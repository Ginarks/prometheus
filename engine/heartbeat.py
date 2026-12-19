"""Dynamic adaptive heartbeat runner with watchdog, auto-replan, and headless control."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
try:
    import fcntl  # type: ignore[import-not-found]
except ImportError:
    fcntl = None  # type: ignore[assignment]
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

from core.state import (
    DATA_DIR,
    PLAN_PATH,
    AgentState,
    atomic_write_text,
    default_plan,
    load_plan,
    save_plan,
)
from engine.events import DEFAULT_EVENTS_PATH, EventBus
from engine.executor import (
    DEFAULT_OVERNIGHT_SUMMARY_PATH,
    StepExecutor,
    RunResult,
    write_overnight_summary,
)
from engine.router import resolve_tier_name
from engine.server import LlamaServerManager, ServerError

DEFAULT_HEARTBEAT_PATH = DATA_DIR / "heartbeat.json"
DEFAULT_HEARTBEAT_MD_PATH = DATA_DIR / "HEARTBEAT.md"
DEFAULT_CONTROL_PATH = DATA_DIR / "control.json"
DEFAULT_HEARTBEAT_LOG_PATH = DATA_DIR / "heartbeat.log"

_UNCHECKED_TASK_RE = re.compile(r"^(\s*[-*]\s+)\[ \]\s+(.+?)\s*$")

ReplanFn = Callable[[dict[str, Any], dict[str, Any], AgentState], list[str] | None]


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def _is_pid_running(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    proc_cmd = Path(f"/proc/{pid}/cmdline")
    try:
        if proc_cmd.is_file():
            raw = proc_cmd.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore").lower()
            if raw and not any(tok in raw for tok in ("python", "prometheus", "cli.py", "heartbeat")):
                return False
    except OSError:
        pass
    return True


@dataclass
class HeartbeatConfig:
    """Tunable timing and recovery thresholds for dynamic heartbeat pacing."""

    active_interval_s: float = 5.0
    idle_interval_s: float = 180.0
    cooldown_intervals_s: tuple[float, ...] = (15.0, 30.0, 60.0, 180.0, 300.0)
    fixed_interval_s: float | None = None
    max_replans: int = 1
    max_same_step_failures: int = 3
    heartbeat_path: Path = DEFAULT_HEARTBEAT_PATH
    heartbeat_md_path: Path = DEFAULT_HEARTBEAT_MD_PATH
    control_path: Path = DEFAULT_CONTROL_PATH
    plan_path: Path = PLAN_PATH
    summary_path: Path = DEFAULT_OVERNIGHT_SUMMARY_PATH
    events_path: Path = DEFAULT_EVENTS_PATH
    slot_lock_path: Path | None = None

    @property
    def resolved_slot_lock_path(self) -> Path:
        if self.slot_lock_path is not None:
            return Path(self.slot_lock_path).expanduser()
        return Path(self.heartbeat_path).expanduser().with_name("fg_slot.lock")


@contextmanager
def acquire_foreground_slot(lock_path: str | os.PathLike[str]):
    """Hold a non-blocking advisory flock while a foreground session uses llama-server."""
    path = Path(lock_path).expanduser()
    fh = None
    locked = False
    if fcntl is None:
        yield True
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(path, "a+", encoding="utf-8")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError:
            locked = False
    except OSError:
        fh = None
    try:
        yield locked
    finally:
        if fh is not None:
            try:
                if locked:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                fh.close()
            except OSError:
                pass


def is_foreground_slot_busy(lock_path: str | os.PathLike[str]) -> bool:
    """Return True if another process holds the foreground server slot lock."""
    if fcntl is None:
        return False
    path = Path(lock_path).expanduser()
    if not path.exists():
        return False
    try:
        with open(path, "a+", encoding="utf-8") as fh:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            except OSError:
                return False
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
    except OSError:
        return False
    return False


@dataclass
class HeartbeatSnapshot:
    """Serializable live status written atomically to data/heartbeat.json."""

    pid: int
    running: bool
    headless: bool
    mode: str  # "active" | "cooldown" | "idle" | "paused" | "stopped"
    interval_s: float
    last_tick_at: str
    next_wake_at: str
    ticks: int
    uptime_s: float
    autonomy: str
    cwd: str
    server_online: bool
    server_tier: str
    server_pid: int | None
    goal: str
    plan_status: str
    completed_steps: int
    total_steps: int
    replan_count: int
    reason: str = ""
    last_error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "pid": self.pid,
            "running": self.running,
            "headless": self.headless,
            "mode": self.mode,
            "interval_s": round(self.interval_s, 2),
            "last_tick_at": self.last_tick_at,
            "next_wake_at": self.next_wake_at,
            "ticks": self.ticks,
            "uptime_s": round(self.uptime_s, 1),
            "autonomy": self.autonomy,
            "cwd": self.cwd,
            "server_online": self.server_online,
            "server_tier": self.server_tier,
            "server_pid": self.server_pid,
            "goal": self.goal,
            "plan_status": self.plan_status,
            "completed_steps": self.completed_steps,
            "total_steps": self.total_steps,
            "replan_count": self.replan_count,
            "reason": self.reason,
            "last_error": self.last_error,
        }


def load_heartbeat_status(path: str | os.PathLike[str] = DEFAULT_HEARTBEAT_PATH) -> dict[str, Any]:
    """Load data/heartbeat.json safely, marking stale PIDs as not running."""
    target = Path(path).expanduser()
    if not target.is_file():
        return {"running": False, "mode": "stopped"}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {"running": False, "mode": "stopped"}
    except (OSError, ValueError):
        return {"running": False, "mode": "stopped"}

    if data.get("running") and not _is_pid_running(data.get("pid")):
        data["running"] = False
        data["mode"] = "stopped"
        data["reason"] = "process exited"
    return data


def write_heartbeat_status(
    snapshot: HeartbeatSnapshot,
    path: str | os.PathLike[str] = DEFAULT_HEARTBEAT_PATH,
) -> Path:
    payload = json.dumps(snapshot.to_dict(), indent=2, ensure_ascii=False) + "\n"
    return atomic_write_text(path, payload, encoding="utf-8")


def send_control_command(
    action: str,
    *,
    control_path: str | os.PathLike[str] = DEFAULT_CONTROL_PATH,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a control command ('stop' | 'pause' | 'resume' | 'wake') for a heartbeat runner."""
    payload: dict[str, Any] = {
        "action": (action or "").strip().lower(),
        "ts": _iso(_now_utc()),
    }
    if extra:
        payload.update(extra)
    return atomic_write_text(control_path, json.dumps(payload, indent=2) + "\n")


def consume_control_command(
    control_path: str | os.PathLike[str] = DEFAULT_CONTROL_PATH,
) -> dict[str, Any] | None:
    """Read and remove a pending control command file if present."""
    target = Path(control_path).expanduser()
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    try:
        target.unlink()
    except OSError:
        pass
    return data if isinstance(data, dict) else None


def parse_heartbeat_tasks(path: str | os.PathLike[str] = DEFAULT_HEARTBEAT_MD_PATH) -> list[str]:
    """Extract unchecked '- [ ] <task>' entries from data/HEARTBEAT.md."""
    target = Path(path).expanduser()
    if not target.is_file():
        return []
    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    tasks: list[str] = []
    for ln in lines:
        m = _UNCHECKED_TASK_RE.match(ln)
        if m:
            task = " ".join(m.group(2).split())
            if task:
                tasks.append(task)
    return tasks


def mark_heartbeat_tasks_done(
    tasks: Sequence[str],
    path: str | os.PathLike[str] = DEFAULT_HEARTBEAT_MD_PATH,
) -> bool:
    """Mark matching '- [ ] <task>' items as '- [x] <task>' in HEARTBEAT.md."""
    target = Path(path).expanduser()
    if not target.is_file() or not tasks:
        return False
    want = {" ".join(t.split()) for t in tasks if t.strip()}
    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False

    changed = False
    new_lines: list[str] = []
    for ln in lines:
        m = _UNCHECKED_TASK_RE.match(ln)
        if m and " ".join(m.group(2).split()) in want:
            new_lines.append(f"{m.group(1)}[x] {m.group(2).strip()}")
            changed = True
        else:
            new_lines.append(ln)
    if changed:
        atomic_write_text(target, "\n".join(new_lines).rstrip() + "\n")
    return changed


def find_independent_pending_step(
    plan: dict[str, Any],
    blocked_step_id: int | None = None,
) -> dict[str, Any] | None:
    """Return the next pending step that does not depend on any blocked step."""
    steps = plan.get("steps") or []
    blocked_ids = {
        int(s["id"])
        for s in steps
        if s.get("status") == "blocked" and s.get("id") is not None
    }
    if blocked_step_id is not None:
        blocked_ids.add(int(blocked_step_id))

    for st in steps:
        if st.get("status") != "pending":
            continue
        deps = {int(d) for d in (st.get("depends_on") or []) if str(d).isdigit()}
        if not (deps & blocked_ids):
            return st
    return None


def apply_replan(
    plan: dict[str, Any],
    blocked_step: dict[str, Any],
    new_instructions: Sequence[str],
) -> dict[str, Any]:
    """Preserve done steps and replace blocked/pending tail with recovery steps."""
    done_steps = [s for s in (plan.get("steps") or []) if s.get("status") == "done"]
    next_id = max((int(s.get("id") or 0) for s in done_steps), default=0) + 1

    recovery_steps: list[dict[str, Any]] = []
    for idx, instr in enumerate(new_instructions, start=next_id):
        cleaned = " ".join((instr or "").strip().split())
        if cleaned:
            recovery_steps.append(
                {
                    "id": idx,
                    "instruction": cleaned,
                    "status": "pending",
                    "attempts": 0,
                    "last_error": "",
                    "summary": "",
                }
            )

    if not recovery_steps:
        return plan

    blocked_id = blocked_step.get("id", "?")
    blocked_err = " ".join(str(blocked_step.get("last_error") or "blocked").split())[:120]
    scratch = list(plan.get("scratchpad") or [])
    scratch.append(f"Replanned from Step {blocked_id} blocker: {blocked_err}")

    plan["steps"] = [*done_steps, *recovery_steps]
    plan["scratchpad"] = scratch[-12:]
    plan["replan_count"] = int(plan.get("replan_count") or 0) + 1
    plan["status"] = "active"
    plan["current_step"] = recovery_steps[0]["id"]
    return plan


def recover_from_blocker(
    plan: dict[str, Any],
    blocked_step: dict[str, Any],
    state: AgentState,
    *,
    replan_fn: ReplanFn | None = None,
    max_replans: int = 1,
) -> tuple[bool, str]:
    """Try auto-replan once, or skip to an independent pending step."""
    replan_count = int(plan.get("replan_count") or 0)
    if replan_count < max_replans and replan_fn is not None:
        try:
            new_steps = replan_fn(plan, blocked_step, state) or []
        except Exception:
            new_steps = []
        cleaned = [" ".join(s.split()) for s in new_steps if s and s.strip()]
        if cleaned:
            apply_replan(plan, blocked_step, cleaned)
            return True, f"auto-replanned ({len(cleaned)} recovery steps, replan #{plan['replan_count']})"

    nxt = find_independent_pending_step(plan, blocked_step.get("id"))
    if nxt is not None:
        nxt["status"] = "in_progress"
        plan["current_step"] = nxt.get("id", 0)
        plan["status"] = "active"
        return True, f"skipped blocked step {blocked_step.get('id')} -> step {nxt.get('id')}"

    return False, "no replans or independent pending steps remaining"


def compute_next_interval(
    plan: dict[str, Any],
    *,
    server_online: bool,
    cooldown_level: int,
    has_checklist_tasks: bool,
    paused: bool,
    config: HeartbeatConfig,
) -> tuple[str, float, str]:
    """Compute dynamic (mode, interval_seconds, reason) from current runtime needs."""
    if paused:
        return "paused", max(1.0, config.idle_interval_s), "paused"

    if not server_online:
        idx = min(max(0, cooldown_level), len(config.cooldown_intervals_s) - 1)
        delay = config.cooldown_intervals_s[idx]
        if config.fixed_interval_s is not None and config.fixed_interval_s > 0:
            delay = min(delay, config.fixed_interval_s)
        return "cooldown", delay, "server unavailable / cooldown backoff"

    steps = plan.get("steps") or []
    has_actionable = any(s.get("status") in ("pending", "in_progress") for s in steps)
    if has_actionable or has_checklist_tasks:
        delay = config.active_interval_s
        if config.fixed_interval_s is not None and config.fixed_interval_s > 0:
            delay = min(delay, config.fixed_interval_s)
        return "active", max(0.0, delay), "actionable plan/checklist work"

    delay = config.idle_interval_s
    if config.fixed_interval_s is not None and config.fixed_interval_s > 0:
        delay = config.fixed_interval_s
    return "idle", max(1.0, delay), "watching plan.json & HEARTBEAT.md"


class HeartbeatRunner:
    """Decoupled dynamic heartbeat & execution driver (in-thread or detached headless)."""

    def __init__(
        self,
        state: AgentState,
        executor: StepExecutor,
        *,
        server_manager: LlamaServerManager | None = None,
        event_bus: EventBus | None = None,
        replan_fn: ReplanFn | None = None,
        busy_fn: Callable[[], bool] | None = None,
        config: HeartbeatConfig | None = None,
        headless: bool = False,
    ) -> None:
        self.state = state
        self.executor = executor
        self.server_manager = server_manager
        self.config = config or HeartbeatConfig(
            plan_path=executor.plan_path,
        )
        self.event_bus = event_bus or EventBus(self.config.events_path)
        self.replan_fn = replan_fn
        self.busy_fn = busy_fn
        self.headless = headless

        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._paused = False
        self._ticks = 0
        self._started_mono = time.monotonic()
        self._cooldown_level = 0
        self._last_failed_step_id: int | None = None
        self._same_step_failures = 0
        self._last_error = ""
        self._active_checklist_tasks: list[str] = []

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_paused(self) -> bool:
        return self._paused

    def set_fixed_interval(self, seconds: float | None) -> None:
        self.config.fixed_interval_s = None if seconds is None else max(0.5, float(seconds))
        self.wake()

    def pause(self) -> None:
        self._paused = True
        self.event_bus.emit("heartbeat", "Heartbeat paused")
        self.wake()

    def resume(self) -> None:
        self._paused = False
        self.event_bus.emit("heartbeat", "Heartbeat resumed")
        self.wake()

    def wake(self) -> None:
        self._wake_event.set()

    def _check_and_recover_server(self) -> bool:
        if self.server_manager is None:
            return True
        if self.server_manager.check_health():
            self._cooldown_level = 0
            return True

        preferred_tier = resolve_tier_name(self.state.active_server_model) or "xs"
        self.state.failed_tiers.clear()
        for tier in (preferred_tier, "xs", "caveman"):
            if tier in self.state.failed_tiers:
                continue
            try:
                self.server_manager.ensure_tier(self.state, tier)
                self._cooldown_level = 0
                self.event_bus.emit("server", f"Recovered llama-server on tier '{tier}'", tier=tier)
                return True
            except ServerError as exc:
                self._last_error = str(exc)
        self._cooldown_level = min(
            self._cooldown_level + 1,
            len(self.config.cooldown_intervals_s) - 1,
        )
        self.event_bus.emit(
            "server",
            f"llama-server unhealthy (cooldown level {self._cooldown_level})",
            error=self._last_error,
        )
        return False

    def _process_control(self) -> str | None:
        cmd = consume_control_command(self.config.control_path)
        if not cmd:
            return None
        action = str(cmd.get("action") or "").strip().lower()
        if action == "stop":
            self._stop_event.set()
            return "stop"
        if action == "wake":
            self._wake_event.set()
        elif action == "pause":
            self._paused = True
        elif action == "resume":
            self._paused = False
        elif action == "interval" and cmd.get("seconds") is not None:
            try:
                self.config.fixed_interval_s = float(cmd["seconds"])
            except (TypeError, ValueError):
                pass
        return action

    def _maybe_load_heartbeat_md(self, plan: dict[str, Any]) -> dict[str, Any]:
        steps = plan.get("steps") or []
        has_actionable = any(s.get("status") in ("pending", "in_progress") for s in steps)
        if has_actionable:
            return plan

        tasks = parse_heartbeat_tasks(self.config.heartbeat_md_path)
        if not tasks:
            return plan

        new_plan = default_plan(goal="HEARTBEAT.md tasks", steps=tasks)
        new_plan["source"] = "heartbeat_md"
        save_plan(new_plan, self.config.plan_path)
        self._active_checklist_tasks = list(tasks)
        self.event_bus.emit(
            "heartbeat",
            f"Loaded {len(tasks)} task(s) from HEARTBEAT.md",
            tasks=len(tasks),
        )
        return new_plan

    def _emit_snapshot(
        self,
        plan: dict[str, Any],
        *,
        running: bool,
        mode: str,
        interval_s: float,
        reason: str,
        server_online: bool,
    ) -> HeartbeatSnapshot:
        now = _now_utc()
        next_wake = now + timedelta(seconds=interval_s) if running else now
        steps = plan.get("steps") or []
        done_count = sum(1 for s in steps if s.get("status") == "done")
        snap = HeartbeatSnapshot(
            pid=os.getpid(),
            running=running,
            headless=self.headless,
            mode=mode,
            interval_s=interval_s,
            last_tick_at=_iso(now),
            next_wake_at=_iso(next_wake),
            ticks=self._ticks,
            uptime_s=time.monotonic() - self._started_mono,
            autonomy=self.state.autonomy,
            cwd=self.state.cwd,
            server_online=server_online,
            server_tier=resolve_tier_name(self.state.active_server_model) or "-",
            server_pid=self.state.active_server_pid,
            goal=str(plan.get("goal") or "(none)"),
            plan_status=str(plan.get("status") or "idle"),
            completed_steps=done_count,
            total_steps=len(steps),
            replan_count=int(plan.get("replan_count") or 0),
            reason=reason,
            last_error=self._last_error,
        )
        write_heartbeat_status(snap, self.config.heartbeat_path)
        return snap

    def tick(self) -> HeartbeatSnapshot:
        """Execute one dynamic heartbeat cycle: health check, step/replan, and snapshot."""
        self._ticks += 1
        ctrl = self._process_control()
        plan = load_plan(self.config.plan_path)
        if ctrl == "stop" or self._stop_event.is_set():
            return self._emit_snapshot(
                plan,
                running=False,
                mode="stopped",
                interval_s=0.0,
                reason="stopped by control",
                server_online=self.server_manager.check_health() if self.server_manager else True,
            )

        if self._paused:
            mode, interval_s, reason = compute_next_interval(
                plan,
                server_online=True,
                cooldown_level=0,
                has_checklist_tasks=bool(parse_heartbeat_tasks(self.config.heartbeat_md_path)),
                paused=True,
                config=self.config,
            )
            return self._emit_snapshot(
                plan,
                running=True,
                mode=mode,
                interval_s=interval_s,
                reason=reason,
                server_online=self.server_manager.check_health() if self.server_manager else True,
            )

        fg_busy = (
            (self.busy_fn is not None and self.busy_fn())
            or (self.headless and is_foreground_slot_busy(self.config.resolved_slot_lock_path))
        )
        if fg_busy:
            return self._emit_snapshot(
                plan,
                running=True,
                mode="active",
                interval_s=self.config.active_interval_s,
                reason="foreground turn active",
                server_online=self.server_manager.check_health() if self.server_manager else True,
            )

        plan = self._maybe_load_heartbeat_md(plan)
        steps = plan.get("steps") or []
        has_actionable = any(s.get("status") in ("pending", "in_progress") for s in steps)

        server_online = self._check_and_recover_server() if (has_actionable or self.server_manager) else True

        if has_actionable and server_online:
            self.state.failed_tiers.clear()
            step = next((s for s in steps if s.get("status") in ("pending", "in_progress")), None)
            if step is not None:
                step_id = int(step.get("id") or 0)
                remaining = [s for s in steps if s.get("status") in ("pending", "in_progress")]
                is_final = len(remaining) <= 1
                self.event_bus.emit(
                    "step_start",
                    f"Starting step {step_id}/{len(steps)}: {step.get('instruction', '')[:90]}",
                    step_id=step_id,
                    total_steps=len(steps),
                )
                try:
                    res = self.executor.run_step(self.state, plan, step, is_final_step=is_final)
                except KeyboardInterrupt:
                    self._stop_event.set()
                    self._last_error = "interrupted by user"
                    save_plan(plan, self.config.plan_path)
                    return self._emit_snapshot(
                        plan,
                        running=False,
                        mode="stopped",
                        interval_s=0.0,
                        reason="interrupted",
                        server_online=server_online,
                    )

                if res.status == "done":
                    self._last_failed_step_id = None
                    self._same_step_failures = 0
                    self._last_error = ""
                    self.event_bus.emit(
                        "step_done",
                        f"Step {res.step_id}/{len(steps)} done (subturns={res.subturns_used})",
                        step_id=res.step_id,
                        total_steps=len(steps),
                        subturns=res.subturns_used,
                        tier=res.tier_used,
                    )
                    # Finalize overnight summary & HEARTBEAT.md checkoff when plan completes.
                    if not any(s.get("status") in ("pending", "in_progress") for s in (plan.get("steps") or [])):
                        done_n = sum(1 for s in (plan.get("steps") or []) if s.get("status") == "done")
                        run_res = RunResult(
                            plan_status=str(plan.get("status") or "done"),
                            completed_steps=done_n,
                            total_steps=len(plan.get("steps") or []),
                            step_results=[res],
                        )
                        write_overnight_summary(plan, run_res, self.config.summary_path, cycles=self._ticks)
                        if plan.get("source") == "heartbeat_md" and self._active_checklist_tasks:
                            mark_heartbeat_tasks_done(self._active_checklist_tasks, self.config.heartbeat_md_path)
                            self._active_checklist_tasks = []
                        self.event_bus.emit("exec_done", f"Plan finished ({done_n}/{len(plan.get('steps') or [])} steps)")
                else:
                    self._last_error = res.last_error or res.status
                    if self._last_failed_step_id == step_id:
                        self._same_step_failures += 1
                    else:
                        self._last_failed_step_id = step_id
                        self._same_step_failures = 1

                    self.event_bus.emit(
                        "step_fail",
                        f"Step {step_id} {res.status}: {self._last_error[:120]}",
                        step_id=step_id,
                        status=res.status,
                        error=self._last_error,
                    )

                    if res.status == "blocked" or self._same_step_failures >= self.config.max_same_step_failures:
                        if step.get("status") != "blocked":
                            step["status"] = "blocked"
                            step["last_error"] = self._last_error
                        recovered, rec_msg = recover_from_blocker(
                            plan,
                            step,
                            self.state,
                            replan_fn=self.replan_fn,
                            max_replans=self.config.max_replans,
                        )
                        save_plan(plan, self.config.plan_path)
                        if recovered:
                            self._last_failed_step_id = None
                            self._same_step_failures = 0
                            self.event_bus.emit("replan", rec_msg, step_id=step_id)
                        else:
                            plan["status"] = "blocked"
                            save_plan(plan, self.config.plan_path)
                            done_n = sum(1 for s in (plan.get("steps") or []) if s.get("status") == "done")
                            run_res = RunResult(
                                plan_status="blocked",
                                completed_steps=done_n,
                                total_steps=len(plan.get("steps") or []),
                                step_results=[res],
                                halted_reason=self._last_error,
                            )
                            write_overnight_summary(plan, run_res, self.config.summary_path, cycles=self._ticks)
                            self.event_bus.emit("exec_done", f"Plan halted on blocker: {self._last_error[:120]}")

        elif has_actionable and not server_online:
            # Server down: cooldown mode will retry on next wake.
            pass

        refreshed = load_plan(self.config.plan_path)
        mode, interval_s, reason = compute_next_interval(
            refreshed,
            server_online=server_online,
            cooldown_level=self._cooldown_level,
            has_checklist_tasks=bool(parse_heartbeat_tasks(self.config.heartbeat_md_path)),
            paused=self._paused,
            config=self.config,
        )
        return self._emit_snapshot(
            refreshed,
            running=not self._stop_event.is_set(),
            mode=mode,
            interval_s=interval_s,
            reason=reason,
            server_online=server_online,
        )

    def run_forever(self, *, max_ticks: int | None = None) -> HeartbeatSnapshot:
        """Run dynamic heartbeat loop until stopped, control='stop', or max_ticks reached."""
        self._stop_event.clear()
        self.event_bus.emit(
            "heartbeat",
            f"Heartbeat started (headless={self.headless}, pid={os.getpid()})",
            pid=os.getpid(),
            headless=self.headless,
        )
        last_snap: HeartbeatSnapshot | None = None
        while not self._stop_event.is_set():
            if max_ticks is not None and self._ticks >= max_ticks:
                break
            last_snap = self.tick()
            if self._stop_event.is_set() or not last_snap.running:
                break
            if max_ticks is not None and self._ticks >= max_ticks:
                break
            self._wake_event.clear()
            wait_s = max(0.05, last_snap.interval_s)
            # Wake every <= 1s to check control commands promptly during long idle sleeps.
            deadline = time.monotonic() + wait_s
            while not self._stop_event.is_set() and not self._wake_event.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                if self._process_control() == "stop":
                    break
                self._wake_event.wait(timeout=min(1.0, rem))

        plan = load_plan(self.config.plan_path)
        final_snap = self._emit_snapshot(
            plan,
            running=False,
            mode="stopped",
            interval_s=0.0,
            reason="heartbeat stopped",
            server_online=self.server_manager.check_health() if self.server_manager else True,
        )
        self.event_bus.emit("heartbeat", "Heartbeat stopped")
        return final_snap

    def start_in_thread(self) -> threading.Thread:
        """Start dynamic heartbeat loop in a daemon background thread."""
        if self.is_running:
            assert self._thread is not None
            return self._thread
        self._stop_event.clear()
        t = threading.Thread(target=self.run_forever, name="gin-heartbeat", daemon=True)
        self._thread = t
        t.start()
        return t

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None
