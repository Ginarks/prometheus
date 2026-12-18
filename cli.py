#!/usr/bin/env python3
"""Interactive v2 CLI & headless runner wiring state, policy, router, server, heartbeat, and Rich UI."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from rich.panel import Panel

from core.policy import AUTONOMY_MODES, normalize_autonomy
from core.state import DATA_DIR, PLAN_PATH, AgentState, default_plan, load_plan, save_plan
from engine.adapters import (
    DEFAULT_ALLOW_PATH,
    ChatInterrupted,
    DurableStepExecutor,
    LlamaChatError,
    change_directory,
    get_llama_ctx,
    load_dotenv,
    make_chat_fn,
    make_tool_fn,
    strip_control_chars,
)
from engine.context import DEFAULT_STATE_PATH, compact_subturns
from engine.events import DEFAULT_EVENTS_PATH, Event, EventBus
from engine.executor import (
    DEFAULT_OVERNIGHT_SUMMARY_PATH,
    RunResult,
    StepResult,
    has_tool_failure,
    has_unexecuted_tool_call,
)
from engine.heartbeat import (
    DEFAULT_CONTROL_PATH,
    DEFAULT_HEARTBEAT_LOG_PATH,
    DEFAULT_HEARTBEAT_MD_PATH,
    DEFAULT_HEARTBEAT_PATH,
    HeartbeatConfig,
    HeartbeatRunner,
    load_heartbeat_status,
    send_control_command,
)
from engine.router import ModelRouter, RouteDecision
from engine.server import LlamaServerManager, ServerError
from engine.worker import ApprovalQueue, TaskWorker
from ui.async_term import AsyncTerminal, default_slash_completer
from ui.tui import RichUI, build_dashboard, build_plan_table, build_status_text, setup_readline

CHAT_SYSTEM_PROMPT = (
    "You are gin, a sharp local technical assistant. Be direct, verify before claiming, "
    "and use exact bracket syntax ([tool] <verb> <arg>, [write] <path>...END, [edit] <path>...END) "
    "when tools are needed."
)

PLANNER_SYSTEM_PROMPT = (
    "You are gin in PLANNER mode. Break the goal into 3 to 7 concrete, ordered steps. "
    "Output ONLY a numbered list (1. ..., 2. ...), concise and actionable."
)

REPLANNER_SYSTEM_PROMPT = (
    "You are gin in RECOVERY PLANNER mode. A step was blocked during unattended execution. "
    "Output ONLY 2 to 4 concise, numbered recovery steps (1. ..., 2. ...) to resolve or work around the blocker."
)


def parse_plan_steps(raw_text: str) -> list[str]:
    """Parse a numbered or bulleted planner response into clean step instructions."""
    steps: list[str] = []
    for line in (raw_text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        m = re.match(r"^(?:step\s*\d+[:.)-]?|\d+[.)]|[-*])\s+(.+)$", s, flags=re.IGNORECASE)
        if m:
            item = " ".join(m.group(1).strip().split())
            if item:
                steps.append(item)
    return steps[:10]


def _build_chat_system_prompt(query: str = "", cwd: str = "") -> str:
    base = f"{CHAT_SYSTEM_PROMPT}\nCurrent working directory: {cwd}" if cwd else CHAT_SYSTEM_PROMPT
    try:
        from gintools.memory import build_system_prompt
        return build_system_prompt(base, query)
    except Exception:
        return base


def _reset_web_budget_safe() -> None:
    try:
        from gintools.web import reset_web_budget
        reset_web_budget()
    except Exception:
        pass


def _set_plan_executing_safe(active: bool) -> None:
    try:
        from gintools.tools import set_plan_executing
        set_plan_executing(active)
    except Exception:
        pass


def _close_gate_io_safe() -> None:
    try:
        from gintools.tools import close_gate_io
        close_gate_io()
    except Exception:
        pass


_STATUS_MARKERS: dict[str, str] = {
    "done": "[✓]",
    "in_progress": "[→]",
    "blocked": "[!]",
    "error": "[!]",
    "checkpointed": "[!]",
    "interrupted": "[!]",
    "capped": "[!]",
    "pending": "[·]",
    "idle": "[·]",
}


def status_marker(status: str) -> str:
    """Return a compact visual status marker for a step or run status."""
    return _STATUS_MARKERS.get((status or "").strip().lower(), "[·]")


def format_step_status_line(
    step_res: StepResult,
    total_steps: int,
    *,
    verbose: bool = False,
) -> str:
    """Render one compact status line for a completed/halted step."""
    marker = status_marker(step_res.status)
    line = (
        f"  {marker} step {step_res.step_id}/{total_steps} "
        f"| status={step_res.status} | subturns={step_res.subturns_used}"
    )
    if verbose and step_res.tier_used:
        line += f" | tier={step_res.tier_used}"
    if step_res.last_error:
        err = " ".join(step_res.last_error.split())[:100]
        line += f" | err={err}"
    return line


def _format_tool_preview(out: str, max_chars: int = 300, max_lines: int = 6) -> str:
    text = (out or "").strip()
    if not text:
        return "(no output)"
    lines = text.splitlines()
    clipped = False
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        clipped = True
    preview = "\n".join(lines)
    if len(preview) > max_chars:
        preview = preview[:max_chars].rstrip()
        clipped = True
    return f"{preview} ... [{len(text)} chars]" if clipped else preview


def parse_exec_args(arg: str) -> tuple[bool, int | None, str | None]:
    """Parse /exec arguments into (until_done, max_cycles_or_steps, error_msg)."""
    tokens = (arg or "").strip().split()
    if not tokens:
        return False, None, None

    until_done = False
    limit: int | None = None
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        low = tok.lower()
        if low in ("loop", "--until-done", "until-done"):
            until_done = True
            i += 1
            continue
        if low in ("--max-steps", "--max-cycles"):
            if i + 1 >= len(tokens):
                return False, None, f"missing value after {tok}"
            try:
                limit = max(1, int(tokens[i + 1]))
            except ValueError:
                return False, None, f"invalid integer '{tokens[i + 1]}'"
            i += 2
            continue
        if low.startswith(("--max-steps=", "--max-cycles=")):
            val = tok.split("=", 1)[1]
            try:
                limit = max(1, int(val))
            except ValueError:
                return False, None, f"invalid integer '{val}'"
            i += 1
            continue
        try:
            limit = max(1, int(tok))
            i += 1
            continue
        except ValueError:
            return False, None, "usage: /exec [loop|--until-done] [max_cycles] [--max-steps N]"

    if until_done and limit is None:
        limit = 50
    return until_done, limit, None


def _format_plan_summary(plan: dict[str, Any]) -> str:
    goal = plan.get("goal") or "(none)"
    status = plan.get("status") or "idle"
    steps = plan.get("steps") or []
    lines = [f"  {status_marker(status)} [plan] status={status} goal={goal} ({len(steps)} steps)"]
    for st in steps:
        sid = st.get("id", "?")
        st_status = st.get("status", "pending")
        attempts = st.get("attempts", 0)
        instr = st.get("instruction", "")
        err = st.get("last_error", "")
        extra = f" | err={err[:80]}" if err else ""
        lines.append(f"    {status_marker(st_status)} {sid}. (x{attempts}) {instr}{extra}")
    return "\n".join(lines)


def _drain_pasted_stdin_lines(stream: Any = None, timeout: float = 0.04) -> list[str]:
    """Read any immediately buffered continuation lines from stdin after a multi-line paste."""
    s = sys.stdin if stream is None else stream
    if s is None:
        return []
    try:
        fd = s.fileno()
    except (AttributeError, OSError, ValueError):
        return []

    extra: list[str] = []
    while True:
        try:
            ready, _, _ = select.select([fd], [], [], timeout)
        except (OSError, ValueError):
            break
        if not ready:
            break
        nxt = s.readline()
        if not nxt:
            break
        extra.append(nxt.rstrip("\r\n"))
        timeout = 0.005
    return extra


def launch_headless_daemon(
    *,
    autonomy: str = "autonomous",
    cwd: str | None = None,
    interval_s: float | None = None,
    heartbeat_path: str | os.PathLike[str] = DEFAULT_HEARTBEAT_PATH,
    log_path: str | os.PathLike[str] = DEFAULT_HEARTBEAT_LOG_PATH,
    script_path: str | os.PathLike[str] | None = None,
) -> tuple[bool, int | None, str]:
    """Spawn a detached headless heartbeat process if one is not already active."""
    cur = load_heartbeat_status(heartbeat_path)
    if cur.get("running") and cur.get("headless") and cur.get("pid"):
        return False, int(cur["pid"]), f"already running (pid={cur['pid']}, mode={cur.get('mode')})"

    target_script = str(Path(script_path or __file__).resolve())
    argv = [sys.executable, target_script, "--headless", "--autonomy", normalize_autonomy(autonomy)]
    if cwd:
        argv.extend(["--cwd", cwd])
    if interval_s is not None:
        argv.extend(["--interval", str(interval_s)])

    log_file = Path(log_path).expanduser()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            argv,
            stdout=lf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    return True, proc.pid, f"started detached heartbeat daemon (pid={proc.pid}, log={log_file})"


class ReplSession:
    """Owns interactive v2 REPL state, slash commands, heartbeat, and Rich UI binding."""

    def __init__(
        self,
        *,
        state: AgentState | None = None,
        router: ModelRouter | None = None,
        server_manager: LlamaServerManager | None = None,
        chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]] | None = None,
        tool_fn: Callable[[str, AgentState], Any] | None = None,
        plan_path: str | os.PathLike[str] = PLAN_PATH,
        state_path: str | os.PathLike[str] = DEFAULT_STATE_PATH,
        allow_path: str | os.PathLike[str] = DEFAULT_ALLOW_PATH,
        overnight_summary_path: str | os.PathLike[str] = DEFAULT_OVERNIGHT_SUMMARY_PATH,
        events_path: str | os.PathLike[str] | None = None,
        heartbeat_path: str | os.PathLike[str] | None = None,
        heartbeat_md_path: str | os.PathLike[str] | None = None,
        control_path: str | os.PathLike[str] | None = None,
        show_thoughts: bool = False,
        verbose: bool = False,
        loop_backoff_seconds: float = 1.0,
        max_subturns: int = 6,
        max_chat_subturns: int = 8,
        out: Any = None,
        confirm_fn: Callable[[str], str] | None = None,
        ui: RichUI | None = None,
        async_term: AsyncTerminal | None = None,
        approval_queue: ApprovalQueue | None = None,
        worker: TaskWorker | None = None,
        headless: bool = False,
    ) -> None:
        self.state = state or AgentState()
        self.state.autonomy = normalize_autonomy(self.state.autonomy)
        self.plan_path = Path(plan_path).expanduser()
        self.state_path = Path(state_path).expanduser()
        self.allow_path = Path(allow_path).expanduser()
        self.overnight_summary_path = Path(overnight_summary_path).expanduser()

        # Isolate runtime heartbeat/event files alongside custom plan_path during tests.
        is_default_plan = self.plan_path.resolve() == PLAN_PATH.resolve()
        runtime_dir = DATA_DIR if is_default_plan else self.plan_path.parent
        self.events_path = Path(events_path).expanduser() if events_path else (
            DEFAULT_EVENTS_PATH if is_default_plan else runtime_dir / "events.jsonl"
        )
        self.heartbeat_path = Path(heartbeat_path).expanduser() if heartbeat_path else (
            DEFAULT_HEARTBEAT_PATH if is_default_plan else runtime_dir / "heartbeat.json"
        )
        self.heartbeat_md_path = Path(heartbeat_md_path).expanduser() if heartbeat_md_path else (
            DEFAULT_HEARTBEAT_MD_PATH if is_default_plan else runtime_dir / "HEARTBEAT.md"
        )
        self.control_path = Path(control_path).expanduser() if control_path else (
            DEFAULT_CONTROL_PATH if is_default_plan else runtime_dir / "control.json"
        )

        self.show_thoughts = show_thoughts
        self.verbose = verbose
        self._in_exec = False
        self._in_chat = False
        self._headless = bool(headless)
        self._owns_heartbeat_daemon = False
        self.loop_backoff_seconds = max(0.0, float(loop_backoff_seconds))
        self.max_subturns = max(1, int(max_subturns))
        self.max_chat_subturns = max_chat_subturns
        self.out = sys.stdout if out is None else out
        self.ui = ui or RichUI(out=self.out)
        self.async_term = async_term
        self.route_mode = "auto"
        self.prev_route_mode = "auto"

        self.event_bus = EventBus(self.events_path)
        self.approval_queue = approval_queue or ApprovalQueue(event_bus=self.event_bus)
        self.worker = worker or TaskWorker(
            event_bus=self.event_bus,
            approval_queue=self.approval_queue,
        )
        self._live_refresh_cb: Callable[[], None] | None = None
        self.event_bus.subscribe(self._on_event)

        ctx_limit = get_llama_ctx()
        self.router = router or ModelRouter(ctx_limit=ctx_limit)
        self.server_manager = server_manager or LlamaServerManager()
        self.chat_fn = chat_fn or make_chat_fn(
            self.state,
            self.server_manager,
            show_thoughts=lambda: self.show_thoughts,
            use_heartbeat=lambda: self.verbose and self.async_term is None and not self._headless,
            suppress_stream=lambda: self._headless or (self._in_exec and not self.verbose),
            stream_out=self.out,
            on_token=self.async_term.write_stream_delta if self.async_term is not None else None,
            cancel_event=self.worker.cancel_event,
        )

        def _wrapped_confirm(prompt: str) -> str:
            if confirm_fn is not None:
                if self.async_term is None:
                    with self.ui.suspend_live():
                        return confirm_fn(prompt)
                return confirm_fn(prompt)
            if self._headless:
                return "n"
            if self.async_term is not None:
                raw_cmd = prompt.strip()
                if raw_cmd.startswith("$ "):
                    raw_cmd = raw_cmd[2:].split("   (Y/n", 1)[0].strip()
                return self.approval_queue.request_approval(
                    raw_cmd,
                    prompt,
                    cancel_event=self.worker.cancel_event,
                )
            with self.ui.suspend_live():
                from engine.adapters import _default_confirm_gate
                return _default_confirm_gate(prompt)

        def _tool_log(msg: str) -> None:
            if self.async_term is not None:
                self.async_term.write_above_prompt(msg)
            elif not self._in_exec or not self.ui.is_interactive:
                self._println(msg)

        effective_confirm = (
            _wrapped_confirm
            if (confirm_fn is not None or self._headless or self.async_term is not None or self.ui.is_interactive)
            else None
        )
        self.tool_fn = tool_fn or make_tool_fn(
            allow_path=self.allow_path,
            confirm_fn=effective_confirm,
            log_fn=_tool_log,
        )
        self.executor = DurableStepExecutor(
            chat_fn=self.chat_fn,
            tool_fn=self.tool_fn,
            router=self.router,
            server_manager=self.server_manager,
            plan_path=self.plan_path,
            state_path=self.state_path,
            max_subturns=self.max_subturns,
            ctx_limit=ctx_limit,
            on_tool=self._on_exec_tool,
            cancel_event=self.worker.cancel_event,
        )
        self.heartbeat_config = HeartbeatConfig(
            heartbeat_path=self.heartbeat_path,
            heartbeat_md_path=self.heartbeat_md_path,
            control_path=self.control_path,
            plan_path=self.plan_path,
            summary_path=self.overnight_summary_path,
            events_path=self.events_path,
        )
        self.heartbeat = HeartbeatRunner(
            self.state,
            self.executor,
            server_manager=self.server_manager,
            event_bus=self.event_bus,
            replan_fn=self._replan_from_blocker,
            busy_fn=lambda: self._in_exec or self._in_chat or self.worker.is_busy,
            config=self.heartbeat_config,
            headless=self._headless,
        )

        if not self.state.msgs:
            self.state.msgs = [{"role": "system", "content": _build_chat_system_prompt("", self.state.cwd)}]

    def build_prompt(self) -> str:
        """Dynamic prompt label reflecting pending approvals or active background tasks."""
        pending = self.approval_queue.current_prompt()
        if pending is not None:
            return f"approve #{pending.request_id} [y/n/s/a]> "
        if self.worker.is_busy:
            label = self.worker.current_label or "busy"
            return f"gin [{label}]> "
        return "gin> "

    def _println(self, text: str = "") -> None:
        if self.async_term is not None:
            self.async_term.write_above_prompt(text)
            return
        self.out.write(f"{text}\n")
        self.out.flush()

    def _print_renderable(self, item: Any) -> None:
        if self.async_term is not None:
            self.async_term.write_above_prompt(item)
            return
        self.ui.console.print(item)

    def _on_event(self, ev: Event) -> None:
        cb = self._live_refresh_cb
        if cb is not None:
            try:
                cb()
            except Exception:
                pass
        if self.async_term is None:
            return
        if ev.kind == "tool":
            marker = "[!]" if ev.data.get("failed") else "[·]"
            self.async_term.write_above_prompt(f"  {marker} -> {ev.message}")
        elif ev.kind in ("step_done", "step_fail"):
            self.async_term.write_above_prompt(f"  {ev.message}")
        elif ev.kind == "approval":
            self.async_term.write_above_prompt(f"  [?] {ev.message}")
            self.async_term.redraw_prompt()
        elif ev.kind in ("error", "task_cancel", "task_error"):
            self.async_term.write_above_prompt(f"  [!] {ev.message}")
            self.async_term.redraw_prompt()
        elif ev.kind in ("worker", "task_done"):
            if self.verbose and ev.kind == "worker":
                self.async_term.write_above_prompt(f"  [·] {ev.message}")
            self.async_term.redraw_prompt()
        elif ev.kind == "exec_start" and self.verbose:
            self.async_term.write_above_prompt(f"  [→] {ev.message}")

    def _on_exec_tool(self, out: str, failed: bool) -> None:
        marker = "[!]" if failed else "[·]"
        preview = _format_tool_preview(out, max_chars=240, max_lines=4)
        self.event_bus.emit("tool", preview, failed=failed)
        if self.async_term is None and not self.ui.is_interactive:
            self._println(f"  {marker} -> {preview}")

    def _replan_from_blocker(
        self,
        plan: dict[str, Any],
        blocked_step: dict[str, Any],
        state: AgentState,
    ) -> list[str] | None:
        prompt = (
            f"Goal: {plan.get('goal')}\n"
            f"Blocked Step #{blocked_step.get('id')}: {blocked_step.get('instruction')}\n"
            f"Error: {blocked_step.get('last_error')}\n"
            f"Recent Scratchpad:\n" + "\n".join(f"- {s}" for s in (plan.get("scratchpad") or [])[-5:])
        )
        decision = self.router.route(
            state,
            step_text=prompt,
            attempt=2,
            subturn=1,
            max_subturns=1,
            is_final_step=True,
            route_mode=self.route_mode,
            app_mode="planner",
        )
        msgs = [
            {"role": "system", "content": REPLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        reply, _ = self.chat_fn(msgs, decision)
        steps = parse_plan_steps(reply)
        return steps or None

    def print_status_banner(self) -> None:
        plan = load_plan(self.plan_path)
        hb = load_heartbeat_status(self.heartbeat_path)
        online = self.server_manager.check_health() if (self.async_term is not None or self.ui.is_interactive) else None
        if self.async_term is not None:
            self.async_term.write_above_prompt(
                build_status_text(self.state, plan, hb, server_online=online)
            )
        elif self.ui.is_interactive:
            self.ui.print_status_bar(self.state, plan, hb, server_online=online)
        else:
            steps = plan.get("steps") or []
            done_n = sum(1 for s in steps if s.get("status") == "done")
            self._println(
                f"gintools v2 | cwd={self.state.cwd} | autonomy={self.state.autonomy} "
                f"| hb={hb.get('mode', 'off')} | plan={done_n}/{len(steps)}"
            )

    def reset(self) -> None:
        """Handle /reset: reset session flags and clear conversation history."""
        self.state.reset_session_flags()
        self.state.last_gear = 0
        self.state.msgs = [{"role": "system", "content": _build_chat_system_prompt("", self.state.cwd)}]
        self.route_mode = "auto"
        self.prev_route_mode = "auto"
        self.event_bus.emit("info", "Session flags and conversation history cleared")
        self._println("  [reset] session flags and conversation history cleared (memory.md, state.md, plan.json kept)")

    def start_new_turn(self) -> None:
        """Clear per-turn tier failure state at the beginning of each new user turn."""
        self.state.failed_tiers.clear()

    def _handle_cwd_cmd(self, arg: str) -> None:
        cleaned = arg.strip()
        if not cleaned:
            self._println(f"  [cwd] {self.state.cwd}")
            return
        res = change_directory(cleaned, self.state)
        if res.startswith("error:"):
            self._println(f"  [cwd] {res}")
            return
        self._println(f"  [cwd] {self.state.cwd}")

    def _handle_autonomy_cmd(self, arg: str) -> None:
        cleaned = arg.strip().lower()
        if not cleaned:
            self._println(f"  [autonomy] current={self.state.autonomy} (options: {', '.join(AUTONOMY_MODES)})")
            return
        if cleaned not in AUTONOMY_MODES:
            self._println(f"  [autonomy] invalid '{arg}' -> use: {', '.join(AUTONOMY_MODES)}")
            return
        self.state.autonomy = normalize_autonomy(cleaned)
        self._println(f"  [autonomy] set to {self.state.autonomy}")

    def _handle_route_cmd(self, op: str, arg: str) -> None:
        if op == "/auto":
            self.route_mode = "auto"
            self.prev_route_mode = "auto"
            self.state.auto_floor = "q3"
            self.state.manual_ttl = 0
            self.state.latched_caveman = False
            self._println("  [model] auto routing enabled")
            return

        ttl = 0
        if arg.strip():
            try:
                ttl = max(0, int(arg.strip().split()[0]))
            except ValueError:
                self._println(f"  [model] invalid TTL '{arg}', using 0")

        tier_map = {"/q3": "q3", "/q4": "q4", "/caveman": "caveman"}
        new_mode = tier_map[op]
        if ttl > 0 and self.route_mode != new_mode:
            self.prev_route_mode = self.route_mode
        self.route_mode = new_mode
        self.state.manual_ttl = ttl
        self.state.tool_fail_streak = 0
        self.state.clean_tool_streak = 0
        self._println(f"  [model] locked to {new_mode} (ttl={ttl})")

    def _handle_heartbeat_cmd(self, arg: str) -> None:
        parts = arg.strip().lower().split()
        sub = parts[0] if parts else "status"
        daemon_st = load_heartbeat_status(self.heartbeat_path)
        daemon_running = bool(daemon_st.get("running") and daemon_st.get("headless"))

        if sub == "start":
            interval = None
            if len(parts) > 1:
                try:
                    interval = float(parts[1])
                    self.heartbeat.set_fixed_interval(interval)
                except ValueError:
                    pass
            if self.async_term is not None:
                started, _pid, msg = launch_headless_daemon(
                    autonomy=self.state.autonomy,
                    cwd=self.state.cwd,
                    interval_s=interval if interval is not None else self.heartbeat.config.fixed_interval_s,
                    heartbeat_path=self.heartbeat_path,
                )
                if started:
                    self._owns_heartbeat_daemon = True
                marker = "[✓]" if started else "[·]"
                self._println(f"  {marker} heartbeat (isolated): {msg}")
                return
            self.heartbeat.start_in_thread()
            self._println("  [♥] dynamic heartbeat started in background thread")
            return

        if sub == "stop":
            if daemon_running:
                send_control_command("stop", control_path=self.control_path)
                self._owns_heartbeat_daemon = False
                self._println(f"  [♥] sent stop signal to heartbeat daemon pid={daemon_st.get('pid')}")
            if self.heartbeat.is_running or not daemon_running:
                self.heartbeat.stop()
                if not daemon_running:
                    self._println("  [♥] dynamic heartbeat stopped")
            return

        if sub == "pause":
            if daemon_running:
                send_control_command("pause", control_path=self.control_path)
                self._println("  [♥] heartbeat daemon pause requested")
            else:
                self.heartbeat.pause()
                self._println("  [♥] heartbeat paused")
            return

        if sub == "resume":
            if daemon_running:
                send_control_command("resume", control_path=self.control_path)
                self._println("  [♥] heartbeat daemon resume requested")
            else:
                self.heartbeat.resume()
                self._println("  [♥] heartbeat resumed")
            return

        if sub == "wake":
            if daemon_running:
                send_control_command("wake", control_path=self.control_path)
                self._println("  [♥] heartbeat daemon wake requested")
            elif self.heartbeat.is_running:
                self.heartbeat.wake()
                self._println("  [♥] heartbeat woken")
            elif self.async_term is not None:
                self.worker.submit("hb-tick", lambda _ev: self.heartbeat.tick())
                self._println("  [♥] queued single heartbeat tick")
            else:
                snap = self.heartbeat.tick()
                self._println(f"  [♥] single tick -> mode={snap.mode} | plan={snap.completed_steps}/{snap.total_steps}")
            return

        if sub == "auto":
            self.heartbeat.set_fixed_interval(None)
            self._println("  [♥] dynamic adaptive interval restored")
            return

        if sub == "status":
            st = load_heartbeat_status(self.heartbeat_path)
            self._println(
                f"  [♥] running={st.get('running', False)} mode={st.get('mode', 'stopped')} "
                f"interval={st.get('interval_s', '-')}s ticks={st.get('ticks', 0)} "
                f"pid={st.get('pid', '-')} reason={st.get('reason', '-')}"
            )
            return

        try:
            sec = float(sub)
            self.heartbeat.set_fixed_interval(sec)
            self._println(f"  [♥] heartbeat interval set to {sec}s")
        except ValueError:
            self._println("  [♥] usage: /heartbeat [start|stop|pause|resume|wake|auto|status|<seconds>]")

    def _handle_bg_cmd(self, arg: str) -> None:
        parts = arg.strip().lower().split()
        sub = parts[0] if parts else "status"

        if sub == "start":
            interval = None
            if len(parts) > 1:
                try:
                    interval = float(parts[1])
                except ValueError:
                    pass
            started, pid, msg = launch_headless_daemon(
                autonomy=self.state.autonomy,
                cwd=self.state.cwd,
                interval_s=interval,
                heartbeat_path=self.heartbeat_path,
            )
            marker = "[✓]" if started else "[·]"
            self._println(f"  {marker} bg: {msg}")
            return

        if sub == "stop":
            st = load_heartbeat_status(self.heartbeat_path)
            if not st.get("running"):
                self._println("  [·] bg: no running heartbeat daemon")
                return
            send_control_command("stop", control_path=self.control_path)
            self._println(f"  [✓] bg: sent stop signal to pid={st.get('pid')}")
            return

        if sub == "attach":
            self.ui.watch_detached(
                state=self.state,
                plan_path=self.plan_path,
                heartbeat_path=self.heartbeat_path,
                events_path=self.events_path,
            )
            return

        st = load_heartbeat_status(self.heartbeat_path)
        self._println(
            f"  [·] bg: running={st.get('running', False)} headless={st.get('headless', False)} "
            f"pid={st.get('pid', '-')} mode={st.get('mode', 'stopped')} "
            f"plan={st.get('completed_steps', 0)}/{st.get('total_steps', 0)}"
        )

    def run_plan_execution(
        self,
        *,
        max_steps: int | None = None,
        until_done: bool = False,
        max_cycles: int = 50,
    ) -> RunResult:
        plan = load_plan(self.plan_path)
        steps = plan.get("steps") or []
        if not steps:
            self._println("  [·] no plan steps found; use '/plan <goal>' first.")
            return RunResult(plan_status="idle", completed_steps=0, total_steps=0)

        if plan.get("status") == "blocked":
            plan["status"] = "active"
            for st in steps:
                if st.get("status") == "blocked":
                    st["status"] = "pending"
                    st["attempts"] = 0
            save_plan(plan, self.plan_path)

        goal = " ".join(str(plan.get("goal") or "(none)").split())[:90]
        self.event_bus.emit(
            "exec_start",
            f"Started {'exec loop' if until_done else 'exec'}: {goal}",
            until_done=until_done,
        )
        if not self.ui.is_interactive or self.async_term is not None:
            if until_done:
                self._println(f"  [→] exec loop | goal={goal} | steps={len(steps)} | max_cycles={max_cycles}")
            else:
                step_label = f"max_steps={max_steps}" if max_steps is not None else f"steps={len(steps)}"
                self._println(f"  [→] exec | goal={goal} | {step_label}")
            if self.verbose:
                self._println(_format_plan_summary(plan))

        def _render_live():
            cur_plan = load_plan(self.plan_path)
            hb = load_heartbeat_status(self.heartbeat_path)
            return build_dashboard(
                self.state,
                cur_plan,
                hb,
                self.event_bus.recent(10),
                server_online=bool(self.state.active_server_pid) or None,
            )

        def _on_step(step_res: StepResult, done_n: int, total: int, _plan: dict[str, Any]) -> None:
            kind = "step_done" if step_res.status == "done" else "step_fail"
            self.event_bus.emit(
                kind,
                format_step_status_line(step_res, total, verbose=self.verbose).strip(),
                step_id=step_res.step_id,
                status=step_res.status,
                subturns=step_res.subturns_used,
            )
            if self.async_term is None and not self.ui.is_interactive:
                self._println(format_step_status_line(step_res, total, verbose=self.verbose))

        _set_plan_executing_safe(True)
        self._in_exec = True
        try:
            if self.async_term is not None:
                if until_done:
                    res = self.executor.run_until_done(
                        self.state,
                        plan,
                        max_cycles=max_cycles,
                        backoff_seconds=self.loop_backoff_seconds,
                        summary_path=self.overnight_summary_path,
                        on_step=_on_step,
                    )
                else:
                    res = self.executor.run_plan(
                        self.state,
                        plan,
                        max_steps=max_steps,
                        on_step=_on_step,
                    )
            else:
                with self.ui.live_exec_view(_render_live) as refresh_cb:
                    self._live_refresh_cb = refresh_cb
                    if until_done:
                        res = self.executor.run_until_done(
                            self.state,
                            plan,
                            max_cycles=max_cycles,
                            backoff_seconds=self.loop_backoff_seconds,
                            summary_path=self.overnight_summary_path,
                            on_step=_on_step,
                        )
                    else:
                        res = self.executor.run_plan(
                            self.state,
                            plan,
                            max_steps=max_steps,
                            on_step=_on_step,
                        )
        finally:
            self._live_refresh_cb = None
            self._in_exec = False
            _set_plan_executing_safe(False)
            if self.async_term is not None:
                self.async_term.flush_stream()

        reason_note = f" | {res.halted_reason}" if res.halted_reason else ""
        summary_note = f" | summary={self.overnight_summary_path}" if until_done else ""
        marker = status_marker(res.plan_status)
        summary_line = (
            f"  {marker} exec{' loop' if until_done else ''} | status={res.plan_status} "
            f"| {res.completed_steps}/{res.total_steps} steps{reason_note}{summary_note}"
        )
        self.event_bus.emit("exec_done", summary_line.strip(), plan_status=res.plan_status)
        self._println(summary_line)
        return res

    def create_plan(self, goal: str, *, steps: list[str] | None = None) -> dict[str, Any]:
        clean_goal = goal.strip()
        parsed = [s for s in (steps or []) if s.strip()]
        if not parsed:
            decision = self.router.route(
                self.state,
                step_text=clean_goal,
                attempt=1,
                subturn=1,
                max_subturns=1,
                is_final_step=True,
                route_mode=self.route_mode,
                app_mode="planner",
            )
            planner_msgs = [
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": f"Goal: {clean_goal}"},
            ]
            try:
                reply, _ = self.chat_fn(planner_msgs, decision)
                parsed = parse_plan_steps(reply)
            except ChatInterrupted:
                self._println("  [plan] planner interrupted; creating single-step plan")
                parsed = []
            except (ServerError, LlamaChatError) as exc:
                self._println(f"  [plan] planner model error ({exc}); creating single-step plan")
                parsed = []
            finally:
                if self.async_term is not None:
                    self.async_term.flush_stream()

        if not parsed:
            parsed = [clean_goal]
        plan = default_plan(goal=clean_goal, steps=parsed)
        save_plan(plan, self.plan_path)
        self.event_bus.emit("info", f"Saved plan ({len(parsed)} steps): {clean_goal[:80]}")
        if self.async_term is not None:
            g_short = " ".join(str(plan.get("goal") or "(none)").split())[:90]
            self.async_term.write_above_prompt(
                Panel(
                    build_plan_table(plan),
                    title=f"Plan: {g_short} [{plan.get('status', 'idle')}]",
                    border_style="cyan",
                )
            )
        elif self.ui.is_interactive:
            self.ui.print_plan(plan)
        else:
            self._println(f"  [plan] saved {len(parsed)} steps -> {self.plan_path}")
            self._println(_format_plan_summary(plan))
        self.heartbeat.wake()
        return plan

    def _run_chat_turn(self, user_text: str) -> None:
        self._in_chat = True
        try:
            self._run_chat_turn_inner(user_text)
        finally:
            self._in_chat = False
            if self.async_term is not None:
                self.async_term.flush_stream()

    def _run_chat_turn_inner(self, user_text: str) -> None:
        _reset_web_budget_safe()
        sys_prompt = _build_chat_system_prompt(user_text, self.state.cwd)
        if not self.state.msgs or self.state.msgs[0].get("role") != "system":
            self.state.msgs.insert(0, {"role": "system", "content": sys_prompt})
        else:
            self.state.msgs[0]["content"] = sys_prompt
        self.state.msgs.append({"role": "user", "content": user_text})

        for subturn in range(1, self.max_chat_subturns + 1):
            if self.worker.cancel_event.is_set():
                self._println("  [turn cancelled]")
                return
            try:
                decision = self.router.route(
                    self.state,
                    step_text=user_text,
                    attempt=1,
                    subturn=subturn,
                    max_subturns=self.max_chat_subturns,
                    is_final_step=False,
                    route_mode=self.route_mode,
                    app_mode="normal",
                )
            except RuntimeError as exc:
                self._println(f"  [router] {exc}")
                return

            if self.verbose:
                self._println(f"  [route -> {decision.tier} | {decision.reason}]")
            try:
                window_msgs = compact_subturns(self.state.msgs, keep_latest_results=1)
                reply, done_reason = self.chat_fn(window_msgs, decision)
            except ChatInterrupted:
                if self.async_term is not None:
                    self.async_term.flush_stream()
                self._println("  [turn interrupted]")
                return
            except (ServerError, LlamaChatError) as exc:
                if self.async_term is not None:
                    self.async_term.flush_stream()
                self.state.failed_tiers.add(decision.tier)
                self._println(f"  [!] server/chat error on {decision.tier}: {exc}")
                continue
            if self.async_term is not None:
                self.async_term.flush_stream()

            if self.route_mode != "auto" and self.state.manual_ttl > 0:
                self.state.manual_ttl -= 1
                if self.state.manual_ttl == 0:
                    self.route_mode = self.prev_route_mode
                    self.prev_route_mode = "auto"
                    if self.verbose:
                        self._println(f"  [model] manual lock expired -> {self.route_mode}")

            tool_res = self.tool_fn(reply, self.state)
            if tool_res is not None:
                out = tool_res.output if hasattr(tool_res, "output") else str(tool_res)
                failed = tool_res.failed if hasattr(tool_res, "failed") else has_tool_failure(out)
                if failed:
                    self.state.tool_fail_streak += 1
                    self.state.clean_tool_streak = 0
                    self.state.last_tool_error = (out or "").splitlines()[0][:200] if out else "tool error"
                    if self.state.tool_fail_streak >= 2:
                        self.state.latched_caveman = True
                else:
                    self.state.tool_fail_streak = 0
                    self.state.clean_tool_streak += 1
                    self.state.last_tool_error = ""

                self._println(f"  -> {_format_tool_preview(out)}")
                self.state.msgs.append({"role": "assistant", "content": reply})
                self.state.msgs.append({"role": "user", "content": f"tool result:\n{out}"})
                continue

            if has_unexecuted_tool_call(reply) and subturn < self.max_chat_subturns:
                self.state.tool_fail_streak += 1
                self.state.clean_tool_streak = 0
                self.state.last_tool_error = "unexecuted tool call"
                self.state.msgs.append({"role": "assistant", "content": reply})
                self.state.msgs.append(
                    {
                        "role": "user",
                        "content": (
                            "tool result:\nerror: tool call was not parsed or executed; "
                            "emit exact [tool] <verb> <arg> or [write]/[edit] ... END syntax."
                        ),
                    }
                )
                continue

            if reply:
                self.state.msgs.append({"role": "assistant", "content": reply})
            if done_reason == "length" and subturn < self.max_chat_subturns:
                self.state.msgs.append(
                    {"role": "user", "content": "[continue] Resume without repeating."}
                )
                continue
            return

        self._println("  [chat] subturn limit reached")

    def handle_line(self, raw_line: str) -> bool:
        """Process one user input line. Returns False when the REPL should exit."""
        raw_lines = strip_control_chars(raw_line).splitlines()
        user = "\n".join(raw_lines).strip()
        if not user:
            return True

        first_line = next((ln.strip() for ln in raw_lines if ln.strip()), "")
        low = first_line.lower()
        if low in ("/quit", "/exit", "q", "quit", "exit"):
            return False

        if low == "/reset":
            self.reset()
            return True

        if low in ("/help", "/h"):
            self._println(
                "  Commands: /autonomy <cautious|autonomous|unleashed>, /cwd [path], /plan [goal], "
                "/exec [loop|--until-done] [max_cycles], /step, /cancel, "
                "/heartbeat [start|stop|pause|resume|wake|auto|status|<sec>], "
                "/bg [start|stop|status|attach], /attach, /status, /q3, /q4, /caveman, /auto, "
                "/health, /thoughts [on|off], /verbose [on|off], /reset, /quit"
            )
            return True

        if low in ("/cancel", "/stop"):
            cancelled = self.worker.cancel_current()
            pending_n = self.approval_queue.cancel_all()
            if cancelled or pending_n:
                self._println("  [cancel] requested cancellation of active background task")
            else:
                self._println("  [cancel] no active background task")
            return True

        if low == "/status":
            plan = load_plan(self.plan_path)
            hb = load_heartbeat_status(self.heartbeat_path)
            if self.async_term is not None or self.ui.is_interactive:
                self._print_renderable(
                    build_dashboard(
                        self.state,
                        plan,
                        hb,
                        self.event_bus.recent(8),
                        server_online=self.server_manager.check_health(),
                    )
                )
            else:
                self.print_status_banner()
                self._println(_format_plan_summary(plan))
            return True

        if low == "/cwd" or low.startswith("/cwd "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            self._handle_cwd_cmd(arg)
            return True

        if low == "/heartbeat" or low.startswith("/heartbeat "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            self._handle_heartbeat_cmd(arg)
            return True

        if low == "/bg" or low.startswith("/bg "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            self._handle_bg_cmd(arg)
            return True

        if low in ("/attach", "/watch"):
            self.ui.watch_detached(
                state=self.state,
                plan_path=self.plan_path,
                heartbeat_path=self.heartbeat_path,
                events_path=self.events_path,
            )
            return True

        if low == "/health":
            ok = self.server_manager.check_health()
            self._println(
                f"  [health] online={ok} url={self.server_manager.base_url} "
                f"pid={self.state.active_server_pid} model={self.state.active_server_model or '-'}"
            )
            return True

        if low == "/thoughts" or low.startswith("/thoughts "):
            arg = low.split(maxsplit=1)[1].strip() if " " in low else ""
            if arg in ("on", "1", "true"):
                self.show_thoughts = True
            elif arg in ("off", "0", "false"):
                self.show_thoughts = False
            elif not arg:
                self.show_thoughts = not self.show_thoughts
            else:
                self._println("  [thoughts] usage: /thoughts [on|off]")
                return True
            self._println(f"  [thoughts] {'enabled' if self.show_thoughts else 'disabled'}")
            return True

        if low == "/verbose" or low.startswith("/verbose "):
            arg = low.split(maxsplit=1)[1].strip() if " " in low else ""
            if arg in ("on", "1", "true"):
                self.verbose = True
            elif arg in ("off", "0", "false"):
                self.verbose = False
            elif not arg:
                self.verbose = not self.verbose
            else:
                self._println("  [verbose] usage: /verbose [on|off]")
                return True
            self._println(f"  [verbose] {'enabled' if self.verbose else 'disabled'}")
            return True

        if low == "/autonomy" or low.startswith("/autonomy "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            self._handle_autonomy_cmd(arg)
            return True

        if low in ("/q3", "/q4", "/caveman", "/auto") or low.startswith(("/q3 ", "/q4 ", "/caveman ")):
            parts = user.split(maxsplit=1)
            self._handle_route_cmd(parts[0].lower(), parts[1] if len(parts) > 1 else "")
            return True

        # Start of a new active turn: clear transient per-turn failed tiers.
        self.start_new_turn()

        if low == "/plan":
            plan = load_plan(self.plan_path)
            if self.async_term is not None:
                g_short = " ".join(str(plan.get("goal") or "(none)").split())[:90]
                self.async_term.write_above_prompt(
                    Panel(
                        build_plan_table(plan),
                        title=f"Plan: {g_short} [{plan.get('status', 'idle')}]",
                        border_style="cyan",
                    )
                )
            elif self.ui.is_interactive:
                self.ui.print_plan(plan)
            else:
                self._println(_format_plan_summary(plan))
            return True

        if low.startswith("/plan ") or low.startswith("plan:"):
            goal = re.sub(r"^(?:/plan\s+|plan:\s*)", "", first_line, flags=re.IGNORECASE).strip()
            pasted_steps = parse_plan_steps("\n".join(raw_lines[1:]))
            if not goal:
                self._println(_format_plan_summary(load_plan(self.plan_path)))
                return True
            self.create_plan(goal, steps=pasted_steps or None)
            return True

        if low == "/exec" or low.startswith("/exec "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            until_done, limit, err = parse_exec_args(arg)
            if err:
                self._println(f"  [!] {err}")
                return True
            if until_done:
                self.run_plan_execution(until_done=True, max_cycles=limit or 50)
            else:
                self.run_plan_execution(max_steps=limit)
            return True

        if low == "/step":
            self.run_plan_execution(max_steps=1)
            return True

        self._run_chat_turn(user)
        return True

    def dispatch_async(self, raw_line: str) -> bool:
        """Process one line without blocking the prompt: resolve approvals, run fast commands, or queue model jobs."""
        raw_clean = strip_control_chars(raw_line)
        ans_low = raw_clean.strip().lower()
        if self.approval_queue.has_pending() and ans_low in ("y", "yes", "n", "no", "s", "a"):
            norm = "y" if ans_low in ("y", "yes") else ("n" if ans_low in ("n", "no") else ans_low)
            if self.approval_queue.resolve(norm):
                self._println(f"  [approval] -> {norm}")
            if self.async_term is not None:
                self.async_term.redraw_prompt()
            return True

        raw_lines = raw_clean.splitlines()
        user = "\n".join(raw_lines).strip()
        if not user:
            return True

        first_line = next((ln.strip() for ln in raw_lines if ln.strip()), "")
        low = first_line.lower()

        if low in ("/quit", "/exit", "q", "quit", "exit"):
            return False

        if low in ("/attach", "/watch"):
            if self.async_term is not None:
                self.async_term.restore()
                try:
                    self.ui.watch_detached(
                        state=self.state,
                        plan_path=self.plan_path,
                        heartbeat_path=self.heartbeat_path,
                        events_path=self.events_path,
                    )
                finally:
                    self.async_term.enter()
                    self.async_term.redraw_prompt()
                return True
            return self.handle_line(raw_line)

        if low == "/reset":
            if self.worker.is_busy:
                self._println("  [reset] busy executing a task — run /cancel first")
                return True
            return self.handle_line(raw_line)

        immediate_exact = ("/help", "/h", "/status", "/health", "/plan", "/cancel", "/stop", "/auto")
        immediate_prefixes = (
            "/cwd ",
            "/autonomy ",
            "/heartbeat ",
            "/bg ",
            "/thoughts ",
            "/verbose ",
            "/q3 ",
            "/q4 ",
            "/caveman ",
        )
        if (
            low in immediate_exact
            or low in ("/cwd", "/autonomy", "/heartbeat", "/bg", "/thoughts", "/verbose", "/q3", "/q4", "/caveman")
            or low.startswith(immediate_prefixes)
        ):
            return self.handle_line(raw_line)

        if low.startswith("/plan ") or low.startswith("plan:"):
            goal = re.sub(r"^(?:/plan\s+|plan:\s*)", "", first_line, flags=re.IGNORECASE).strip()
            pasted_steps = parse_plan_steps("\n".join(raw_lines[1:]))
            if not goal:
                self._println(_format_plan_summary(load_plan(self.plan_path)))
                return True
            if pasted_steps:
                self.start_new_turn()
                self.create_plan(goal, steps=pasted_steps)
                return True

            def _plan_job(_ev: Any) -> None:
                self.start_new_turn()
                self.create_plan(goal)

            was_busy = self.worker.is_busy
            qid = self.worker.submit("plan", _plan_job)
            if was_busy:
                self._println(f"  [queued #{qid}] plan (runs after active task)")
            if self.async_term is not None:
                self.async_term.redraw_prompt()
            return True

        if low == "/exec" or low.startswith("/exec "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            until_done, limit, err = parse_exec_args(arg)
            if err:
                self._println(f"  [!] {err}")
                return True
            label = "exec-loop" if until_done else "exec"

            def _exec_job(_ev: Any) -> None:
                self.start_new_turn()
                if until_done:
                    self.run_plan_execution(until_done=True, max_cycles=limit or 50)
                else:
                    self.run_plan_execution(max_steps=limit)

            was_busy = self.worker.is_busy
            qid = self.worker.submit(label, _exec_job)
            if was_busy:
                self._println(f"  [queued #{qid}] {label} (runs after active task)")
            if self.async_term is not None:
                self.async_term.redraw_prompt()
            return True

        if low == "/step":
            def _step_job(_ev: Any) -> None:
                self.start_new_turn()
                self.run_plan_execution(max_steps=1)

            was_busy = self.worker.is_busy
            qid = self.worker.submit("step", _step_job)
            if was_busy:
                self._println(f"  [queued #{qid}] step (runs after active task)")
            if self.async_term is not None:
                self.async_term.redraw_prompt()
            return True

        def _chat_job(_ev: Any) -> None:
            self.start_new_turn()
            self._run_chat_turn(user)

        was_busy = self.worker.is_busy
        qid = self.worker.submit("chat", _chat_job)
        if was_busy:
            self._println(f"  [queued #{qid}] chat (runs after active task)")
        if self.async_term is not None:
            self.async_term.redraw_prompt()
        return True

    def shutdown(self) -> None:
        """Stop background worker, owned heartbeat daemon, tracked llama-server, and close gate I/O."""
        try:
            self.worker.stop(timeout=3.0)
        finally:
            try:
                self.heartbeat.stop()
                if self._owns_heartbeat_daemon:
                    send_control_command("stop", control_path=self.control_path)
                    self._owns_heartbeat_daemon = False
            finally:
                try:
                    self.server_manager.stop(self.state)
                finally:
                    _close_gate_io_safe()


def _run_headless_mode(args: argparse.Namespace) -> int:
    st = AgentState(
        autonomy=normalize_autonomy(args.autonomy),
        cwd=args.cwd or "",
    )
    session = ReplSession(
        state=st,
        headless=True,
        confirm_fn=lambda _prompt: "n",
    )
    if args.interval is not None:
        session.heartbeat.set_fixed_interval(args.interval)

    def _sig_handler(_signum: int, _frame: Any) -> None:
        session.heartbeat._stop_event.set()
        session.heartbeat._wake_event.set()

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    try:
        session.heartbeat.run_forever()
    finally:
        session.shutdown()
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="gintools v2 interactive CLI & heartbeat runner")
    parser.add_argument("--headless", "--daemon", action="store_true", help="Run dynamic heartbeat loop headless")
    parser.add_argument("--attach", action="store_true", help="Attach Rich live viewer to running headless daemon")
    parser.add_argument("--status", action="store_true", help="Show current heartbeat & plan status and exit")
    parser.add_argument("--autonomy", choices=AUTONOMY_MODES, default="cautious", help="Initial autonomy mode")
    parser.add_argument("--cwd", default="", help="Initial working directory")
    parser.add_argument("--interval", type=float, default=None, help="Optional fixed heartbeat interval in seconds")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = _build_arg_parser().parse_args(argv)

    if args.headless:
        return _run_headless_mode(args)

    st = AgentState(
        autonomy=normalize_autonomy(args.autonomy),
        cwd=args.cwd or "",
    )
    if args.status:
        session = ReplSession(state=st)
        session.handle_line("/status")
        return 0

    if args.attach:
        ui = RichUI()
        ui.watch_detached(state=st, plan_path=PLAN_PATH)
        return 0

    async_term = AsyncTerminal(completer_fn=default_slash_completer)
    if async_term.is_tty:
        session = ReplSession(state=st, async_term=async_term)
        async_term.prompt_fn = session.build_prompt
        if args.interval is not None:
            session.heartbeat.set_fixed_interval(args.interval)

        try:
            with async_term:
                session.print_status_banner()
                bg = load_heartbeat_status(session.heartbeat_path)
                if bg.get("running") and bg.get("headless"):
                    session._println(
                        f"  [♥] background daemon active (pid={bg.get('pid')}, mode={bg.get('mode')}) "
                        "— use '/attach' to watch or '/bg stop' to stop"
                    )
                async_term.redraw_prompt()
                while True:
                    try:
                        lines, eof_reached = async_term.poll_lines(timeout=0.1)
                    except KeyboardInterrupt:
                        if session.worker.is_busy or session.approval_queue.has_pending():
                            session.worker.cancel_current()
                            session.approval_queue.cancel_all()
                            async_term.write_above_prompt("  [cancel] Ctrl+C requested cancellation of active task")
                            async_term.redraw_prompt()
                            continue
                        if async_term.current_buffer:
                            async_term.clear_buffer()
                            continue
                        async_term.write_above_prompt("")
                        break

                    should_exit = False
                    for line in lines:
                        if not session.dispatch_async(line):
                            should_exit = True
                            break
                    if should_exit or eof_reached:
                        break
        finally:
            session.shutdown()
        return 0

    save_history = setup_readline()
    session = ReplSession(state=st)
    if args.interval is not None:
        session.heartbeat.set_fixed_interval(args.interval)

    session.print_status_banner()
    bg = load_heartbeat_status(session.heartbeat_path)
    if bg.get("running") and bg.get("headless"):
        session._println(
            f"  [♥] background daemon active (pid={bg.get('pid')}, mode={bg.get('mode')}) "
            "— use '/attach' to watch or '/bg stop' to stop"
        )

    try:
        while True:
            try:
                line = input("gin> ")
            except EOFError:
                session._println("")
                break
            except KeyboardInterrupt:
                session._println("")
                break
            if line.strip().lower().startswith(("/plan ", "plan:")):
                pasted = _drain_pasted_stdin_lines()
                if pasted:
                    line = "\n".join([line, *pasted])
            try:
                if not session.handle_line(line):
                    break
            except KeyboardInterrupt:
                session._println("\n  [interrupted]")
                continue
    finally:
        save_history()
        session.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
