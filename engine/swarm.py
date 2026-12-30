"""Prometheus Swarm & Test-Time Scaling coordinator: parallel worktree waves and Best-of-N racing."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any

from core.state import AgentState, default_plan
from engine.chat_client import thread_tps_observer
from engine.executor import StepExecutor, StepResult, ToolFn, VerifyFn, extract_goal_workspace_dir
from engine.hardware import allocate_dynamic_resources
from engine.hooks import record_project_lesson
from engine.plan_ops import (
    _finalize_step_done,
    _record_step_failure,
    extract_non_trivial_targets,
    is_diagnostic_only_step,
    write_overnight_summary,
)
from engine.router import ModelRouter, RouteDecision
from engine.step_diag import run_static_lint_checks
from engine.worktree import (
    WorktreeSession,
    _is_ignored_cache_path,
    _is_scratch_smoke_file,
    _run_git,
    create_worktree_sandbox,
    remove_worktree_sandbox,
)

_BROAD_BARRIER_RE = re.compile(
    r"\b(?:all\s+tests|entire\s+repo|whole\s+project|integrate|wire\s+all|final|live_snap|snap|smoke\s+check|unittest\s+discover)\b",
    re.IGNORECASE,
)

_SWARM_INTERNAL_FILES = frozenset({"plan.json", "state.md"})
_SWARM_TLS = threading.local()


def _is_inside_swarm_soldier() -> bool:
    return int(getattr(_SWARM_TLS, "depth", 0)) > 0


def is_in_swarm_soldier() -> bool:
    """Return True when executing inside a spawned swarm candidate/wave soldier thread."""
    return _is_inside_swarm_soldier()


@dataclass
class CandidateOutcome:
    """Result from one isolated worktree soldier during Best-of-N or wave execution."""

    worker_id: int
    step_id: int
    step_result: StepResult
    worktree: WorktreeSession | None = None
    baseline_sha: str = ""
    edited_rel_paths: list[str] = field(default_factory=list)
    patch_bytes: bytes = b""
    untracked_files: list[str] = field(default_factory=list)
    lint_ok: bool = True
    lint_msg: str = ""
    verify_ok: bool = True
    verify_msg: str = ""
    score: int = 0
    error: str = ""
    mean_tps: float = 0.0


@dataclass
class SwarmSummary:
    """Aggregate report returned by Best-of-N racing or wave swarm execution."""

    mode: str
    completed_steps: int
    total_steps: int
    candidates_run: int
    winning_worker: int | None = None
    waves_executed: int = 0
    notes: list[str] = field(default_factory=list)
    mean_agent_tps: float = 0.0
    worker_tps: dict[int, float] = field(default_factory=dict)


class _SwarmTelemetry:
    """Thread-safe tracker for active soldier count and per-agent mean t/s during a swarm run."""

    def __init__(
        self,
        total_workers: int,
        *,
        on_status: Callable[[int, int, float], None] | None = None,
    ) -> None:
        self.total = max(1, int(total_workers))
        self.on_status = on_status
        self._lock = threading.Lock()
        self._active: set[int] = set()
        self._live_rate: dict[int, float] = {}
        self._final_samples: dict[int, list[tuple[float, int]]] = {}
        self._last_emit = 0.0

    def _compute_mean_locked(self) -> float:
        per_worker: list[float] = []
        wids = set(self._final_samples) | set(self._live_rate)
        for wid in wids:
            samples = [(r, t) for r, t in self._final_samples.get(wid, []) if r > 0.0]
            if samples:
                tot_tok = sum(max(0, t) for _r, t in samples)
                if tot_tok > 0:
                    w_mean = sum(r * max(0, t) for r, t in samples) / tot_tok
                else:
                    w_mean = sum(r for r, _t in samples) / len(samples)
                per_worker.append(w_mean)
            elif self._live_rate.get(wid, 0.0) > 0.0:
                per_worker.append(self._live_rate[wid])
        return round(sum(per_worker) / len(per_worker), 1) if per_worker else 0.0

    def _emit(self, *, force: bool = False) -> None:
        if self.on_status is None:
            return
        with self._lock:
            now = time.monotonic()
            if not force and (now - self._last_emit) < 0.25:
                return
            self._last_emit = now
            snap = (len(self._active), self.total, self._compute_mean_locked())
        try:
            self.on_status(*snap)
        except Exception:
            pass

    def mark_start(self, worker_id: int) -> None:
        with self._lock:
            self._active.add(worker_id)
        self._emit(force=True)

    def mark_tps(self, worker_id: int, rate: float, tokens: int, active: bool) -> None:
        r = max(0.0, float(rate))
        tok = max(0, int(tokens))
        with self._lock:
            if r > 0.0:
                self._live_rate[worker_id] = r
                if not active:
                    self._final_samples.setdefault(worker_id, []).append((r, tok))
        self._emit(force=not active)

    def mark_done(self, worker_id: int) -> float:
        with self._lock:
            self._active.discard(worker_id)
            samples = [(r, t) for r, t in self._final_samples.get(worker_id, []) if r > 0.0]
            if samples:
                tot_tok = sum(max(0, t) for _r, t in samples)
                w_mean = (
                    sum(r * max(0, t) for r, t in samples) / tot_tok
                    if tot_tok > 0
                    else sum(r for r, _t in samples) / len(samples)
                )
            else:
                w_mean = self._live_rate.get(worker_id, 0.0)
        self._emit(force=True)
        return round(w_mean, 1)

    def summary_stats(self) -> tuple[float, dict[int, float]]:
        with self._lock:
            per_map: dict[int, float] = {}
            for wid in sorted(set(self._final_samples) | set(self._live_rate)):
                samples = [(r, t) for r, t in self._final_samples.get(wid, []) if r > 0.0]
                if samples:
                    tot_tok = sum(max(0, t) for _r, t in samples)
                    val = (
                        sum(r * max(0, t) for r, t in samples) / tot_tok
                        if tot_tok > 0
                        else sum(r for r, _t in samples) / len(samples)
                    )
                    per_map[wid] = round(val, 1)
                elif self._live_rate.get(wid, 0.0) > 0.0:
                    per_map[wid] = round(self._live_rate[wid], 1)
            mean_all = round(sum(per_map.values()) / len(per_map), 1) if per_map else 0.0
            return mean_all, per_map


def is_git_workspace(cwd: str | Path | None) -> bool:
    """Return True if `cwd` lives inside a valid git working tree with at least one commit (HEAD)."""
    raw = str(cwd or "").strip()
    if not raw:
        return False
    p = Path(os.path.expanduser(raw))
    if not p.is_dir():
        return False
    res = _run_git(p, "rev-parse", "--verify", "HEAD")
    return res.returncode == 0


def can_isolate_swarm(cwd: str | Path | None, *, max_files: int = 250, max_bytes: int = 30 * 1024 * 1024) -> bool:
    """Return True if `cwd` can use git worktree or a bounded temporary directory copy."""
    if is_git_workspace(cwd):
        return True
    raw = str(cwd or "").strip()
    if not raw:
        return False
    try:
        target = Path(os.path.expanduser(raw)).resolve()
    except OSError:
        return False
    if not target.is_dir() or target in (Path("/"), Path.home().resolve()):
        return False
    count = 0
    total_b = 0
    for cur_root, dirs, files in os.walk(target):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "node_modules", ".venv", "venv", "dist", "build")]
        for fn in files:
            count += 1
            if count > max_files:
                return False
            try:
                total_b += (Path(cur_root) / fn).stat().st_size
            except OSError:
                pass
            if total_b > max_bytes:
                return False
    return True


def _create_temp_mirror_sandbox(target_cwd: str | Path) -> WorktreeSession:
    """Copy a bounded non-git directory into a temp dir with its own throwaway git baseline."""
    orig = Path(os.path.expanduser(str(target_cwd or "."))).resolve()
    tmp_root = Path(tempfile.mkdtemp(prefix="gin_swtmp_")).resolve()

    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if n in (".git", "__pycache__", ".pytest_cache", ".mypy_cache", "node_modules")}

    shutil.copytree(orig, tmp_root, dirs_exist_ok=True, ignore=_ignore)
    _run_git(tmp_root, "init")
    _run_git(tmp_root, "add", "-A")
    _run_git(
        tmp_root,
        "-c",
        "user.name=Prometheus Swarm",
        "-c",
        "user.email=swarm@local",
        "commit",
        "--allow-empty",
        "-m",
        "swarm-baseline",
    )
    return WorktreeSession(
        repo_root=orig,
        worktree_root=tmp_root,
        orig_cwd=orig,
        effective_cwd=tmp_root,
        active=True,
    )


def _create_soldier_sandbox(target_cwd: str | Path) -> tuple[WorktreeSession, bool]:
    """Return `(session, is_temp_mirror)` using zero-copy git worktree or bounded temp mirror."""
    if is_git_workspace(target_cwd):
        return create_worktree_sandbox(target_cwd), False
    return _create_temp_mirror_sandbox(target_cwd), True


def _cleanup_soldier_sandbox(wt: WorktreeSession | None) -> None:
    if wt is None or not wt.active:
        return
    if (wt.repo_root / ".git").exists() or is_git_workspace(wt.orig_cwd):
        remove_worktree_sandbox(wt)
    else:
        shutil.rmtree(wt.worktree_root, ignore_errors=True)
        wt.active = False


def plan_step_waves(
    steps: Sequence[dict[str, Any]],
    *,
    max_parallel: int = 4,
) -> list[list[dict[str, Any]]]:
    """Group actionable plan steps into dependency- and file-disjoint execution waves.

    Consecutive actionable steps enter the same wave only when they explicitly name non-empty
    disjoint file targets, have no unsatisfied `depends_on` references, and are not integration/
    repo-wide test barriers.
    """
    cap = max(1, int(max_parallel))
    actionable = [s for s in steps if s.get("status") in ("pending", "in_progress")]
    if not actionable:
        return []

    done_ids = {int(s.get("id") or 0) for s in steps if s.get("status") == "done"}
    waves: list[list[dict[str, Any]]] = []
    remaining = list(actionable)

    while remaining:
        wave: list[dict[str, Any]] = []
        claimed_targets: set[str] = set()
        deferred: list[dict[str, Any]] = []

        for step in remaining:
            sid = int(step.get("id") or 0)
            deps = {int(d) for d in (step.get("depends_on") or []) if str(d).isdigit()}
            if not deps.issubset(done_ids):
                deferred.append(step)
                continue

            instr = str(step.get("instruction") or "")
            is_barrier = bool(_BROAD_BARRIER_RE.search(instr)) or is_diagnostic_only_step(step)
            raw_targets = extract_non_trivial_targets(instr)
            for art in step.get("artifacts") or []:
                norm_art = Path(str(art)).name if "/" not in str(art) else str(art).strip("./")
                if norm_art:
                    raw_targets.append(norm_art)
            step_targets = {str(t).strip().lstrip("./").lower() for t in raw_targets if str(t).strip()}

            if not wave:
                wave.append(step)
                claimed_targets.update(step_targets)
                if is_barrier or not step_targets or cap == 1:
                    # Run broad, barrier, or ambiguous steps alone in their own wave.
                    deferred.extend(remaining[remaining.index(step) + 1 :])
                    break
                continue

            if len(wave) >= cap or is_barrier or not step_targets:
                deferred.append(step)
                continue

            if step_targets.isdisjoint(claimed_targets):
                wave.append(step)
                claimed_targets.update(step_targets)
            else:
                deferred.append(step)

        if not wave:
            # Break dependency deadlocks conservatively by emitting the next step solo.
            wave = [remaining[0]]
            deferred = remaining[1:]

        waves.append(wave)
        for s in wave:
            done_ids.add(int(s.get("id") or 0))
        remaining = deferred

    return waves


def _clone_worker_state(base: AgentState, worker_cwd: str) -> AgentState:
    return AgentState(
        cwd=worker_cwd,
        msgs=[],
        autonomy=base.autonomy,
        active_server_pid=base.active_server_pid,
        active_server_model=base.active_server_model,
        auto_floor=base.auto_floor,
        prefer_device=base.prefer_device,
        spec_mode=base.spec_mode,
        auto_test=base.auto_test,
        sandbox=base.sandbox,
        reasoning_effort=getattr(base, "reasoning_effort", "auto"),
        incognito=bool(getattr(base, "incognito", False)),
        active_toolbox=str(getattr(base, "active_toolbox", "auto") or "auto"),
    )


def _sync_dirty_and_commit_baseline(wt: WorktreeSession) -> str:
    """Copy origin dirty/untracked state into detached worktree and create a clean baseline SHA."""
    diff_proc = _run_git(wt.repo_root, "diff", "--binary", "HEAD", text=False)
    if diff_proc.returncode == 0 and diff_proc.stdout:
        _run_git(wt.worktree_root, "apply", input_bytes=diff_proc.stdout, text=False)

    untracked_proc = _run_git(wt.repo_root, "ls-files", "--others", "--exclude-standard")
    if untracked_proc.returncode == 0:
        for rel in untracked_proc.stdout.splitlines():
            clean_rel = rel.strip()
            if (
                not clean_rel
                or _is_ignored_cache_path(clean_rel)
                or Path(clean_rel).name in _SWARM_INTERNAL_FILES
            ):
                continue
            src = wt.repo_root / clean_rel
            dst = wt.worktree_root / clean_rel
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

    _run_git(wt.worktree_root, "add", "-A")
    _run_git(
        wt.worktree_root,
        "-c",
        "user.name=Prometheus Swarm",
        "-c",
        "user.email=swarm@local",
        "commit",
        "--allow-empty",
        "-m",
        "swarm-baseline",
    )
    sha_proc = _run_git(wt.worktree_root, "rev-parse", "HEAD")
    return sha_proc.stdout.strip() or "HEAD"


def _collect_soldier_delta(wt: WorktreeSession, baseline_sha: str) -> tuple[bytes, list[str], list[str]]:
    """Extract patch + new untracked files produced strictly by the soldier since `baseline_sha`."""
    diff_proc = _run_git(wt.worktree_root, "diff", "--binary", baseline_sha, text=False)
    patch_bytes = diff_proc.stdout if diff_proc.returncode == 0 else b""

    names_proc = _run_git(wt.worktree_root, "diff", "--name-only", baseline_sha)
    edited: list[str] = []
    if names_proc.returncode == 0:
        for ln in names_proc.stdout.splitlines():
            rel = ln.strip()
            if rel and Path(rel).name not in _SWARM_INTERNAL_FILES and not _is_ignored_cache_path(rel):
                edited.append(rel)

    untracked_proc = _run_git(wt.worktree_root, "ls-files", "--others", "--exclude-standard")
    new_files: list[str] = []
    if untracked_proc.returncode == 0:
        for ln in untracked_proc.stdout.splitlines():
            rel = ln.strip()
            if (
                rel
                and not _is_ignored_cache_path(rel)
                and not _is_scratch_smoke_file(rel)
                and Path(rel).name not in _SWARM_INTERNAL_FILES
            ):
                new_files.append(rel)
                if rel not in edited:
                    edited.append(rel)

    return patch_bytes, new_files, edited


def _apply_soldier_delta_to_origin(wt: WorktreeSession, patch_bytes: bytes, new_files: Sequence[str]) -> tuple[bool, str]:
    """Apply a verified soldier's tracked patch + new untracked files onto `wt.repo_root`."""
    if not patch_bytes and not new_files:
        return True, "no file changes"

    is_git_dest = is_git_workspace(wt.repo_root)
    if not is_git_dest:
        # Non-git origin directory: apply directly inside worktree cleanly? No — copy changed/new files cleanly!
        changed_proc = _run_git(wt.worktree_root, "diff", "--name-only", "HEAD")
        changed = [ln.strip() for ln in (changed_proc.stdout or "").splitlines() if ln.strip()]
        targets = list(dict.fromkeys([*changed, *new_files]))
        applied_items: list[str] = []
        for rel in targets:
            if Path(rel).name in _SWARM_INTERNAL_FILES or _is_ignored_cache_path(rel) or _is_scratch_smoke_file(rel):
                continue
            src = wt.worktree_root / rel
            dst = wt.repo_root / rel
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                applied_items.append(f"+{rel}" if rel in new_files else f"~{rel}")
        return True, ", ".join(applied_items) or "applied"

    if patch_bytes:
        chk = _run_git(wt.repo_root, "apply", "--check", input_bytes=patch_bytes, text=False)
        if chk.returncode != 0:
            err = (chk.stderr or chk.stdout or b"patch conflict").decode("utf-8", errors="replace").strip()
            return False, f"patch conflict: {err}"

    for rel in new_files:
        if (wt.repo_root / rel).exists():
            return False, f"target file already exists: {rel}"

    if patch_bytes:
        ap = _run_git(wt.repo_root, "apply", input_bytes=patch_bytes, text=False)
        if ap.returncode != 0:
            err = (ap.stderr or ap.stdout or b"git apply failed").decode("utf-8", errors="replace").strip()
            return False, f"git apply failed: {err}"

    applied: list[str] = [f"patch({len(patch_bytes)}B)"] if patch_bytes else []
    for rel in new_files:
        src = wt.worktree_root / rel
        dst = wt.repo_root / rel
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            applied.append(f"+{rel}")
    return True, ", ".join(applied) or "applied"


class _TemperatureRouter:
    """Thin proxy over ModelRouter injecting a candidate sampling temperature without mutating base router."""

    def __init__(self, base_router: ModelRouter, temperature: float | None = None) -> None:
        self._base = base_router
        self._temp = temperature

    def route(self, state: AgentState, **kwargs: Any) -> RouteDecision:
        dec = self._base.route(state, **kwargs)
        if self._temp is None:
            return dec
        return RouteDecision(
            tier=dec.tier,
            model=dec.model,
            wrap_up=dec.wrap_up,
            reason=dec.reason,
            use_tools=dec.use_tools,
            tool_profile=dec.tool_profile,
            temperature=self._temp,
        )


def _run_worktree_soldier(
    worker_id: int,
    *,
    base_state: AgentState,
    plan_snapshot: dict[str, Any],
    step_template: dict[str, Any],
    chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]],
    tool_fn: ToolFn,
    router: ModelRouter,
    server_manager: Any = None,
    verify_fn: VerifyFn | None = None,
    temperature: float | None = None,
    strategy_hint: str = "",
    max_subturns: int = 12,
    auto_test_affected: bool = False,
    enable_static_lint: bool = True,
    enable_diff_critic: bool = True,
    telemetry: _SwarmTelemetry | None = None,
    on_log: Callable[[str], None] | None = None,
) -> CandidateOutcome:
    """Execute one isolated worktree soldier cleanly and return scored outcome (worktree kept for caller cleanup)."""
    step_id = int(step_template.get("id") or 0)
    prev_depth = int(getattr(_SWARM_TLS, "depth", 0))
    _SWARM_TLS.depth = prev_depth + 1
    wt, is_mirror = _create_soldier_sandbox(base_state.cwd)
    baseline_sha = "HEAD" if is_mirror else _sync_dirty_and_commit_baseline(wt)
    worker_state = _clone_worker_state(base_state, str(wt.effective_cwd))

    tmp_meta = tempfile.TemporaryDirectory(prefix=f"gin-swarm-meta-{worker_id}-")
    meta_dir = Path(tmp_meta.name)
    if telemetry is not None:
        telemetry.mark_start(worker_id)
    if on_log is not None:
        on_log(f"  [swarm] soldier #{worker_id} started (step #{step_id})")
    soldier_mean_tps = 0.0
    try:
        local_step = dict(step_template)
        if strategy_hint:
            local_step["instruction"] = f"{step_template.get('instruction', '')}\n[Squad Hint: {strategy_hint}]"
        local_plan = default_plan(str(plan_snapshot.get("goal") or ""), [])
        local_plan["contract"] = str(plan_snapshot.get("contract") or "")
        local_plan["steps"] = [local_step]
        local_plan["scratchpad"] = list(plan_snapshot.get("scratchpad") or [])[-4:]

        w_router: Any = _TemperatureRouter(router, temperature=temperature)
        executor = StepExecutor(
            chat_fn=chat_fn,
            tool_fn=tool_fn,
            router=w_router,
            server_manager=server_manager,
            verify_fn=verify_fn,
            auto_test_affected=auto_test_affected,
            enable_static_lint=enable_static_lint,
            enable_diff_critic=enable_diff_critic,
            plan_path=meta_dir / "plan.json",
            state_path=meta_dir / "state.md",
            update_state_md=False,
            max_subturns=max_subturns,
            max_step_attempts=1,
        )
        tps_cb = (lambda r, t, a: telemetry.mark_tps(worker_id, r, t, a)) if telemetry is not None else None
        with thread_tps_observer(tps_cb):
            res = executor.run_step(worker_state, local_plan, local_step)
        patch_bytes, new_files, edited_rel = _collect_soldier_delta(wt, baseline_sha)

        abs_edited = [str((wt.worktree_root / rel).resolve()) for rel in edited_rel if (wt.worktree_root / rel).is_file()]
        lint_ok, lint_msg = (
            run_static_lint_checks(abs_edited, cwd=str(wt.effective_cwd))
            if abs_edited and enable_static_lint
            else (True, "")
        )
        verify_ok = True
        verify_msg = ""
        if verify_fn is not None and res.status == "done":
            try:
                raw_v = verify_fn(local_step, abs_edited, worker_state)
                verify_ok, verify_msg = (raw_v[0], str(raw_v[1] or "")) if isinstance(raw_v, tuple) else (bool(raw_v), "")
            except Exception as exc:
                verify_ok, verify_msg = False, str(exc)

        score = 0
        if res.status == "done":
            score += 100
        if patch_bytes or new_files:
            score += 20
        score += 40 if lint_ok else -100
        score += 60 if verify_ok else -80
        score -= min(20, int(res.subturns_used))

        soldier_mean_tps = telemetry.mark_done(worker_id) if telemetry is not None else 0.0
        if on_log is not None:
            tps_tag = f" | {soldier_mean_tps:.1f} t/s" if soldier_mean_tps > 0.0 else ""
            v_tag = "verified" if (res.status == "done" and lint_ok and verify_ok) else res.status
            on_log(f"  [swarm] soldier #{worker_id} finished ({v_tag}{tps_tag})")

        return CandidateOutcome(
            worker_id=worker_id,
            step_id=step_id,
            step_result=res,
            worktree=wt,
            baseline_sha=baseline_sha,
            edited_rel_paths=edited_rel,
            patch_bytes=patch_bytes,
            untracked_files=new_files,
            lint_ok=lint_ok,
            lint_msg=lint_msg,
            verify_ok=verify_ok,
            verify_msg=verify_msg,
            score=score,
            mean_tps=soldier_mean_tps,
        )
    except Exception as exc:
        if telemetry is not None:
            soldier_mean_tps = telemetry.mark_done(worker_id)
        if on_log is not None:
            on_log(f"  [swarm] soldier #{worker_id} error: {str(exc)[:100]}")
        return CandidateOutcome(
            worker_id=worker_id,
            step_id=step_id,
            step_result=StepResult(step_id=step_id, status="blocked", attempts=1, subturns_used=0, last_error=str(exc)),
            worktree=wt,
            baseline_sha=baseline_sha,
            score=-999,
            error=str(exc),
            mean_tps=soldier_mean_tps,
        )
    finally:
        _SWARM_TLS.depth = prev_depth
        tmp_meta.cleanup()


def _select_winning_candidate(
    candidates: Sequence[CandidateOutcome],
    *,
    step_text: str,
    chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]] | None = None,
    router: ModelRouter | None = None,
    use_officer_judge: bool = True,
) -> CandidateOutcome | None:
    """Rank candidates deterministically, optionally letting Officer pick among multiple clean winners."""
    if not candidates:
        return None
    ranked = sorted(candidates, key=lambda c: c.score, reverse=True)
    top = ranked[0]
    if not use_officer_judge or chat_fn is None or router is None:
        return top

    passing = [
        c
        for c in ranked
        if c.step_result.status == "done" and c.lint_ok and c.verify_ok and (c.patch_bytes or c.untracked_files)
    ]
    if len(passing) < 2:
        return top

    # Invoke Officer review across the top distinct verified diffs cleanly.
    summaries: list[str] = []
    for c in passing[:3]:
        diff_txt = c.patch_bytes.decode("utf-8", errors="replace")[:900]
        summaries.append(
            f"Candidate #{c.worker_id} (score={c.score}, files={','.join(c.edited_rel_paths) or 'none'}):\n"
            f"{diff_txt or '(new files only: ' + ','.join(c.untracked_files) + ')'}"
        )
    msgs = [
        {
            "role": "system",
            "content": (
                "You are the Prometheus Swarm Officer. Multiple candidates passed all checks. "
                "Pick the single cleanest, most idiomatic candidate number. Reply with ONLY `WINNER: <id>`."
            ),
        },
        {
            "role": "user",
            "content": f"Step: {step_text[:240]}\n\n" + "\n\n---\n\n".join(summaries),
        },
    ]
    try:
        dec = RouteDecision(tier="xl", model="", wrap_up=True, reason="swarm officer judge", temperature=0.0)
        reply, _ = chat_fn(msgs, dec)
        m = re.search(r"\bWINNER:\s*#?(\d+)\b", reply or "", re.IGNORECASE)
        if m:
            want_id = int(m.group(1))
            for c in passing:
                if c.worker_id == want_id:
                    return c
    except Exception:
        pass
    return top


def race_best_of_n_step(
    state: AgentState,
    plan: dict[str, Any],
    step: dict[str, Any],
    *,
    chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]],
    tool_fn: ToolFn,
    router: ModelRouter | None = None,
    server_manager: Any = None,
    verify_fn: VerifyFn | None = None,
    n_candidates: int = 3,
    max_subturns: int = 12,
    auto_test_affected: bool = False,
    enable_static_lint: bool = True,
    enable_diff_critic: bool = True,
    use_officer_judge: bool = True,
    remote_concurrent: bool = False,
    on_status: Callable[[int, int, float], None] | None = None,
    on_log: Callable[[str], None] | None = None,
) -> tuple[StepResult, SwarmSummary]:
    """Run `N` isolated worktree soldiers concurrently on one step, verify all, and apply the winner."""
    step_id = int(step.get("id") or 0)
    if not can_isolate_swarm(state.cwd):
        return (
            StepResult(
                step_id=step_id,
                status="blocked",
                attempts=1,
                subturns_used=0,
                last_error="best-of-N swarm race cannot snapshot directory (run inside a project subfolder or git repo)",
            ),
            SwarmSummary(mode="race", completed_steps=0, total_steps=1, candidates_run=0),
        )

    eff_n = max(1, min(6, int(n_candidates)))
    active_router = router or ModelRouter()
    if remote_concurrent:
        pool_workers = eff_n
        alloc_note = f"remote-http parallel={pool_workers}"
    else:
        if server_manager is not None and hasattr(server_manager, "allocate_for_workload"):
            dyn = server_manager.allocate_for_workload(state, "caveman", desired_workers=eff_n)
        else:
            dyn = allocate_dynamic_resources(
                desired_workers=eff_n,
                prefer=getattr(state, "prefer_device", "default"),
                max_slots=eff_n,
            )
            if server_manager is not None and hasattr(server_manager, "set_parallel_slots"):
                server_manager.set_parallel_slots(dyn.parallel_slots)
        pool_workers = max(1, min(eff_n, dyn.swarm_workers))
        alloc_note = dyn.note

    temps = [0.1, 0.45, 0.75, 0.3, 0.6, 0.85][:eff_n]
    hints = [
        "Focus on minimal, clean direct edits.",
        "Consider edge cases and alternative structure cleanly.",
        "Verify contracts and exports carefully before finishing.",
    ]
    telemetry = _SwarmTelemetry(eff_n, on_status=on_status)
    if on_status is not None:
        try:
            on_status(0, eff_n, 0.0)
        except Exception:
            pass
    if on_log is not None:
        on_log(f"  [swarm] racing {eff_n} soldiers (concurrency={pool_workers}, {alloc_note}) on step #{step_id}")

    outcomes: list[CandidateOutcome] = []
    try:
        with ThreadPoolExecutor(max_workers=pool_workers) as pool:
            futs = [
                pool.submit(
                    _run_worktree_soldier,
                    idx + 1,
                    base_state=state,
                    plan_snapshot=plan,
                    step_template=step,
                    chat_fn=chat_fn,
                    tool_fn=tool_fn,
                    router=active_router,
                    server_manager=(None if remote_concurrent else server_manager),
                    verify_fn=verify_fn,
                    temperature=temps[idx],
                    strategy_hint=hints[idx % len(hints)],
                    max_subturns=max_subturns,
                    auto_test_affected=auto_test_affected,
                    enable_static_lint=enable_static_lint,
                    enable_diff_critic=enable_diff_critic,
                    telemetry=telemetry,
                    on_log=on_log,
                )
                for idx in range(eff_n)
            ]
            for fut in as_completed(futs):
                outcomes.append(fut.result())

        mean_tps, worker_tps = telemetry.summary_stats()
        winner = _select_winning_candidate(
            outcomes,
            step_text=str(step.get("instruction") or ""),
            chat_fn=chat_fn,
            router=active_router,
            use_officer_judge=use_officer_judge,
        )
        if winner is None or winner.worktree is None or winner.step_result.status != "done" or not (winner.lint_ok and winner.verify_ok):
            err = (
                winner.step_result.last_error or winner.lint_msg or winner.verify_msg or winner.error
                if winner is not None
                else "all swarm soldiers failed"
            )
            _record_step_failure(plan, step, f"swarm race failed: {err}", block_step=False)
            return (
                StepResult(step_id=step_id, status="checkpointed", attempts=1, subturns_used=0, last_error=err),
                SwarmSummary(
                    mode="race",
                    completed_steps=0,
                    total_steps=1,
                    candidates_run=len(outcomes),
                    notes=[f"winner=none ({err[:100]})"],
                    mean_agent_tps=mean_tps,
                    worker_tps=worker_tps,
                ),
            )

        ok_apply, apply_msg = _apply_soldier_delta_to_origin(
            winner.worktree,
            winner.patch_bytes,
            winner.untracked_files,
        )
        if not ok_apply:
            _record_step_failure(plan, step, f"swarm merge error: {apply_msg}", block_step=False)
            return (
                StepResult(step_id=step_id, status="checkpointed", attempts=1, subturns_used=0, last_error=apply_msg),
                SwarmSummary(
                    mode="race",
                    completed_steps=0,
                    total_steps=1,
                    candidates_run=len(outcomes),
                    winning_worker=winner.worker_id,
                    notes=[apply_msg],
                    mean_agent_tps=mean_tps,
                    worker_tps=worker_tps,
                ),
            )

        merged_paths = [str((Path(state.cwd) / rel).resolve()) for rel in winner.edited_rel_paths]
        _finalize_step_done(
            plan,
            step,
            winner.step_result.summary or f"Swarm soldier #{winner.worker_id} verified ({apply_msg})",
            merged_paths,
        )
        prior_err = str(step.get("last_error") or "").strip()
        if prior_err and not getattr(state, "incognito", False):
            record_project_lesson(state.cwd, f"Solved '{prior_err[:80]}' via swarm race on: {str(step.get('instruction') or '')[:80]}")

        tps_note = f"; mean={mean_tps:.1f} t/s/agent" if mean_tps > 0.0 else ""
        return (
            StepResult(
                step_id=step_id,
                status="done",
                attempts=1,
                subturns_used=winner.step_result.subturns_used,
                summary=str(step.get("summary") or ""),
                edited_paths=merged_paths,
                tier_used=winner.step_result.tier_used,
            ),
            SwarmSummary(
                mode="race",
                completed_steps=1,
                total_steps=1,
                candidates_run=len(outcomes),
                winning_worker=winner.worker_id,
                notes=[f"soldier #{winner.worker_id} won (score={winner.score}; {apply_msg}{tps_note})"],
                mean_agent_tps=mean_tps,
                worker_tps=worker_tps,
            ),
        )
    finally:
        if on_status is not None:
            try:
                on_status(0, 0, 0.0)
            except Exception:
                pass
        for out in outcomes:
            _cleanup_soldier_sandbox(out.worktree)


def run_swarm_waves(
    state: AgentState,
    plan: dict[str, Any],
    *,
    chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]],
    tool_fn: ToolFn,
    router: ModelRouter | None = None,
    server_manager: Any = None,
    verify_fn: VerifyFn | None = None,
    max_parallel: int = 4,
    max_subturns: int = 12,
    auto_test_affected: bool = False,
    enable_static_lint: bool = True,
    enable_diff_critic: bool = True,
    remote_concurrent: bool = False,
    online_mode_fn: Callable[[], str] | None = None,
    hybrid_swarm_fn: Callable[[], bool] | None = None,
    on_status: Callable[[int, int, float], None] | None = None,
    on_log: Callable[[str], None] | None = None,
) -> SwarmSummary:
    """Execute independent steps in parallel git worktree waves, falling back safely to sequential when needed."""
    detected_ws = extract_goal_workspace_dir(str(plan.get("goal") or ""), state.cwd)
    if detected_ws:
        state.cwd = detected_ws

    active_router = router or ModelRouter()
    steps = plan.get("steps") or []
    waves = plan_step_waves(steps, max_parallel=max_parallel)
    if not waves:
        return SwarmSummary(mode="waves", completed_steps=0, total_steps=len(steps), candidates_run=0)

    seq_executor = StepExecutor(
        chat_fn=chat_fn,
        tool_fn=tool_fn,
        router=active_router,
        server_manager=server_manager,
        verify_fn=verify_fn,
        auto_test_affected=auto_test_affected,
        enable_static_lint=enable_static_lint,
        enable_diff_critic=enable_diff_critic,
        max_subturns=max_subturns,
        update_state_md=False,
        online_mode_fn=online_mode_fn,
        hybrid_swarm_fn=hybrid_swarm_fn,
        swarm_status_fn=on_status,
        swarm_log_fn=on_log,
    )

    git_ok = can_isolate_swarm(state.cwd)
    # Force concurrency if remote_concurrent=True even in non-git? Worktree requires git for multi-worker isolation;
    # wait: in `run_swarm_waves`, `len(wave) > 1 and git_ok` uses `_run_worktree_soldier`. Let's inspect `git_ok` multi-wave below!
    max_wave = max((len(w) for w in waves), default=1)
    if git_ok and max_wave > 1 and not remote_concurrent:
        want_slots = min(max_parallel, max_wave)
        if server_manager is not None and hasattr(server_manager, "allocate_for_workload"):
            dyn_init = server_manager.allocate_for_workload(state, "caveman", desired_workers=want_slots)
        else:
            dyn_init = allocate_dynamic_resources(
                desired_workers=want_slots,
                prefer=getattr(state, "prefer_device", "default"),
                max_slots=want_slots,
            )
            if server_manager is not None and hasattr(server_manager, "set_parallel_slots"):
                server_manager.set_parallel_slots(dyn_init.parallel_slots)

    total_candidates = 0
    completed_now = 0
    notes: list[str] = []
    waves_ran = 0
    all_worker_tps: dict[int, float] = {}
    wave_means: list[float] = []

    try:
        for wave_idx, wave in enumerate(waves, 1):
            waves_ran += 1
            if len(wave) == 1 or not git_ok:
                for st_item in wave:
                    if on_status is not None:
                        try:
                            on_status(1, 1, 0.0)
                        except Exception:
                            pass
                    if on_log is not None:
                        on_log(f"  [swarm wave {wave_idx}] solo step #{st_item.get('id')}: {str(st_item.get('instruction') or '')[:64]}")
                    res = seq_executor.run_step(state, plan, st_item)
                    total_candidates += 1
                    if res.status == "done":
                        completed_now += 1
                    else:
                        notes.append(f"wave {wave_idx} step #{st_item.get('id')} {res.status}: {res.last_error}")
                continue

            if remote_concurrent:
                wave_workers = max(1, min(max_parallel, len(wave)))
            else:
                dyn_wave = allocate_dynamic_resources(
                    desired_workers=min(max_parallel, len(wave)),
                    prefer=getattr(state, "prefer_device", "default"),
                    max_slots=min(max_parallel, len(wave)),
                )
                wave_workers = max(1, min(len(wave), dyn_wave.swarm_workers))
            telemetry = _SwarmTelemetry(len(wave), on_status=on_status)
            if on_status is not None:
                try:
                    on_status(0, len(wave), 0.0)
                except Exception:
                    pass
            if on_log is not None:
                ids_str = ", ".join(f"#{s.get('id')}" for s in wave)
                on_log(f"  [swarm wave {wave_idx}] deploying {len(wave)} soldiers (concurrency={wave_workers}; {ids_str})")

            outcomes: list[CandidateOutcome] = []
            try:
                with ThreadPoolExecutor(max_workers=wave_workers) as pool:
                    futs = [
                        pool.submit(
                            _run_worktree_soldier,
                            idx + 1,
                            base_state=state,
                            plan_snapshot=plan,
                            step_template=st_item,
                            chat_fn=chat_fn,
                            tool_fn=tool_fn,
                            router=active_router,
                            server_manager=(None if remote_concurrent else server_manager),
                            verify_fn=verify_fn,
                            max_subturns=max_subturns,
                            auto_test_affected=auto_test_affected,
                            enable_static_lint=enable_static_lint,
                            enable_diff_critic=enable_diff_critic,
                            telemetry=telemetry,
                            on_log=on_log,
                        )
                        for idx, st_item in enumerate(wave)
                    ]
                    for fut in as_completed(futs):
                        outcomes.append(fut.result())

                w_mean, w_map = telemetry.summary_stats()
                if w_mean > 0.0:
                    wave_means.append(w_mean)
                    notes.append(f"wave {wave_idx} mean={w_mean:.1f} t/s/agent")
                all_worker_tps.update(w_map)
                total_candidates += len(outcomes)
                by_step = {c.step_id: c for c in outcomes}
                merged_wave_paths: list[str] = []

                for st_item in wave:
                    sid = int(st_item.get("id") or 0)
                    cand = by_step.get(sid)
                    if cand is None or cand.worktree is None or cand.step_result.status != "done" or not cand.lint_ok or not cand.verify_ok:
                        # Safe sequential retry if one parallel soldier failed.
                        notes.append(f"wave {wave_idx} soldier #{sid} fell back to sequential")
                        res = seq_executor.run_step(state, plan, st_item)
                        if res.status == "done":
                            completed_now += 1
                        continue

                    ok_apply, apply_msg = _apply_soldier_delta_to_origin(
                        cand.worktree,
                        cand.patch_bytes,
                        cand.untracked_files,
                    )
                    if ok_apply:
                        paths = [str((Path(state.cwd) / rel).resolve()) for rel in cand.edited_rel_paths]
                        merged_wave_paths.extend(paths)
                        _finalize_step_done(
                            plan,
                            st_item,
                            cand.step_result.summary or f"Swarm wave #{wave_idx}: {apply_msg}",
                            paths,
                        )
                        completed_now += 1
                        notes.append(f"wave {wave_idx} step #{sid}: {apply_msg}")
                    else:
                        # Conflict during merge -> run cleanly in sequence against updated workspace.
                        notes.append(f"wave {wave_idx} step #{sid} merge conflict ({apply_msg}); retrying sequentially")
                        res = seq_executor.run_step(state, plan, st_item)
                        if res.status == "done":
                            completed_now += 1

                if merged_wave_paths and enable_static_lint:
                    ok_lint, lint_msg = run_static_lint_checks(merged_wave_paths, cwd=state.cwd)
                    if not ok_lint:
                        notes.append(f"wave {wave_idx} post-merge lint warning: {lint_msg[:180]}")
            finally:
                for out in outcomes:
                    _cleanup_soldier_sandbox(out.worktree)
    finally:
        if on_status is not None:
            try:
                on_status(0, 0, 0.0)
            except Exception:
                pass

    all_done = all(s.get("status") == "done" for s in steps)
    if all_done and steps:
        plan["status"] = "done"

    overall_mean = round(sum(wave_means) / len(wave_means), 1) if wave_means else 0.0
    return SwarmSummary(
        mode="waves",
        completed_steps=completed_now,
        total_steps=len(steps),
        candidates_run=total_candidates,
        waves_executed=waves_ran,
        notes=notes,
        mean_agent_tps=overall_mean,
        worker_tps=all_worker_tps,
    )


def dispatch_native_swarm(
    line: str,
    *,
    cwd: str | None = None,
    state: AgentState | None = None,
    chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]] | None = None,
    tool_fn: ToolFn | None = None,
    router: Any = None,
    server_manager: Any = None,
    max_subturns: int | None = None,
    online_mode: str = "",
    hybrid_swarm: bool = True,
) -> str | None:
    """Handle `[tool] swarm <status|race [N] | <task>|<task1> | <task2>>` invoked by the model."""
    stripped = (line or "").strip()
    if stripped != "[tool] swarm" and not stripped.startswith("[tool] swarm "):
        return None
    if _is_inside_swarm_soldier():
        return "error: recursive [tool] swarm disabled inside soldier sandbox"

    raw = stripped[len("[tool] swarm") :].strip()
    active_cwd = (cwd or (state.cwd if state else "") or "").strip() or "."
    work_state = state or AgentState(cwd=active_cwd)
    from engine.remote import should_use_remote_swarm_workers

    eff_online = (online_mode or os.environ.get("GIN_ONLINE_MODE", "offline")).strip().lower()
    remote_conc = should_use_remote_swarm_workers(eff_online, hybrid_swarm=hybrid_swarm)

    if not raw or raw.lower() == "status":
        dyn = allocate_dynamic_resources(
            desired_workers=4,
            prefer=getattr(work_state, "prefer_device", "default"),
            max_slots=4,
        )
        rem_tag = f" | remote_burst={'on' if remote_conc else 'off'}"
        return (
            f"swarm status: isolated={can_isolate_swarm(active_cwd)} "
            f"(git={is_git_workspace(active_cwd)}){rem_tag} | {dyn.note}"
        )

    if chat_fn is None:
        return "error: [tool] swarm execution requires an active chat runner; use [tool] swarm status"

    active_router = router or ModelRouter()
    active_tool = tool_fn
    if active_tool is None:
        from engine.adapters import make_tool_fn

        active_tool = make_tool_fn(server_manager=server_manager)
    eff_subturns = max(1, int(max_subturns)) if max_subturns is not None else 12

    low = raw.lower()
    if low == "race" or low.startswith("race "):
        rest = raw[4:].strip()
        n_cand = 3
        task_txt = rest
        if "|" in rest:
            head, task_txt = rest.split("|", 1)
            head_tok = head.strip()
            if head_tok.isdigit():
                n_cand = max(1, min(6, int(head_tok)))
            task_txt = task_txt.strip()
        if not task_txt:
            return "error: usage: [tool] swarm race [N] | <subtask>"
        plan = default_plan(task_txt, [task_txt])
        res, summary = race_best_of_n_step(
            work_state,
            plan,
            plan["steps"][0],
            chat_fn=chat_fn,
            tool_fn=active_tool,
            router=active_router,
            server_manager=server_manager,
            n_candidates=n_cand,
            max_subturns=eff_subturns,
            remote_concurrent=remote_conc,
        )
        note = "; ".join(summary.notes)
        return f"swarm race status={res.status} | candidates={summary.candidates_run} | {note}"

    tasks = [t.strip() for t in raw.split("|") if t.strip()]
    if len(tasks) == 1 and low.startswith("waves "):
        tasks = [raw[6:].strip()]
    plan = default_plan(" | ".join(tasks), tasks)
    summary = run_swarm_waves(
        work_state,
        plan,
        chat_fn=chat_fn,
        tool_fn=active_tool,
        router=active_router,
        server_manager=server_manager,
        max_parallel=4,
        max_subturns=eff_subturns,
        remote_concurrent=remote_conc,
    )
    return (
        f"swarm waves completed={summary.completed_steps}/{summary.total_steps} | "
        f"waves={summary.waves_executed} | candidates={summary.candidates_run}"
    )
