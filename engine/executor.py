"""Stateless-per-step self-driving executor backed by AgentState, router, and server."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any

from core.policy import is_high_risk_command, normalize_autonomy, should_auto_approve_shell
from core.state import DATA_DIR, PLAN_PATH, AgentState, atomic_write_text, load_plan, save_plan
from engine.context import (
    DEFAULT_STATE_PATH,
    build_state_card,
    build_step_messages,
    extract_paths_and_lines,
    extract_status_and_errors,
)
from engine.router import TIERS, ModelRouter, RouteDecision, resolve_tier_name
from engine.server import LlamaServerManager, ServerError

TOOL_SYNTAX_HELP = (
    "Tools:\n"
    "[tool] run <shell command>\n"
    "[tool] read <path> [start] [end]\n"
    "[tool] ls [path]\n"
    "[tool] grep <pattern> [path]\n"
    "[tool] cd <path>\n"
    "[write] <path>\n<content>\nEND\n"
    "[append] <path>\n<content>\nEND\n"
    "[edit] <path>\n[find]\n<old>\n[replace]\n<new>\nEND\n"
    "Emit one valid tool block per action; never wrap single-line [tool] calls in END, XML, or code fences."
)

DEFAULT_OVERNIGHT_SUMMARY_PATH = DATA_DIR / "last_overnight_run.md"

DEFAULT_EXECUTOR_SYSTEM = (
    "You are a concise local execution agent. Focus strictly on the current step, "
    "use exact tool syntax, verify edits cleanly, and respect wrap-up directives.\n\n"
    f"{TOOL_SYNTAX_HELP}"
)

_EDIT_HEADER_RE = re.compile(
    r"^\[(?:write|edit|append)\]\s+([^\n]+)",
    re.IGNORECASE | re.MULTILINE,
)
_EDIT_RESULT_RE = re.compile(
    r"^(?:wrote|edited|appended)\s+([^\s(]+)",
    re.IGNORECASE | re.MULTILINE,
)
_LOOKUP_HINT_RE = re.compile(
    r"(?:cannot import name ['\"]([^'\"]+)['\"]"
    r"|No module named ['\"]([^'\"]+)['\"]"
    r"|name ['\"]([^'\"]+)['\"] is not defined"
    r"|has no attribute ['\"]([^'\"]+)['\"]"
    r"|No such file or directory:\s*['\"]?([^\n'\"]+))",
    re.IGNORECASE,
)
_LOOKUP_TOOL_RE = re.compile(
    r"^\[tool\]\s+(?:read|grep|lookup|ls)\s+([^\n]+)",
    re.IGNORECASE | re.MULTILINE,
)
_UNEXECUTED_TOOL_RE = re.compile(
    r"(?:<\s*(?:tool_call|function=|parameter=|invoke)\b"
    r"|^\s*\[(?:tool|write|append|edit|find|replace|run|read|ls|grep|cd|workdir)\b)",
    re.IGNORECASE | re.MULTILINE,
)
_CODE_STEP_RE = re.compile(
    r"(?:\.(?:py|sh|json|md|txt|yaml|yml|toml|ini|cfg)\b"
    r"|(?:~?/|core/|engine/|gintools/|tests/)"
    r"|\b(?:write|edit|create|modify|update|patch|implement|refactor|delete|fix|pytest|py_compile|compile|inspect|read|run)\b)",
    re.IGNORECASE,
)
_CONDITIONAL_OR_REPORT_RE = re.compile(
    r"^\s*(?:if\s+(?:any|a|the|tests?|it|there)\b|repeat\b|otherwise\b|summarize\b|report\b|record\b|cross-reference\b|read\s+the\s+verbose\s+output\b)",
    re.IGNORECASE,
)
_NONZERO_EXIT_LINE_RE = re.compile(
    r"^exit(?:[\s_]+(?:code|status))?\s*[:=]?\s*[1-9]\d*\b"
)


@dataclass
class ToolExecution:
    """Structured return type optional for custom tool_fn implementations."""

    output: str | None
    failed: bool = False
    edited_paths: list[str] = field(default_factory=list)
    lookup_targets: list[str] = field(default_factory=list)


@dataclass
class StepResult:
    """Outcome of running a single plan step."""

    step_id: int
    status: str  # "done" | "blocked" | "checkpointed" | "error"
    attempts: int
    subturns_used: int
    summary: str = ""
    last_error: str = ""
    wrap_up_triggered: bool = False
    edited_paths: list[str] = field(default_factory=list)
    tier_used: str = ""


@dataclass
class RunResult:
    """Outcome of running actionable steps in a plan."""

    plan_status: str  # "done" | "blocked" | "checkpointed" | "idle" | "error"
    completed_steps: int
    total_steps: int
    step_results: list[StepResult] = field(default_factory=list)
    halted_reason: str = ""


ChatFn = Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str] | str]
ToolFn = Callable[[str, AgentState], str | ToolExecution | None]
VerifyFn = Callable[[dict[str, Any], Sequence[str], AgentState], tuple[bool, str] | bool | None]


def evaluate_shell_policy(
    cmd: str,
    state: AgentState,
    allow_prefixes: Iterable[str] | None = None,
) -> tuple[bool, bool]:
    """Return (auto_approved, high_risk) for a shell command under state.autonomy."""
    state.autonomy = normalize_autonomy(state.autonomy)
    high_risk = is_high_risk_command(cmd)
    approved = should_auto_approve_shell(cmd, state.autonomy, allow_prefixes=allow_prefixes)
    return approved, high_risk


def has_tool_failure(out: str | None) -> bool:
    """Detect whether a tool output string indicates an error or non-zero exit."""
    if not out:
        return False
    for block in out.split("\n---\n"):
        low = block.strip().lower()
        if low == "denied" or low.startswith(("error:", "sudo failed")):
            return True
        if _NONZERO_EXIT_LINE_RE.match(low):
            return True
    status, errors = extract_status_and_errors(out, max_error_lines=1)
    if status and status != "exit 0":
        return True
    return bool(errors)


def _extract_edited_paths(reply: str, out: str) -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()
    for pat, text in ((_EDIT_HEADER_RE, reply or ""), (_EDIT_RESULT_RE, out or "")):
        for match in pat.finditer(text):
            candidate = match.group(1).strip().strip("'\"")
            if candidate and candidate not in seen:
                seen.add(candidate)
                paths.append(candidate)
    return paths


def _extract_lookup_notes(step_id: int, reply: str, out: str) -> list[str]:
    notes: list[str] = []
    seen: set[str] = set()

    for match in _LOOKUP_HINT_RE.finditer(out or ""):
        target = next((g for g in match.groups() if g), "").strip()
        if target:
            note = f"Step {step_id} lookup target: {target}"
            if note not in seen:
                seen.add(note)
                notes.append(note)

    for match in _LOOKUP_TOOL_RE.finditer(reply or ""):
        arg = " ".join(match.group(1).strip().split())[:100]
        if arg:
            note = f"Step {step_id} inspected: {arg}"
            if note not in seen:
                seen.add(note)
                notes.append(note)

    if has_tool_failure(out):
        _, errs = extract_status_and_errors(out, max_error_lines=1)
        paths = extract_paths_and_lines(out, limit=3)
        if errs:
            suffix = f" [{', '.join(paths)}]" if paths else ""
            note = f"Step {step_id} error: {errs[0][:120]}{suffix}"
            if note not in seen:
                seen.add(note)
                notes.append(note)

    return notes


def _append_scratchpad(plan: dict[str, Any], entries: Sequence[str], max_items: int = 12) -> None:
    if not entries:
        return
    scratch = [str(x) for x in (plan.get("scratchpad") or []) if str(x).strip()]
    for entry in entries:
        cleaned = " ".join(str(entry).strip().split())[:220]
        if not cleaned:
            continue
        if cleaned in scratch:
            scratch.remove(cleaned)
        scratch.append(cleaned)
    plan["scratchpad"] = scratch[-max_items:]


def next_actionable_step(plan: dict[str, Any]) -> dict[str, Any] | None:
    """Select the next pending or in_progress step and mark it in_progress."""
    for st in plan.get("steps") or []:
        if st.get("status") in ("pending", "in_progress"):
            st["status"] = "in_progress"
            plan["current_step"] = st.get("id", 0)
            plan["status"] = "active"
            return st
    return None


def _finalize_step_done(
    plan: dict[str, Any],
    step: dict[str, Any],
    summary: str,
    edited_paths: Sequence[str],
) -> None:
    step["status"] = "done"
    step["last_error"] = ""
    cleaned_summary = " ".join((summary or "").strip().split())[:400]
    step["summary"] = cleaned_summary or "completed"

    step_id = step.get("id", 0)
    art_note = f" [paths: {', '.join(edited_paths[:6])}]" if edited_paths else ""
    scratch = [s for s in (plan.get("scratchpad") or []) if not str(s).startswith(f"Step {step_id} done:")]
    scratch.append(f"Step {step_id} done: {cleaned_summary[:180]}{art_note}")
    plan["scratchpad"] = scratch[-12:]

    remaining = [s for s in (plan.get("steps") or []) if s.get("status") != "done"]
    if not remaining:
        plan["status"] = "done"
        plan["current_step"] = 0
    else:
        nxt = next_actionable_step(plan)
        if nxt is not None:
            plan["current_step"] = nxt.get("id", 0)


def _record_step_failure(
    plan: dict[str, Any],
    step: dict[str, Any],
    err_msg: str,
    block_step: bool = False,
) -> None:
    cleaned = " ".join((err_msg or "").strip().split())[:500]
    step["last_error"] = cleaned
    if block_step:
        step["status"] = "blocked"
        plan["status"] = "blocked"
    _append_scratchpad(plan, [f"Step {step.get('id', '?')} fail: {cleaned[:180]}"])


def has_unexecuted_tool_call(reply: str) -> bool:
    """Return True if reply appears to contain raw XML or bracket tool syntax."""
    return bool(_UNEXECUTED_TOOL_RE.search(reply or ""))


def step_requires_tool_action(
    step: dict[str, Any],
    plan: dict[str, Any] | None = None,
) -> bool:
    """Return True when a step involves code/file changes or checks needing tool confirmation."""
    if step.get("requires_tool"):
        return True
    instr = str(step.get("instruction") or "").strip()
    if _CONDITIONAL_OR_REPORT_RE.match(instr):
        if plan is not None:
            has_prior_done = any(s.get("status") == "done" for s in (plan.get("steps") or []))
            if has_prior_done or bool(plan.get("scratchpad")):
                return False
        else:
            return False
    return bool(_CODE_STEP_RE.search(instr))


def default_verify_paths(
    edited_paths: Sequence[str],
    cwd: str | None = None,
) -> tuple[bool, str]:
    """Run python3 -m py_compile on existing edited .py files."""
    resolved: list[str] = []
    for raw_p in edited_paths:
        if not raw_p.endswith(".py"):
            continue
        expanded = os.path.expanduser(raw_p)
        candidate = (
            Path(expanded)
            if os.path.isabs(expanded) or not (cwd or "").strip()
            else Path(cwd) / expanded
        )
        if candidate.is_file():
            resolved.append(str(candidate))
    if not resolved:
        return True, ""

    proc = subprocess.run(
        [sys.executable, "-m", "py_compile", *resolved],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode == 0:
        return True, ""
    detail = (proc.stderr or proc.stdout or f"py_compile exited {proc.returncode}").strip()
    return False, detail[:400]


def sync_state_md(
    plan: dict[str, Any],
    state_path: str | os.PathLike[str] = DEFAULT_STATE_PATH,
    verified_paths: Sequence[str] = (),
) -> Path:
    """Atomically sync plan status and verified paths into state.md without clobbering notes."""
    target = Path(state_path).expanduser()
    existing = ""
    if target.is_file():
        try:
            existing = target.read_text(encoding="utf-8", errors="replace")
        except OSError:
            existing = ""

    steps = plan.get("steps") or []
    done_count = sum(1 for s in steps if s.get("status") == "done")
    goal = " ".join(str(plan.get("goal") or "(none)").split())[:160]
    status = str(plan.get("status") or "idle")
    cur_step = plan.get("current_step") or 0
    status_line = f"- [executor] status={status} step={cur_step} ({done_count}/{len(steps)} done) goal={goal}"

    if not existing.strip():
        lines = ["## Active Plan", status_line, "", "## File & Symbol Map"]
        if verified_paths:
            lines.extend(f"- {p}" for p in verified_paths)
        else:
            lines.append("- (none)")
        return atomic_write_text(target, "\n".join(lines) + "\n")

    raw_lines = existing.splitlines()
    out_lines: list[str] = []
    in_active = False
    replaced_executor_line = False
    saw_active = False

    for line in raw_lines:
        stripped = line.strip()
        if stripped.startswith("## "):
            if in_active and not replaced_executor_line:
                out_lines.append(status_line)
                replaced_executor_line = True
            in_active = stripped.lower() == "## active plan"
            if in_active:
                saw_active = True
            out_lines.append(line)
            continue
        if in_active and stripped.startswith("- [executor]"):
            if not replaced_executor_line:
                out_lines.append(status_line)
                replaced_executor_line = True
            continue
        out_lines.append(line)

    if in_active and not replaced_executor_line:
        out_lines.append(status_line)
        replaced_executor_line = True

    if not saw_active:
        out_lines = ["## Active Plan", status_line, "", *out_lines]

    if verified_paths:
        existing_text = "\n".join(out_lines)
        missing = [p for p in verified_paths if p not in existing_text]
        if missing:
            map_idx = next(
                (i for i, ln in enumerate(out_lines) if ln.strip().lower() == "## file & symbol map"),
                None,
            )
            new_bullets = [f"- {p}" for p in missing]
            if map_idx is not None:
                out_lines[map_idx + 1 : map_idx + 1] = new_bullets
            else:
                out_lines.extend(["", "## File & Symbol Map", *new_bullets])

    return atomic_write_text(target, "\n".join(out_lines).rstrip() + "\n")


def write_overnight_summary(
    plan: dict[str, Any],
    result: RunResult,
    path: str | os.PathLike[str] = DEFAULT_OVERNIGHT_SUMMARY_PATH,
    *,
    cycles: int | None = None,
) -> Path:
    """Atomically write a concise Markdown summary of an unattended /exec loop run."""
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    goal = " ".join(str(plan.get("goal") or "(unspecified)").split())
    cycle_note = f" (cycles={cycles})" if cycles is not None else ""

    notes: list[str] = []
    if result.halted_reason:
        notes.append(f"- Halted: {result.halted_reason}")
    for st in plan.get("steps") or []:
        err = " ".join(str(st.get("last_error") or "").split())
        if err:
            notes.append(f"- Step {st.get('id', '?')} [{st.get('status', '?')}]: {err[:220]}")
    if not notes:
        notes.append("- (none)")

    lines = [
        "# Last Unattended Run Summary",
        "",
        f"- **Timestamp:** {ts}",
        f"- **Goal:** {goal}",
        f"- **Final Status:** {result.plan_status}",
        f"- **Steps:** {result.completed_steps}/{result.total_steps} completed{cycle_note}",
        "",
        "## Blockers / Error Notes",
        *notes,
        "",
    ]
    return atomic_write_text(path, "\n".join(lines), encoding="utf-8")


class StepExecutor:
    """Self-driving, stateless-per-step executor using injected chat and tool runners."""

    def __init__(
        self,
        chat_fn: ChatFn,
        tool_fn: ToolFn,
        *,
        router: ModelRouter | None = None,
        server_manager: LlamaServerManager | None = None,
        verify_fn: VerifyFn | None = None,
        auto_verify_py: bool = True,
        plan_path: str | os.PathLike[str] = PLAN_PATH,
        state_path: str | os.PathLike[str] = DEFAULT_STATE_PATH,
        update_state_md: bool = True,
        max_subturns: int = 6,
        max_step_attempts: int = 2,
        app_mode: str = "executor",
        route_mode: str = "auto",
        ctx_limit: int = 32768,
        system_prompt: str = DEFAULT_EXECUTOR_SYSTEM,
        on_tool: Callable[[str, bool], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self.chat_fn = chat_fn
        self.tool_fn = tool_fn
        self.router = router or ModelRouter(ctx_limit=ctx_limit)
        self.server_manager = server_manager
        self.verify_fn = verify_fn
        self.auto_verify_py = auto_verify_py
        self.plan_path = Path(plan_path).expanduser()
        self.state_path = Path(state_path).expanduser()
        self.update_state_md = update_state_md
        self.max_subturns = max(1, int(max_subturns))
        self.max_step_attempts = max(1, int(max_step_attempts))
        self.app_mode = app_mode
        self.route_mode = route_mode
        self.ctx_limit = ctx_limit
        self.system_prompt = system_prompt
        self.on_tool = on_tool
        self.cancel_event = cancel_event

    def _persist(self, plan: dict[str, Any], verified_paths: Sequence[str] = ()) -> None:
        save_plan(plan, self.plan_path)
        if self.update_state_md:
            sync_state_md(plan, self.state_path, verified_paths=verified_paths)

    def _resolve_and_ensure_tier(
        self,
        state: AgentState,
        step_text: str,
        attempt: int,
        subturn: int,
        is_final_step: bool,
    ) -> RouteDecision:
        """Route and ensure an active server tier, falling back cleanly on ServerError."""
        last_err: Exception | None = None
        for _ in range(len(TIERS)):
            decision = self.router.route(
                state=state,
                step_text=step_text,
                attempt=attempt,
                subturn=subturn,
                max_subturns=self.max_subturns,
                is_final_step=is_final_step,
                route_mode=self.route_mode,
                app_mode=self.app_mode,
                ctx_limit=self.ctx_limit,
            )

            if self.server_manager is None:
                return decision

            # On wrap-up, avoid restarting llama-server if an active tier is already healthy.
            active_tier = resolve_tier_name(state.active_server_model)
            if (
                decision.wrap_up
                and active_tier is not None
                and active_tier not in state.failed_tiers
                and self.server_manager.check_health()
            ):
                if active_tier != decision.tier:
                    return RouteDecision(
                        tier=active_tier,
                        model=self.router.tier_models.get(active_tier, decision.model),
                        wrap_up=True,
                        reason=f"wrap-up (keep active {active_tier})",
                    )
                return decision

            try:
                self.server_manager.ensure_tier(state, decision.tier)
                return decision
            except ServerError as exc:
                last_err = exc
                state.failed_tiers.add(decision.tier)
                continue

        if last_err is not None:
            raise last_err
        raise ServerError("All model tiers exhausted")

    def _run_verification(
        self,
        step: dict[str, Any],
        edited_paths: Sequence[str],
        state: AgentState,
    ) -> tuple[bool, str]:
        if self.verify_fn is not None:
            raw = self.verify_fn(step, edited_paths, state)
            if raw is None:
                return True, ""
            if isinstance(raw, bool):
                return raw, "" if raw else "verification callback returned False"
            ok, msg = raw
            return bool(ok), str(msg or "")
        if self.auto_verify_py and edited_paths:
            return default_verify_paths(edited_paths, cwd=state.cwd)
        return True, ""

    def _normalize_tool_result(
        self,
        raw: str | ToolExecution | None,
        reply: str,
    ) -> ToolExecution | None:
        if raw is None:
            return None
        if isinstance(raw, ToolExecution):
            if raw.output is None:
                return None
            edited = list(raw.edited_paths) or _extract_edited_paths(reply, raw.output)
            failed = raw.failed or has_tool_failure(raw.output)
            return ToolExecution(
                output=raw.output,
                failed=failed,
                edited_paths=edited,
                lookup_targets=list(raw.lookup_targets),
            )
        edited = _extract_edited_paths(reply, raw)
        return ToolExecution(
            output=raw,
            failed=has_tool_failure(raw),
            edited_paths=edited,
        )

    def _checkpoint_on_server_error(
        self,
        plan: dict[str, Any],
        step: dict[str, Any],
        attempt: int,
        subturns_used: int,
        wrap_up_triggered: bool,
        edited_paths: list[str],
        tier_used: str,
        err_msg: str,
    ) -> StepResult:
        state_msg = " ".join((err_msg or "server unavailable").split())[:400]
        step["last_error"] = state_msg
        plan["status"] = "blocked" if step.get("status") == "blocked" else "active"
        _append_scratchpad(
            plan,
            [f"Step {step.get('id', '?')} checkpointed after server error: {state_msg[:160]}"],
        )
        self._persist(plan)
        return StepResult(
            step_id=int(step.get("id") or 0),
            status="checkpointed",
            attempts=attempt,
            subturns_used=subturns_used,
            last_error=state_msg,
            wrap_up_triggered=wrap_up_triggered,
            edited_paths=edited_paths,
            tier_used=tier_used,
        )

    def run_step(
        self,
        state: AgentState,
        plan: dict[str, Any],
        step: dict[str, Any],
        *,
        is_final_step: bool = False,
    ) -> StepResult:
        """Execute one step across up to max_subturns with routing, verification, and checkpoints."""
        state.autonomy = normalize_autonomy(state.autonomy)
        step_id = int(step.get("id") or 0)
        step_text = str(step.get("instruction") or "")
        attempt = int(step.get("attempts") or 0) + 1
        step["attempts"] = attempt
        step["status"] = "in_progress"
        plan["current_step"] = step_id
        plan["status"] = "active"
        self._persist(plan)

        subturn_history: list[dict[str, Any]] = []
        latest_tool_output = ""
        edited_paths: list[str] = []
        wrap_up_triggered = False
        tier_used = ""
        any_tool_succeeded = False
        last_tool_failed = False
        last_failed_reply_norm = ""

        for subturn in range(1, self.max_subturns + 1):
            if self.cancel_event is not None and self.cancel_event.is_set():
                step["last_error"] = "cancelled"
                _append_scratchpad(plan, [f"Step {step_id} cancelled"])
                self._persist(plan)
                return StepResult(
                    step_id=step_id,
                    status="checkpointed",
                    attempts=attempt,
                    subturns_used=subturn - 1,
                    last_error="cancelled",
                    wrap_up_triggered=wrap_up_triggered,
                    edited_paths=edited_paths,
                    tier_used=tier_used,
                )
            try:
                decision = self._resolve_and_ensure_tier(
                    state=state,
                    step_text=step_text,
                    attempt=attempt,
                    subturn=subturn,
                    is_final_step=is_final_step,
                )
            except (ServerError, RuntimeError) as exc:
                return self._checkpoint_on_server_error(
                    plan=plan,
                    step=step,
                    attempt=attempt,
                    subturns_used=subturn - 1,
                    wrap_up_triggered=wrap_up_triggered,
                    edited_paths=edited_paths,
                    tier_used=tier_used,
                    err_msg=str(exc),
                )

            tier_used = decision.tier
            if decision.wrap_up:
                wrap_up_triggered = True
            if decision.tier == "caveman" and subturn >= 3:
                state.latched_caveman = True

            card = build_state_card(
                plan,
                step,
                state_path=self.state_path,
                latest_tool_output=latest_tool_output,
                decision=decision,
                cwd=state.cwd,
                target_tokens=800,
            )
            messages = build_step_messages(
                self.system_prompt,
                card,
                subturn_history=subturn_history,
                keep_latest_results=1,
                ctx_limit=self.ctx_limit,
            )

            try:
                raw_chat = self.chat_fn(messages, decision)
            except Exception as exc:
                err_msg = f"model error: {exc}"
                state.tool_fail_streak += 1
                state.clean_tool_streak = 0
                state.last_tool_error = err_msg[:300]
                if state.tool_fail_streak >= 2:
                    state.latched_caveman = True
                _append_scratchpad(plan, [f"Step {step_id} model error: {err_msg[:160]}"])
                if subturn >= self.max_subturns:
                    block = attempt >= self.max_step_attempts
                    _record_step_failure(plan, step, err_msg, block_step=block)
                    self._persist(plan)
                    return StepResult(
                        step_id=step_id,
                        status="blocked" if block else "checkpointed",
                        attempts=attempt,
                        subturns_used=subturn,
                        last_error=err_msg,
                        wrap_up_triggered=wrap_up_triggered,
                        edited_paths=edited_paths,
                        tier_used=tier_used,
                    )
                latest_tool_output = f"error: {err_msg}"
                self._persist(plan)
                continue

            if isinstance(raw_chat, tuple):
                reply, done_reason = str(raw_chat[0] or ""), str(raw_chat[1] or "stop")
            else:
                reply, done_reason = str(raw_chat or ""), "stop"

            raw_tool = self.tool_fn(reply, state)
            tool_exec = self._normalize_tool_result(raw_tool, reply)

            if tool_exec is not None:
                out = tool_exec.output or ""
                for p in tool_exec.edited_paths:
                    if p not in edited_paths:
                        edited_paths.append(p)

                lookup_notes = _extract_lookup_notes(step_id, reply, out)
                for target in tool_exec.lookup_targets:
                    note = f"Step {step_id} lookup target: {target}"
                    if note not in lookup_notes:
                        lookup_notes.append(note)
                _append_scratchpad(plan, lookup_notes)

                if tool_exec.failed:
                    last_tool_failed = True
                    state.tool_fail_streak += 1
                    state.clean_tool_streak = 0
                    _, errs = extract_status_and_errors(out, max_error_lines=1)
                    state.last_tool_error = errs[0] if errs else out.splitlines()[0][:200]
                    if state.tool_fail_streak >= 2:
                        state.latched_caveman = True
                    norm_reply = " ".join(reply.split())
                    extra_hints: list[str] = []
                    if norm_reply and norm_reply == last_failed_reply_norm:
                        state.latched_caveman = True
                        extra_hints.append(
                            "Hint: repeated identical failing action; switch approach or inspect files with [tool] ls/[tool] read first."
                        )
                    last_failed_reply_norm = norm_reply
                    low_out = out.lower()
                    if "[find] not found" in low_out:
                        extra_hints.append(
                            "Hint: re-read target lines with [tool] read <path> <start> <end> before [edit]."
                        )
                    elif "no such file or directory" in low_out:
                        extra_hints.append(
                            "Hint: check path exists with [tool] ls or [tool] grep before retrying."
                        )
                    elif "command not found" in low_out:
                        extra_hints.append(
                            "Hint: verify command/venv with which or python3 -m before retrying."
                        )
                    if extra_hints:
                        _append_scratchpad(plan, extra_hints)
                        out = out + "\n" + "\n".join(extra_hints)
                else:
                    last_tool_failed = False
                    last_failed_reply_norm = ""
                    any_tool_succeeded = True
                    state.tool_fail_streak = 0
                    state.clean_tool_streak += 1
                    state.last_tool_error = ""

                if self.on_tool is not None:
                    self.on_tool(out, tool_exec.failed)

                subturn_history.append({"role": "assistant", "content": reply})
                subturn_history.append({"role": "user", "content": f"tool result:\n{out}"})
                latest_tool_output = out
                self._persist(plan)

                # If budget hit right after a successful tool call, give one no-tool wrap-up turn.
                if (
                    subturn == self.max_subturns
                    and self.max_subturns >= 2
                    and any_tool_succeeded
                    and not last_tool_failed
                ):
                    wrap_decision = RouteDecision(
                        tier=decision.tier,
                        model=decision.model,
                        wrap_up=True,
                        reason="wrap-up synthesis after final tool",
                    )
                    wrap_card = build_state_card(
                        plan,
                        step,
                        state_path=self.state_path,
                        latest_tool_output=latest_tool_output,
                        decision=wrap_decision,
                        cwd=state.cwd,
                        target_tokens=800,
                    )
                    wrap_msgs = build_step_messages(
                        self.system_prompt,
                        wrap_card,
                        subturn_history=subturn_history,
                        keep_latest_results=1,
                        ctx_limit=self.ctx_limit,
                    )
                    try:
                        raw_wrap = self.chat_fn(wrap_msgs, wrap_decision)
                        wrap_reply = str(raw_wrap[0] if isinstance(raw_wrap, tuple) else raw_wrap or "").strip()
                    except Exception:
                        wrap_reply = ""
                    if wrap_reply and not has_unexecuted_tool_call(wrap_reply):
                        ok_verify, _ = self._run_verification(step, edited_paths, state)
                        if ok_verify:
                            _finalize_step_done(plan, step, wrap_reply, edited_paths)
                            self._persist(plan, verified_paths=edited_paths)
                            return StepResult(
                                step_id=step_id,
                                status="done",
                                attempts=attempt,
                                subturns_used=subturn,
                                summary=str(step.get("summary") or ""),
                                wrap_up_triggered=True,
                                edited_paths=edited_paths,
                                tier_used=tier_used,
                            )
                continue

            # Model produced a non-tool text response.
            if not reply.strip():
                err_msg = "empty model reply"
                state.tool_fail_streak += 1
                state.clean_tool_streak = 0
                state.last_tool_error = err_msg
                if subturn < self.max_subturns:
                    latest_tool_output = "error: empty reply; execute a tool or summarize step completion."
                    continue
                block = attempt >= self.max_step_attempts
                _record_step_failure(plan, step, err_msg, block_step=block)
                self._persist(plan)
                return StepResult(
                    step_id=step_id,
                    status="blocked" if block else "checkpointed",
                    attempts=attempt,
                    subturns_used=subturn,
                    last_error=err_msg,
                    wrap_up_triggered=wrap_up_triggered,
                    edited_paths=edited_paths,
                    tier_used=tier_used,
                )

            if done_reason == "length" and subturn < self.max_subturns:
                subturn_history.append({"role": "assistant", "content": reply})
                latest_tool_output = f"warning: output truncated at length limit; continue from:\n{reply[-350:]}"
                continue

            if has_unexecuted_tool_call(reply):
                err_msg = "unparsed or unexecuted tool call in reply"
                state.tool_fail_streak += 1
                state.clean_tool_streak = 0
                state.last_tool_error = err_msg
                if state.tool_fail_streak >= 2:
                    state.latched_caveman = True
                _append_scratchpad(plan, [f"Step {step_id} {err_msg}"])
                subturn_history.append({"role": "assistant", "content": reply})
                subturn_history.append(
                    {
                        "role": "user",
                        "content": (
                            "tool result:\nerror: tool call was not parsed or executed; "
                            "emit exact [tool] <verb> <arg> or [write]/[edit] ... END syntax."
                        ),
                    }
                )
                latest_tool_output = f"error: {err_msg}"
                self._persist(plan)
                if subturn < self.max_subturns:
                    continue
                block = attempt >= self.max_step_attempts
                _record_step_failure(plan, step, err_msg, block_step=block)
                self._persist(plan)
                return StepResult(
                    step_id=step_id,
                    status="blocked" if block else "checkpointed",
                    attempts=attempt,
                    subturns_used=subturn,
                    last_error=err_msg,
                    wrap_up_triggered=wrap_up_triggered,
                    edited_paths=edited_paths,
                    tier_used=tier_used,
                )

            if step_requires_tool_action(step, plan) and (
                (not any_tool_succeeded and self.verify_fn is None) or last_tool_failed
            ):
                err_msg = (
                    "last tool call failed; fix and verify before completing step"
                    if last_tool_failed
                    else "code/file step requires tool execution and verification before completion"
                )
                state.tool_fail_streak += 1
                state.clean_tool_streak = 0
                state.last_tool_error = err_msg
                if state.tool_fail_streak >= 2:
                    state.latched_caveman = True
                _append_scratchpad(plan, [f"Step {step_id} {err_msg}"])
                subturn_history.append({"role": "assistant", "content": reply})
                subturn_history.append({"role": "user", "content": f"tool result:\nerror: {err_msg}"})
                latest_tool_output = f"error: {err_msg}"
                self._persist(plan)
                if subturn < self.max_subturns:
                    continue
                block = attempt >= self.max_step_attempts
                _record_step_failure(plan, step, err_msg, block_step=block)
                self._persist(plan)
                return StepResult(
                    step_id=step_id,
                    status="blocked" if block else "checkpointed",
                    attempts=attempt,
                    subturns_used=subturn,
                    last_error=err_msg,
                    wrap_up_triggered=wrap_up_triggered,
                    edited_paths=edited_paths,
                    tier_used=tier_used,
                )

            ok_verify, verify_msg = self._run_verification(step, edited_paths, state)
            if not ok_verify:
                err_msg = f"verification failed: {verify_msg or 'unknown error'}"
                state.tool_fail_streak += 1
                state.clean_tool_streak = 0
                state.last_tool_error = err_msg[:300]
                if state.tool_fail_streak >= 2:
                    state.latched_caveman = True
                _append_scratchpad(plan, [f"Step {step_id} {err_msg[:180]}"])
                subturn_history.append({"role": "assistant", "content": reply})
                subturn_history.append({"role": "user", "content": f"tool result:\nerror: {err_msg}"})
                latest_tool_output = f"error: {err_msg}"
                self._persist(plan)
                if subturn < self.max_subturns:
                    continue
                block = attempt >= self.max_step_attempts
                _record_step_failure(plan, step, err_msg, block_step=block)
                self._persist(plan)
                return StepResult(
                    step_id=step_id,
                    status="blocked" if block else "checkpointed",
                    attempts=attempt,
                    subturns_used=subturn,
                    last_error=err_msg,
                    wrap_up_triggered=wrap_up_triggered,
                    edited_paths=edited_paths,
                    tier_used=tier_used,
                )

            _finalize_step_done(plan, step, reply, edited_paths)
            self._persist(plan, verified_paths=edited_paths)
            return StepResult(
                step_id=step_id,
                status="done",
                attempts=attempt,
                subturns_used=subturn,
                summary=str(step.get("summary") or ""),
                wrap_up_triggered=wrap_up_triggered,
                edited_paths=edited_paths,
                tier_used=tier_used,
            )

        # Subturn budget reached without a verified completion summary.
        err_msg = "step exceeded subturn cap"
        block = attempt >= self.max_step_attempts
        _record_step_failure(plan, step, err_msg, block_step=block)
        self._persist(plan)
        return StepResult(
            step_id=step_id,
            status="blocked" if block else "checkpointed",
            attempts=attempt,
            subturns_used=self.max_subturns,
            last_error=err_msg,
            wrap_up_triggered=wrap_up_triggered,
            edited_paths=edited_paths,
            tier_used=tier_used,
        )

    def run_plan(
        self,
        state: AgentState,
        plan: dict[str, Any] | None = None,
        *,
        max_steps: int | None = None,
        on_step: Callable[[StepResult, int, int, dict[str, Any]], None] | None = None,
    ) -> RunResult:
        """Execute actionable steps in plan.json sequentially until done, blocked, or checkpointed."""
        active_plan = plan if plan is not None else load_plan(self.plan_path)
        steps = active_plan.get("steps") or []
        if not steps:
            return RunResult(
                plan_status=str(active_plan.get("status") or "idle"),
                completed_steps=0,
                total_steps=0,
            )

        results: list[StepResult] = []
        steps_ran = 0
        halted_reason = ""

        while True:
            if self.cancel_event is not None and self.cancel_event.is_set():
                halted_reason = "cancelled"
                break
            if max_steps is not None and steps_ran >= max_steps:
                halted_reason = "step limit reached"
                break

            step = next_actionable_step(active_plan)
            if step is None:
                break

            remaining = [s for s in steps if s.get("status") in ("pending", "in_progress")]
            is_final_step = len(remaining) <= 1

            res = self.run_step(state, active_plan, step, is_final_step=is_final_step)
            results.append(res)
            steps_ran += 1
            if on_step is not None:
                on_step(res, sum(1 for s in steps if s.get("status") == "done"), len(steps), active_plan)

            if res.status != "done":
                halted_reason = res.last_error or res.status
                break

        done_count = sum(1 for s in steps if s.get("status") == "done")
        if halted_reason and results and results[-1].status == "checkpointed":
            plan_status = "checkpointed"
        else:
            plan_status = str(active_plan.get("status") or "idle")

        return RunResult(
            plan_status=plan_status,
            completed_steps=done_count,
            total_steps=len(steps),
            step_results=results,
            halted_reason=halted_reason,
        )

    def run_until_done(
        self,
        state: AgentState,
        plan: dict[str, Any] | None = None,
        *,
        max_cycles: int = 50,
        max_same_step_failures: int = 3,
        backoff_seconds: float = 1.0,
        summary_path: str | os.PathLike[str] | None = DEFAULT_OVERNIGHT_SUMMARY_PATH,
        on_step: Callable[[StepResult, int, int, dict[str, Any]], None] | None = None,
    ) -> RunResult:
        """Continuously run steps until done/blocked, capped, circuit-broken, or interrupted."""
        active_plan = plan if plan is not None else load_plan(self.plan_path)
        steps = active_plan.get("steps") or []
        cycle_cap = max(1, int(max_cycles))
        fail_cap = max(1, int(max_same_step_failures))
        pause_s = max(0.0, float(backoff_seconds))

        if not steps:
            empty_res = RunResult(
                plan_status=str(active_plan.get("status") or "idle"),
                completed_steps=0,
                total_steps=0,
            )
            if summary_path is not None:
                write_overnight_summary(active_plan, empty_res, summary_path, cycles=0)
            return empty_res

        results: list[StepResult] = []
        cycles_ran = 0
        halted_reason = ""
        last_failed_step_id: int | None = None
        same_step_failures = 0
        interrupted = False
        capped = False

        while True:
            if self.cancel_event is not None and self.cancel_event.is_set():
                interrupted = True
                halted_reason = "cancelled"
                break
            if not any(s.get("status") in ("pending", "in_progress") for s in steps):
                break

            if cycles_ran >= cycle_cap:
                capped = True
                halted_reason = f"max_cycles ({cycle_cap}) reached"
                break

            step = next_actionable_step(active_plan)
            if step is None:
                break

            state.failed_tiers.clear()
            remaining = [s for s in steps if s.get("status") in ("pending", "in_progress")]
            is_final_step = len(remaining) <= 1
            step_id = int(step.get("id") or 0)

            try:
                res = self.run_step(state, active_plan, step, is_final_step=is_final_step)
            except KeyboardInterrupt:
                interrupted = True
                halted_reason = "interrupted by user (Ctrl+C)"
                step["last_error"] = halted_reason
                _append_scratchpad(active_plan, [f"Step {step_id} interrupted by user (Ctrl+C)"])
                self._persist(active_plan)
                break

            cycles_ran += 1
            results.append(res)
            done_now = sum(1 for s in steps if s.get("status") == "done")
            if on_step is not None:
                on_step(res, done_now, len(steps), active_plan)

            if res.status == "done":
                last_failed_step_id = None
                same_step_failures = 0
            else:
                if last_failed_step_id == step_id:
                    same_step_failures += 1
                else:
                    last_failed_step_id = step_id
                    same_step_failures = 1

                if res.status == "blocked" or active_plan.get("status") == "blocked":
                    halted_reason = res.last_error or f"step {step_id} blocked"
                    break

                if same_step_failures >= fail_cap:
                    halted_reason = (
                        f"circuit breaker: step {step_id} failed {same_step_failures} "
                        f"consecutive times ({res.last_error or res.status})"
                    )
                    _record_step_failure(active_plan, step, halted_reason, block_step=True)
                    self._persist(active_plan)
                    break

            # Stop immediately if no actionable steps remain before sleeping.
            if not any(s.get("status") in ("pending", "in_progress") for s in steps):
                break

            if pause_s > 0.0:
                try:
                    time.sleep(pause_s)
                except KeyboardInterrupt:
                    interrupted = True
                    halted_reason = "interrupted by user (Ctrl+C)"
                    _append_scratchpad(active_plan, [halted_reason])
                    self._persist(active_plan)
                    break

        done_count = sum(1 for s in steps if s.get("status") == "done")
        if interrupted:
            plan_status = "interrupted"
        elif capped:
            plan_status = "capped"
        elif done_count == len(steps) or active_plan.get("status") == "done":
            plan_status = "done"
        elif active_plan.get("status") == "blocked":
            plan_status = "blocked"
        elif results and results[-1].status == "checkpointed":
            plan_status = "checkpointed"
        else:
            plan_status = str(active_plan.get("status") or "idle")

        run_result = RunResult(
            plan_status=plan_status,
            completed_steps=done_count,
            total_steps=len(steps),
            step_results=results,
            halted_reason=halted_reason,
        )
        if summary_path is not None:
            write_overnight_summary(active_plan, run_result, summary_path, cycles=cycles_ran)
        return run_result
