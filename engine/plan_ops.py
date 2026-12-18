"""Plan progression, verification, scratchpad, state.md sync, and summary helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

from core.policy import is_high_risk_command, normalize_autonomy, should_auto_approve_shell
from core.state import DATA_DIR, AgentState, atomic_write_text
from engine.context import (
    DEFAULT_STATE_PATH,
    extract_paths_and_lines,
    extract_status_and_errors,
)
from engine.router import RouteDecision

DEFAULT_OVERNIGHT_SUMMARY_PATH = DATA_DIR / "last_overnight_run.md"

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
    r"|^\s*\[(?:tool|write|append|edit|find|replace|run|read|ls|grep|cd|workdir|"
    r"web|fetch|lookup|pdf-fetch|note|remember|recall|forget|inv|see|speak|match|img)\b)",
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
_DIAGNOSTIC_FAILURE_STEP_RE = re.compile(
    r"\b(?:inspect|reproduce|capture|record|check\s+for|identify|note|find)\b.*\b(?:fail\w*|error\w*|bug\w*|traceback\w*)",
    re.IGNORECASE,
)
_MUTATING_OR_PASS_STEP_RE = re.compile(
    r"\b(?:fix|edit|write|patch|create|modify|update|implement|refactor|resolve|confirm\s+ok|all\s+tests?\s+pass)\b",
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


def is_diagnostic_only_step(step: dict[str, Any]) -> bool:
    """Return True when a step's goal is observing/capturing a failing command without fixing yet."""
    instr = str(step.get("instruction") or "").strip()
    if not instr:
        return False
    return bool(_DIAGNOSTIC_FAILURE_STEP_RE.search(instr)) and not bool(_MUTATING_OR_PASS_STEP_RE.search(instr))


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
