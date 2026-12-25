"""Plan progression, verification, scratchpad, state.md sync, and summary helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
import ast
from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any

from core.policy import is_high_risk_command, normalize_autonomy, should_auto_approve_shell
from core.state import BASE_DIR, DATA_DIR, AgentState, atomic_write_text
from engine.context import (
    DEFAULT_STATE_PATH,
    discover_related_tests,
    extract_paths_and_lines,
    extract_status_and_errors,
)
from engine.router import RouteDecision
from engine.tool_registry import SHORTHAND_VERBS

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
    r"^\[tool\]\s+(?:read_sym|refs|read|grep|lookup|ls|diag|scout)\s+([^\n]+)",
    re.IGNORECASE | re.MULTILINE,
)
_UNEXECUTED_TOOL_RE = re.compile(
    rf"(?:<\s*(?:tool_call|function=|parameter=|invoke)\b"
    rf"|^\s*\[(?:tool|write|append|edit|find|replace|{'|'.join(re.escape(v) for v in SHORTHAND_VERBS)})\]"
    rf"|`\[(?:tool|write|append|edit|run)\b)",
    re.IGNORECASE | re.MULTILINE,
)
_STEP_FILE_TARGET_RE = re.compile(
    r"(?:^|[\s`'\"(])((?:~?/|(?:\./)?)?(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:py|md|sh|toml|json|txt|yaml|yml))(?=$|[\s`'\"),:;])"
)
_TRIVIAL_FILENAME_RE = re.compile(r"(?:^|/)(?:__init__\.py|__main__\.py|README\.md|\.gitignore)$", re.IGNORECASE)
_NON_FILE_LIB_NAMES = frozenset({"three.js", "react.js", "vue.js", "node.js", "next.js", "chart.js", "d3.js", "p5.js"})
_MULTI_TARGET_FILE_RE = re.compile(
    r"(?:^|[\s`'\"(])((?:~?/|(?:\./)?)?(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:py|js|jsx|ts|tsx|mjs|cjs|rs|go|html|css|md|sh|toml|json|txt|yaml|yml))(?=$|[\s`'\"),:;])"
)


def extract_non_trivial_targets(instr: str) -> set[str]:
    """Return unique non-trivial target file names mentioned in a step instruction."""
    targets: set[str] = set()
    for m in _MULTI_TARGET_FILE_RE.finditer(instr or ""):
        raw = m.group(1)
        if _TRIVIAL_FILENAME_RE.search(raw):
            continue
        base = os.path.basename(raw)
        if "/" not in raw and base.lower() in _NON_FILE_LIB_NAMES:
            continue
        targets.add(base)
    return targets
_COMPOUND_IMPLEMENT_RE = re.compile(r"\b(?:write|create|implement|build|extend|add)\b", re.IGNORECASE)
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
_STUB_EXEMPT_FILENAMES = frozenset({"__init__.py", "__main__.py"})
_IMPLEMENT_STEP_RE = re.compile(
    r"\b(?:implement|write|build|create|define|add|extend|complete|refactor|fix)\b",
    re.IGNORECASE,
)
_EXPLICIT_STUB_STEP_RE = re.compile(
    r"\b(?:placeholder|skeleton|empty\s+file|empty\s+module|stub\s+only|touch)\b",
    re.IGNORECASE,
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


def has_tool_failure(out: str | None, *, inspection_only: bool = False) -> bool:
    """Detect whether a tool output string indicates an error or non-zero exit."""
    if not out:
        return False
    for block in out.split("\n---\n"):
        low = block.strip().lower()
        if low == "denied" or low.startswith(("error:", "sudo failed", "ls: cannot access ")):
            return True
        if _NONZERO_EXIT_LINE_RE.match(low):
            return True
    if inspection_only:
        return False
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

    rollup_completed_parents(plan)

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


def is_stub_only_py_file(path: Path) -> bool:
    """Return True if a non-init Python file contains only docstrings, imports, or pass."""
    if not path.is_file() or path.suffix != ".py" or path.name in _STUB_EXEMPT_FILENAMES:
        return False
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src, filename=str(path))
    except (OSError, SyntaxError):
        return False
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Pass)):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        if isinstance(stmt, ast.Assign) and all(
            isinstance(t, ast.Name) and t.id in ("__all__", "__version__")
            for t in stmt.targets
        ):
            continue
        return False
    return True


def default_verify_paths(
    edited_paths: Sequence[str],
    cwd: str | None = None,
    *,
    step_text: str = "",
) -> tuple[bool, str]:
    """Run python3 -m py_compile on existing edited .py files and guard against stub-only deliverables."""
    candidates: list[str] = list(edited_paths)
    if step_text:
        for m in _STEP_FILE_TARGET_RE.finditer(step_text):
            raw_t = m.group(1)
            if raw_t.endswith(".py") and raw_t not in candidates:
                candidates.append(raw_t)

    resolved: list[str] = []
    seen_resolved: set[str] = set()
    for raw_p in candidates:
        if not raw_p.endswith(".py"):
            continue
        expanded = os.path.expanduser(raw_p)
        candidate = (
            Path(expanded)
            if os.path.isabs(expanded) or not (cwd or "").strip()
            else Path(cwd) / expanded
        )
        if candidate.is_file():
            key = str(candidate)
            if key not in seen_resolved:
                seen_resolved.add(key)
                resolved.append(key)
    if not resolved:
        return True, ""

    proc = subprocess.run(
        [sys.executable, "-m", "py_compile", *resolved],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or f"py_compile exited {proc.returncode}").strip()
        return False, detail[:400]

    step_clean = (step_text or "").strip()
    if step_clean and _IMPLEMENT_STEP_RE.search(step_clean) and not _EXPLICIT_STUB_STEP_RE.search(step_clean):
        for py_path in resolved:
            cand_path = Path(py_path)
            if is_stub_only_py_file(cand_path):
                return (
                    False,
                    f"stub-only Python file without implementations: {cand_path.name} "
                    "(implement the required classes/functions before completing step)",
                )
            if cand_path.name.startswith("test_") and cand_path.suffix == ".py":
                try:
                    t_tree = ast.parse(cand_path.read_text(encoding="utf-8", errors="replace"), filename=str(cand_path))
                except (OSError, SyntaxError):
                    t_tree = None
                if t_tree is not None:
                    for top_node in t_tree.body:
                        if (
                            isinstance(top_node, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and top_node.name.startswith("test_")
                            and top_node.args.args
                            and top_node.args.args[0].arg == "self"
                        ):
                            return (
                                False,
                                f"unindented test method '{top_node.name}(self)' outside a unittest.TestCase class in {cand_path.name}",
                            )
    return True, ""


def _should_use_pytest(root: Path, targets: Sequence[str]) -> bool:
    """Return True when targeted tests belong to a pytest suite and pytest is installed."""
    import importlib.util

    if importlib.util.find_spec("pytest") is None:
        return False
    if (root / "pytest.ini").is_file() or (root / "conftest.py").is_file():
        return True
    pyproj = root / "pyproject.toml"
    if pyproj.is_file():
        try:
            if "pytest" in pyproj.read_text(encoding="utf-8", errors="replace").lower():
                return True
        except OSError:
            pass
    for rel in targets:
        tpath = root / rel
        if not tpath.is_file():
            continue
        try:
            src = tpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "import pytest" in src or "from pytest" in src:
            return True
        if "\ndef test_" in ("\n" + src) and "unittest.TestCase" not in src:
            return True
    return False


def _build_targeted_test_commands(root: Path, targets: Sequence[str]) -> list[tuple[list[str], list[str]]]:
    """Return [(argv, label_targets), ...] across Python, Go, Rust, and JS/TS suites."""
    cmds: list[tuple[list[str], list[str]]] = []
    py_targets = [t for t in targets if t.endswith(".py")]
    go_targets = [t for t in targets if t.endswith(".go")]
    rs_targets = [t for t in targets if t.endswith(".rs")]
    js_targets = [t for t in targets if Path(t).suffix.lower() in (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")]

    if py_targets:
        runner = "pytest" if _should_use_pytest(root, py_targets) else "unittest"
        cmds.append(([sys.executable, "-m", runner, "-q", *py_targets], py_targets))
    if go_targets and shutil.which("go"):
        pkgs = list(dict.fromkeys("." if Path(t).parent == Path(".") else f"./{Path(t).parent.as_posix()}" for t in go_targets))
        cmds.append((["go", "test", *pkgs], go_targets))
    if rs_targets and shutil.which("cargo"):
        int_tests = [Path(t).stem for t in rs_targets if Path(t).parts and Path(t).parts[0] in ("tests", "test")]
        if int_tests:
            argv = ["cargo", "test", *[flag for name in int_tests for flag in ("--test", name)], "--", "--quiet"]
        else:
            argv = ["cargo", "test", "--quiet"]
        cmds.append((argv, rs_targets))
    if js_targets:
        npx = shutil.which("npx")
        node = shutil.which("node")
        pkg_txt = ""
        pkg_path = root / "package.json"
        if pkg_path.is_file():
            try:
                pkg_txt = pkg_path.read_text(encoding="utf-8", errors="ignore").lower()
            except OSError:
                pass
        if npx and "vitest" in pkg_txt:
            cmds.append(([npx, "--no-install", "vitest", "run", *js_targets], js_targets))
        elif npx and "jest" in pkg_txt:
            cmds.append(([npx, "--no-install", "jest", *js_targets], js_targets))
        elif node and all(Path(t).suffix.lower() in (".js", ".mjs", ".cjs") for t in js_targets):
            cmds.append(([node, "--test", *js_targets], js_targets))
    return cmds


def run_targeted_tests(
    test_paths: Sequence[str],
    cwd: str | None = None,
    *,
    timeout: float = 20.0,
    on_cmd_result: Callable[[str, str], None] | None = None,
) -> tuple[bool, str]:
    """Run targeted unit tests in `cwd` across Python/Go/Rust/JS and return (passed, diagnostic)."""
    clean_cwd = str(cwd or "").strip()
    targets = [p.strip() for p in test_paths if (p or "").strip()]
    if not targets or not clean_cwd:
        return True, ""
    root = Path(os.path.expanduser(clean_cwd))
    if not root.is_dir():
        return True, ""
    cmds = _build_targeted_test_commands(root, targets)
    if not cmds:
        return True, ""
    passed_labels: list[str] = []
    for argv, subset in cmds:
        try:
            proc = subprocess.run(
                argv,
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=max(2.0, float(timeout)),
            )
        except subprocess.TimeoutExpired:
            return False, f"targeted tests timed out after {timeout:.0f}s ({', '.join(subset[:4])})"
        except OSError as exc:
            return False, f"failed to run targeted tests: {exc}"
        combined = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
        if on_cmd_result is not None:
            try:
                obs_out = (
                    f"exit {proc.returncode}: " + ("\n".join(combined.splitlines()[-16:])[:750])
                    if proc.returncode != 0
                    else (combined[:750] or "(exit 0)")
                )
                on_cmd_result(shlex.join(argv), obs_out)
            except Exception:
                pass
        if proc.returncode != 0:
            tail = "\n".join(combined.splitlines()[-16:])[:750]
            return False, f"targeted test failure ({', '.join(subset[:4])}):\n{tail}"
        passed_labels.extend(subset[:4])
    return True, f"targeted tests passed ({', '.join(passed_labels[:4])})"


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


def _step_deliverables_present(step_text: str, cwd: str | None) -> bool:
    """Return True if all explicit source/doc/config file paths named in step_text exist on disk."""
    matches = [m.group(1) for m in _STEP_FILE_TARGET_RE.finditer(step_text or "")]
    if not matches:
        return False
    base = Path(os.path.expanduser(cwd)).resolve() if (cwd or "").strip() else Path.cwd()
    for raw in matches:
        exp = Path(os.path.expanduser(raw))
        cand = exp if exp.is_absolute() else (base / exp)
        if not cand.is_file():
            return False
    return True


def step_needs_decomposition(step: dict[str, Any]) -> bool:
    """Return True when an unstarted coding milestone is clearly multi-file or multi-feature."""
    # Already-decomposed sub-steps should only split further on real blockers, never proactively.
    if int(step.get("depth") or 0) >= 1:
        return False
    instr = " ".join(str(step.get("instruction") or "").split())
    if not instr or not _COMPOUND_IMPLEMENT_RE.search(instr):
        return False
    # Never proactively decompose pure shell/unittest verification steps.
    low = instr.lower()
    if low.startswith(("run ", "execute ", "mkdir ")) or "unittest discover" in low:
        return False

    # Exclude files merely imported/loaded by a single target file (e.g. "Write js/main.js importing ./water.js").
    scrubbed = re.sub(
        r"\b(?:import(?:ing|s)?|from|load(?:ing|s)?|us(?:e|ing)|via|call(?:ing|s)?)\s+[`'\"]?(?:~?/|(?:\./)?)?(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:py|js|jsx|ts|tsx|mjs|cjs|rs|go|html|css)[`'\"]?",
        "",
        instr,
        flags=re.IGNORECASE,
    )
    # If the step explicitly starts with authoring one named file and has no second file creation verb, keep it whole.
    single_head = re.match(
        r"^(?:write|create|edit|update|overwrite|append)\s+[`'\"]?(?:~?/|(?:\./)?)?(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:py|js|jsx|ts|tsx|mjs|cjs|rs|go|html|css)\b",
        low,
    )
    non_trivial = extract_non_trivial_targets(scrubbed)
    if len(non_trivial) >= 2 and not (single_head and not re.search(r"\b(?:and|&)\s+(?:write|create|add)\b", low)):
        return True
    if "part 1" in low and bool(non_trivial):
        return True
    return len(instr) >= 340 and bool(non_trivial)


def extract_goal_workspace_dir(goal: str, current_cwd: str | None = None) -> str | None:
    """If current_cwd is default BASE_DIR and goal names an external existing dir, return it."""
    cur_raw = (current_cwd or "").strip()
    if cur_raw:
        try:
            if Path(os.path.expanduser(cur_raw)).resolve() != BASE_DIR.resolve():
                return None
        except OSError:
            return None

    base_resolved = BASE_DIR.resolve()
    for m in re.finditer(r"(?:^|[\s`'\"(])((?:/|~/)[^\s`'\"(),;:]+)", goal or ""):
        cand = Path(os.path.expanduser(m.group(1)))
        if not cand.is_dir():
            continue
        try:
            res = cand.resolve()
        except OSError:
            continue
        if len(res.parts) < 3:
            continue
        if res == base_resolved or res.is_relative_to(base_resolved):
            continue
        return str(res)
    return None


def _ensure_step_uid(step: dict[str, Any], seed: int = 0) -> str:
    uid = str(step.get("uid") or "").strip()
    if not uid:
        uid = f"u{seed}_{abs(hash(str(step.get('instruction') or ''))) % 10000}"
        step["uid"] = uid
    return uid


def rollup_completed_parents(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Mark any 'expanded' parent step done once all of its direct child steps are done."""
    steps = plan.get("steps") or []
    completed: list[dict[str, Any]] = []
    changed = True
    while changed:
        changed = False
        for idx, st in enumerate(steps):
            if st.get("status") != "expanded":
                continue
            p_uid = _ensure_step_uid(st, idx + 1)
            children = [c for c in steps if c.get("parent_uid") == p_uid]
            if not children:
                continue
            if all(c.get("status") == "done" for c in children):
                child_sums = [str(c.get("summary") or c.get("instruction") or "")[:90] for c in children]
                st["status"] = "done"
                st["last_error"] = ""
                st["summary"] = "Rolled up subtasks: " + "; ".join(child_sums)[:320]
                completed.append(st)
                changed = True
    return completed


def expand_step_children(
    plan: dict[str, Any],
    parent_step: dict[str, Any],
    child_instructions: Sequence[str],
    *,
    reason: str = "decomposed",
) -> dict[str, Any]:
    """Expand parent_step recursively into 2-4 child sub-steps executed before resuming siblings."""
    steps = list(plan.get("steps") or [])
    cleaned = [" ".join((instr or "").strip().split()) for instr in child_instructions if (instr or "").strip()]
    if not cleaned:
        return plan

    target_idx = next((idx for idx, s in enumerate(steps) if s is parent_step), None)
    if target_idx is None:
        target_id = parent_step.get("id")
        target_idx = next((idx for idx, s in enumerate(steps) if s.get("id") == target_id), len(steps) - 1)
    if target_idx < 0:
        return plan

    parent_uid = _ensure_step_uid(parent_step, target_idx + 1)
    parent_depth = max(0, int(parent_step.get("depth") or 0))
    parent_step["status"] = "expanded"
    parent_step["last_error"] = ""

    child_steps = [
        {
            "id": 0,
            "uid": f"{parent_uid}_{i + 1}",
            "parent_uid": parent_uid,
            "depth": parent_depth + 1,
            "instruction": text,
            "status": "pending",
            "attempts": 0,
            "last_error": "",
            "summary": "",
        }
        for i, text in enumerate(cleaned[:4])
    ]
    merged = [*steps[: target_idx + 1], *child_steps, *steps[target_idx + 1 :]]
    for new_id, st in enumerate(merged, start=1):
        st["id"] = new_id

    parent_id = parent_step.get("id", "?")
    scratch = list(plan.get("scratchpad") or [])
    scratch.append(
        f"Recursive {reason} of Step {parent_id} (depth {parent_depth}->{parent_depth + 1}) "
        f"into {len(child_steps)} sub-steps"
    )
    plan["steps"] = merged
    plan["scratchpad"] = scratch[-12:]
    if reason == "replan":
        plan["replan_count"] = int(plan.get("replan_count") or 0) + 1
    plan["status"] = "active"
    plan["current_step"] = child_steps[0]["id"]
    return plan


def split_blocked_step(
    plan: dict[str, Any],
    blocked_step: dict[str, Any],
    new_instructions: Sequence[str],
) -> dict[str, Any]:
    """Replace blocked_step in-place with 2-4 smaller steps while keeping pending tail intact."""
    steps = list(plan.get("steps") or [])
    cleaned = [" ".join((instr or "").strip().split()) for instr in new_instructions if (instr or "").strip()]
    if not cleaned:
        return plan

    target_idx = next((idx for idx, s in enumerate(steps) if s is blocked_step), None)
    if target_idx is None:
        target_id = blocked_step.get("id")
        target_idx = next((idx for idx, s in enumerate(steps) if s.get("id") == target_id), len(steps) - 1)
    if target_idx < 0:
        return plan

    parent_uid = blocked_step.get("parent_uid")
    child_depth = max(0, int(blocked_step.get("depth") or 0)) + 1
    base_uid = _ensure_step_uid(blocked_step, target_idx + 1)
    replacement_steps = [
        {
            "id": 0,
            "uid": f"{base_uid}_r{i + 1}",
            "depth": child_depth,
            **({"parent_uid": parent_uid} if parent_uid else {}),
            "instruction": text,
            "status": "pending",
            "attempts": 0,
            "last_error": "",
            "summary": "",
        }
        for i, text in enumerate(cleaned[:4])
    ]
    merged = [*steps[:target_idx], *replacement_steps, *steps[target_idx + 1 :]]
    for new_id, st in enumerate(merged, start=1):
        st["id"] = new_id

    blocked_id = blocked_step.get("id", "?")
    blocked_err = " ".join(str(blocked_step.get("last_error") or "blocked").split())[:120]
    scratch = list(plan.get("scratchpad") or [])
    scratch.append(f"Split blocked Step {blocked_id} into {len(replacement_steps)} sub-steps ({blocked_err})")

    plan["steps"] = merged
    plan["scratchpad"] = scratch[-12:]
    plan["replan_count"] = int(plan.get("replan_count") or 0) + 1
    plan["status"] = "active"
    plan["current_step"] = merged[target_idx]["id"]
    return plan
