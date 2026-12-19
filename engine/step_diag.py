"""Step prompts, tool syntax diagnostics, read-only checks, and traceback auto-context."""

from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path
import re
import shutil
import subprocess

from core.config import load_runtime_config
from engine.fs_ops import resolve_cwd_path

TOOL_SYNTAX_HELP = (
    "Tools:\n"
    "[tool] run <shell command>\n"
    "[tool] read <path> [start] [end]\n"
    "[tool] read_sym <path> <Symbol[.method]>\n"
    "[tool] refs <Symbol[.method]> [path]\n"
    "[tool] ls [path]\n"
    "[tool] grep <pattern> [path]\n"
    "[tool] diag [path]\n"
    "[tool] scout <query>\n"
    "[tool] swarm status|race|waves <task>\n"
    "[tool] cd <path>\n"
    "[write] <path>\n<content>\nEND\n"
    "[append] <path>\n<content>\nEND\n"
    "[edit] <path>\n[find]\n<old>\n[replace]\n<new>\nEND  (multiple [find]/[replace] hunks allowed)\n"
    "Emit one valid tool block per action; never wrap single-line [tool] calls in END, XML, or code fences. "
    "Use native function calls directly when available."
)

DEFAULT_EXECUTOR_SYSTEM = (
    "You are a concise local execution agent. Focus strictly on the current step, "
    "use exact tool syntax, verify edits cleanly, and respect wrap-up directives.\n"
    "Completion rule: as soon as all files and checks for the current step succeed, immediately reply "
    "with a short plain-text completion summary (NO tool tags) to finish the step — "
    "never repeat a file write or command that just succeeded. "
    "Verify only files and symbols created in the current or completed steps (never import modules from future steps), "
    "if Module Symbols already shows the step's target function/class present and working on disk, verify it cleanly and summarize completion without appending duplicates, "
    "always emit ONE `[write]`/`[edit]`/`[append]` block per reply closed cleanly with `END` on its own line (raw target path only, never `path=...`; never split mid-body after `def ...:` or chain multiple unclosed file blocks), "
    "to animate a static `.glb` call `[tool] anim_glb <path.glb> | bob|spin|hover|sway|recoil` directly instead of hand-writing glTF binary buffers in Python, "
    "check imports before any `pip install`, run smoke checks inline (`python3 - <<'PY'`) instead of leaving throwaway `smoke_*.py` files inside the repository, "
    "once edits + verification checks succeed, STOP calling `ls`/`read` and immediately reply with a concise plain-text summary, "
    "and prefer [tool] read_sym <path> <Class.method> / [tool] refs <Symbol> (or [tool] read <path> <start> <end> using @L line spans) + [edit] "
    "over reading or rewriting a whole file.\n\n"
    f"{TOOL_SYNTAX_HELP}"
)

_READ_ONLY_SHELL_INSPECT_RE = re.compile(
    r"^(?:cd\s+\S+\s*&&\s*)?(?:cat|ls|sed|head|tail|awk|grep|rg|wc|find|stat|pwd)\b",
    re.IGNORECASE,
)
_PY_TB_LINE_RE = re.compile(r'File "([^"\n]+)", line (\d+)')
_FILE_COLON_LINE_RE = re.compile(
    r'(?:^|[\s(>])([A-Za-z0-9_./-]+\.(?:py|js|jsx|ts|tsx|mjs|cjs|rs|go|sh))(?::(\d+)(?::\d*)?|\((\d+),\d+\))(?=\s|:|$)'
)


def get_executor_system_prompt() -> str:
    """Return executor system prompt with optional user persona suffix."""
    cfg = load_runtime_config()
    if cfg.persona_extra:
        return f"{DEFAULT_EXECUTOR_SYSTEM}\n\nCustom instructions: {cfg.persona_extra}"
    return DEFAULT_EXECUTOR_SYSTEM


def _has_truncated_block(reply: str) -> bool:
    """Return True when a reply contains an unclosed XML or bracket file/run block."""
    low = (reply or "").lower()
    if low.rfind("<tool_call") > low.rfind("</tool_call>"):
        return True
    if low.rfind("<function=") > low.rfind("</function>"):
        return True
    in_blk = False
    for line in (reply or "").splitlines():
        s = line.strip()
        if s == "[run]" or s.startswith(("[write] ", "[append] ", "[edit] ", "[run] ")):
            in_blk = True
        elif s == "END":
            in_blk = False
    return in_blk


def _diagnose_unparsed_reply(reply: str) -> str:
    """Return actionable diagnostic text when model output looks like malformed tool syntax."""
    raw = (reply or "").strip()
    low = raw.lower()
    if "<function=edit" in low or "[edit]" in low or '<invoke name="edit"' in low:
        if "replace" not in low and "[replace]" not in low and "<parameter=new" not in low:
            return "tool call was not parsed (edit missing [replace] / <parameter=replace> before END)"
        if "find" not in low and "[find]" not in low and "<parameter=old" not in low:
            return "tool call was not parsed (edit missing [find] / <parameter=find>)"
    if ("<function=write" in low or "[write]" in low) and "content" not in low and "\n" not in raw:
        return "tool call was not parsed (write missing body lines + END)"
    if "`[" in raw:
        return "tool call wrapped in backticks was ignored; emit [tool] / [write] / [edit] cleanly on its own line without backticks"
    snippet = " ".join(raw.split())[:120]
    return (
        f"tool call could not be parsed ({snippet}); emit exact [tool] <verb> <arg> or [write]/[edit] ... END syntax"
    )


def _is_read_only_reply(reply: str) -> bool:
    """Return True when reply executes only read/read_sym/ls/grep/shell-inspect actions without writes or checks."""
    saw_read = False
    for ln in (reply or "").splitlines():
        s = ln.strip().lower()
        if not s:
            continue
        if (
            s.startswith(("[write] ", "[append] ", "[edit] ", "[run]"))
            or any(
                tag in s
                for tag in ("<function=write", "<function=append", "<function=edit", "<function=run", "<function=exec")
            )
        ):
            return False
        if s.startswith("[tool] run "):
            cmd = s[11:].strip()
            clean_cmd = re.sub(r"\b[12]?>(?:/dev/null|&\d)|>=", " ", cmd)
            if (
                ">" in clean_cmd
                or "py_compile" in cmd
                or "unittest" in cmd
                or "pytest" in cmd
                or "python" in cmd
                or not _READ_ONLY_SHELL_INSPECT_RE.match(cmd)
            ):
                return False
            saw_read = True
            continue
        if (
            s.startswith(("[tool] read", "[tool] refs", "[tool] ls", "[tool] grep", "[tool] diag", "[tool] scout", "[tool] swarm status"))
            or "<function=read" in s
            or "<function=read_sym" in s
            or "<function=refs" in s
            or "<function=ls" in s
            or "<function=grep" in s
            or "<function=diag" in s
            or "<function=scout" in s
        ):
            saw_read = True
    return saw_read


_TEST_FAIL_MARKER_RE = re.compile(
    r"(?:^FAILED\s*\(|^(?:FAIL|ERROR):\s|^---\s+FAIL:\s|^test\s+\S+\s+\.\.\.\s+FAILED\b|\bAssertionError\b|\b\d+\s+failed\b)",
    re.MULTILINE,
)
_UNITTEST_PASS_RE = re.compile(r"\bRan\s+\d+\s+tests?\b[^\n]*\n+\s*OK\b")
_PYTEST_PASS_RE = re.compile(r"\b\d+\s+passed\b")


def output_shows_test_failure(out: str) -> bool:
    """Return True when failed tool output actually reflects failing tests (not just a chained trailing smoke script)."""
    txt = out or ""
    if _TEST_FAIL_MARKER_RE.search(txt):
        return True
    low = txt.lower()
    if _UNITTEST_PASS_RE.search(txt):
        return False
    if _PYTEST_PASS_RE.search(txt) and "failed" not in low and "error" not in low:
        return False
    return True


def extract_traceback_snippets(
    output: str,
    cwd: str | None = None,
    *,
    radius: int = 3,
    max_hits: int = 2,
    max_total_chars: int = 900,
) -> str:
    """Inline workspace source lines around traceback or compiler file:line failures."""
    text = output or ""
    if not text or "[Traceback context:" in text:
        return ""
    clean_cwd = str(cwd or "").strip()
    if not clean_cwd:
        return ""
    root = Path(os.path.expanduser(clean_cwd))
    if not root.is_dir():
        return ""
    try:
        root_res = root.resolve()
    except OSError:
        return ""

    raw_hits: list[tuple[str, int]] = []
    for pat in (_PY_TB_LINE_RE, _FILE_COLON_LINE_RE):
        for m in pat.finditer(text):
            raw_p = m.group(1).strip()
            raw_ln = m.group(2) if m.group(2) is not None else (m.group(3) if len(m.groups()) >= 3 else None)
            if not raw_ln:
                continue
            try:
                line_no = int(raw_ln)
            except ValueError:
                continue
            if line_no >= 1:
                raw_hits.append((raw_p, line_no))

    if not raw_hits:
        return ""

    # Deduplicate (resolved_path, line_no); prioritize deepest frames/last entries first for Python tracebacks,
    # keeping workspace files only so stdlib internals never consume context budget.
    blocks: list[str] = []
    seen: set[tuple[Path, int]] = set()
    used_chars = 0
    for raw_p, line_no in reversed(raw_hits):
        if raw_p.startswith("<"):
            continue
        cand = resolve_cwd_path(raw_p, clean_cwd)
        try:
            res = cand.resolve()
        except OSError:
            continue
        if not res.is_file() or not res.is_relative_to(root_res):
            continue
        key = (res, line_no)
        if key in seen:
            continue
        seen.add(key)
        try:
            lines = res.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        if not lines or line_no > len(lines):
            continue
        s_idx = max(1, line_no - max(1, radius))
        e_idx = min(len(lines), line_no + max(1, radius))
        rel = res.relative_to(root_res).as_posix()
        chunk_lines = [f"[Traceback context: {rel}:{line_no}]"]
        for idx in range(s_idx, e_idx + 1):
            marker = ">" if idx == line_no else " "
            chunk_lines.append(f"{marker} {idx}: {lines[idx - 1][:160]}")
        blk = "\n".join(chunk_lines)
        if used_chars + len(blk) > max_total_chars and blocks:
            break
        blocks.append(blk)
        used_chars += len(blk) + 2
        if len(blocks) >= max(1, max_hits):
            break

    return "\n".join(reversed(blocks))


def build_failure_hints(out: str, *, repeated_same: bool = False) -> list[str]:
    """Generate targeted next-action hints from tool failure output."""
    hints: list[str] = []
    if repeated_same:
        hints.append(
            "Hint: repeated identical failing action; switch approach or inspect target via [tool] read_sym or [tool] read first."
        )
    low_out = (out or "").lower()
    if "[find] not found" in low_out:
        hints.append(
            "Hint: re-read target lines with [tool] read_sym <path> <Symbol> or [tool] read <path> <start> <end> before [edit]."
        )
    elif "no such file or directory" in low_out:
        hints.append("Hint: check path exists with [tool] ls or [tool] grep before retrying.")
    elif "command not found" in low_out:
        hints.append("Hint: verify command/venv with which or python3 -m before retrying.")
    elif "modulenotfounderror" in low_out or "importerror" in low_out:
        hints.append("Hint: run with python3 -m unittest / check sys.path or missing package import cleanly.")
    elif "attributeerror" in low_out:
        hints.append("Hint: inspect the class/method signature with [tool] read_sym before fixing the call site.")
    return hints


def run_static_lint_checks(paths: Sequence[str | os.PathLike[str]], *, cwd: str | None = None) -> tuple[bool, str]:
    """Run fast, non-stylistic static checks (ruff E9/F63/F7/F82, tsc --noEmit, cargo check) when installed."""
    target_paths = [Path(str(p)) for p in paths if str(p).strip() and Path(str(p)).is_file()]
    if not target_paths:
        return True, ""

    py_files = [str(p) for p in target_paths if p.suffix.lower() == ".py"]
    if py_files:
        ruff = shutil.which("ruff")
        if ruff:
            try:
                proc = subprocess.run(
                    [ruff, "check", "--no-fix", "--output-format=concise", "--select=E9,F63,F7,F82", *py_files],
                    cwd=cwd or None,
                    capture_output=True,
                    text=True,
                    timeout=8,
                )
                if proc.returncode != 0:
                    err = (proc.stdout or proc.stderr or "ruff check failed").strip()
                    snip = extract_traceback_snippets(err, cwd=cwd)
                    msg = f"static check failed (ruff):\n{err[:600]}"
                    return False, f"{msg}\n{snip}".strip() if snip else msg
            except (OSError, subprocess.TimeoutExpired):
                pass

    root = Path(os.path.expanduser(cwd)).resolve() if cwd else None
    ts_files = [p for p in target_paths if p.suffix.lower() in (".ts", ".tsx")]
    if ts_files and root is not None and (root / "tsconfig.json").is_file():
        tsc = shutil.which("tsc")
        if tsc:
            try:
                proc = subprocess.run([tsc, "--noEmit"], cwd=str(root), capture_output=True, text=True, timeout=12)
                if proc.returncode != 0:
                    err = (proc.stdout or proc.stderr or "tsc failed").strip()
                    return False, f"static check failed (tsc):\n{err[:600]}"
            except (OSError, subprocess.TimeoutExpired):
                pass

    rs_files = [p for p in target_paths if p.suffix.lower() == ".rs"]
    if rs_files and root is not None and (root / "Cargo.toml").is_file():
        cargo = shutil.which("cargo")
        if cargo:
            try:
                proc = subprocess.run(
                    [cargo, "check", "--message-format=short"],
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if proc.returncode != 0:
                    err = (proc.stderr or proc.stdout or "cargo check failed").strip()
                    return False, f"static check failed (cargo):\n{err[:600]}"
            except (OSError, subprocess.TimeoutExpired):
                pass

    try:
        from engine.lsp_ops import diagnose_workspace_targets

        ok_diag, diag_msg = diagnose_workspace_targets(target_paths, cwd=cwd, use_lsp=True)
        if not ok_diag and diag_msg:
            return False, f"static check failed (semantic/LSP):\n{diag_msg[:800]}"
    except Exception:
        pass

    return True, ""


_STUB_PLACEHOLDER_RE = re.compile(
    r"(?:\braise\s+NotImplementedError\b|#\s*TODO:\s*(?:implement|finish|fix)\b|//\s*TODO:\s*(?:implement|finish|fix)\b)",
    re.IGNORECASE,
)


def audit_edited_files_critic(
    paths: Sequence[str | os.PathLike[str]],
    *,
    step_text: str = "",
) -> tuple[bool, str]:
    """Catch accidental NotImplementedError / stub placeholders left in edited non-abstract files."""
    if re.search(r"\b(?:stub|interface|protocol|abstract)\b", step_text or "", re.IGNORECASE):
        return True, ""
    for raw_p in paths:
        p = Path(str(raw_p))
        if not p.is_file() or p.suffix.lower() not in (".py", ".js", ".ts", ".tsx", ".rs", ".go"):
            continue
        if "test" in p.name.lower() or p.suffix.lower() == ".pyi":
            continue
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for idx, line in enumerate(lines, 1):
            if not _STUB_PLACEHOLDER_RE.search(line):
                continue
            prev_win = "\n".join(lines[max(0, idx - 5) : idx])
            if "@abstractmethod" in prev_win or "Protocol" in prev_win:
                continue
            return False, (
                f"diff critic blocked unfinished placeholder at {p.name}:{idx}: {line.strip()[:100]}"
            )
    return True, ""
