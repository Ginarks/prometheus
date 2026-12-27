"""Stateless State Card prompt assembly and diagnostic-preserving subturn compaction."""

from __future__ import annotations

from collections.abc import Sequence
from collections import OrderedDict
import ast
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from core.state import BASE_DIR, DATA_DIR
from engine.hooks import load_project_instructions
from engine.router import RouteDecision, estimate_tokens

DEFAULT_STATE_PATH = DATA_DIR / "state.md"
DEFAULT_STATE_CARD_TOKENS = 800
DEFAULT_RAW_OUTPUT_CHARS = 1400

_PATH_LINE_RE = re.compile(
    r"(?:"
    r"/(?:home|tmp|etc|usr|var|opt|srv|mnt|root)/[A-Za-z0-9_.\-/]+"
    r"|(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,8}"
    r"|\b[A-Za-z0-9_.-]+\.(?:py|json|md|txt|sh|toml|yaml|yml|ini|cfg|conf|log|db)\b"
    r")"
    r"(?::\d+(?:-\d+)?(?::\d+)?)?"
)

_EXIT_CODE_RE = re.compile(
    r"(?:\[\s*exit\s+(\d+)\s*\]|\bexit(?:\s+code|\s+status)?\s*[:=]?\s*(\d+)\b|\breturncode\s*=\s*(\d+)\b)",
    re.IGNORECASE,
)

_ERROR_LINE_RE = re.compile(
    r"(?:^\s*(?:error:|fatal:|exception:|traceback\b|fail:|failed\b|syntaxerror|importerror|modulenotfounderror|"
    r"attributeerror|typeerror|valueerror|nameerror|assertionerror|oserror|filenotfounderror|"
    r"sudo\s+failed|failed\s*\()|"
    r"\b(?:failed|failure|denied|timed\s*out|cannot\s+import|no\s+such\s+file)\b|"
    r"\[\s*exit\s+[1-9]\d*\s*\])",
    re.IGNORECASE,
)

_DIAG_HIGHLIGHT_RE = re.compile(
    r"(?:^\s*(?:traceback\b|file\s+\"[^\"]+\",\s*line\s+\d+|(?:fail|error|fatal):|ran\s+\d+\s+tests?|failed\b|assertionerror\b)|"
    r"\b(?:error:|exception:|traceback|syntaxerror|importerror|modulenotfounderror|assertionerror)\b|"
    r"\[\s*exit\s+[1-9]\d*\s*\])",
    re.IGNORECASE,
)

_SNAPSHOT_SKIP_DIRS = frozenset(
    {"__pycache__", ".git", ".venv", "venv", "node_modules", ".pytest_cache", ".mypy_cache", "dist", "build", "target"}
)
_JS_TS_EXTS = frozenset({".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"})
_JS_TS_SYM_RE = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?)?(?:(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)|class\s+([A-Za-z_$][\w$]*)|(?:interface|type)\s+([A-Za-z_$][\w$]*)|(?:const|let)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>)"
)
_RS_SYM_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn\s+([A-Za-z_]\w*)\s*\(([^)]*)\)|(?:struct|enum|trait)\s+([A-Za-z_]\w*))"
)
_GO_SYM_RE = re.compile(
    r"^\s*(?:func\s+(?:\([^)]+\)\s*)?([A-Za-z_]\w*)\s*\(([^)]*)\)|type\s+([A-Za-z_]\w*)\s+(?:struct|interface)\b)"
)
_SH_SYM_RE = re.compile(r"^\s*(?:function\s+([A-Za-z_]\w*)(?:\s*\(\))?|([A-Za-z_]\w*)\s*\(\)\s*\{)")
_SUPPORTED_SYMBOL_EXTS = frozenset({".py", ".rs", ".go", ".sh"}) | _JS_TS_EXTS


def _collapse_ws(text: str) -> str:
    return " ".join((text or "").strip().split())


def extract_paths_and_lines(text: str, limit: int = 8) -> list[str]:
    """Extract unique file paths (with optional :line ranges) from text."""
    seen: set[str] = set()
    results: list[str] = []
    for match in _PATH_LINE_RE.finditer(text or ""):
        candidate = match.group(0).rstrip(".,;:'\")")
        if candidate and candidate not in seen:
            seen.add(candidate)
            results.append(candidate)
            if len(results) >= limit:
                break
    return results


def extract_status_and_errors(
    text: str,
    max_error_lines: int = 3,
) -> tuple[str | None, list[str]]:
    """Extract exit status token and key error/failure lines from tool output."""
    raw = text or ""
    exit_status: str | None = None
    m_exit = _EXIT_CODE_RE.search(raw)
    if m_exit:
        code = next((g for g in m_exit.groups() if g is not None), None)
        if code is not None:
            exit_status = f"exit {code}"

    errors: list[str] = []
    seen: set[str] = set()
    for line in raw.splitlines():
        cleaned = _collapse_ws(line)
        if not cleaned:
            continue
        if _ERROR_LINE_RE.search(cleaned):
            clipped = cleaned[:140]
            if clipped not in seen:
                seen.add(clipped)
                errors.append(clipped)
                if len(errors) >= max_error_lines:
                    break

    if exit_status is None and errors:
        exit_status = "failed"
    return exit_status, errors


def summarize_outcome(text: str, max_part_chars: int = 90) -> str:
    """Return a brief 1-line outcome summary using first and last meaningful lines."""
    lines = [_collapse_ws(ln) for ln in (text or "").splitlines()]
    non_empty = [ln for ln in lines if ln]
    if not non_empty:
        return "(empty output)"
    first = non_empty[0][:max_part_chars]
    last = non_empty[-1][:max_part_chars]
    if len(non_empty) == 1 or first == last:
        return first
    return f"{first} ... {last}"


def compact_subturn_entry(raw_output: str, tool_label: str = "") -> str:
    """Collapse an older tool result while keeping exit status, errors, paths, and 1-line summary."""
    body = raw_output or ""
    if body.startswith("tool result:\n"):
        body = body[len("tool result:\n") :]

    # Avoid double-compacting already compacted entries.
    if body.lstrip().startswith("[compacted "):
        return body.strip()

    exit_status, error_lines = extract_status_and_errors(body)
    paths = extract_paths_and_lines(body)
    outcome = summarize_outcome(body)

    header = f"[compacted {tool_label + ' ' if tool_label else ''}{len(body)} chars"
    if exit_status:
        header += f" | {exit_status}"
    header += "]"

    parts = [f"{header} {outcome}"]
    if error_lines:
        parts.append("errors: " + " | ".join(error_lines))
    if paths:
        parts.append("paths: " + ", ".join(paths))
    return "\n".join(parts)


def compact_subturns(
    messages: Sequence[dict[str, Any]],
    keep_latest_results: int = 1,
) -> list[dict[str, Any]]:
    """Return a new message list with older tool results collapsed and diagnostics preserved."""
    out = [dict(m) for m in messages]
    result_indices = [
        idx
        for idx, m in enumerate(out)
        if m.get("role") in ("user", "tool")
        and isinstance(m.get("content"), str)
        and (m.get("role") == "tool" or m["content"].startswith("tool result:\n"))
    ]
    if keep_latest_results < 0:
        keep_latest_results = 0
    if len(result_indices) <= keep_latest_results:
        return out

    cutoff = len(result_indices) if keep_latest_results == 0 else len(result_indices) - keep_latest_results
    for idx in result_indices[:cutoff]:
        msg = out[idx]
        content = str(msg.get("content") or "")
        compacted = compact_subturn_entry(content)
        if msg.get("role") == "user":
            msg["content"] = f"tool result:\n{compacted}"
        else:
            msg["content"] = compacted
    return out


def _parse_markdown_sections(state_md: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current = ""
    for line in (state_md or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            current = stripped[3:].strip()
            sections.setdefault(current, [])
        elif current:
            if stripped:
                sections[current].append(line.rstrip())
    return sections


def extract_state_slice(
    state_md: str,
    query_text: str = "",
    max_chars: int = 700,
) -> str:
    """Extract the most relevant slice from state.md (prioritizing ## File & Symbol Map)."""
    if not state_md or max_chars <= 0:
        return ""

    sections = _parse_markdown_sections(state_md)
    map_lines: list[str] = []
    other_lines: list[str] = []

    for heading, lines in sections.items():
        low = heading.lower()
        if "file" in low and "symbol" in low:
            map_lines.extend(lines)
        elif "decision" in low:
            other_lines.extend(lines)

    candidate_lines = map_lines if map_lines else other_lines
    if not candidate_lines:
        candidate_lines = [ln.rstrip() for ln in state_md.splitlines() if ln.strip()]

    keywords = {
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9_.-]{3,}", query_text or "")
        if tok.lower() not in {"the", "and", "for", "with", "from", "that", "this", "step"}
    }

    if keywords:
        scored = sorted(
            enumerate(candidate_lines),
            key=lambda item: (-sum(1 for kw in keywords if kw in item[1].lower()), item[0]),
        )
        ordered = [ln for _, ln in scored]
    else:
        ordered = candidate_lines

    selected: list[str] = []
    used = 0
    for ln in ordered:
        trimmed = ln if len(ln) <= max_chars else ln[: max_chars - 3] + "..."
        cost = len(trimmed) + (1 if selected else 0)
        if used + cost > max_chars:
            if not selected:
                selected.append(trimmed[:max_chars])
            break
        selected.append(trimmed)
        used += cost

    return "\n".join(selected)


def _bound_raw_output(raw_output: str, max_chars: int) -> str:
    body = (raw_output or "").strip()
    if not body or max_chars <= 0:
        return ""
    if len(body) <= max_chars:
        return body

    # Extract high-signal diagnostics from the middle so tracebacks/assertions aren't lost.
    head_len = max(60, int(max_chars * 0.25))
    tail_len = max(80, int(max_chars * 0.30))
    head_text = body[:head_len]
    tail_text = body[-tail_len:]

    diag_budget = max(0, max_chars - head_len - tail_len - 45)
    diag_lines: list[str] = []
    if diag_budget >= 60:
        seen_diag: set[str] = set()
        candidates: list[tuple[int, int, str]] = []
        for idx, line in enumerate(body[head_len : max(head_len, len(body) - tail_len)].splitlines()):
            cleaned = _collapse_ws(line)
            if not cleaned or not _DIAG_HIGHLIGHT_RE.search(cleaned):
                continue
            clipped = cleaned[:140]
            if clipped in seen_diag or clipped in head_text or clipped in tail_text:
                continue
            seen_diag.add(clipped)
            low = cleaned.lower()
            # Rank actual errors/assertions above File:line and generic Traceback header.
            if low.startswith("traceback"):
                rank = 2
            elif low.startswith("file "):
                rank = 1
            else:
                rank = 0
            candidates.append((rank, idx, clipped))

        chosen: list[tuple[int, str]] = []
        used_diag = 0
        for _rank, idx, clipped in sorted(candidates, key=lambda x: (x[0], x[1])):
            cost = len(clipped) + (1 if chosen else 0)
            if used_diag + cost > diag_budget:
                continue
            chosen.append((idx, clipped))
            used_diag += cost
        diag_lines = [clipped for _, clipped in sorted(chosen, key=lambda x: x[0])]

    if diag_lines:
        diag_block = "\n".join(diag_lines)
        return f"{head_text}\n...[key diagnostics]...\n{diag_block}\n...[tail]...\n{tail_text}"

    # Fallback: preserve leading context and trailing summary/error lines.
    head_len = max(80, int(max_chars * 0.45))
    tail_len = max(80, max_chars - head_len - 40)
    omitted = len(body) - head_len - tail_len
    if omitted <= 0:
        return body[:max_chars]
    return f"{body[:head_len]}\n...[truncated {omitted} chars]...\n{body[-tail_len:]}"


def build_workspace_snapshot(cwd: str, max_chars: int = 360) -> str:
    """Return a compact workspace overview (including 1-level subdir files) to guide step actions."""
    raw = (cwd or "").strip()
    if not raw or max_chars <= 40:
        return ""
    root = Path(os.path.expanduser(raw))
    if not root.is_dir():
        return ""
    try:
        entries = sorted(os.scandir(root), key=lambda e: (not e.is_dir(follow_symlinks=False), e.name.lower()))
    except OSError:
        return ""

    dirs: list[str] = []
    files: list[str] = []
    nested: list[str] = []
    for entry in entries:
        name = entry.name
        if name.startswith(".") and name not in (".env", ".gitignore"):
            continue
        if name in _SNAPSHOT_SKIP_DIRS:
            continue
        try:
            is_dir = entry.is_dir(follow_symlinks=False)
        except OSError:
            continue
        if is_dir:
            if len(dirs) < 7:
                dirs.append(f"{name}/")
            if len(nested) < 10:
                try:
                    sub_entries = sorted(os.scandir(entry.path), key=lambda e: e.name.lower())
                    for sub in sub_entries:
                        if sub.name.startswith(".") or sub.name in _SNAPSHOT_SKIP_DIRS:
                            continue
                        try:
                            if sub.is_file(follow_symlinks=False):
                                sz = sub.stat(follow_symlinks=False).st_size
                                nested.append(f"{name}/{sub.name}({sz}B)")
                                if len(nested) >= 10:
                                    break
                        except OSError:
                            continue
                except OSError:
                    pass
        else:
            if len(files) < 8:
                try:
                    sz = entry.stat(follow_symlinks=False).st_size
                    files.append(f"{name}({sz}B)")
                except OSError:
                    files.append(name)

    if not dirs and not files and not nested:
        return ""
    parts: list[str] = []
    if dirs:
        parts.append("dirs=" + ", ".join(dirs))
    if nested:
        parts.append("existing=" + ", ".join(nested))
    if files:
        parts.append("files=" + ", ".join(files))
    if (root / "tests").is_dir():
        parts.append("tests=tests/")
    summary = " | ".join(parts)
    if len(summary) > max_chars:
        return summary[: max_chars - 3] + "..."
    return summary


def _format_return_ann(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    if node.returns is None:
        return ""
    try:
        ret = " ".join(ast.unparse(node.returns).split())
        if len(ret) > 28:
            ret = ret[:25] + "..."
        return f"->{ret}" if ret else ""
    except Exception:
        return ""


def _line_span(node: ast.AST) -> str:
    ln = getattr(node, "lineno", None)
    if not ln:
        return ""
    end_ln = getattr(node, "end_lineno", None)
    return f"@L{ln}-{end_ln}" if end_ln and end_ln > ln else f"@L{ln}"


def _summarize_class_symbol(node: ast.ClassDef) -> str:
    """Summarize a public class with annotated fields and typed public methods."""
    fields: list[str] = []
    methods: list[str] = []
    for item in node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            fname = item.target.id
            if not fname.startswith("_") and fname not in fields:
                fields.append(fname)
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_"):
            args = [a.arg for a in item.args.args if a.arg not in ("self", "cls")]
            ret = _format_return_ann(item)
            ln_tag = f"@{item.lineno}" if getattr(item, "lineno", None) else ""
            if args or ret:
                sig = ", ".join(args[:4]) + (", ..." if len(args) > 4 else "")
                label = f"{item.name}({sig}){ret}{ln_tag}"
            else:
                label = f"{item.name}{ln_tag}"
            if label not in methods:
                methods.append(label)
    span = _line_span(node)
    parts: list[str] = []
    if fields:
        f_txt = ", ".join(fields[:8]) + (", ..." if len(fields) > 8 else "")
        parts.append(f_txt)
    if methods:
        m_txt = ", ".join(methods[:12]) + (", ..." if len(methods) > 12 else "")
        parts.append("methods: " + m_txt)
    if not parts:
        return f"class {node.name}{span}"
    return f"class {node.name}{span}(" + " | ".join(parts) + ")"


def _git_changed_files(cwd: str | Path, limit: int = 12) -> list[str]:
    """Return modified/untracked relative paths inside a git repo, or [] if unavailable."""
    raw = str(cwd or "").strip()
    if not raw:
        return []
    root = Path(os.path.expanduser(raw))
    if not root.is_dir():
        return []
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "status", "--short"],
            capture_output=True,
            text=True,
            timeout=0.5,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout:
        return []
    changed: list[str] = []
    seen: set[str] = set()
    for line in proc.stdout.splitlines():
        if len(line) < 4:
            continue
        status = line[:2]
        if "D" in status:
            continue
        rel = line[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip()
        if rel and rel not in seen:
            seen.add(rel)
            changed.append(rel)
            if len(changed) >= limit:
                break
    return changed


def _git_diff_stat(cwd: str | Path, max_lines: int = 6) -> str:
    """Return a compact git diff --stat summary when inside a dirty git repo."""
    raw = str(cwd or "").strip()
    if not raw:
        return ""
    root = Path(os.path.expanduser(raw))
    if not root.is_dir():
        return ""
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "diff", "--stat=56,36", "--no-color"],
            capture_output=True,
            text=True,
            timeout=0.5,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0 or not proc.stdout.strip():
        return ""
    lines = [ln.rstrip() for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) > max_lines:
        lines = [*lines[: max_lines - 1], lines[-1]]
    return "\n".join(lines)[:480]


def _extract_python_symbols_and_imports(fpath: Path) -> tuple[list[str], set[str]]:
    """Return (public_symbol_signatures, imported_module_and_symbol_stems) for a Python file."""
    try:
        src = fpath.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src, filename=str(fpath))
    except Exception:
        return [], set()
    syms: list[str] = []
    imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            syms.append(_summarize_class_symbol(node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            args = [a.arg for a in node.args.args if a.arg != "self"][:4]
            sig = ", ".join(args) + (", ..." if len(node.args.args) > 4 else "")
            ret = _format_return_ann(node)
            syms.append(f"{node.name}({sig}){ret}{_line_span(node)}")
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id.isupper() and not tgt.id.startswith("_"):
                    ln_tag = f"@L{node.lineno}" if getattr(node, "lineno", None) else ""
                    syms.append(f"{tgt.id}{ln_tag}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                for part in (alias.name or "").split("."):
                    if part:
                        imports.add(part.lower())
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                for part in node.module.split("."):
                    if part:
                        imports.add(part.lower())
            for alias in node.names:
                if alias.name and alias.name != "*":
                    imports.add(alias.name.lower())
    return syms, imports


def _extract_python_symbols(fpath: Path) -> list[str]:
    syms, _ = _extract_python_symbols_and_imports(fpath)
    return syms


def _extract_regex_imports(lines: list[str], ext: str) -> set[str]:
    """Extract imported module/package stems for JS/TS, Rust, and Go files."""
    imports: set[str] = set()
    if ext in _JS_TS_EXTS:
        pat = re.compile(r"""(?:from\s+|require\s*\(\s*|import\s+)['"]([^'"]+)['"]""")
        for line in lines[:200]:
            for m in pat.finditer(line):
                spec = m.group(1).strip().rstrip("/")
                tail = Path(spec).stem.lower()
                if tail and tail not in ("index", "node_modules"):
                    imports.add(tail)
    elif ext == ".rs":
        use_re = re.compile(r"^\s*(?:pub\s+)?(?:use|mod)\s+([A-Za-z0-9_:]+)")
        for line in lines[:200]:
            m = use_re.match(line)
            if not m:
                continue
            for part in m.group(1).split("::"):
                clean = part.strip().lower()
                if clean and clean not in ("crate", "super", "self", "std", "core", "alloc"):
                    imports.add(clean)
    elif ext == ".go":
        in_block = False
        str_re = re.compile(r'"([^"]+)"')
        for line in lines[:200]:
            s = line.strip()
            if s.startswith("import ("):
                in_block = True
                continue
            if in_block and s.startswith(")"):
                in_block = False
                continue
            if in_block or s.startswith("import "):
                for m in str_re.finditer(s):
                    tail = m.group(1).strip().rsplit("/", 1)[-1].lower()
                    if tail:
                        imports.add(tail)
    return imports


def _extract_regex_symbols_and_imports(
    fpath: Path,
    pattern: re.Pattern[str],
    ext: str,
) -> tuple[list[str], set[str]]:
    try:
        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return [], set()
    syms: list[str] = []
    seen: set[str] = set()
    for line_no, line in enumerate(lines[:500], 1):
        m = pattern.match(line)
        if not m:
            continue
        groups = [g for g in m.groups() if g is not None]
        if not groups:
            continue
        name = groups[0].strip()
        label = name
        if len(groups) >= 2 and "(" in line and not name.startswith(("class ", "type ")):
            arg_names = [a.strip().split(":")[0].split("=")[0].strip() for a in groups[1].split(",") if a.strip()]
            sig = ", ".join(arg_names[:3]) + (", ..." if len(arg_names) > 3 else "")
            label = f"{name}({sig})"
        label_with_ln = f"{label}@L{line_no}"
        if label_with_ln and label_with_ln not in seen:
            seen.add(label_with_ln)
            syms.append(label_with_ln)
            if len(syms) >= 18:
                break
    return syms, _extract_regex_imports(lines, ext)


def _extract_regex_symbols(fpath: Path, pattern: re.Pattern[str]) -> list[str]:
    syms, _ = _extract_regex_symbols_and_imports(fpath, pattern, fpath.suffix.lower())
    return syms


_SYMBOL_CACHE: OrderedDict[str, tuple[int, int, str, list[str], set[str]]] = OrderedDict()
_SYMBOL_CACHE_MAX = 512


def _cached_extract_symbols_and_imports(fpath: Path, ext: str) -> tuple[list[str], set[str]]:
    """Return cached `(symbols, imports)` when `(mtime_ns, size)` matches disk."""
    try:
        st = fpath.stat()
        key = str(fpath.resolve())
        sig = (st.st_mtime_ns, st.st_size, ext)
    except OSError:
        key, sig = "", None

    if key and key in _SYMBOL_CACHE:
        cached = _SYMBOL_CACHE[key]
        if cached[:3] == sig:
            _SYMBOL_CACHE.move_to_end(key)
            return cached[3], cached[4]

    if ext == ".py":
        syms, imports = _extract_python_symbols_and_imports(fpath)
    elif ext in _JS_TS_EXTS:
        syms, imports = _extract_regex_symbols_and_imports(fpath, _JS_TS_SYM_RE, ext)
    elif ext == ".rs":
        syms, imports = _extract_regex_symbols_and_imports(fpath, _RS_SYM_RE, ext)
    elif ext == ".go":
        syms, imports = _extract_regex_symbols_and_imports(fpath, _GO_SYM_RE, ext)
    elif ext == ".sh":
        syms, imports = _extract_regex_symbols(fpath, _SH_SYM_RE), set()
    else:
        syms, imports = [], set()

    if key and sig is not None:
        _SYMBOL_CACHE[key] = (sig[0], sig[1], sig[2], syms, imports)
        _SYMBOL_CACHE.move_to_end(key)
        while len(_SYMBOL_CACHE) > _SYMBOL_CACHE_MAX:
            _SYMBOL_CACHE.popitem(last=False)
    return syms, imports


def build_workspace_symbol_map(cwd: str | os.PathLike[str], max_chars: int = 750, query_text: str = "") -> str:
    """Summarize exported classes/functions of workspace source files, prioritizing query & git hits."""
    raw = str(cwd or "").strip()
    if not raw or max_chars <= 60:
        return ""
    root = Path(os.path.expanduser(raw))
    if not root.is_dir():
        return ""

    query_low = (query_text or "").lower()
    want_tests = any(tok in query_low for tok in ("test", "tests/", "pytest", "unittest"))
    query_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9_.-]{3,}", query_low)
        if tok not in {"the", "and", "for", "with", "from", "that", "this", "step", "file", "code"}
    }
    git_dirty = set(_git_changed_files(root, limit=24))

    candidates: list[tuple[int, int, str, Path]] = []
    try:
        root_depth = len(root.parts)
        for cur_root, dirs, files in os.walk(root):
            cur_path = Path(cur_root)
            depth = len(cur_path.parts) - root_depth
            dirs[:] = sorted(
                d
                for d in dirs
                if not d.startswith(".") and d not in _SNAPSHOT_SKIP_DIRS and (want_tests or d != "tests")
            )
            if depth >= 4:
                dirs[:] = []
            for fname in sorted(files):
                if fname.startswith("."):
                    continue
                fpath = cur_path / fname
                if fpath.suffix.lower() not in _SUPPORTED_SYMBOL_EXTS:
                    continue
                rel = fpath.relative_to(root).as_posix()
                rel_low = rel.lower()
                score = 0
                if fname.lower() in query_low or rel_low in query_low:
                    score += 100
                score += sum(25 for tok in query_tokens if tok in rel_low)
                if rel in git_dirty:
                    score += 40
                if not rel_low.startswith("tests/"):
                    score += 5
                candidates.append((-score, depth, rel, fpath))
    except OSError:
        return ""

    # Parse symbols & imports for top candidates so symbol-content matches & import dependents rank accurately.
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    parsed_entries: list[dict[str, Any]] = []
    for neg_base, depth, rel, pf in candidates[:48]:
        ext = pf.suffix.lower()
        syms, imports = _cached_extract_symbols_and_imports(pf, ext)
        if not syms:
            continue
        syms_low = " ".join(syms).lower()
        sym_hits = sum(35 for tok in query_tokens if tok in syms_low)
        base_score = (-neg_base) + sym_hits
        parsed_entries.append(
            {
                "score": base_score,
                "depth": depth,
                "rel": rel,
                "stem": pf.stem.lower(),
                "syms": syms,
                "imports": imports,
            }
        )

    anchor_stems = {
        e["stem"]
        for e in parsed_entries
        if e["score"] >= 30 and e["stem"] not in ("__init__", "main", "app", "utils", "helpers")
    }
    if anchor_stems:
        for e in parsed_entries:
            if e["stem"] not in anchor_stems and (e["imports"] & anchor_stems):
                e["score"] += 20

    parsed_entries.sort(key=lambda e: (-e["score"], e["depth"], e["rel"]))
    lines: list[str] = []
    used = 0
    for e in parsed_entries[:16]:
        syms = e["syms"]
        rel = e["rel"]
        priority_syms = [s for s in syms if s.startswith(("class ", "main(", "COMMANDS", "EXPORT_VERSION", "SCHEMA"))]
        other_syms = [s for s in syms if s not in priority_syms]
        ordered_syms = [*priority_syms, *other_syms]
        row = f"- {rel}: " + ", ".join(ordered_syms[:22])
        if len(row) > 720:
            row = row[:717] + "..."
        cost = len(row) + (1 if lines else 0)
        if used + cost > max_chars:
            break
        lines.append(row)
        used += cost
    return "\n".join(lines)


_REPO_MAP_MAX_FILES = 400
_REPO_MAP_PR_ITERATIONS = 20
_REPO_MAP_PR_DAMPING = 0.85


def _repo_map_candidate_files(
    root: Path, query_tokens: set[str], want_tests: bool
) -> list[Path]:
    """Collect source files under `root`, skipping vendored/hidden dirs and deep nesting."""
    found: list[Path] = []
    try:
        root_depth = len(root.parts)
        for cur_root, dirs, files in os.walk(root):
            cur_path = Path(cur_root)
            depth = len(cur_path.parts) - root_depth
            dirs[:] = sorted(
                d
                for d in dirs
                if not d.startswith(".")
                and d not in _SNAPSHOT_SKIP_DIRS
                and (want_tests or d != "tests")
            )
            if depth >= 5:
                dirs[:] = []
            for fname in sorted(files):
                if fname.startswith("."):
                    continue
                fpath = cur_path / fname
                if fpath.suffix.lower() not in _SUPPORTED_SYMBOL_EXTS:
                    continue
                found.append(fpath)
                if len(found) >= _REPO_MAP_MAX_FILES:
                    return found
    except OSError:
        return found
    return found


def build_repo_map(cwd: str | os.PathLike[str], max_tokens: int = 800, query_text: str = "") -> str:
    """Rank workspace files with PageRank over an import/doc reference graph, then emit a compact map."""
    raw = str(cwd or "").strip()
    if not raw or max_tokens <= 20:
        return ""
    root = Path(os.path.expanduser(raw))
    if not root.is_dir():
        return ""

    query_low = (query_text or "").lower()
    want_tests = any(tok in query_low for tok in ("test", "tests/", "pytest", "unittest"))
    query_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9_.-]{3,}", query_low)
        if tok not in {"the", "and", "for", "with", "from", "that", "this", "step", "file", "code"}
    }

    files = _repo_map_candidate_files(root, query_tokens, want_tests)
    if not files:
        return ""

    rels: list[str] = []
    stems: dict[str, str] = {}
    docs: list[list[str]] = []
    file_sigs: list[list[str]] = []
    for fpath in files:
        try:
            rel = fpath.relative_to(root).as_posix()
        except ValueError:
            continue
        syms, imports = _cached_extract_symbols_and_imports(fpath, fpath.suffix.lower())
        rels.append(rel)
        stems[fpath.stem.lower()] = rel
        file_sigs.append(list(syms[:4]))
        docs.append([*{fpath.stem.lower()}, *imports, *(s.split("(")[0].split()[-1].lower() for s in syms)])

    if not rels:
        return ""
    index = {rel: i for i, rel in enumerate(rels)}
    n = len(rels)

    # Directed edges: file -> files it imports / names that resolve to other files.
    edges: list[list[int]] = []
    for doc in docs:
        targets = {index[stems[t]] for t in doc if t in stems and stems[t] != rels[len(edges)]}
        edges.append(sorted(targets))

    git_dirty = set(_git_changed_files(root, limit=24))
    teleport = [1.0] * n
    for i, rel in enumerate(rels):
        bonus = 1.0
        rel_low = rel.lower()
        if rel in git_dirty:
            bonus += 1.5
        if query_tokens and any(tok in rel_low for tok in query_tokens):
            bonus += 2.0
        if not rel_low.startswith("tests/"):
            bonus += 0.3
        teleport[i] = bonus
    total = sum(teleport)
    teleport = [w / total for w in teleport]

    rank = list(teleport)
    for _ in range(_REPO_MAP_PR_ITERATIONS):
        nxt = [(1.0 - _REPO_MAP_PR_DAMPING) * t for t in teleport]
        dangling = 0.0
        for i, targets in enumerate(edges):
            if targets:
                share = _REPO_MAP_PR_DAMPING * rank[i] / len(targets)
                for j in targets:
                    nxt[j] += share
            else:
                dangling += rank[i]
        if dangling:
            spread = _REPO_MAP_PR_DAMPING * dangling
            for i in range(n):
                nxt[i] += spread * teleport[i]
        rank = nxt

    order = sorted(range(n), key=lambda i: (-rank[i], rels[i]))
    budget = max(200, max_tokens * 4)
    lines: list[str] = []
    used = 0
    for i in order[:40]:
        sigs = ", ".join(file_sigs[i][:3])
        row = f"- {rels[i]}: {sigs}" if sigs else f"- {rels[i]}"
        cost = len(row) + (1 if lines else 0)
        if used + cost > budget:
            row = f"- {rels[i]}"
            cost = len(row) + (1 if lines else 0)
            if used + cost > budget:
                break
        lines.append(row)
        used += cost
    return "\n".join(lines)


_TEST_FILE_NAME_RE = re.compile(r"^(?:test_.+|.+_test)\.py$", re.IGNORECASE)
_POLYGLOT_TEST_FILE_RE = re.compile(
    r"^(?:.+[._](?:test|spec)\.(?:js|jsx|ts|tsx|mjs|cjs)|.+_test\.go)$",
    re.IGNORECASE,
)


def _is_test_rel_path(rel: str, fname: str) -> bool:
    if _TEST_FILE_NAME_RE.match(fname) or _POLYGLOT_TEST_FILE_RE.match(fname):
        return True
    parts = Path(rel).parts
    return len(parts) >= 2 and parts[0] in ("tests", "test", "__tests__") and fname.endswith(".rs")


def discover_related_tests(
    edited_paths: Sequence[str],
    cwd: str | os.PathLike[str] | None = None,
    *,
    limit: int = 8,
) -> list[str]:
    """Return test file paths likely covering `edited_paths` across Python, JS/TS, Rust, and Go."""
    raw_cwd = str(cwd or "").strip()
    if not raw_cwd or not edited_paths:
        return []
    root = Path(os.path.expanduser(raw_cwd))
    if not root.is_dir():
        return []

    direct_tests: set[str] = set()
    edited_stems: set[str] = set()
    edited_dirs: set[str] = set()
    source_exts = {".py", ".rs", ".go"} | _JS_TS_EXTS
    for raw_p in edited_paths:
        clean_p = (raw_p or "").strip()
        if not clean_p or Path(clean_p).suffix.lower() not in source_exts:
            continue
        p_obj = Path(os.path.expanduser(clean_p))
        try:
            rel = p_obj.resolve().relative_to(root.resolve()).as_posix() if p_obj.is_absolute() else p_obj.as_posix().lstrip("./")
        except ValueError:
            rel = p_obj.as_posix()
        fname = Path(rel).name
        if _is_test_rel_path(rel, fname):
            direct_tests.add(rel)
        else:
            stem = Path(rel).stem.lower()
            if len(stem) >= 2 and stem not in ("__init__", "index", "mod", "lib"):
                edited_stems.add(stem)
            parent = Path(rel).parent.as_posix()
            if parent and parent != ".":
                edited_dirs.add(parent.lower())
            for part in Path(rel).parts[:-1]:
                if len(part) >= 3 and part not in ("src", "lib", "pkg", "app"):
                    edited_stems.add(part.lower())

    matched: list[tuple[int, str]] = []
    seen: set[str] = set()
    try:
        root_depth = len(root.parts)
        for cur_root, dirs, files in os.walk(root):
            cur_path = Path(cur_root)
            depth = len(cur_path.parts) - root_depth
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in _SNAPSHOT_SKIP_DIRS)
            if depth >= 4:
                dirs[:] = []
            for fname in sorted(files):
                fpath = cur_path / fname
                rel = fpath.relative_to(root).as_posix()
                if not _is_test_rel_path(rel, fname):
                    continue
                if rel in seen:
                    continue
                if rel in direct_tests:
                    seen.add(rel)
                    matched.append((100, rel))
                    continue
                if not edited_stems and not edited_dirs:
                    continue
                score = 0
                fname_low = fname.lower()
                ext = fpath.suffix.lower()
                for stem in edited_stems:
                    if len(stem) >= 3 and (
                        f"test_{stem}" in fname_low
                        or f"{stem}_test" in fname_low
                        or f"{stem}.test" in fname_low
                        or f"{stem}.spec" in fname_low
                    ):
                        score += 60
                if ext == ".go" and fpath.parent != root:
                    tparent = fpath.parent.relative_to(root).as_posix().lower()
                    if tparent in edited_dirs:
                        score += 45
                if ext == ".py":
                    _, imports = _extract_python_symbols_and_imports(fpath)
                else:
                    try:
                        tlines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
                    except OSError:
                        tlines = []
                    imports = _extract_regex_imports(tlines, ext)
                if imports & edited_stems:
                    score += 40
                if score > 0:
                    seen.add(rel)
                    matched.append((score, rel))
    except OSError:
        return sorted(direct_tests)[:limit]

    matched.sort(key=lambda item: (-item[0], item[1]))
    return [rel for _, rel in matched[:limit]]


def _is_within_dir(target: str, parent: Path) -> bool:
    try:
        return Path(os.path.expanduser(target)).resolve().is_relative_to(parent.resolve())
    except OSError:
        return False


def _read_optional_state(state_path: str | os.PathLike[str]) -> str:
    path = Path(state_path).expanduser()
    if not path.is_file():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def build_state_card(
    plan: dict[str, Any],
    step: dict[str, Any] | None = None,
    *,
    state_md: str | None = None,
    state_path: str | os.PathLike[str] = DEFAULT_STATE_PATH,
    scratchpad: Sequence[str] | None = None,
    latest_tool_output: str = "",
    decision: RouteDecision | None = None,
    wrap_up: bool | None = None,
    prior_summaries: Sequence[str] | None = None,
    cwd: str | None = None,
    target_tokens: int = DEFAULT_STATE_CARD_TOKENS,
    max_tool_output_chars: int = DEFAULT_RAW_OUTPUT_CHARS,
    recalled_memories: str | None = None,
    recalled_trajectories: str | None = None,
    memory_db_path: str | os.PathLike[str] | None = None,
    traces_db_path: str | os.PathLike[str] | None = None,
    include_memory: bool = False,
    include_instructions: bool = True,
) -> str:
    """Assemble a compact (~800 token target) State Card for the active step."""
    char_budget = max(600, int(target_tokens) * 3)
    goal = _collapse_ws(str(plan.get("goal") or "(unspecified)"))
    clean_cwd = _collapse_ws(str(cwd if cwd is not None else (plan.get("cwd") or "")))

    if step is None:
        cur_id = int(plan.get("current_step") or 0)
        for st in plan.get("steps") or []:
            if st.get("id") == cur_id or st.get("status") in ("in_progress", "pending"):
                step = st
                break

    if step is not None:
        step_id = step.get("id", "?")
        attempts = int(step.get("attempts") or 0)
        instr = _collapse_ws(str(step.get("instruction") or ""))
        step_header = f"Current Step: #{step_id} (attempt {attempts}): {instr}"
        step_err = _collapse_ws(str(step.get("last_error") or ""))
        query_text = f"{goal} {instr}"
    else:
        step_header = "Current Step: (none pending)"
        step_err = ""
        query_text = goal

    is_wrap_up = wrap_up if wrap_up is not None else bool(decision and decision.wrap_up)
    wrap_block = ""
    if is_wrap_up:
        wrap_block = (
            "Wrap-Up Directive:\n"
            "- Final wrap-up budget: do NOT emit new [tool] calls unless fixing a failing check.\n"
            "- Summarize verified facts/changes, surface any remaining errors, and state concrete next actions."
        )

    if state_md is not None:
        raw_state_md = state_md
    else:
        try:
            default_state = Path(os.path.expanduser(str(state_path))).resolve() == DEFAULT_STATE_PATH.resolve()
        except OSError:
            default_state = False
        if clean_cwd and default_state and not _is_within_dir(clean_cwd, BASE_DIR):
            raw_state_md = ""
        else:
            raw_state_md = _read_optional_state(state_path)
    state_slice = extract_state_slice(raw_state_md, query_text=query_text, max_chars=min(650, char_budget // 3))
    has_real_map = bool(state_slice.strip()) and state_slice.strip() != "- (none)"
    workspace_snapshot = build_workspace_snapshot(clean_cwd) if (clean_cwd and not has_real_map) else ""
    workspace_symbols = (
        build_workspace_symbol_map(
            clean_cwd,
            max_chars=min(2200, max(900, int(char_budget * 0.58))),
            query_text=query_text,
        )
        if (clean_cwd and not has_real_map)
        else ""
    )
    dirty_files = _git_changed_files(clean_cwd, limit=8) if (clean_cwd and not is_wrap_up) else []
    git_dirty = ", ".join(dirty_files[:6])
    git_diff = _git_diff_stat(clean_cwd, max_lines=6) if (clean_cwd and not is_wrap_up) else ""
    step_artifacts = [str(p).strip() for p in ((step or {}).get("artifacts") or []) if str(p).strip()]
    seed_targets = list(dict.fromkeys([*dirty_files, *step_artifacts]))
    affected_tests_list = discover_related_tests(seed_targets, clean_cwd, limit=5) if seed_targets else []
    affected_tests = ", ".join(affected_tests_list)
    contract = _collapse_ws(str(plan.get("contract") or ""))[:380]
    project_instructions = (
        load_project_instructions(clean_cwd, max_chars=min(900, max(320, char_budget // 4)))
        if (clean_cwd and not is_wrap_up and include_instructions)
        else ""
    )

    mem_recalls = ""
    traj_recalls = ""
    if not is_wrap_up:
        mem_query = f"{query_text} {step_err}".strip()
        if recalled_memories is not None:
            mem_recalls = str(recalled_memories).strip()[:500]
        elif (memory_db_path is not None or include_memory) and mem_query:
            try:
                from engine.memory_ops import recall_do_memories

                mem_recalls = recall_do_memories(
                    mem_query,
                    db_path=memory_db_path,
                    limit=4,
                    max_chars=500,
                )
            except Exception:
                mem_recalls = ""

        if recalled_trajectories is not None:
            traj_recalls = str(recalled_trajectories).strip()[:700]
        else:
            try:
                from engine.trace_log import is_tracing_enabled, recall_verified_trajectories

                if traces_db_path is not None or (include_memory and is_tracing_enabled()):
                    traj_cap = max(0, min(700, 1200 - len(mem_recalls)))
                    if traj_cap > 0:
                        traj_recalls = recall_verified_trajectories(
                            db_path=traces_db_path,
                            query=mem_query,
                            repo_context=clean_cwd,
                            limit=3,
                            max_chars=traj_cap,
                        )
            except Exception:
                traj_recalls = ""
        if len(mem_recalls) + len(traj_recalls) > 1200:
            avail_traj = max(0, 1200 - len(mem_recalls))
            traj_recalls = traj_recalls[:avail_traj].rstrip()

    if prior_summaries is None:
        done_items = [
            f"Step {s['id']}: {_collapse_ws(str(s.get('summary') or 'done'))[:220]}"
            for s in (plan.get("steps") or [])
            if s.get("status") == "done"
        ]
    else:
        done_items = [_collapse_ws(x)[:220] for x in prior_summaries if _collapse_ws(x)]
    done_items = done_items[-3:]

    raw_scratch = list(scratchpad if scratchpad is not None else (plan.get("scratchpad") or []))
    scratch_items = [_collapse_ws(str(x))[:180] for x in raw_scratch if _collapse_ws(str(x))][-6:]
    if step_err and not any(step_err[:60] in s for s in scratch_items):
        scratch_items.append(f"Last step error: {step_err[:180]}")

    raw_out = _bound_raw_output(latest_tool_output, max_chars=min(max_tool_output_chars, char_budget // 2))

    def _render(
        done_list: list[str],
        map_text: str,
        snap_text: str,
        sym_text: str,
        scratch_list: list[str],
        out_text: str,
        contract_text: str = contract,
        diff_text: str = git_diff,
        dirty_text: str = git_dirty,
        tests_text: str = affected_tests,
        instructions_text: str = project_instructions,
        mem_text: str = mem_recalls,
        traj_text: str = traj_recalls,
    ) -> str:
        sections = [f"Goal: {goal}", step_header]
        if clean_cwd:
            sections.append(f"Working Directory: {clean_cwd}")
        if instructions_text:
            sections.append("Project Instructions:\n" + instructions_text)
        if mem_text:
            sections.append("Recalled Memories:\n" + mem_text)
        if traj_text:
            sections.append("Verified Past Fixes:\n" + traj_text)
        if dirty_text:
            sections.append(f"Git Dirty: {dirty_text}")
        if tests_text:
            sections.append(f"Affected Tests: {tests_text}")
        if diff_text:
            sections.append("Git Diff:\n" + diff_text)
        if contract_text:
            sections.append(f"API Contract: {contract_text}")
        if wrap_block:
            sections.append(wrap_block)
        if snap_text:
            sections.append(f"Workspace Snapshot: {snap_text}")
        if sym_text:
            sections.append("Module Symbols:\n" + sym_text)
        if done_list:
            sections.append("Completed Steps:\n" + "\n".join(f"- {d}" for d in done_list))
        if map_text:
            sections.append("File & Symbol Map:\n" + map_text)
        if scratch_list:
            sections.append("Scratchpad:\n" + "\n".join(f"- {s}" for s in scratch_list))
        if out_text:
            sections.append("Latest Tool Output:\n" + out_text)
        return "\n\n".join(sections)

    card = _render(done_items, state_slice, workspace_snapshot, workspace_symbols, scratch_items, raw_out)

    # Progressively shed lower-priority detail if card exceeds the ~800-token budget.
    if len(card) > char_budget and git_diff:
        git_diff = ""
        card = _render(done_items, state_slice, workspace_snapshot, workspace_symbols, scratch_items, raw_out, diff_text="")
    if len(card) > char_budget and mem_recalls:
        mem_recalls = ""
        card = _render(done_items, state_slice, workspace_snapshot, workspace_symbols, scratch_items, raw_out, diff_text="", mem_text="")
    if len(card) > char_budget and traj_recalls:
        traj_recalls = ""
        card = _render(done_items, state_slice, workspace_snapshot, workspace_symbols, scratch_items, raw_out, diff_text="", mem_text="", traj_text="")
    if len(card) > char_budget and project_instructions and len(project_instructions) > 360:
        project_instructions = load_project_instructions(clean_cwd, max_chars=360)
        card = _render(
            done_items,
            state_slice,
            workspace_snapshot,
            workspace_symbols,
            scratch_items,
            raw_out,
            diff_text="",
            instructions_text=project_instructions,
            mem_text=mem_recalls,
            traj_text=traj_recalls,
        )
    if len(card) > char_budget and affected_tests:
        affected_tests = ""
        card = _render(
            done_items,
            state_slice,
            workspace_snapshot,
            workspace_symbols,
            scratch_items,
            raw_out,
            diff_text="",
            tests_text="",
            instructions_text=project_instructions,
            mem_text=mem_recalls,
            traj_text=traj_recalls,
        )
    if len(card) > char_budget and workspace_snapshot:
        workspace_snapshot = ""
        card = _render(
            done_items,
            state_slice,
            workspace_snapshot,
            workspace_symbols,
            scratch_items,
            raw_out,
            diff_text="",
            tests_text="",
            instructions_text=project_instructions,
            mem_text=mem_recalls,
            traj_text=traj_recalls,
        )
    if len(card) > char_budget and state_slice:
        state_slice = extract_state_slice(raw_state_md, query_text=query_text, max_chars=300)
        card = _render(
            done_items,
            state_slice,
            workspace_snapshot,
            workspace_symbols,
            scratch_items,
            raw_out,
            diff_text="",
            tests_text="",
            instructions_text=project_instructions,
            mem_text=mem_recalls,
            traj_text=traj_recalls,
        )
    if len(card) > char_budget and done_items:
        done_items = [d[:100] for d in done_items[-1:]]
        card = _render(
            done_items,
            state_slice,
            workspace_snapshot,
            workspace_symbols,
            scratch_items,
            raw_out,
            diff_text="",
            tests_text="",
            instructions_text=project_instructions,
            mem_text=mem_recalls,
            traj_text=traj_recalls,
        )
    if len(card) > char_budget and len(scratch_items) > 3:
        scratch_items = scratch_items[-3:]
        card = _render(
            done_items,
            state_slice,
            workspace_snapshot,
            workspace_symbols,
            scratch_items,
            raw_out,
            diff_text="",
            tests_text="",
            instructions_text=project_instructions,
            mem_text=mem_recalls,
            traj_text=traj_recalls,
        )
    if len(card) > char_budget and state_slice:
        state_slice = ""
        card = _render(
            done_items,
            state_slice,
            workspace_snapshot,
            workspace_symbols,
            scratch_items,
            raw_out,
            diff_text="",
            tests_text="",
            instructions_text=project_instructions,
            mem_text=mem_recalls,
            traj_text=traj_recalls,
        )
    # Trim duplicated Latest Tool Output before shedding Module Symbols (history already has raw out).
    if len(card) > char_budget and raw_out and len(raw_out) > 400:
        overshoot = len(card) - char_budget
        new_out_cap = max(360, len(raw_out) - overshoot - 20)
        raw_out = _bound_raw_output(latest_tool_output, max_chars=new_out_cap)
        card = _render(
            done_items,
            state_slice,
            workspace_snapshot,
            workspace_symbols,
            scratch_items,
            raw_out,
            diff_text="",
            tests_text="",
            instructions_text=project_instructions,
            mem_text=mem_recalls,
            traj_text=traj_recalls,
        )
    if len(card) > char_budget and workspace_symbols:
        workspace_symbols = (
            build_workspace_symbol_map(clean_cwd, max_chars=480, query_text=query_text) if clean_cwd else ""
        )
        card = _render(
            done_items,
            state_slice,
            workspace_snapshot,
            workspace_symbols,
            scratch_items,
            raw_out,
            diff_text="",
            tests_text="",
            instructions_text=project_instructions,
            mem_text=mem_recalls,
            traj_text=traj_recalls,
        )
    if len(card) > char_budget and workspace_symbols:
        workspace_symbols = ""
        card = _render(
            done_items,
            state_slice,
            workspace_snapshot,
            workspace_symbols,
            scratch_items,
            raw_out,
            diff_text="",
            tests_text="",
            instructions_text=project_instructions,
            mem_text=mem_recalls,
            traj_text=traj_recalls,
        )
    if len(card) > char_budget and project_instructions:
        project_instructions = ""
        card = _render(
            done_items,
            state_slice,
            workspace_snapshot,
            workspace_symbols,
            scratch_items,
            raw_out,
            diff_text="",
            tests_text="",
            instructions_text="",
            mem_text=mem_recalls,
            traj_text=traj_recalls,
        )
    if len(card) > char_budget and raw_out:
        overshoot = len(card) - char_budget
        new_out_cap = max(160, len(raw_out) - overshoot - 20)
        raw_out = _bound_raw_output(latest_tool_output, max_chars=new_out_cap)
        card = _render(
            done_items,
            state_slice,
            workspace_snapshot,
            workspace_symbols,
            scratch_items,
            raw_out,
            diff_text="",
            tests_text="",
            instructions_text="",
            mem_text=mem_recalls,
            traj_text=traj_recalls,
        )

    return card


def build_step_messages(
    system_prompt: str,
    state_card: str,
    subturn_history: Sequence[dict[str, Any]] | None = None,
    *,
    keep_latest_results: int = 1,
    ctx_limit: int = 32768,
    reserve_tokens: int = 2048,
) -> list[dict[str, Any]]:
    """Build stateless messages from system prompt, State Card, and compacted subturns."""
    compacted_history = compact_subturns(
        subturn_history or (),
        keep_latest_results=keep_latest_results,
    )
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": state_card},
        *compacted_history,
    ]
    budget = max(1024, ctx_limit - max(256, reserve_tokens))
    # Drop oldest assistant/tool pairs beyond the State Card if prompt approaches budget.
    while len(msgs) > 3 and estimate_tokens(msgs) > budget:
        msgs.pop(2)
    return msgs
