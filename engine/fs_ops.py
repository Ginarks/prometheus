"""Thread-safe, cwd-explicit v2 file, directory, grep, and smart edit operations."""

from __future__ import annotations

import difflib
import os
from pathlib import Path
import re
import shlex
from typing import Any

from core.state import atomic_write_text

_SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache", ".mypy_cache"})
_SKIP_EXTS = frozenset(
    {
        ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp",
        ".pdf", ".epub", ".onnx", ".gguf", ".db", ".sqlite",
        ".zip", ".tar", ".gz", ".7z", ".pyc", ".so", ".o", ".bin",
    }
)


def resolve_cwd_path(raw_path: str, cwd: str | None = None) -> Path:
    """Resolve raw_path (expanding ~) relative to cwd without mutating process cwd."""
    cleaned = (raw_path or "").strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    expanded = Path(os.path.expanduser(cleaned))
    if expanded.is_absolute() or not (cwd or "").strip():
        return expanded
    return Path(os.path.expanduser(cwd.strip())) / expanded


def _parse_read_arg(arg: str, cwd: str | None) -> tuple[str | None, int, int | None]:
    raw = (arg or "").strip()
    if not raw:
        return None, 1, None
    try:
        toks = shlex.split(raw)
    except ValueError:
        toks = raw.split()
    start = 1
    end: int | None = None
    if len(toks) >= 2 and toks[-2].isdigit() and toks[-1].isdigit():
        start = int(toks[-2])
        end = int(toks[-1])
        toks = toks[:-2]
    elif len(toks) >= 1 and toks[-1].isdigit() and not resolve_cwd_path(raw, cwd).exists():
        start = int(toks[-1])
        toks = toks[:-1]
    path_str = " ".join(toks) if toks else raw
    if not resolve_cwd_path(path_str, cwd).exists() and resolve_cwd_path(raw, cwd).exists():
        path_str = raw
    return path_str, start, end


def native_read(
    arg: str,
    *,
    cwd: str | None = None,
    max_lines_per_call: int = 300,
) -> str:
    """Read line-numbered slices of a file relative to cwd without global chdir."""
    path_str, start, end = _parse_read_arg(arg, cwd)
    if not path_str:
        return "error: missing path"
    target = resolve_cwd_path(path_str, cwd)
    lower = str(target).lower()

    if lower.endswith((".pdf", ".epub")):
        try:
            from gintools.files import _read_epub_lines, _read_pdf_lines
            lines = _read_pdf_lines(str(target)) if lower.endswith(".pdf") else _read_epub_lines(str(target))
        except Exception as exc:
            return f"error: {exc}"
        total = len(lines)
        s_idx = max(1, start)
        limit = max_lines_per_call if end is None else min(max_lines_per_call, max(1, end - s_idx + 1))
        e_idx = min(total, s_idx + limit - 1)
        if total == 0 or s_idx > total:
            return f"--- [lines 0 of {total}] ---\n"
        chunk = lines[s_idx - 1 : e_idx]
        body = "\n".join(f"{idx}: {ln.rstrip(chr(10) + chr(13))}" for idx, ln in enumerate(chunk, start=s_idx))
        return f"{body}\n--- [lines {s_idx}-{e_idx} of {total}] ---\n"

    if not target.exists():
        return f"error: [Errno 2] No such file or directory: '{target}'"
    if target.is_dir():
        return f"error: Is a directory: '{target}'"

    s_idx = max(1, start)
    limit = max_lines_per_call if end is None else min(max_lines_per_call, max(1, end - s_idx + 1))
    want_end = s_idx + limit - 1

    try:
        size = target.stat().st_size
        with open(target, "rb") as bf:
            sample = bf.read(1024)
        if b"\x00" in sample:
            return f"error: binary file skipped ({target})"
        large_file = size > 10 * 1024 * 1024
        chunk: list[tuple[int, str]] = []
        total = 0
        with open(target, encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f, 1):
                total = idx
                if s_idx <= idx <= want_end:
                    chunk.append((idx, line))
                elif end is not None and idx > want_end and large_file:
                    total = -1
                    break
    except OSError as exc:
        return f"error: {exc}"

    if not chunk:
        tot_label = f"{total}" if total >= 0 else f"{want_end}+"
        return f"--- [lines 0 of {tot_label}] ---\n"
    e_idx = chunk[-1][0]
    tot_label = f"{total}" if total >= 0 else f"{e_idx}+"
    out = "\n".join(f"{idx}: {line.rstrip(chr(10) + chr(13))}" for idx, line in chunk)
    return f"{out}\n--- [lines {s_idx}-{e_idx} of {tot_label}] ---\n"


def native_ls(arg: str = ".", *, cwd: str | None = None) -> str:
    """List directory contents cleanly relative to cwd (ignoring ls flags like -la)."""
    raw = (arg or "").strip()
    if not raw:
        target_arg = "."
    else:
        try:
            toks = shlex.split(raw)
        except ValueError:
            toks = raw.split()
        paths = [t for t in toks if not t.startswith("-") or resolve_cwd_path(t, cwd).exists()]
        target_arg = paths[0] if paths else "."

    target = resolve_cwd_path(target_arg, cwd)
    try:
        entries = sorted(os.listdir(target), key=lambda s: s.lower())
    except OSError as exc:
        return f"error: {exc}"
    out: list[str] = []
    for name in entries:
        full = target / name
        if full.is_dir():
            out.append(f"{name}/")
        else:
            try:
                out.append(f"{name} ({full.stat().st_size}B)")
            except OSError:
                out.append(name)
    return "\n".join(out) if out else "(empty)"


def native_grep(arg: str, *, cwd: str | None = None, max_matches: int = 50) -> str:
    """Regex search across files relative to cwd without mutating process cwd."""
    raw = (arg or "").strip()
    if not raw:
        return "error: usage: grep <pattern> [path]"
    try:
        toks = shlex.split(raw)
    except ValueError:
        toks = raw.split()
    pattern = toks[0]
    target_arg = toks[1] if len(toks) > 1 else "."
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return f"error: invalid regex: {exc}"

    target = resolve_cwd_path(target_arg, cwd)
    if not target.exists():
        return f"error: path not found: {target}"

    max_bytes = 5 * 1024 * 1024
    matches: list[str] = []
    base = Path(os.path.expanduser(cwd.strip())) if (cwd or "").strip() else None

    def _display_path(fpath: Path) -> str:
        if base is not None:
            try:
                return str(fpath.relative_to(base))
            except ValueError:
                pass
        return str(fpath)

    def _scan_file(fpath: Path) -> bool:
        if fpath.suffix.lower() in _SKIP_EXTS:
            return False
        try:
            if fpath.stat().st_size > max_bytes:
                return False
            with open(fpath, encoding="utf-8", errors="ignore") as f:
                disp = _display_path(fpath)
                for lineno, line in enumerate(f, 1):
                    if regex.search(line):
                        matches.append(f"{disp}:{lineno}: {line.rstrip()}")
                        if len(matches) >= max_matches:
                            return True
        except OSError:
            pass
        return False

    if target.is_file():
        _scan_file(target)
    else:
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("."))
            for fname in sorted(files):
                if fname.startswith("."):
                    continue
                if _scan_file(Path(root) / fname):
                    break
            if len(matches) >= max_matches:
                break

    if not matches:
        return f"(no matches for {pattern!r} in {target_arg})"
    suffix = f"\n... [capped at {max_matches} matches]" if len(matches) >= max_matches else ""
    return ("\n".join(matches) + suffix)[:1500]


def native_write(path: str, body: str, *, cwd: str | None = None) -> str:
    target = resolve_cwd_path(path, cwd)
    try:
        atomic_write_text(target, body)
        return f"wrote {target} ({len(body)} chars)"
    except OSError as exc:
        return f"error: {exc}"


def native_append(path: str, body: str, *, cwd: str | None = None) -> str:
    target = resolve_cwd_path(path, cwd)
    try:
        existing = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
        addition = ("\n" + body) if (existing and body and not existing.endswith("\n") and not body.startswith("\n")) else (
            ("\n" + body) if body and not body.startswith("\n") else body
        )
        atomic_write_text(target, existing + addition)
        return f"appended {target} ({len(body)} chars)"
    except OSError as exc:
        return f"error: {exc}"


def _leading_spaces(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _shift_indent(text: str, delta: int) -> str:
    if delta == 0:
        return text
    out: list[str] = []
    for ln in text.splitlines():
        if not ln.strip():
            out.append("")
        elif delta > 0:
            out.append((" " * delta) + ln)
        else:
            trim = min(-delta, _leading_spaces(ln))
            out.append(ln[trim:])
    return "\n".join(out)


def closest_file_snippet(file_lines: list[str], find_lines: list[str], path_str: str) -> str:
    """Return a short numbered snippet around the closest match in file_lines."""
    if not file_lines or not find_lines:
        return ""
    tokens = {tok for tok in re.findall(r"[A-Za-z0-9_]{3,}", "\n".join(find_lines))}
    stripped_file = [ln.strip() for ln in file_lines]
    k = max(1, min(len(find_lines), len(file_lines)))
    scores: list[tuple[int, int]] = []
    if tokens:
        for i in range(0, len(stripped_file) - k + 1):
            win = " ".join(stripped_file[i : i + k])
            hits = sum(1 for t in tokens if t in win)
            if hits:
                scores.append((hits, i))
    if not scores:
        return ""

    top_candidates = [idx for _, idx in sorted(scores, key=lambda x: (-x[0], x[1]))[:8]]
    target_joined = "\n".join(ln.strip() for ln in find_lines)
    best_idx = top_candidates[0]
    best_ratio = -1.0
    for idx in top_candidates:
        cand_joined = "\n".join(stripped_file[idx : idx + k])
        ratio = difflib.SequenceMatcher(None, target_joined, cand_joined).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_idx = idx
    if best_ratio < 0.25:
        return ""
    lo = max(0, best_idx - 1)
    hi = min(len(file_lines), best_idx + k + 2, lo + 10)
    snippet = "\n".join(f"{ln_no}: {file_lines[ln_no - 1]}" for ln_no in range(lo + 1, hi + 1))
    return f"closest lines near {path_str}:{lo + 1}-{hi}:\n{snippet}"


def native_edit(path: str, find_text: str, replace_text: str, *, cwd: str | None = None) -> str:
    """Atomic file edit with unique exact, rstrip, uniform-indent, and line-hint modes."""
    if not find_text:
        return "error: [find] cannot be empty"
    target = resolve_cwd_path(path, cwd)
    try:
        content = target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"error: {exc}"

    n = content.count(find_text)
    if n == 1:
        atomic_write_text(target, content.replace(find_text, replace_text, 1))
        return f"edited {target} (1 exact match replaced)"
    if n > 1:
        line_hits: list[str] = []
        pos = 0
        while True:
            idx = content.find(find_text, pos)
            if idx == -1:
                break
            line_hits.append(str(content[:idx].count("\n") + 1))
            pos = idx + len(find_text)
        return f"error: [find] matches {n} times (lines {', '.join(line_hits[:6])}) - make it more specific"

    file_lines = content.splitlines()
    find_lines = find_text.splitlines()
    if not find_lines or len(find_lines) > len(file_lines):
        return "error: [find] not found - must match EXACTLY (spaces included)"

    k = len(find_lines)
    find_rstrip = [ln.rstrip() for ln in find_lines]
    file_rstrip = [ln.rstrip() for ln in file_lines]
    ws_matches = [i for i in range(len(file_lines) - k + 1) if file_rstrip[i : i + k] == find_rstrip]
    if len(ws_matches) == 1:
        exact_find = "\n".join(file_lines[ws_matches[0] : ws_matches[0] + k])
        if exact_find in content:
            atomic_write_text(target, content.replace(exact_find, replace_text, 1))
            return f"edited {target} (1 exact match replaced) [whitespace-normalized]"
    if len(ws_matches) > 1:
        lines_str = ", ".join(str(i + 1) for i in ws_matches[:6])
        return f"error: [find] matches {len(ws_matches)} times (lines {lines_str}) - include more context"

    # Stage 3: uniform indentation-shift match (e.g., off by 4 spaces across block).
    find_stripped = [ln.strip() for ln in find_lines]
    if any(find_stripped) and not any("\t" in ln for ln in find_lines):
        indent_matches: list[tuple[int, int]] = []
        for i in range(len(file_lines) - k + 1):
            win = file_lines[i : i + k]
            if [ln.strip() for ln in win] != find_stripped:
                continue
            deltas = {
                _leading_spaces(w_ln) - _leading_spaces(f_ln)
                for w_ln, f_ln in zip(win, find_lines)
                if f_ln.strip() and "\t" not in w_ln
            }
            if len(deltas) == 1:
                indent_matches.append((i, next(iter(deltas))))
        if len(indent_matches) == 1:
            idx, delta = indent_matches[0]
            exact_find = "\n".join(file_lines[idx : idx + k])
            shifted_replace = _shift_indent(replace_text, delta)
            if exact_find in content:
                atomic_write_text(target, content.replace(exact_find, shifted_replace, 1))
                return f"edited {target} (1 exact match replaced) [indent-normalized]"

    hint = closest_file_snippet(file_lines, find_lines, path)
    base_err = "error: [find] not found - must match EXACTLY (spaces included)"
    return f"{base_err}\n{hint}" if hint else base_err


def parse_edit_block_parts(block: str) -> tuple[str, str, str] | None:
    """Extract (path, find_text, replace_text) from a normalized [edit] ... END block."""
    lines = (block or "").splitlines()
    if not lines or not lines[0].strip().lower().startswith("[edit] "):
        return None
    path_str = lines[0].strip()[7:].strip()
    body = lines[1:-1] if lines[-1].strip() == "END" else lines[1:]
    find_idx = next((idx for idx, ln in enumerate(body) if ln.strip().lower() == "[find]"), None)
    rep_idx = next((idx for idx, ln in enumerate(body) if ln.strip().lower() == "[replace]"), None)
    if find_idx is None or rep_idx is None or rep_idx <= find_idx:
        return None
    return path_str, "\n".join(body[find_idx + 1 : rep_idx]), "\n".join(body[rep_idx + 1 :])


def parse_write_or_append_block(block: str) -> tuple[str, str, str] | None:
    """Extract (kind, path, body) from [write]/[append] ... END."""
    lines = (block or "").splitlines()
    if not lines:
        return None
    head = lines[0].strip()
    low = head.lower()
    if low.startswith("[write] "):
        kind, path_str = "write", head[8:].strip()
    elif low.startswith("[append] "):
        kind, path_str = "append", head[9:].strip()
    else:
        return None
    body_lines = lines[1:-1] if lines[-1].strip() == "END" else lines[1:]
    return kind, path_str, "\n".join(body_lines)


def dispatch_native_block_or_line(text: str, *, cwd: str | None = None) -> str | None:
    """Execute native fs tools (read, ls, grep, write, append, edit); return None for other verbs."""
    stripped = (text or "").strip()
    low = stripped.lower()

    if low.startswith("[edit] "):
        parsed = parse_edit_block_parts(stripped)
        if parsed is None:
            return "error: malformed [edit] block; expected [edit] <path>\\n[find]...\\n[replace]...\\nEND"
        return native_edit(parsed[0], parsed[1], parsed[2], cwd=cwd)

    if low.startswith(("[write] ", "[append] ")):
        parsed_w = parse_write_or_append_block(stripped)
        if parsed_w is None:
            return "error: malformed [write]/[append] block"
        kind, path_str, body = parsed_w
        if kind == "write":
            return native_write(path_str, body, cwd=cwd)
        return native_append(path_str, body, cwd=cwd)

    if low == "[tool] ls" or low.startswith("[tool] ls "):
        arg = stripped[9:].strip() if len(stripped) > 9 else "."
        return native_ls(arg or ".", cwd=cwd)

    if low.startswith("[tool] read "):
        return native_read(stripped[12:].strip(), cwd=cwd)
    if low == "[tool] read":
        return "error: missing path"

    if low.startswith("[tool] grep "):
        return native_grep(stripped[12:].strip(), cwd=cwd)
    if low == "[tool] grep":
        return "error: usage: grep <pattern> [path]"

    return None
