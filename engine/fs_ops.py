"""Thread-safe, cwd-explicit v2 file, directory, grep, and smart edit operations."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
import difflib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from typing import Any

from core.state import atomic_write_text

_BEFORE_WRITE_HOOK: ContextVar[Callable[[Path, str], None] | None] = ContextVar(
    "gintools_before_write_hook",
    default=None,
)


@contextmanager
def before_write_hook(cb: Callable[[Path, str], None] | None) -> Iterator[None]:
    """Temporarily register a thread/task-scoped pre-write callback (used by UndoStore)."""
    token = _BEFORE_WRITE_HOOK.set(cb)
    try:
        yield
    finally:
        _BEFORE_WRITE_HOOK.reset(token)


def _write_with_hook(target: Path, text: str, op: str) -> None:
    hook = _BEFORE_WRITE_HOOK.get()
    if hook is not None:
        try:
            hook(target, op)
        except Exception:
            pass
    atomic_write_text(target, text)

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
    range_m = re.fullmatch(r"(\d+)-(\d+)", toks[-1]) if toks else None
    kv_start: int | None = None
    kv_end: int | None = None
    clean_toks: list[str] = []
    for tok in toks:
        ms = re.fullmatch(r"start=(\d+)", tok, flags=re.IGNORECASE)
        me = re.fullmatch(r"end=(\d+)", tok, flags=re.IGNORECASE)
        if ms:
            kv_start = int(ms.group(1))
        elif me:
            kv_end = int(me.group(1))
        else:
            clean_toks.append(tok)
    if kv_start is not None or kv_end is not None:
        start = kv_start if kv_start is not None else 1
        end = kv_end
        toks = clean_toks
    elif (
        len(toks) >= 5
        and toks[-4].lower() == "start"
        and toks[-3].isdigit()
        and toks[-2].lower() == "end"
        and toks[-1].isdigit()
    ):
        start = int(toks[-3])
        end = int(toks[-1])
        toks = toks[:-4]
    elif range_m is not None and not resolve_cwd_path(raw, cwd).exists():
        start = int(range_m.group(1))
        end = int(range_m.group(2))
        toks = toks[:-1]
    elif len(toks) >= 2 and toks[-2].isdigit() and toks[-1].isdigit():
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
            from engine.media_ops import read_epub_lines, read_pdf_lines
            lines = read_pdf_lines(str(target)) if lower.endswith(".pdf") else read_epub_lines(str(target))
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


def _parse_read_sym_arg(arg: str, cwd: str | None) -> tuple[str, str]:
    raw = (arg or "").strip()
    if not raw:
        return "", ""
    try:
        toks = shlex.split(raw)
    except ValueError:
        toks = raw.split()
    if len(toks) == 1 and ":" in toks[0] and not toks[0].endswith(":"):
        cand_p, cand_s = toks[0].rsplit(":", 1)
        if resolve_cwd_path(cand_p, cwd).is_file():
            return cand_p, cand_s.strip()
    if len(toks) < 2:
        return toks[0] if toks else "", ""
    return toks[0], toks[-1].strip().strip("()")


def _locate_python_symbol(
    src: str,
    symbol: str,
    filename: str,
) -> tuple[tuple[int, int, str] | None, list[str], list[tuple[int, int, str]]]:
    """Find (start_line, end_line, canonical_name) for `symbol` in Python source via AST."""
    tree = ast.parse(src, filename=filename)
    want = symbol.strip()
    want_cls, _, want_member = want.partition(".") if "." in want else ("", "", want)
    available: list[str] = []
    matches: list[tuple[int, int, str]] = []

    for node in tree.body:
        ln = int(getattr(node, "lineno", 1))
        end_ln = int(getattr(node, "end_lineno", ln))
        if isinstance(node, ast.ClassDef):
            available.append(f"{node.name}@L{ln}-{end_ln}")
            if not want_cls and node.name == want:
                matches.append((ln, end_ln, node.name))
                continue
            if want_cls and node.name != want_cls:
                continue
            for item in node.body:
                iln = int(getattr(item, "lineno", ln))
                iend = int(getattr(item, "end_lineno", iln))
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == want_member:
                    matches.append((iln, iend, f"{node.name}.{item.name}"))
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.target.id == want_member:
                    matches.append((iln, iend, f"{node.name}.{item.target.id}"))
                elif isinstance(item, ast.Assign):
                    for tgt in item.targets:
                        if isinstance(tgt, ast.Name) and tgt.id == want_member:
                            matches.append((iln, iend, f"{node.name}.{tgt.id}"))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            available.append(f"{node.name}@L{ln}-{end_ln}")
            if not want_cls and node.name == want:
                matches.append((ln, end_ln, node.name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            available.append(f"{node.target.id}@L{ln}")
            if not want_cls and node.target.id == want:
                matches.append((ln, end_ln, node.target.id))
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    available.append(f"{tgt.id}@L{ln}")
                    if not want_cls and tgt.id == want:
                        matches.append((ln, end_ln, tgt.id))
    return (matches[0] if len(matches) == 1 else None), available, matches


def native_read_symbol(
    arg: str,
    *,
    cwd: str | None = None,
    context_lines: int = 3,
    max_lines_per_call: int = 220,
) -> str:
    """Read the exact line-numbered implementation of a symbol (`Symbol` or `Class.method`)."""
    path_str, symbol = _parse_read_sym_arg(arg, cwd)
    if not path_str or not symbol:
        return "error: usage: read_sym <path> <symbol>"
    target = resolve_cwd_path(path_str, cwd)
    if not target.exists():
        return f"error: [Errno 2] No such file or directory: '{target}'"
    if target.is_dir():
        return f"error: Is a directory: '{target}'"
    try:
        src = target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"error: {exc}"
    lines = src.splitlines()
    total = len(lines)
    if total == 0:
        return f"--- [lines 0 of 0] ---\n"

    pad = max(0, int(context_lines))
    cap = max(20, int(max_lines_per_call))
    canonical = symbol
    if target.suffix.lower() == ".py":
        try:
            exact, available, matches = _locate_python_symbol(src, symbol, str(target))
        except SyntaxError as exc:
            return f"error: cannot parse {target.name} ({exc.msg} at line {exc.lineno})"
        if len(matches) > 1:
            opts = ", ".join(f"{name}@L{s}-{e}" for s, e, name in matches[:8])
            return f"error: ambiguous symbol '{symbol}' in {target.name}; qualify with Class.method ({opts})"
        if exact is None:
            avail_txt = ", ".join(available[:16]) if available else "(none)"
            return f"error: symbol '{symbol}' not found in {target.name} (available: {avail_txt})"
        sym_start, sym_end, canonical = exact
    else:
        clean_sym = symbol.split(".")[-1]
        sym_pat = re.compile(
            rf"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:class|def|function|fn|func|type|struct|impl|interface|enum|const|let|var)\s+{re.escape(clean_sym)}\b"
            rf"|^\s*{re.escape(clean_sym)}\s*\(\s*\)\s*\{{",
        )
        hit = next((idx for idx, ln in enumerate(lines, 1) if sym_pat.match(ln)), None)
        if hit is None:
            return f"error: symbol '{symbol}' not found in {target.name}"
        sym_start = hit
        sym_end = min(total, hit + 70)

    s_idx = max(1, sym_start - pad)
    want_end = min(total, sym_end + pad)
    e_idx = min(want_end, s_idx + cap - 1)
    body = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(s_idx, e_idx + 1))
    trunc_note = " (truncated)" if e_idx < want_end else ""
    return f"{body}\n--- [symbol {canonical} @ lines {s_idx}-{e_idx} of {total}{trunc_note}] ---\n"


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
    idx = 0
    flags = 0
    literal = False
    while idx < len(toks) and toks[idx].startswith("-") and len(toks[idx]) > 1:
        opt = toks[idx]
        idx += 1
        if opt == "--":
            break
        if opt in ("--ignore-case", "-i"):
            flags |= re.IGNORECASE
            continue
        if opt in ("--fixed-strings", "-F"):
            literal = True
            continue
        if opt.startswith("--"):
            continue
        for ch in opt[1:]:
            if ch == "i":
                flags |= re.IGNORECASE
            elif ch == "F":
                literal = True
    rem = toks[idx:]
    if not rem:
        return "error: usage: grep <pattern> [path]"
    raw_pat = rem[0]
    if not literal and r"\|\|" not in raw_pat:
        raw_pat = re.sub(r"(?<!\\)\\([|()])", r"\1", raw_pat)
    pattern = re.escape(raw_pat) if literal else raw_pat
    target_arg = rem[1] if len(rem) > 1 and rem[1] != "|" else "."
    try:
        regex = re.compile(pattern, flags)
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


def _collect_py_refs(fpath: Path, want_cls: str, want_name: str, src: str) -> dict[int, tuple[int, str]]:
    """Return {lineno: (priority, kind)} for AST-accurate definitions, calls, imports, and references."""
    try:
        tree = ast.parse(src, filename=str(fpath))
    except SyntaxError:
        return {}
    hits: dict[int, tuple[int, str]] = {}

    def _rec(ln: int | None, prio: int, kind: str) -> None:
        if not ln or ln < 1:
            return
        cur = hits.get(ln)
        if cur is None or prio < cur[0]:
            hits[ln] = (prio, kind)

    for node in ast.walk(tree):
        ln = getattr(node, "lineno", None)
        if isinstance(node, ast.ClassDef):
            if not want_cls and node.name == want_name:
                _rec(ln, 0, "def")
            elif want_cls and node.name == want_cls:
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == want_name:
                        _rec(getattr(item, "lineno", None), 0, "def")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not want_cls and node.name == want_name:
                _rec(ln, 0, "def")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = (alias.name or "").split(".")
                if want_name in parts or (want_cls and want_cls in parts):
                    _rec(ln, 1, "import")
        elif isinstance(node, ast.ImportFrom):
            mod_parts = (node.module or "").split(".")
            names = {alias.name for alias in node.names if alias.name}
            if want_name in names or (want_cls and want_cls in names) or want_name in mod_parts:
                _rec(ln, 1, "import")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and (fn.id == want_name or (want_cls and fn.id == want_cls)):
                _rec(ln, 2, "call")
            elif isinstance(fn, ast.Attribute) and fn.attr == want_name:
                _rec(ln, 2, "call")
        elif isinstance(node, ast.Attribute) and node.attr == want_name:
            _rec(ln, 3, "ref")
        elif isinstance(node, ast.Name) and node.id == want_name and not want_cls:
            _rec(ln, 3, "ref")
    return hits


def native_find_symbol_refs(arg: str, *, cwd: str | None = None, max_hits: int = 24) -> str:
    """Find AST-classified definitions, imports, calls, and references for `<Symbol[.method]> [path]`."""
    raw = (arg or "").strip()
    if not raw:
        return "error: usage: refs <Symbol[.method]> [path]"
    try:
        toks = shlex.split(raw)
    except ValueError:
        toks = raw.split()
    sym = toks[0].strip().strip("()")
    target_arg = toks[1] if len(toks) > 1 else "."
    if not sym:
        return "error: usage: refs <Symbol[.method]> [path]"
    want_cls, _, want_member = sym.partition(".") if "." in sym else ("", "", sym)
    if not want_member:
        return "error: usage: refs <Symbol[.method]> [path]"

    target = resolve_cwd_path(target_arg, cwd)
    if not target.exists():
        return f"error: path not found: {target}"

    base = Path(os.path.expanduser(cwd.strip())) if (cwd or "").strip() else None
    word_re = re.compile(rf"\b{re.escape(want_member)}\b")
    non_py_exts = {".js", ".jsx", ".ts", ".tsx", ".rs", ".go", ".sh"}
    records: list[tuple[int, str, int, str, str]] = []

    def _scan_ref_file(fpath: Path) -> None:
        ext = fpath.suffix.lower()
        if ext != ".py" and ext not in non_py_exts:
            return
        try:
            if fpath.stat().st_size > 1_048_576:
                return
            src = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return
        if want_member not in src and (not want_cls or want_cls not in src):
            return
        lines = src.splitlines()
        if base is not None:
            try:
                disp = fpath.relative_to(base).as_posix()
            except ValueError:
                disp = str(fpath)
        else:
            disp = str(fpath)
        if ext == ".py":
            hits = _collect_py_refs(fpath, want_cls, want_member, src)
            for ln, (prio, kind) in hits.items():
                if 1 <= ln <= len(lines):
                    records.append((prio, disp, ln, kind, lines[ln - 1].strip()[:120]))
        else:
            for ln, text in enumerate(lines, 1):
                st = text.strip()
                if not st or st.startswith(("//", "#")):
                    continue
                if word_re.search(st):
                    records.append((3, disp, ln, "ref", st[:120]))

    if target.is_file():
        _scan_ref_file(target)
    else:
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("."))
            for fname in sorted(files):
                if not fname.startswith("."):
                    _scan_ref_file(Path(root) / fname)

    if not records:
        return f"(no references found for {sym!r} in {target_arg})"
    records.sort(key=lambda item: (item[0], item[1], item[2]))
    capped = records[:max_hits]
    out_lines = [f"{disp}:{ln}: [{kind}] {snippet}" for _, disp, ln, kind, snippet in capped]
    if len(records) > max_hits:
        out_lines.append(f"... [{len(records) - max_hits} more references]")
    return "\n".join(out_lines)[:1600]


_COMMON_STDLIB_MODULES = frozenset(
    {
        "argparse",
        "collections",
        "csv",
        "datetime",
        "difflib",
        "functools",
        "hashlib",
        "io",
        "itertools",
        "json",
        "math",
        "os",
        "pathlib",
        "re",
        "shutil",
        "sqlite3",
        "subprocess",
        "sys",
        "tempfile",
        "time",
        "unittest",
        "urllib",
        "uuid",
    }
)


def _find_missing_stdlib_imports(tree: ast.AST) -> list[str]:
    """Return sorted stdlib module names used via mod.attr without being imported or bound."""
    bound: set[str] = set()
    used_attrs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound.add(alias.asname or alias.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            if not isinstance(node, ast.Lambda):
                bound.add(node.name)
            all_args = (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            )
            if node.args.vararg:
                all_args.append(node.args.vararg)
            if node.args.kwarg:
                all_args.append(node.args.kwarg)
            for arg in all_args:
                bound.add(arg.arg)
        elif isinstance(node, ast.ClassDef):
            bound.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
        elif hasattr(ast, "MatchAs") and isinstance(node, ast.MatchAs) and node.name:
            bound.add(node.name)
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and isinstance(node.value.ctx, ast.Load)
            and node.value.id in _COMMON_STDLIB_MODULES
        ):
            used_attrs.add(node.value.id)
    return sorted(used_attrs - bound)


def _find_duplicate_defs(tree: ast.Module) -> tuple[str, int, int] | None:
    """Detect accidental duplicate undecorated class/function/method names in the same scope."""
    scopes: list[tuple[str, list[ast.stmt]]] = [("", list(tree.body))]
    scopes.extend((node.name, list(node.body)) for node in tree.body if isinstance(node, ast.ClassDef))
    for scope_name, stmts in scopes:
        seen: dict[str, int] = {}
        for stmt in stmts:
            if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and not getattr(
                stmt, "decorator_list", None
            ):
                ln = int(getattr(stmt, "lineno", 1))
                if stmt.name in seen:
                    qual = f"{scope_name}.{stmt.name}" if scope_name else stmt.name
                    return qual, seen[stmt.name], ln
                seen[stmt.name] = ln
    return None


def _check_py_syntax(target: Path, source_text: str) -> str:
    """Return an error line if a .py/.json file has syntax errors or missing .py stdlib imports."""
    ext = target.suffix.lower()
    if ext == ".json":
        try:
            json.loads(source_text)
        except ValueError as exc:
            line_no = getattr(exc, "lineno", None) or "?"
            msg = getattr(exc, "msg", None) or str(exc)
            return f"\nerror: JSONDecodeError at {target}:{line_no}: {msg}"
        return ""
    if ext != ".py":
        return ""
    try:
        tree = ast.parse(source_text, filename=str(target))
    except SyntaxError as exc:
        line_no = exc.lineno or "?"
        msg = exc.msg or "invalid syntax"
        return f"\nerror: SyntaxError at {target}:{line_no}: {msg}"
    dup = _find_duplicate_defs(tree)
    if dup is not None:
        qual, first_ln, dup_ln = dup
        return f"\nerror: duplicate definition '{qual}' in {target.name} at line {dup_ln} (first at line {first_ln})"
    missing = _find_missing_stdlib_imports(tree)
    if missing:
        mods = ", ".join(missing)
        return f"\nerror: missing import for stdlib module(s) in {target}: {mods} (add import statement)"
    if (
        os.environ.get("GIN_LINT", "1").strip().lower() not in ("0", "false", "no", "off")
        and shutil.which("ruff")
        and target.is_file()
    ):
        try:
            proc = subprocess.run(
                ["ruff", "check", "--no-cache", "--quiet", "--output-format", "concise", "--select", "F,E9", str(target)],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            if proc.returncode != 0:
                issues = [ln.strip() for ln in (proc.stdout or proc.stderr or "").splitlines() if ln.strip()][:3]
                if issues:
                    return "\nwarning: ruff: " + " | ".join(issues)[:240]
        except Exception:
            pass
    return ""


def _is_plausible_write_path(path: str) -> bool:
    s = (path or "").strip()
    if not s or len(s) > 220 or s in (".", ".."):
        return False
    if any(ch in s for ch in "`\"'\n\r\x00<>"):
        return False
    if ". " in s or re.search(r"[,;?!]$|(?<![./])\.$", s):
        return False
    if "=" in s and " " in s:
        return False
    return len(s.split()) <= 3

def native_write(path: str, body: str, *, cwd: str | None = None) -> str:
    if not _is_plausible_write_path(path):
        return f"error: refusing invalid write target path {path!r}"
    target = resolve_cwd_path(path, cwd)
    try:
        _write_with_hook(target, body, f"write {target.name}")
        return f"wrote {target} ({len(body)} chars){_check_py_syntax(target, body)}"
    except OSError as exc:
        return f"error: {exc}"


def native_append(path: str, body: str, *, cwd: str | None = None) -> str:
    if not body or not body.strip():
        return "error: [append] content cannot be empty"
    if not _is_plausible_write_path(path):
        return f"error: refusing invalid append target path {path!r}"
    target = resolve_cwd_path(path, cwd)
    try:
        existing = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
        if existing and not body.startswith("\n"):
            sep = "\n" if not existing.endswith("\n") else ""
            if (
                target.suffix.lower() == ".py"
                and existing.strip()
                and not existing.endswith("\n\n")
                and re.match(r"^(?:def |async def |class |@)", body)
            ):
                sep = "\n\n" if not existing.endswith("\n") else "\n"
            addition = sep + body
        else:
            addition = body
        combined = existing + addition
        _write_with_hook(target, combined, f"append {target.name}")
        return f"appended {target} ({len(body)} chars){_check_py_syntax(target, combined)}"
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


def _apply_edit_hunk(
    content: str,
    find_text: str,
    replace_text: str,
    path: str,
) -> tuple[str | None, str]:
    """Apply one [find]/[replace] hunk in memory using exact, whitespace, indent, or blankline normalization."""
    if not find_text:
        return None, "error: [find] cannot be empty"
    n = content.count(find_text)
    if n == 1:
        return content.replace(find_text, replace_text, 1), ""
    if n > 1:
        line_hits: list[str] = []
        pos = 0
        while True:
            idx = content.find(find_text, pos)
            if idx == -1:
                break
            line_hits.append(str(content[:idx].count("\n") + 1))
            pos = idx + len(find_text)
        return None, f"error: [find] matches {n} times (lines {', '.join(line_hits[:6])}) - make it more specific"

    file_lines = content.splitlines()
    find_lines = find_text.splitlines()
    if not find_lines or len(find_lines) > len(file_lines):
        return None, "error: [find] not found - must match EXACTLY (spaces included)"

    k = len(find_lines)
    find_rstrip = [ln.rstrip() for ln in find_lines]
    file_rstrip = [ln.rstrip() for ln in file_lines]
    ws_matches = [i for i in range(len(file_lines) - k + 1) if file_rstrip[i : i + k] == find_rstrip]
    # Resilient matching for cases where find_text ends with a trailing empty line/newline
    if not ws_matches and len(find_lines) > 1 and not find_lines[-1].strip():
        k_alt = k - 1
        find_rstrip_alt = find_rstrip[:-1]
        ws_matches = [i for i in range(len(file_lines) - k_alt + 1) if file_rstrip[i : i + k_alt] == find_rstrip_alt]
    if len(ws_matches) == 1:
        exact_find = "\n".join(file_lines[ws_matches[0] : ws_matches[0] + k])
        if exact_find in content:
            return content.replace(exact_find, replace_text, 1), " [whitespace-normalized]"
    if len(ws_matches) > 1:
        lines_str = ", ".join(str(i + 1) for i in ws_matches[:6])
        return None, f"error: [find] matches {len(ws_matches)} times (lines {lines_str}) - include more context"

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
                return content.replace(exact_find, shifted_replace, 1), " [indent-normalized]"

    find_nonblank = [(idx, ln.rstrip()) for idx, ln in enumerate(find_lines) if ln.strip()]
    if find_nonblank:
        target_seq = [txt for _, txt in find_nonblank]
        file_nonblank = [(idx, ln.rstrip()) for idx, ln in enumerate(file_lines) if ln.strip()]
        m = len(target_seq)
        bl_hits = [
            (file_nonblank[i][0], file_nonblank[i + m - 1][0])
            for i in range(len(file_nonblank) - m + 1)
            if [txt for _, txt in file_nonblank[i : i + m]] == target_seq
        ]
        if len(bl_hits) == 1:
            start_ln, end_ln = bl_hits[0]
            exact_find = "\n".join(file_lines[start_ln : end_ln + 1])
            if exact_find in content:
                return content.replace(exact_find, replace_text, 1), " [blankline-normalized]"

    hint = closest_file_snippet(file_lines, find_lines, path)
    base_err = "error: [find] not found - must match EXACTLY (spaces included)"
    return None, (f"{base_err}\n{hint}" if hint else base_err)


def native_edit(path: str, find_text: str, replace_text: str, *, cwd: str | None = None) -> str:
    """Atomic file edit with unique exact, rstrip, uniform-indent, and line-hint modes."""
    if not find_text:
        return "error: [find] cannot be empty"
    target = resolve_cwd_path(path, cwd)
    try:
        content = target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"error: {exc}"

    updated, status_or_err = _apply_edit_hunk(content, find_text, replace_text, path)
    if updated is None:
        return status_or_err
    _write_with_hook(target, updated, f"edit {target.name}")
    return f"edited {target} (1 exact match replaced){status_or_err}{_check_py_syntax(target, updated)}"


def native_edit_hunks(path: str, hunks: Sequence[tuple[str, str]], *, cwd: str | None = None) -> str:
    """Apply 1+ [find]/[replace] hunks atomically to `path`; aborts cleanly on any failing hunk."""
    if not hunks:
        return "error: [edit] requires at least one [find]/[replace] hunk"
    if len(hunks) == 1:
        return native_edit(path, hunks[0][0], hunks[0][1], cwd=cwd)
    target = resolve_cwd_path(path, cwd)
    try:
        updated = target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"error: {exc}"

    notes: list[str] = []
    for idx, (find_text, replace_text) in enumerate(hunks, 1):
        next_text, note_or_err = _apply_edit_hunk(updated, find_text, replace_text, path)
        if next_text is None:
            return f"error: hunk {idx}/{len(hunks)}: {note_or_err}"
        updated = next_text
        if note_or_err.strip() and note_or_err.strip() not in notes:
            notes.append(note_or_err.strip())
    _write_with_hook(target, updated, f"edit {target.name}")
    note_txt = f" {' '.join(notes)}" if notes else ""
    return f"edited {target} ({len(hunks)} hunks replaced){note_txt}{_check_py_syntax(target, updated)}"


def _clean_block_path(raw: str) -> str:
    """Strip accidental key= prefixes like `path=foo/bar.py` emitted by local models."""
    s = (raw or "").strip()
    m = re.match(r"^(?:path|file|file_path|target)\s*=\s*(.+)$", s, flags=re.IGNORECASE)
    return m.group(1).strip() if m else s


def parse_edit_hunks(block: str) -> tuple[str, list[tuple[str, str]]] | None:
    """Extract (path, [(find_text, replace_text), ...]) from a normalized [edit] ... END block."""
    lines = (block or "").splitlines()
    if not lines or not lines[0].strip().lower().startswith("[edit] "):
        return None
    path_str = _clean_block_path(lines[0].strip()[7:])
    body = lines[1:-1] if lines[-1].strip() == "END" else lines[1:]
    find_indices = [idx for idx, ln in enumerate(body) if ln.strip().lower() == "[find]"]
    if not find_indices:
        return None
    hunks: list[tuple[str, str]] = []
    for pos, f_idx in enumerate(find_indices):
        end_bound = find_indices[pos + 1] if pos + 1 < len(find_indices) else len(body)
        r_idx = next(
            (idx for idx in range(f_idx + 1, end_bound) if body[idx].strip().lower() == "[replace]"),
            None,
        )
        if r_idx is None:
            return None
        hunks.append(("\n".join(body[f_idx + 1 : r_idx]), "\n".join(body[r_idx + 1 : end_bound])))
    return path_str, hunks


def parse_edit_block_parts(block: str) -> tuple[str, str, str] | None:
    """Extract (path, find_text, replace_text) from a single-hunk [edit] ... END block."""
    parsed = parse_edit_hunks(block)
    if parsed is None or not parsed[1]:
        return None
    path_str, hunks = parsed
    return path_str, hunks[0][0], hunks[0][1]


def parse_write_or_append_block(block: str) -> tuple[str, str, str] | None:
    """Extract (kind, path, body) from [write]/[append] ... END."""
    lines = (block or "").splitlines()
    if not lines:
        return None
    head = lines[0].strip()
    low = head.lower()
    if low.startswith("[write] "):
        kind, path_str = "write", _clean_block_path(head[8:])
    elif low.startswith("[append] "):
        kind, path_str = "append", _clean_block_path(head[9:])
    else:
        return None
    body_lines = lines[1:-1] if lines[-1].strip() == "END" else lines[1:]
    if (
        len(body_lines) >= 2
        and body_lines[0].strip().startswith("```")
        and body_lines[-1].strip() == "```"
        and not path_str.lower().endswith((".md", ".markdown", ".mdx"))
    ):
        body_lines = body_lines[1:-1]
    return kind, path_str, "\n".join(body_lines)


def dispatch_native_block_or_line(text: str, *, cwd: str | None = None) -> str | None:
    """Execute native fs tools (read, ls, grep, write, append, edit); return None for other verbs."""
    stripped = (text or "").strip()
    low = stripped.lower()

    if low.startswith("[edit] "):
        parsed = parse_edit_hunks(stripped)
        if parsed is None:
            return "error: malformed [edit] block; expected [edit] <path>\\n[find]...\\n[replace]...\\nEND"
        return native_edit_hunks(parsed[0], parsed[1], cwd=cwd)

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

    if low.startswith("[tool] read_sym "):
        return native_read_symbol(stripped[16:].strip(), cwd=cwd)
    if low == "[tool] read_sym":
        return "error: usage: read_sym <path> <symbol>"

    if low.startswith("[tool] read "):
        return native_read(stripped[12:].strip(), cwd=cwd)
    if low == "[tool] read":
        return "error: missing path"

    if low.startswith("[tool] refs "):
        return native_find_symbol_refs(stripped[12:].strip(), cwd=cwd)
    if low == "[tool] refs":
        return "error: usage: refs <Symbol[.method]> [path]"

    if low.startswith("[tool] grep "):
        return native_grep(stripped[12:].strip(), cwd=cwd)
    if low == "[tool] grep":
        return "error: usage: grep <pattern> [path]"

    return None
