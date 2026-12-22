"""AST-based codebase index: classes, methods, functions, constants with line ranges."""
import ast
import os
from dataclasses import dataclass
from pathlib import Path

SKIP_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "node_modules", ".tox", "build", "dist",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".idea", ".vscode", "site-packages",
    ".eggs", "htmlcov", "assets", "data", "downloads", "tmp", "test_sessions",
}
KIND_CLASS, KIND_METHOD, KIND_FUNC, KIND_CONST = "class", "method", "function", "const"


@dataclass
class Symbol:
    name: str
    kind: str
    path: str
    start: int
    end: int
    signature: str = ""
    doc: str = ""
    decorators: tuple = ()

    def line(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"


def _sig(node):
    try:
        return ast.unparse(node.args) if hasattr(node, "args") else ""
    except Exception:
        return ""


def _doc(node):
    d = ast.get_docstring(node) or ""
    return " ".join(d.split())[:120]


def _decos(node):
    out = []
    for d in node.decorator_list:
        try:
            out.append(ast.unparse(d))
        except Exception:
            pass
    return tuple(out)


def _walk_file(path, rel):
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return []
    syms = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            syms.append(Symbol(node.name, KIND_CLASS, rel, node.lineno, node.end_lineno or node.lineno, _sig(node), _doc(node), _decos(node)))
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    syms.append(Symbol(sub.name, KIND_METHOD, rel, sub.lineno, sub.end_lineno or sub.lineno, _sig(sub), _doc(sub), _decos(sub)))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            syms.append(Symbol(node.name, KIND_FUNC, rel, node.lineno, node.end_lineno or node.lineno, _sig(node), _doc(node), _decos(node)))
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id.isupper():
                    syms.append(Symbol(t.id, KIND_CONST, rel, node.lineno, node.end_lineno or node.lineno, "", "", ()))
    return syms


def scan(root) -> dict:
    root = Path(root)
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in SKIP_DIRS and not d.startswith(".") and not d.endswith(".egg-info")
        )
        for fn in sorted(filenames):
            if not fn.endswith(".py"):
                continue
            p = Path(dirpath) / fn
            rel = str(p.relative_to(root))
            syms = _walk_file(p, rel)
            if syms:
                out[rel] = syms
    return out


ENTRY_NAMES = ("main", "boot", "mount")


def _entrypoints(syms: dict) -> list:
    """Module-level main/boot/mount callables, plus __main__ blocks."""
    hits = []
    for rel in sorted(syms):
        for s in syms[rel]:
            if s.kind == KIND_CLASS:
                continue
            if s.name in ENTRY_NAMES:
                hits.append((rel, s))
    return hits


def _is_main_argv(syms: dict) -> bool:
    return any(s.name == "main" and "argv" in s.signature for s in syms.get("__main__.py", []))


def render(syms) -> str:
    if not isinstance(syms, dict):
        grouped: dict = {}
        for s in syms:
            grouped.setdefault(s.path, []).append(s)
        syms = grouped
    lines = []
    for rel, items in sorted(syms.items()):
        lines.append(f"## {rel}")
        lines.append("")
        lines.append("| kind | name | signature | lines |")
        lines.append("| --- | --- | --- | --- |")
        for s in items:
            sig = s.signature.replace("|", "\\|") if s.signature else "-"
            lines.append(f"| {s.kind} | {s.name} | `{sig}` | {s.start}-{s.end} |")
        lines.append("")
    lines.append("## entrypoints")
    lines.append("")
    hits = _entrypoints(syms)
    if hits:
        lines.append("| module | entrypoint | signature | lines |")
        lines.append("| --- | --- | --- | --- |")
        for rel, s in hits:
            sig = s.signature.replace("|", "\\|") if s.signature else "-"
            lines.append(f"| {rel} | {s.name} | `{sig}` | {s.start}-{s.end} |")
    else:
        lines.append("_no main/boot/mount found_")
    lines.append("")
    if _is_main_argv(syms) or any(s.name == "__main__" for rel in syms for s in syms[rel]):
        lines.append("`__main__` block present.")
    return "\n".join(lines)


def index_codebase(root, out) -> Path:
    root = Path(root)
    out = Path(out)
    syms = scan(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(syms), encoding="utf-8")
    return out


if __name__ == "__main__":
    import sys
    _root = sys.argv[1] if len(sys.argv) > 1 else "."
    _out = sys.argv[2] if len(sys.argv) > 2 else "docs/CODEBASE_MAP.md"
    print(index_codebase(_root, _out))