"""Codebase map generator: module tree, entry points, symbol index, import edges, assets.

Walks a repository root, skips VCS/venv/build noise, reuses the AST scanner in
``gintools.tool_index`` for per-file symbol lists, and adds an import-based
dependency graph. Output is a human/agent readable ``docs/CODEMAP.md``.
"""
from __future__ import annotations

import argparse
import ast
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gintools.tool_index import (  # noqa: E402
    KIND_CLASS,
    KIND_CONST,
    KIND_FUNC,
    KIND_METHOD,
    Symbol,
    scan,
)

SKIP_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "node_modules", ".tox", "build", "dist",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".idea", ".vscode", "site-packages",
    ".eggs", "htmlcov", "data", "assets", "downloads", "tmp", "test_sessions",
}
SKIP_FILES = {"test_tor.py"}
SKIP_EXT = {".db", ".sqlite", ".sqlite3", ".pyc", ".bak"}
CODE_EXT = {".py", ".sh", ".toml", ".ini", ".cfg", ".yml", ".yaml", ".json"}
ASSET_EXT = {
    ".glb", ".gltf", ".fbx", ".obj", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg",
    ".ico", ".mp3", ".wav", ".ogg", ".mp4", ".webm", ".woff", ".woff2", ".ttf",
    ".gbnf", ".gguf", ".bin", ".onnx", ".safetensors", ".css", ".html",
}
DATA_EXT = {".md", ".txt", ".csv", ".jsonl", ".json", ".yaml", ".yml", ".toml", ".db", ".sqlite"}
MAX_SYMBOL_ROWS = 400
MAX_EDGE_ROWS = 400


# --------------------------------------------------------------------------- walk


def _iter_files(root: Path):
    """Yield paths under root, pruning SKIP_DIRS and dot-directories."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in SKIP_DIRS and not d.startswith(".") and not d.endswith(".egg-info")
        )
        for fn in sorted(filenames):
            if fn.startswith(".") or fn in SKIP_FILES or Path(fn).suffix.lower() in SKIP_EXT:
                continue
            yield Path(dirpath) / fn


def _rel(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


# ------------------------------------------------------------------- imports


def _module_name(root: Path, rel: str) -> str:
    """Map a file path to an importable module dotted name (best effort)."""
    if rel.endswith("__init__.py"):
        rel = rel[: -len("__init__.py")].rstrip("/")
    stem = rel[:-3] if rel.endswith(".py") else rel
    parts = [p for p in stem.split("/") if p]
    return ".".join(parts)


def _import_edges(root: Path, modules: dict) -> dict:
    """rel_path -> sorted list of local module dotted names it imports."""
    known = {mod["name"] for mod in modules.values() if mod["path"].endswith(".py")}
    # Include top-level package names for implicit namespace packages (core/, engine/, ui/, scripts/).
    pkg_heads = {name.split(".", 1)[0] for name in known if "." in name}
    edges: dict[str, list] = {}
    for rel in sorted(mod for mod in modules if mod.endswith(".py")):
        src = (root / rel).read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(src)
        except SyntaxError:
            edges[rel] = []
            continue
        seen = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = _parent_pkg(rel, node.level) if node.level else ""
                mod = node.module or ""
                names = [f"{base}.{mod}" if base and mod else (base or mod)]
            else:
                continue
            for name in names:
                if not name:
                    continue
                head = name.split(".")[0]
                if (head in known or head in pkg_heads) and name not in seen:
                    seen.add(name)
        edges[rel] = sorted(seen)
    return edges


def _parent_pkg(rel: str, level: int) -> str:
    parts = rel.split("/")[:-1]
    if level > 1:
        parts = parts[: -(level - 1)]
    return ".".join(parts)


def _resolve(edges: dict, modules: dict) -> dict:
    """Map imported dotted names back onto concrete module file paths."""
    by_name = {mod["name"]: rel for rel, mod in modules.items()}
    out: dict[str, list] = {}
    for rel, deps in edges.items():
        targets = []
        for dep in deps:
            target = by_name.get(dep)
            if target is None:
                # longest prefix match (package import)
                parts = dep.split(".")
                for i in range(len(parts), 0, -1):
                    target = by_name.get(".".join(parts[:i]))
                    if target:
                        break
            if target and target != rel:
                targets.append(target)
        out[rel] = sorted(set(targets))
    return out


# ------------------------------------------------------------------ inventory


def _inventory(root: Path) -> dict:
    assets, data = {}, {}
    for path in _iter_files(root):
        rel = _rel(root, path)
        ext = path.suffix.lower()
        if ext in ASSET_EXT:
            assets.setdefault(ext, []).append(rel)
        elif ext in DATA_EXT:
            data.setdefault(ext, []).append(rel)
    return {"assets": assets, "data": data}


# ------------------------------------------------------------------- scan all


def scan_modules(root) -> dict:
    """Full index of a repository: modules, symbols, imports, entries, assets."""
    root = Path(root)
    syms = {
        rel: items
        for rel, items in scan(root).items()
        if not any(p in SKIP_DIRS or p.startswith(".") or p.endswith(".egg-info") for p in Path(rel).parts[:-1])
        and Path(rel).name not in SKIP_FILES
        and Path(rel).suffix.lower() not in SKIP_EXT
    }
    modules: dict[str, dict] = {}
    for rel, items in syms.items():
        modules[rel] = {
            "path": rel,
            "name": _module_name(root, rel),
            "symbols": items,
            "classes": [s for s in items if s.kind == KIND_CLASS],
            "methods": [s for s in items if s.kind == KIND_METHOD],
            "functions": [s for s in items if s.kind == KIND_FUNC],
            "consts": [s for s in items if s.kind == KIND_CONST],
            "lines": _count_lines(root / rel),
            "doc": _module_doc(root / rel),
        }
    # Include remaining files (non-python assets/docs and import-only .py scripts/__init__.py)
    for path in _iter_files(root):
        rel = _rel(root, path)
        if rel not in modules:
            modules[rel] = {
                "path": rel,
                "name": rel,
                "symbols": [],
                "classes": [], "methods": [], "functions": [], "consts": [],
                "lines": _count_lines(path),
                "doc": "",
            }
    edges = _resolve(_import_edges(root, modules), modules)
    for rel, mod in modules.items():
        mod["imports"] = edges.get(rel, [])
        mod["imported_by"] = sorted(r for r, deps in edges.items() if rel in deps)
    return {
        "root": str(root),
        "modules": modules,
        "edges": edges,
        "entrypoints": _entrypoints(root, modules),
        "inventory": _inventory(root),
        "stats": {
            "files": len(modules),
            "py_files": len(syms),
            "symbols": sum(len(m["symbols"]) for m in modules.values()),
            "edges": sum(len(d) for d in edges.values()),
        },
    }


def _count_lines(path: Path) -> int:
    try:
        with path.open("rb") as fh:
            return sum(1 for _ in fh)
    except OSError:
        return 0


def _module_doc(path: Path) -> str:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (SyntaxError, OSError):
        return ""
    doc = ast.get_docstring(tree) or ""
    return " ".join(doc.split())[:200]


def _entrypoints(root: Path, modules: dict) -> dict:
    """Runnable entry points: ``main``-style callables and ``if __name__`` blocks."""
    hits = []
    for rel, mod in sorted(modules.items()):
        for s in mod["symbols"]:
            if s.kind in (KIND_CLASS, KIND_CONST):
                continue
            if s.name in ("main", "boot", "mount", "cli", "run"):
                hits.append((rel, s))
    mains = []
    for rel in sorted(modules):
        if rel.endswith(".py") and "if __name__" in _read(root, rel):
            mains.append(rel)
    return {"callables": hits, "main_blocks": mains}


def _read(root: Path, rel: str) -> str:
    try:
        return (Path(root) / rel).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


# -------------------------------------------------------------------- render


def render_markdown(index) -> str:
    """Render a scan_modules() index into the CODEMAP.md document body."""
    root = index.get("root", ".")
    modules = index["modules"]
    stats = index["stats"]
    L = [
        "# Codebase Map",
        "",
        f"Root: `{root}` — {stats['files']} files, {stats['py_files']} Python files, "
        f"{stats['symbols']} symbols, {stats['edges']} internal import edges.",
        "",
        "Generated by `gintools/mapgen.py` (`python3 -m gintools.mapgen .`).",
        "",
        "## Module tree",
        "",
        _tree(modules),
        "",
        "## Entry points",
        "",
        "| module | entrypoint | signature | lines |",
        "| --- | --- | --- | --- |",
    ]
    entries = index.get("entrypoints", {})
    for rel, s in entries.get("callables", []):
        sig = (s.signature or "-").replace("|", "\\|")
        L.append(f"| {rel} | {s.name} | `{sig}` | {s.start}-{s.end} |")
    if entries.get("main_blocks"):
        L.append("")
        L.append("`if __name__ == \"__main__\"` blocks: " + ", ".join(f"`{r}`" for r in entries["main_blocks"]))
    L += ["", "## Package overview", "", "| module | lines | summary |", "| --- | --- | --- |"]
    for rel, mod in sorted(modules.items()):
        if not rel.endswith(".py"):
            continue
        doc = (mod.get("doc") or "-").replace("|", "\\|")
        L.append(f"| `{rel}` | {mod['lines']} | {doc} |")
    L += ["", "## Dependency edges (internal imports)", ""]
    edges = index.get("edges", {})
    rows = [(rel, deps) for rel, deps in sorted(edges.items()) if deps]
    for rel, deps in rows[:MAX_EDGE_ROWS]:
        L.append(f"- `{rel}` → " + ", ".join(f"`{d}`" for d in deps))
    if len(rows) > MAX_EDGE_ROWS:
        L.append(f"- _{len(rows) - MAX_EDGE_ROWS} more edges omitted_")
    if not rows:
        L.append("_no internal imports detected_")
    L += ["", "## Symbol index", ""]
    rows = [(rel, mod) for rel, mod in sorted(modules.items()) if mod["symbols"]]
    for rel, mod in rows[:MAX_SYMBOL_ROWS]:
        L.append(f"### {rel}")
        L.append("")
        L.append("| kind | name | signature | lines |")
        L.append("| --- | --- | --- | --- |")
        for s in mod["symbols"]:
            sig = (s.signature or "-").replace("|", "\\|")
            L.append(f"| {s.kind} | {s.name} | `{sig}` | {s.start}-{s.end} |")
        L.append("")
    if len(rows) > MAX_SYMBOL_ROWS:
        L.append(f"_{len(rows) - MAX_SYMBOL_ROWS} modules omitted; run "
                 "`python3 -m gintools.tool_index . docs/CODEBASE_MAP.md` for the full list._")
    inv = index.get("inventory", {})
    L += ["", "## Data & asset inventory", ""]
    for label, key in (("Assets", "assets"), ("Data/docs", "data")):
        L.append(f"### {label}")
        L.append("")
        for ext in sorted(inv.get(key, {})):
            files = inv[key][ext]
            shown = ", ".join(f"`{f}`" for f in files[:20])
            more = f" (+{len(files) - 20} more)" if len(files) > 20 else ""
            L.append(f"- `{ext}`: {len(files)} — {shown}{more}")
        L.append("")
    return "\n".join(L)


def _tree(modules: dict) -> str:
    """Nested directory tree of all module paths."""
    root: dict = {}
    for rel in sorted(modules):
        node = root
        parts = rel.split("/")
        for p in parts[:-1]:
            node = node.setdefault(p + "/", {})
        node[parts[-1]] = None
    lines = ["```"]

    def walk(node: dict, depth: int) -> None:
        for name, child in node.items():
            lines.append("  " * depth + name)
            if child:
                walk(child, depth + 1)

    walk(root, 0)
    lines.append("```")
    return "\n".join(lines)


# ----------------------------------------------------------------------- main


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description="Generate docs/CODEMAP.md for a repository.")
    ap.add_argument("root", nargs="?", default=".", help="repository root (default: .)")
    ap.add_argument("-o", "--out", default="docs/CODEMAP.md", help="output markdown path")
    args = ap.parse_args(argv)
    root = Path(args.root)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_markdown(scan_modules(root)), encoding="utf-8")
    # second pass so the freshly-written CODEMAP.md itself is included
    out.write_text(render_markdown(scan_modules(root)), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
