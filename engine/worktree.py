"""Isolated detached git worktree sandboxes for safe brownfield execution."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


@dataclass
class WorktreeSession:
    """Tracks an isolated detached git worktree mapped back to its origin repo."""

    repo_root: Path
    worktree_root: Path
    orig_cwd: Path
    effective_cwd: Path
    active: bool = True


_CACHE_DIR_NAMES = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
_CACHE_SUFFIXES = frozenset({".pyc", ".pyo"})
_SCRATCH_SCRIPT_PREFIXES = ("smoke_", "check_step", "tmp_", "_smoke_")


def _is_ignored_cache_path(rel_path: str) -> bool:
    p = Path(rel_path)
    if p.suffix.lower() in _CACHE_SUFFIXES:
        return True
    return any(part in _CACHE_DIR_NAMES for part in p.parts)


def _is_scratch_smoke_file(rel_path: str) -> bool:
    p = Path(rel_path)
    return p.suffix.lower() == ".py" and p.name.startswith(_SCRATCH_SCRIPT_PREFIXES) and "tests" not in p.parts


def _list_worktree_untracked(wt_root: Path) -> list[str]:
    proc = _run_git(wt_root, "ls-files", "--others", "--exclude-standard")
    if proc.returncode != 0:
        return []
    return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip() and not _is_ignored_cache_path(ln.strip())]


def _run_git(cwd: Path, *args: str, input_bytes: bytes | None = None, text: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        input=input_bytes,
        capture_output=True,
        text=text,
        timeout=10.0,
    )


def create_worktree_sandbox(target_cwd: str | Path) -> WorktreeSession:
    """Create a detached git worktree from HEAD for target_cwd and return mapped paths."""
    orig = Path(os.path.expanduser(str(target_cwd or "."))).resolve()
    if not orig.is_dir():
        raise RuntimeError(f"worktree cwd does not exist: {orig}")

    top = _run_git(orig, "rev-parse", "--show-toplevel")
    if top.returncode != 0 or not top.stdout.strip():
        raise RuntimeError(f"not inside a git repository: {orig}")
    repo_root = Path(top.stdout.strip()).resolve()

    try:
        rel_sub = orig.relative_to(repo_root)
    except ValueError:
        rel_sub = Path(".")

    wt_dir = Path(tempfile.mkdtemp(prefix="gin_wt_"))
    shutil.rmtree(wt_dir, ignore_errors=True)
    added = _run_git(repo_root, "worktree", "add", "--detach", str(wt_dir), "HEAD")
    if added.returncode != 0:
        shutil.rmtree(wt_dir, ignore_errors=True)
        err = (added.stderr or added.stdout or "git worktree add failed").strip()
        raise RuntimeError(err)

    effective = (wt_dir / rel_sub).resolve()
    return WorktreeSession(
        repo_root=repo_root,
        worktree_root=wt_dir.resolve(),
        orig_cwd=orig,
        effective_cwd=effective,
    )


def worktree_has_changes(wt: WorktreeSession) -> bool:
    """Return True when the detached worktree has tracked changes or non-cache untracked files."""
    if not wt.active or not wt.worktree_root.is_dir():
        return False
    df = _run_git(wt.worktree_root, "diff", "--name-only", "HEAD")
    if df.returncode == 0 and df.stdout.strip():
        return True
    return bool(_list_worktree_untracked(wt.worktree_root))


def worktree_diff_summary(wt: WorktreeSession) -> str:
    """Return compact git status + diff --stat summary for the detached worktree."""
    if not wt.active or not wt.worktree_root.is_dir():
        return "(worktree inactive)"
    st = _run_git(wt.worktree_root, "status", "--short")
    df = _run_git(wt.worktree_root, "diff", "--stat", "--no-color")
    parts: list[str] = []
    if st.stdout.strip():
        status_lines = [
            ln
            for ln in st.stdout.splitlines()
            if ln.strip() and not _is_ignored_cache_path(ln[3:].strip().rstrip("/"))
        ]
        if status_lines:
            parts.append("\n".join(status_lines))
    if df.stdout.strip():
        parts.append(df.stdout.strip())
    return "\n".join(parts) if parts else "(clean: no changes)"


def apply_worktree_changes(wt: WorktreeSession) -> str:
    """Apply tracked diffs and copy new non-cache untracked files from worktree back into origin repo."""
    if not wt.active or not wt.worktree_root.is_dir():
        return "error: worktree is not active"
    if not worktree_has_changes(wt):
        return "worktree has no changes to apply"

    patch_proc = _run_git(wt.worktree_root, "diff", "--binary", "HEAD", text=False)
    if patch_proc.returncode != 0:
        return f"error: git diff failed: {(patch_proc.stderr or b'').decode('utf-8', errors='replace').strip()}"

    patch_bytes = patch_proc.stdout or b""
    applied_items: list[str] = []
    untracked = _list_worktree_untracked(wt.worktree_root)
    keep_untracked = [rel for rel in untracked if not _is_scratch_smoke_file(rel)]
    skipped_scratch = [rel for rel in untracked if _is_scratch_smoke_file(rel)]

    if patch_bytes:
        chk = _run_git(wt.repo_root, "apply", "--check", input_bytes=patch_bytes, text=False)
        if chk.returncode != 0:
            err = (chk.stderr or chk.stdout or b"git apply --check failed").decode("utf-8", errors="replace").strip()
            return f"error: patch conflict against origin repo: {err}"

    for rel in keep_untracked:
        if (wt.repo_root / rel).exists():
            return f"error: untracked target already exists in origin repo: {rel}"

    if patch_bytes:
        ap = _run_git(wt.repo_root, "apply", input_bytes=patch_bytes, text=False)
        if ap.returncode != 0:
            err = (ap.stderr or ap.stdout or b"git apply failed").decode("utf-8", errors="replace").strip()
            return f"error: git apply failed: {err}"
        applied_items.append(f"tracked patch ({len(patch_bytes)}B)")

    for rel in keep_untracked:
        src = wt.worktree_root / rel
        dst = wt.repo_root / rel
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            applied_items.append(f"+ {rel}")
    for rel in skipped_scratch:
        applied_items.append(f"skipped scratch {rel}")

    return "applied to origin repo: " + (", ".join(applied_items) or "done")


def remove_worktree_sandbox(wt: WorktreeSession, *, force: bool = True) -> bool:
    """Detach and delete the worktree directory cleanly."""
    if not wt.active:
        return True
    args = ["worktree", "remove"]
    if force:
        args.append("--force")
    args.append(str(wt.worktree_root))
    res = _run_git(wt.repo_root, *args)
    if wt.worktree_root.exists():
        shutil.rmtree(wt.worktree_root, ignore_errors=True)
    _run_git(wt.repo_root, "worktree", "prune")
    wt.active = False
    return res.returncode == 0 or not wt.worktree_root.exists()
