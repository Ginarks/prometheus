"""Optional bubblewrap (bwrap) workspace isolation helpers for shell commands."""

from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path
import shutil


def is_bwrap_available() -> bool:
    """Return True when the bubblewrap binary is installed on PATH."""
    return bool(shutil.which("bwrap"))


def build_bwrap_argv(
    inner_argv: Sequence[str],
    *,
    cwd: str | Path | None = None,
    hide_sensitive: bool = True,
) -> list[str]:
    """Wrap inner_argv inside a read-only root + writable workspace bwrap sandbox."""
    cwd_path = Path(os.path.expanduser(str(cwd or os.getcwd()))).resolve()
    argv: list[str] = [
        "bwrap",
        "--die-with-parent",
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
    ]
    if hide_sensitive:
        home = Path.home().resolve()
        for rel_dir in (".ssh", ".gnupg", ".aws"):
            cand = home / rel_dir
            if cand.is_dir() and cwd_path != cand and not cwd_path.is_relative_to(cand):
                argv.extend(["--tmpfs", str(cand)])
        env_file = home / ".gintools" / ".env"
        if env_file.is_file():
            argv.extend(["--ro-bind", "/dev/null", str(env_file)])

    argv.extend(["--bind", str(cwd_path), str(cwd_path), "--chdir", str(cwd_path), "--"])
    argv.extend(str(a) for a in inner_argv)
    return argv
