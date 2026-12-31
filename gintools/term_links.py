"""Clickable OSC 8 Terminal Hyperlinks (`gintools/term_links.py`).

Wraps local paths (`file://...`) and URLs in standard **OSC 8** escape sequences supported by
Kitty, WezTerm, Ghostty, iTerm2, foot, Alacritty (>=0.11), and VS Code — degrading cleanly
to plain text whenever stdout is redirected, piped, or running in a dumb terminal!
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import sys
import urllib.parse

_OSC_SUPPORTED_TERMS = ("kitty", "wezterm", "ghostty", "iterm", "vscode", "foot", "alacritty", "xterm")
_FILE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_/:])(/(?:tmp|home|var|opt|etc)/[^\s\"'`,;)>\]\}]+)")


def supports_osc8(*, force: bool | None = None) -> bool:
    """Return True when the current terminal supports clickable OSC 8 hyperlinks."""
    if force is not None:
        return bool(force)
    if os.environ.get("NO_COLOR") or os.environ.get("GIN_NO_HYPERLINKS") == "1":
        return False
    if os.environ.get("GIN_HYPERLINKS") == "1":
        return True
    try:
        if not sys.stdout.isatty():
            return False
    except Exception:
        return False
    env_hint = " ".join([
        os.environ.get("TERM", ""),
        os.environ.get("TERM_PROGRAM", ""),
        os.environ.get("KITTY_WINDOW_ID", ""),
        os.environ.get("WEZTERM_EXECUTABLE", ""),
        os.environ.get("WT_SESSION", ""),
    ]).lower()
    if env_hint.strip() == "dumb":
        return False
    return any(tok in env_hint for tok in _OSC_SUPPORTED_TERMS) or bool(os.environ.get("WT_SESSION"))


def path_to_file_url(path: str | Path) -> str:
    """Convert a local filesystem path into a properly encoded `file://` URL."""
    raw = str(path).strip()
    if raw.startswith(("http://", "https://", "file://")):
        return raw
    try:
        resolved = str(Path(raw).expanduser().resolve())
    except Exception:
        resolved = raw
    return "file://" + urllib.parse.quote(resolved, safe="/:@-._~")


def term_link(label: str, target: str | Path, *, force: bool | None = None) -> str:
    """Format `label` as a clickable OSC 8 hyperlink pointing to `target` (plain text if unsupported)."""
    if not target or not supports_osc8(force=force):
        return label
    url = path_to_file_url(target)
    return f"\x1b]8;;{url}\x1b\\{label}\x1b]8;;\x1b\\"


def linkify_paths(text: str, *, force: bool | None = None, basename_only: bool = False) -> str:
    """Replace absolute local paths in `text` with clickable OSC 8 hyperlinks."""
    if not text or not supports_osc8(force=force):
        return text

    def _repl(m: re.Match[str]) -> str:
        raw = m.group(1)
        label = Path(raw).name if basename_only else raw
        return term_link(label, raw, force=True)

    return _FILE_TOKEN_RE.sub(_repl, text)
