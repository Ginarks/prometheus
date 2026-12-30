"""Non-blocking cbreak terminal I/O with sticky bottom prompt, history, and Tab completion."""

from __future__ import annotations

import atexit
import base64
import codecs
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
import io
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess
import sys
try:
    import termios  # type: ignore[import-not-found]
    import tty  # type: ignore[import-not-found]
except ImportError:
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]
import threading
from typing import Any
import unicodedata

from rich.console import Console

from core.config import load_runtime_config
from engine.cmd_registry import complete_slash_line, complete_slash_with_hints
from engine.keybinds import DEFAULT_KEYBINDS, KeymapBindings, translate_ex_command
from ui.tui import DEFAULT_HISTORY_PATH

_ANSI_SGR_RE = re.compile(r"\x1b\[[0-9;]*m")
_ANSI_ALL_RE = re.compile(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
_KITTY_APC_PREFIX_RE = re.compile(r"^(?:\x1b_G[^\x1b]*\x1b\\)+")
_KITTY_IMG_ID_RE = re.compile(r"\bi=(\d+)\b")
_KITTY_CELL_FG_RE = re.compile(r"\x1b\[38;2;(\d+);(\d+);(\d+)m[^\n\x1b]*\U0010EEEE")


def _split_gfx_upload_prefix(payload: str) -> tuple[str, list[str], int | None]:
    """Separate leading Kitty APC upload chunks (`U=1` virtual payload) from grid lines."""
    raw = str(payload or "")
    m = _KITTY_APC_PREFIX_RE.match(raw)
    if not m:
        lines = [ln for ln in raw.rstrip("\r\n").splitlines() if ln]
        return "", lines, None
    upload_seq = m.group(0)
    rest = raw[m.end() :]
    lines = [ln for ln in rest.rstrip("\r\n").splitlines() if ln]
    m_id = _KITTY_IMG_ID_RE.search(upload_seq)
    img_id = int(m_id.group(1)) if m_id else None
    return upload_seq, lines, img_id


def _copy_to_system_clipboard(text: str, raw_write: Callable[[str], None] | None = None) -> bool:
    """Copy `text` to OS clipboard via wl-copy / xclip / xsel and optional OSC 52 escape."""
    copied = False
    if raw_write is not None and text:
        try:
            b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
            raw_write(f"\x1b]52;c;{b64}\x07")
            copied = True
        except Exception:
            pass
    cmds: list[list[str]] = []
    if shutil.which("termux-clipboard-set"):
        cmds.append(["termux-clipboard-set"])
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-copy"):
        cmds.append(["wl-copy"])
    if shutil.which("xclip"):
        cmds.append(["xclip", "-selection", "clipboard"])
    if shutil.which("xsel"):
        cmds.append(["xsel", "--clipboard", "--input"])
    if shutil.which("wl-copy") and ["wl-copy"] not in cmds:
        cmds.append(["wl-copy"])
    for cmd in cmds:
        try:
            proc = subprocess.run(cmd, input=text, text=True, capture_output=True, timeout=2.0)
            if proc.returncode == 0:
                return True
        except (OSError, subprocess.TimeoutExpired):
            continue
    return copied


def _visible_len(text: str) -> int:
    return len(_ANSI_SGR_RE.sub("", text or ""))


def _char_cells(ch: str) -> int:
    if not ch or unicodedata.combining(ch) or unicodedata.category(ch) == "Cf":
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _display_width(text: str) -> int:
    return sum(_char_cells(ch) for ch in _ANSI_SGR_RE.sub("", text or ""))


def _slice_display_window(line_text: str, cur_idx: int, avail: int) -> tuple[str, int]:
    """Slice `line_text` around char index `cur_idx` to fit `avail` terminal cells, returning `(vis, cursor_cells)`."""
    cap = max(1, int(avail))
    idx = max(0, min(len(line_text), int(cur_idx)))
    # Measure cell widths before each char to scroll horizontally cleanly.
    prefix_cells: list[int] = [0]
    total = 0
    for ch in line_text:
        total += _char_cells(ch)
        prefix_cells.append(total)
    cur_cells = prefix_cells[idx]
    target_start_cells = max(0, cur_cells - cap)
    start_i = 0
    while start_i < idx and prefix_cells[start_i] < target_start_cells:
        start_i += 1
    end_i = start_i
    end_cell_limit = prefix_cells[start_i] + cap
    while end_i < len(line_text) and prefix_cells[end_i + 1] <= end_cell_limit:
        end_i += 1
    return line_text[start_i:end_i], max(0, cur_cells - prefix_cells[start_i])


def _clip_plain_text(text: str, max_cols: int) -> str:
    """Flatten whitespace, strip ANSI escapes, and clip text safely to `max_cols`."""
    flat = " ".join(_ANSI_ALL_RE.sub("", str(text or "")).split())
    cap = max(1, int(max_cols))
    if len(flat) <= cap:
        return flat
    if cap >= 6:
        return flat[: cap - 3] + "..."
    return flat[:cap]


def _clip_ansi_text(text: str, max_cols: int) -> str:
    """Clip text to `max_cols` visible columns while preserving ANSI SGR colors and resetting cleanly."""
    cap = max(1, int(max_cols))
    raw = str(text or "")
    if "\x1b" not in raw:
        return raw[:cap]
    out: list[str] = []
    vis = 0
    i = 0
    n = len(raw)
    saw_sgr = False
    while i < n:
        if raw[i] == "\x1b":
            m = _ANSI_ALL_RE.match(raw, i)
            if m:
                seq = m.group(0)
                if seq.startswith("\x1b[") and seq.endswith("m"):
                    out.append(seq)
                    saw_sgr = True
                i = m.end()
                continue
        if vis >= cap and not unicodedata.combining(raw[i]):
            break
        out.append(raw[i])
        if not unicodedata.combining(raw[i]):
            vis += 1
        i += 1
    if saw_sgr and (not out or out[-1] != "\x1b[0m"):
        out.append("\x1b[0m")
    return "".join(out)


def _wrap_ansi_line(colored: str, avail: int) -> list[tuple[str, str]]:
    """Soft-wrap one ANSI-colored line to `avail` display cells without dropping text or breaking SGR colors.

    Returns a list of `(plain_chunk, colored_chunk)` tuples. Image/Kitty rows pass through untouched.
    """
    cap = max(8, int(avail))
    raw = str(colored or "")
    if "\U0010EEEE" in raw or "\U0010eeee" in raw or "\x1b[48;2;" in raw:
        return [(_ANSI_ALL_RE.sub("", raw), raw)]
    plain_full = _ANSI_ALL_RE.sub("", raw)
    if _display_width(plain_full) <= cap:
        return [(plain_full, raw)]

    chunks: list[tuple[str, str]] = []
    cur_c: list[str] = []
    cur_p: list[str] = []
    cur_w = 0
    active_sgr: list[str] = []
    last_space_idx = -1
    last_space_p_idx = -1
    last_space_w = 0

    def _emit_chunk(end_c: int, end_p: int, skip_c: int = 0, skip_p: int = 0) -> None:
        c_part = "".join(cur_c[:end_c])
        p_part = "".join(cur_p[:end_p])
        if active_sgr and not c_part.endswith("\x1b[0m"):
            c_part += "\x1b[0m"
        chunks.append((p_part, c_part))
        rem_c = cur_c[end_c + skip_c :]
        rem_p = cur_p[end_p + skip_p :]
        cur_c.clear()
        cur_p.clear()
        cur_c.extend(active_sgr)
        cur_c.extend(rem_c)
        cur_p.extend(rem_p)

    i = 0
    n = len(raw)
    while i < n:
        if raw[i] == "\x1b":
            m = _ANSI_ALL_RE.match(raw, i)
            if m:
                seq = m.group(0)
                if seq.startswith("\x1b[") and seq.endswith("m"):
                    cur_c.append(seq)
                    if seq in ("\x1b[0m", "\x1b[m"):
                        active_sgr.clear()
                    else:
                        active_sgr.append(seq)
                i = m.end()
                continue
        ch = raw[i]
        cw = _char_cells(ch)
        if cur_w + cw > cap and cur_p:
            if last_space_idx >= 0 and last_space_w >= max(4, cap // 3):
                _emit_chunk(last_space_idx, last_space_p_idx, skip_c=1, skip_p=1)
            else:
                _emit_chunk(len(cur_c), len(cur_p))
            cur_w = _display_width("".join(cur_p))
            last_space_idx = -1
            last_space_p_idx = -1
            last_space_w = 0
        if ch == " ":
            last_space_idx = len(cur_c)
            last_space_p_idx = len(cur_p)
            last_space_w = cur_w
        cur_c.append(ch)
        cur_p.append(ch)
        cur_w += cw
        i += 1

    if cur_p or not chunks:
        c_tail = "".join(cur_c)
        if active_sgr and not c_tail.endswith("\x1b[0m"):
            c_tail += "\x1b[0m"
        chunks.append(("".join(cur_p), c_tail))
    return chunks


def default_slash_completer(line_before_cursor: str, *, cwd: str | None = None) -> list[str]:
    """Return matching slash commands, subcommands, `@path` refs, or `/settings <key> <value>` options."""
    return complete_slash_line(line_before_cursor, cwd=cwd)


# Kept for external callers inspecting default leader keys; runtime lookups read KeymapBindings.
_VIM_LEADER_ACTIONS: dict[str, str] = dict(DEFAULT_KEYBINDS["leader"])


class AsyncTerminal:
    """Thread-safe cbreak terminal allowing typing while background tasks emit output above."""

    def __init__(
        self,
        *,
        in_stream: Any = None,
        out_stream: Any = None,
        console: Console | None = None,
        prompt_fn: Callable[[], str] | None = None,
        status_line_fn: Callable[[], str] | None = None,
        header_line_fn: Callable[[], str] | None = None,
        completer_fn: Callable[[str], list[str]] | None = None,
        cwd_fn: Callable[[], str] | None = None,
        history_path: str | os.PathLike[str] = DEFAULT_HISTORY_PATH,
        max_history: int = 500,
        persist_history: bool = True,
        keymap: str = "standard",
        keybinds: KeymapBindings | dict[str, Any] | None = None,
        on_resize_fn: Callable[[int, int], None] | None = None,
    ) -> None:
        self.in_stream = sys.stdin if in_stream is None else in_stream
        self.out_stream = sys.stdout if out_stream is None else out_stream
        self.console = console or Console(file=self.out_stream)
        self.prompt_fn = prompt_fn or (lambda: f"{load_runtime_config().prompt_label}> ")
        self.status_line_fn = status_line_fn
        self.header_line_fn = header_line_fn
        self.cwd_fn = cwd_fn
        self._uses_default_completer = completer_fn is None
        self.completer_fn = completer_fn or (
            lambda s: default_slash_completer(s, cwd=self.cwd_fn() if self.cwd_fn is not None else None)
        )
        self.on_resize_fn = on_resize_fn
        self.history_path = Path(history_path).expanduser()
        self.max_history = max_history
        self.persist_history = bool(persist_history)
        self.edit_mode: str = "vim" if str(keymap).strip().lower() in ("vim", "vi", "modal") else "standard"
        self.vim_state: str = "insert"
        self._vim_pending: str = ""
        self._keybinds: KeymapBindings = (
            keybinds if isinstance(keybinds, KeymapBindings) else KeymapBindings(keybinds or {})
        )
        self._search_query: str = ""
        self._search_dir: int = 1
        self._search_status: str = ""
        self._comp_open: bool = False
        self._comp_items: list[tuple[str, str]] = []
        self._comp_idx: int = -1
        self._comp_scroll: int = 0
        self._comp_from_colon: bool = False
        self._comp_drawn_rows: int = 0
        self._kill_buf: str = ""
        self._undo_buf: str = ""
        self._undo_cur: int = 0
        self._undo_stack: deque[tuple[str, int]] = deque(maxlen=64)
        self._in_paste: bool = False
        self._paste_buf: list[str] = []

        self._feed_lines: deque[str] = deque(maxlen=2000)
        self._feed_colored_lines: deque[str] = deque(maxlen=2000)
        self._render_items: deque[tuple[str, Any, str | None]] = deque(maxlen=400)
        self._gfx_uploads: dict[int, str] = {}
        self._gfx_live_ids: set[int] = set()
        self._view_lines: list[str] = []
        self._view_source: str = ""
        self._browsing_buffer: bool = False
        self._scroll_top: int = 0
        self._sel_anchor_line: int = 0
        self._sel_anchor_col: int = 0
        self._sel_cur_line: int = 0
        self._sel_cur_col: int = 0

        self._io_lock = threading.RLock()
        self._buf: list[str] = []
        self._cursor: int = 0
        self._esc_buf: str = ""
        self._in_esc: bool = False
        self._history: list[str] = []
        self._hist_idx: int = 0
        self._saved_draft: str = ""
        self._eof: bool = False
        self._stream_partial: str = ""
        self._last_stream_blank: bool = False

        self._fd: int | None = None
        self._orig_termios: list[Any] | None = None
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._active = False
        self._dock_active = False
        self._sync_depth = 0
        self._dock_input_rows = 1
        self._cols = 80
        self._rows = 24
        self._feed_top = 1
        self._feed_bottom = 22
        self._resize_pending = False
        self._prev_sigwinch: Any = None
        self._load_history()

    @property
    def is_tty(self) -> bool:
        if termios is None or tty is None:
            return False
        try:
            return (
                bool(self.in_stream.isatty())
                and bool(self.out_stream.isatty())
                and os.environ.get("TERM", "") != "dumb"
            )
        except Exception:
            return False

    @property
    def current_buffer(self) -> str:
        with self._io_lock:
            return "".join(self._buf)

    @property
    def cursor_pos(self) -> int:
        with self._io_lock:
            return self._cursor

    def _load_history(self) -> None:
        if not self.persist_history or not self.history_path.is_file():
            return
        try:
            lines = self.history_path.read_text(encoding="utf-8", errors="replace").splitlines()
            self._history = [ln for ln in lines if ln.strip()][-self.max_history :]
            self._hist_idx = len(self._history)
        except OSError:
            self._history = []

    def set_persist_history(self, enabled: bool) -> None:
        """Enable or disable persistent `.cli_history` loading/saving cleanly."""
        with self._io_lock:
            self.persist_history = bool(enabled)
            if not enabled:
                self._history.clear()
                self._hist_idx = 0
                self._saved_draft = ""

    def save_history(self) -> None:
        if not self.persist_history:
            return
        try:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            payload = "\n".join(self._history[-self.max_history :])
            if payload:
                payload += "\n"
            self.history_path.write_text(payload, encoding="utf-8")
        except OSError:
            pass

    def _get_term_size(self) -> tuple[int, int]:
        try:
            if hasattr(self.out_stream, "fileno"):
                sz = os.get_terminal_size(self.out_stream.fileno())
                return max(20, sz.columns), max(4, sz.lines)
        except OSError:
            pass
        sz = shutil.get_terminal_size(fallback=(80, 24))
        return max(20, sz.columns), max(4, sz.lines)

    def _handle_sigwinch(self, _signum: int, _frame: Any) -> None:
        self._resize_pending = True

    @property
    def scrollback_lines(self) -> list[str]:
        with self._io_lock:
            return list(self._view_lines) if self._view_lines else list(self._feed_lines)

    def get_feed_slice(self, start: int | None = None, end: int | None = None) -> str:
        """Return numbered 1-based lines from the active scrollback buffer for `@chat#L...` attachments."""
        with self._io_lock:
            lines = list(self._feed_lines)
        if not lines:
            return ""
        s_idx = max(0, (start - 1) if start is not None else max(0, len(lines) - 20))
        e_idx = min(len(lines), end if end is not None else s_idx + 20)
        return "\n".join(f"{i + 1}: {lines[i]}" for i in range(s_idx, e_idx))

    def _active_view_lines_locked(self) -> list[str]:
        return self._view_lines if self._view_lines else list(self._feed_lines)

    def _active_view_colored_lines_locked(self) -> list[str]:
        if self._view_lines:
            return self._view_lines
        if len(self._feed_colored_lines) == len(self._feed_lines):
            return list(self._feed_colored_lines)
        return list(self._feed_lines)

    def _active_view_source_locked(self) -> str:
        return self._view_source if self._view_lines else "chat"

    def _append_feed_pair_locked(self, plain_raw: str, colored_raw: str | None = None) -> None:
        plain = _ANSI_ALL_RE.sub("", str(plain_raw or "")).rstrip()
        colored = plain if colored_raw is None else str(colored_raw).rstrip()
        self._feed_lines.append(plain)
        self._feed_colored_lines.append(colored)

    def _record_feed_item_locked(self, item: Any, *, style: str | None = None) -> None:
        self._render_items.append(("item", item, style))
        use_term = bool(getattr(self.console, "is_terminal", False) or getattr(self.console, "_force_terminal", False))
        no_color = bool(getattr(self.console, "no_color", False))
        color_sys = getattr(self.console, "color_system", None)
        can_color = (not no_color) and (use_term or color_sys is not None)

        if isinstance(item, str):
            raw_lines = item.splitlines() or [""]
            if can_color and (style or "\x1b[" in item):
                for ln in raw_lines:
                    if style and "\x1b[" not in ln:
                        buf = io.StringIO()
                        tmp_con = Console(
                            file=buf,
                            width=max(20, self._cols),
                            force_terminal=use_term,
                            no_color=no_color,
                            color_system=color_sys,
                            legacy_windows=False,
                            soft_wrap=True,
                        )
                        tmp_con.print(ln, style=style, highlight=False, markup=False)
                        styled_parts = buf.getvalue().splitlines() or [ln]
                        for sp in styled_parts:
                            self._append_feed_pair_locked(_ANSI_ALL_RE.sub("", sp), sp)
                    else:
                        self._append_feed_pair_locked(ln, ln)
            else:
                for ln in raw_lines:
                    self._append_feed_pair_locked(ln)
            return

        buf = io.StringIO()
        tmp_con = Console(
            file=buf,
            width=max(20, self._cols - 2),
            force_terminal=use_term,
            no_color=no_color,
            color_system=None if no_color else color_sys,
            legacy_windows=False,
        )
        tmp_con.print(item)
        raw_lines = buf.getvalue().splitlines() or [""]
        for ln in raw_lines:
            self._append_feed_pair_locked(ln, ln if can_color else None)

    def _render_replay_lines_locked(self, cols: int) -> list[str]:
        """Re-render recent feed items wrapped cleanly to `cols` for resize recovery."""
        if not self._render_items:
            return list(self._feed_lines)
        out_lines: list[str] = []
        use_term = bool(getattr(self.console, "is_terminal", False) or getattr(self.console, "_force_terminal", False))
        no_color = bool(getattr(self.console, "no_color", False))
        color_sys = getattr(self.console, "color_system", None)
        for kind, payload, style in list(self._render_items)[-120:]:
            if kind == "raw_lines":
                for rln in str(payload or "").rstrip("\n").splitlines():
                    for _p, c_part in _wrap_ansi_line(rln, max(20, cols)):
                        out_lines.append(c_part)
                continue
            if kind == "raw_gfx":
                # Keep marker + reserve blank slot lines; graphics payload re-emits after text rows.
                out_lines.append(f"\x00RAW_GFX:{payload}\x00")
                continue
            buf = io.StringIO()
            tmp_con = Console(
                file=buf,
                width=max(20, cols),
                force_terminal=use_term,
                no_color=no_color,
                color_system=None if no_color else color_sys,
                legacy_windows=False,
            )
            if kind == "echo":
                plain_echo = _ANSI_ALL_RE.sub("", str(payload or ""))
                tmp_con.print(plain_echo, highlight=False, markup=False)
            elif isinstance(payload, str):
                tmp_con.print(payload, style=style, highlight=False, markup=False)
            else:
                tmp_con.print(payload)
            out_lines.extend(buf.getvalue().splitlines())
        return out_lines

    def _ensure_gfx_uploads_for_lines_locked(self, lines: list[str]) -> str:
        """Re-emit cached Kitty U=1 virtual uploads for visible placeholder lines after ED2 (`\\x1b[2J`)."""
        chunks: list[str] = []
        for ln in lines:
            if "\U0010EEEE" not in ln and "\U0010eeee" not in ln:
                continue
            for m in _KITTY_CELL_FG_RE.finditer(ln):
                img_id = (int(m.group(1)) << 16) | (int(m.group(2)) << 8) | int(m.group(3))
                if img_id in self._gfx_uploads and img_id not in self._gfx_live_ids:
                    chunks.append(self._gfx_uploads[img_id])
                    self._gfx_live_ids.add(img_id)
        return "".join(chunks)

    @contextmanager
    def _sync_frame_locked(self):
        """Wrap multi-step terminal repaints in one synchronized frame and always restore cursor visibility."""
        if not self._active:
            yield
            return
        outer = self._sync_depth == 0
        self._sync_depth += 1
        if outer:
            self._raw_write("\x1b[?2026h\x1b[?25l\x1b[?7l")
        try:
            yield
        finally:
            self._sync_depth = max(0, self._sync_depth - 1)
            if outer and self._sync_depth == 0:
                self._raw_write("\x1b[?7h\x1b[?25h\x1b[?2026l")

    def _replay_feed_locked(self) -> None:
        """Repaint the visible feed tail inside [_feed_top .. _feed_bottom] without artifacts."""
        if not (self._active and self._dock_active):
            return
        vp_h = max(1, self._feed_bottom - self._feed_top + 1)
        cols = max(20, self._cols)
        lines = self._render_replay_lines_locked(cols)
        with self._sync_frame_locked():
            if not lines:
                self._raw_write(f"\x1b[{self._feed_top};1H\x1b7")
                return
            keep_n = max(1, vp_h - 1) if vp_h >= 2 else 1
            tail = lines[-keep_n:]
            reupload = self._ensure_gfx_uploads_for_lines_locked(tail)
            out: list[str] = []
            if reupload:
                out.append(reupload)
            for row_off, raw_ln in enumerate(tail):
                term_row = self._feed_top + row_off
                if raw_ln.startswith("\x00RAW_GFX:") and raw_ln.endswith("\x00"):
                    gfx_payload = raw_ln[9:-1]
                    out.append(f"\x1b[{term_row};1H\x1b[2K{gfx_payload}\x1b[0m")
                else:
                    clipped_ln = _clip_ansi_text(raw_ln, cols)
                    out.append(f"\x1b[{term_row};1H\x1b[2K{clipped_ln}\x1b[0m")
            cursor_row = min(self._feed_bottom, self._feed_top + len(tail))
            out.append(f"\x1b[{cursor_row};1H\x1b7")
            self._raw_write("".join(out))

    def clear_feed(self) -> None:
        """Clear both rendered history and on-screen feed cleanly."""
        with self._io_lock:
            self._render_items.clear()
            self._feed_lines.clear()
            self._feed_colored_lines.clear()
            self._gfx_uploads.clear()
            self._gfx_live_ids.clear()
            self._stream_partial = ""
            self._last_stream_blank = False
            if self._active:
                self._raw_write("\x1b_Ga=d,d=a,q=2\x1b\\")
                self._setup_dock_locked(clear_screen=True)

    def _setup_dock_locked(self, *, clear_screen: bool) -> None:
        cols, rows = self._get_term_size()
        self._cols = cols
        self._rows = rows
        try:
            self.console.width = cols
        except Exception:
            pass
        if self.on_resize_fn is not None:
            try:
                self.on_resize_fn(cols, rows)
            except Exception:
                pass
        if clear_screen:
            self._render_items.clear()
        if rows < 6:
            if self._dock_active or clear_screen:
                self._raw_write("\x1b[r\x1b[2J\x1b[1;1H")
            self._dock_active = False
            self._feed_top = 1
            self._feed_bottom = rows
            if self._active:
                self._draw_dock_locked()
            return

        has_header = self.header_line_fn is not None and rows >= 8
        self._feed_top = 2 if has_header else 1
        want_rows = self._desired_input_rows_locked()
        self._dock_input_rows = want_rows
        self._feed_bottom = max(self._feed_top, rows - 1 - want_rows)
        self._dock_active = True

        # Reset DECSTBM first, clear entire screen cleanly so resized remnants cannot persist, then re-pin region.
        self._gfx_live_ids.clear()
        with self._sync_frame_locked():
            self._raw_write(
                f"\x1b[r\x1b[2J\x1b[{self._feed_top};{self._feed_bottom}r\x1b[{self._feed_top};1H\x1b7"
            )
            if not clear_screen:
                if self._browsing_buffer or self.vim_state in ("visual", "visual_line", "scroll"):
                    self._render_viewer_locked()
                    return
                self._replay_feed_locked()
            self._draw_dock_locked()

    def _sync_resize_locked(self) -> None:
        if not self._active:
            return
        cols, rows = self._get_term_size()
        if self._resize_pending or cols != self._cols or rows != self._rows:
            self._resize_pending = False
            self._setup_dock_locked(clear_screen=False)

    def enter(self) -> bool:
        """Put stdin into cbreak mode and pin the input dock at the bottom."""
        if not self.is_tty:
            return False
        try:
            fd = self.in_stream.fileno()
            orig = termios.tcgetattr(fd)
        except (AttributeError, OSError, ValueError) as exc:
            return False
        except Exception:
            return False
        self._fd = fd
        self._orig_termios = orig
        tty.setcbreak(fd)
        if hasattr(termios, "VSUSP"):
            try:
                attrs = termios.tcgetattr(fd)
                attrs[6][termios.VSUSP] = getattr(termios, "_POSIX_VDISABLE", 0)
                termios.tcsetattr(fd, termios.TCSADRAIN, attrs)
            except Exception:
                pass
        self._active = True
        atexit.register(self.restore)
        try:
            self._prev_sigwinch = signal.getsignal(signal.SIGWINCH)
            signal.signal(signal.SIGWINCH, self._handle_sigwinch)
        except (AttributeError, ValueError, RuntimeError):
            self._prev_sigwinch = None
        with self._io_lock:
            self._setup_dock_locked(clear_screen=True)
            self._raw_write("\x1b[?2004h")
        return True

    def restore(self) -> None:
        """Restore original terminal scroll region and termios settings safely."""
        with self._io_lock:
            if self._active:
                self._raw_write("\x1b[?7h\x1b[?25h\x1b[?2026l\x1b[?2004l")
            if self._active and self._dock_active:
                first_in = max(1, self._rows - max(1, self._dock_input_rows) + 1)
                sep_row = max(1, first_in - 1)
                clear_seq = f"\x1b[{sep_row};1H\x1b[2K"
                for r in range(first_in, self._rows + 1):
                    clear_seq += f"\x1b[{r};1H\x1b[2K"
                self._raw_write(f"{clear_seq}\x1b[r\x1b8\r\n")
                self._dock_active = False
                self._dock_input_rows = 1
            if self._prev_sigwinch is not None:
                try:
                    signal.signal(signal.SIGWINCH, self._prev_sigwinch)
                except (AttributeError, ValueError, RuntimeError):
                    pass
                self._prev_sigwinch = None
            if self._orig_termios is not None and self._fd is not None and termios is not None:
                try:
                    termios.tcsetattr(self._fd, termios.TCSADRAIN, self._orig_termios)
                except Exception:
                    pass
            self._active = False
            self._orig_termios = None

    def __enter__(self) -> AsyncTerminal:
        self.enter()
        return self

    def __exit__(self, *args: Any) -> None:
        try:
            self.flush_stream()
            self.save_history()
        finally:
            self.restore()

    def _raw_write(self, data: str) -> None:
        try:
            self.out_stream.write(data)
            self.out_stream.flush()
        except (KeyboardInterrupt, BrokenPipeError, OSError):
            pass

    def _buf_line_metrics(self) -> tuple[list[str], int, int]:
        """Split current buffer on newlines and return `(lines, cursor_line_idx, cursor_col)`."""
        text = "".join(self._buf)
        lines = text.split("\n")
        cur = max(0, min(len(text), self._cursor))
        before = text[:cur]
        line_idx = before.count("\n")
        last_nl = before.rfind("\n")
        col = cur if last_nl < 0 else (cur - last_nl - 1)
        return lines, line_idx, col

    def _current_line_bounds_locked(self) -> tuple[int, int]:
        """Return `[start_idx, end_idx)` offsets of the line containing `self._cursor`."""
        n = len(self._buf)
        cur = max(0, min(n, self._cursor))
        start = cur
        while start > 0 and self._buf[start - 1] != "\n":
            start -= 1
        end = cur
        while end < n and self._buf[end] != "\n":
            end += 1
        return start, end

    def _move_cursor_vertical_locked(self, delta: int) -> bool:
        """Move cursor up/down one line inside a multiline buffer; return False if at edge."""
        lines, line_idx, col = self._buf_line_metrics()
        if len(lines) <= 1:
            return False
        target_line = line_idx + delta
        if target_line < 0 or target_line >= len(lines):
            return False
        target_col = min(col, len(lines[target_line]))
        self._cursor = sum(len(lines[i]) + 1 for i in range(target_line)) + target_col
        return True

    def _desired_input_rows_locked(self) -> int:
        if not self._active or self._rows < 6:
            return 1
        line_count = self._buf.count("\n") + 1
        if line_count <= 1:
            return 1
        max_rows = min(6, max(2, (self._rows - self._feed_top - 3) // 2))
        return max(1, min(line_count, max_rows))

    @staticmethod
    def _sanitize_paste_text(raw: str) -> str:
        """Strip ANSI escapes, normalize line endings/tabs, and drop empty clipboard noise."""
        cleaned = _ANSI_ALL_RE.sub("", str(raw or ""))
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
        cleaned = "".join(ch for ch in cleaned if ch == "\n" or ord(ch) >= 32)
        cleaned = cleaned.rstrip("\n")
        # Strip leading empty lines while preserving horizontal indentation on content lines.
        lines = cleaned.split("\n")
        while lines and not lines[0].strip():
            lines.pop(0)
        return "\n".join(lines)

    def _insert_paste_text_locked(self, raw_paste: str) -> None:
        """Insert sanitized pasted text into `_buf`, ignoring empty clipboard payloads."""
        pasted = self._sanitize_paste_text(raw_paste)
        if not pasted or not pasted.strip():
            return
        if self.vim_state in ("command", "search"):
            pasted = " ".join(pasted.splitlines()).strip()
            if not pasted:
                return
        elif self.vim_state in ("normal", "visual", "visual_line", "scroll"):
            if self._browsing_buffer or self._view_lines:
                self._exit_viewer_locked(next_state="insert")
            elif self.edit_mode == "vim":
                self.vim_state = "insert"
        self._snapshot_undo_locked()
        chars = list(pasted)
        self._buf[self._cursor : self._cursor] = chars
        self._cursor += len(chars)

    def _draw_dock_locked(self) -> None:
        """Draw separator + horizontally/vertically clipped 1..N-row input dock pinned at bottom."""
        if not self._active:
            return
        prompt = self.prompt_fn()
        if not self._dock_active:
            with self._sync_frame_locked():
                text = "".join(self._buf)
                self._raw_write(f"\r\x1b[2K{prompt}{text}")
                tail = _display_width("".join(self._buf[self._cursor :]))
                if tail > 0:
                    self._raw_write(f"\x1b[{tail}D")
            return

        lines, cur_line_idx, cur_col = self._buf_line_metrics()
        want_rows = self._desired_input_rows_locked()
        if want_rows != self._dock_input_rows:
            prev_bottom = self._feed_bottom
            self._dock_input_rows = want_rows
            self._feed_bottom = max(self._feed_top, self._rows - 1 - want_rows)
            with self._sync_frame_locked():
                self._raw_write(f"\x1b[{self._feed_top};{self._feed_bottom}r")
                if self._feed_bottom != prev_bottom and not (self._browsing_buffer or self.vim_state in ("visual", "visual_line", "scroll")):
                    for r in range(self._feed_top, self._rows + 1):
                        self._raw_write(f"\x1b[{r};1H\x1b[2K")
                    self._replay_feed_locked()

        first_input_row = max(self._feed_bottom + 2, self._rows - want_rows + 1)
        sep_row = max(1, first_input_row - 1)
        cols = max(20, self._cols)
        status_txt = ""
        if self.status_line_fn is not None:
            try:
                try:
                    raw_status = self.status_line_fn(cols)  # type: ignore[call-arg]
                except TypeError:
                    raw_status = self.status_line_fn()
                status_txt = " ".join(str(raw_status or "").split())
            except Exception:
                status_txt = ""
        if len(lines) > 1:
            ml_badge = f"{len(lines)}L · Alt+Enter nl · ^Z undo · ^U clear"
            status_txt = f"[{ml_badge}] {status_txt}".strip() if status_txt else f"[{ml_badge}]"
        if self.edit_mode == "vim":
            if self.vim_state == "visual":
                s1, e1 = sorted((self._sel_anchor_line + 1, self._sel_cur_line + 1))
                v_badge = f"V L{s1}" if s1 == e1 else f"V L{s1}-{e1}"
            elif self.vim_state == "visual_line":
                s1, e1 = sorted((self._sel_anchor_line + 1, self._sel_cur_line + 1))
                v_badge = f"V-LINE L{s1}" if s1 == e1 else f"V-LINE L{s1}-{e1}"
            elif self.vim_state == "command":
                v_badge = "CMD"
            elif self.vim_state == "search":
                tag = "FIND?" if self._search_dir < 0 else "FIND"
                v_badge = f"{tag} {self._search_status}".strip()
            elif self.vim_state == "normal":
                if self._browsing_buffer or self._view_lines:
                    src_tag = self._view_source or "chat"
                    v_badge = f"N {src_tag} L{self._sel_cur_line + 1}/{max(1, len(self._active_view_lines_locked()))}"
                else:
                    v_badge = "N"
                if self._vim_pending == "leader":
                    v_badge = f"{v_badge} <leader>"
                elif self._vim_pending:
                    v_badge = f"{v_badge} {self._vim_pending}"
                if self._search_status:
                    v_badge = f"{v_badge} [{self._search_status}]"
            else:
                v_badge = "I"
            status_txt = f"[{v_badge}] {status_txt}".strip() if status_txt else f"[{v_badge}]"
        elif self._browsing_buffer:
            v_badge = f"SCROLL L{self._sel_cur_line + 1}/{max(1, len(self._active_view_lines_locked()))}"
            status_txt = f"[{v_badge}] {status_txt}".strip() if status_txt else f"[{v_badge}]"
        if status_txt:
            max_lbl = max(4, cols - 6)
            clipped = _clip_plain_text(status_txt, max_lbl)
            lead = f"── {clipped} "
            fill = max(0, cols - _visible_len(lead))
            rule_bar = f"\x1b[2m── \x1b[0;36m{clipped}\x1b[0m \x1b[2m{'─' * fill}\x1b[0m"
        else:
            rule_bar = f"\x1b[2m{'─' * max(1, cols)}\x1b[0m"

        header_seq = ""
        if self._feed_top == 2 and self.header_line_fn is not None:
            hdr_txt = ""
            try:
                try:
                    raw_hdr = self.header_line_fn(cols)  # type: ignore[call-arg]
                except TypeError:
                    raw_hdr = self.header_line_fn()
                hdr_txt = raw_hdr or ""
            except Exception:
                hdr_txt = ""
            hdr_cap = max(4, cols - 2)
            hdr_vis = _clip_plain_text(hdr_txt, hdr_cap)
            pad_n = max(0, cols - _visible_len(hdr_vis) - 1)
            header_seq = f"\x1b[1;1H\x1b[1;37;44m\x1b[2K {hdr_vis}{' ' * pad_n}\x1b[0m"

        prompt_len = _display_width(prompt)
        avail0 = max(4, cols - prompt_len - 1)
        if want_rows == 1:
            line_text = lines[0]
            vis_text, cursor_cells = _slice_display_window(line_text, cur_col, avail0)
            cursor_col = max(1, min(cols, prompt_len + cursor_cells + 1))
            cursor_row = first_input_row
            rows_seq = f"\x1b[{first_input_row};1H\x1b[2K{prompt}{vis_text}"
        else:
            top_line = max(0, min(cur_line_idx, len(lines) - want_rows))
            if cur_line_idx >= top_line + want_rows:
                top_line = cur_line_idx - want_rows + 1
            cont_width = min(max(3, prompt_len), 6)
            if cont_width <= 3:
                cont_raw = ".. "[:cont_width]
            elif cont_width >= 6:
                cont_raw = "... │ "[:cont_width]
            else:
                cont_raw = "...".rjust(cont_width - 1) + " "
            cont_prefix = f"\x1b[2m{cont_raw}\x1b[0m"
            row_chunks: list[str] = []
            cursor_row = first_input_row + max(0, cur_line_idx - top_line)
            cursor_col = 1
            for offset in range(want_rows):
                l_idx = top_line + offset
                r_num = first_input_row + offset
                l_txt = lines[l_idx] if l_idx < len(lines) else ""
                p_str = prompt if l_idx == 0 else cont_prefix
                p_vis = prompt_len if l_idx == 0 else cont_width
                avail = max(4, cols - p_vis - 1)
                if l_idx == cur_line_idx:
                    vis_ln, cursor_cells = _slice_display_window(l_txt, cur_col, avail)
                    cursor_col = max(1, min(cols, p_vis + cursor_cells + 1))
                else:
                    vis_ln, _ = _slice_display_window(l_txt, 0, avail)
                row_chunks.append(f"\x1b[{r_num};1H\x1b[2K{p_str}{vis_ln}")
            rows_seq = "".join(row_chunks)

        with self._sync_frame_locked():
            self._raw_write(
                f"{header_seq}"
                f"\x1b[{sep_row};1H\x1b[2K{rule_bar}"
                f"{rows_seq}"
                f"\x1b[{cursor_row};{cursor_col}H"
            )

    def refresh_dock(self) -> None:
        """Check terminal size and redraw the pinned dock divider/prompt cleanly."""
        with self._io_lock:
            if not self._active:
                return
            self._sync_resize_locked()
            self._draw_dock_locked()

    def _redraw_prompt_locked(self) -> None:
        self._sync_resize_locked()
        self._draw_dock_locked()

    def redraw_prompt(self) -> None:
        with self._io_lock:
            self._redraw_prompt_locked()

    def write_above_prompt(self, item: Any, *, style: str | None = None) -> None:
        """Print text or a Rich renderable cleanly inside the middle feed region."""
        with self._io_lock:
            self._sync_resize_locked()
            self._last_stream_blank = isinstance(item, str) and not item.strip()
            self._record_feed_item_locked(item, style=style)
            if self._browsing_buffer or self.vim_state in ("visual", "visual_line", "scroll"):
                self._draw_dock_locked()
                return
            if self._active and self._dock_active:
                self._raw_write("\x1b8")
                if isinstance(item, str):
                    self.console.print(item, style=style, highlight=False, markup=False)
                else:
                    self.console.print(item)
                self._raw_write("\x1b7")
                if self._comp_open:
                    self._render_comp_menu_locked()
                else:
                    self._draw_dock_locked()
                return

            if self._active:
                self._raw_write("\r\x1b[2K")
            if isinstance(item, str):
                self.console.print(item, style=style, highlight=False, markup=False)
            else:
                self.console.print(item)
            if self._active:
                self._draw_dock_locked()

    def write_raw_above_prompt(self, payload: str) -> None:
        """Write raw ANSI/Kitty/iTerm2 graphics escape sequences cleanly inside the scroll region."""
        if not payload:
            return
        with self._io_lock:
            self._sync_resize_locked()
            self._last_stream_blank = False
            upload_seq, body_lines, kitty_id = _split_gfx_upload_prefix(payload)
            if upload_seq and body_lines:
                if kitty_id is not None:
                    self._gfx_uploads[kitty_id] = upload_seq
                    while len(self._gfx_uploads) > 24:
                        oldest = next(iter(self._gfx_uploads))
                        del self._gfx_uploads[oldest]
                        self._gfx_live_ids.discard(oldest)
                    if self._active:
                        self._raw_write(upload_seq)
                        self._gfx_live_ids.add(kitty_id)
                total_rows = len(body_lines)
                for r_idx, row_line in enumerate(body_lines):
                    label = f"  [preview image {r_idx + 1}/{total_rows}]"
                    self._feed_lines.append(label)
                    self._feed_colored_lines.append(row_line)
                self._render_items.append(("raw_lines", "\n".join(body_lines), None))
                cols_cap = max(8, self._cols)
                safe_lines = [_clip_ansi_text(ln, cols_cap) for ln in body_lines]
                block_text = "\r\n".join(safe_lines) + "\r\n"
                if self._browsing_buffer or self.vim_state in ("visual", "visual_line", "scroll"):
                    self._draw_dock_locked()
                    return
                if self._active and self._dock_active:
                    self._raw_write(f"\x1b[?2026h\x1b[?25l\x1b[?7l\x1b8{block_text}\x1b7\x1b[?7h\x1b[?25h\x1b[?2026l")
                    if self._comp_open:
                        self._render_comp_menu_locked()
                    else:
                        self._draw_dock_locked()
                    return
                if self._active:
                    self._raw_write("\r\x1b[2K")
                self._raw_write(block_text)
                if self._active:
                    self._draw_dock_locked()
                return

            is_raw_gfx = ("\x1b_G" in payload) or ("\x1b]1337" in payload) or ("\x1bPq" in payload)
            if is_raw_gfx:
                self._feed_lines.append("[inline preview rendered]")
                self._feed_colored_lines.append("\x1b[2m[inline preview rendered]\x1b[0m")
                self._render_items.append(("raw_gfx", payload, None))
            else:
                lines = str(payload).rstrip("\r\n").splitlines() or [str(payload).rstrip("\r\n")]
                for row_line in lines:
                    self._append_feed_pair_locked(row_line, row_line)
                self._render_items.append(("raw_lines", "\n".join(lines), None))
            if self._browsing_buffer or self.vim_state in ("visual", "visual_line", "scroll"):
                self._draw_dock_locked()
                return
            if self._active and self._dock_active:
                self._raw_write("\x1b8" + payload + "\x1b7")
                self._draw_dock_locked()
                return
            if self._active:
                self._raw_write("\r\x1b[2K")
            self._raw_write(payload)
            if self._active:
                self._draw_dock_locked()

    def write_stream_delta(self, delta: str) -> None:
        """Buffer streaming LLM tokens by newline and flush completed lines cleanly above prompt."""
        if not delta:
            return
        with self._io_lock:
            self._stream_partial += delta
            while "\n" in self._stream_partial:
                line, self._stream_partial = self._stream_partial.split("\n", 1)
                if not line.strip():
                    if self._last_stream_blank:
                        continue
                    self._last_stream_blank = True
                    self.write_above_prompt("")
                else:
                    self._last_stream_blank = False
                    self.write_above_prompt(line)

    def flush_stream(self) -> None:
        with self._io_lock:
            if self._stream_partial:
                rem = self._stream_partial
                self._stream_partial = ""
                if rem.strip() or not self._last_stream_blank:
                    self.write_above_prompt(rem.rstrip())

    def _record_history(self, line: str) -> None:
        cleaned = line.strip()
        if not cleaned or "\n" in cleaned:
            return
        if not self._history or self._history[-1] != cleaned:
            self._history.append(cleaned)
            if len(self._history) > self.max_history:
                self._history = self._history[-self.max_history :]
        self._hist_idx = len(self._history)

    def set_keymap(self, mode: str) -> str:
        """Switch line-editing keymap between 'standard' and 'vim' live."""
        norm = "vim" if str(mode or "").strip().lower() in ("vim", "vi", "modal") else "standard"
        with self._io_lock:
            self.edit_mode = norm
            self.vim_state = "insert"
            self._vim_pending = ""
            if self._active:
                self._redraw_prompt_locked()
        return norm

    def set_keybinds(self, keybinds: KeymapBindings | dict[str, Any] | None) -> None:
        """Update customizable keybinds at runtime without recreating the terminal."""
        with self._io_lock:
            self._keybinds = (
                keybinds if isinstance(keybinds, KeymapBindings) else KeymapBindings(keybinds or {})
            )
            self._vim_pending = ""
            if self._active:
                self._redraw_prompt_locked()

    def _snapshot_undo_locked(self) -> None:
        text = "".join(self._buf)
        cur = self._cursor
        self._undo_buf = text
        self._undo_cur = cur
        snap = (text, cur)
        if not self._undo_stack or self._undo_stack[-1] != snap:
            self._undo_stack.append(snap)

    def _undo_edit_locked(self) -> bool:
        """Restore the previous buffer snapshot (e.g. reverting a wrong paste in one keystroke)."""
        if self._undo_stack:
            prev_text, prev_cur = self._undo_stack.pop()
            self._buf = list(prev_text)
            self._cursor = max(0, min(len(self._buf), prev_cur))
            self._undo_buf = self._undo_stack[-1][0] if self._undo_stack else ""
            self._undo_cur = self._undo_stack[-1][1] if self._undo_stack else 0
            if self._comp_open:
                self._refresh_comp_menu_locked()
            return True
        if self._undo_buf or self._buf:
            self._buf = list(self._undo_buf)
            self._cursor = max(0, min(len(self._buf), self._undo_cur))
            self._undo_buf = ""
            self._undo_cur = 0
            if self._comp_open:
                self._refresh_comp_menu_locked()
            return True
        return False

    def _word_left(self, pos: int) -> int:
        i = pos
        while i > 0 and self._buf[i - 1].isspace():
            i -= 1
        while i > 0 and not self._buf[i - 1].isspace():
            i -= 1
        return i

    def _word_right(self, pos: int) -> int:
        n = len(self._buf)
        i = pos
        while i < n and not self._buf[i].isspace():
            i += 1
        while i < n and self._buf[i].isspace():
            i += 1
        return i

    def _word_end(self, pos: int) -> int:
        n = len(self._buf)
        if n == 0:
            return 0
        i = min(pos + 1, n - 1)
        while i < n - 1 and self._buf[i].isspace():
            i += 1
        while i < n - 1 and not self._buf[i + 1].isspace():
            i += 1
        return i

    def _find_next_match_locked(self, *, direction: int = 1, advance: bool = True) -> bool:
        """Search active view/scrollback lines for `self._search_query` and jump cursor to match."""
        q = self._search_query
        lines = self._active_view_lines_locked()
        if not q or not lines:
            self._search_status = "no matches" if q else ""
            return False
        case_sens = any(c.isupper() for c in q)
        needle = q if case_sens else q.lower()
        n_lines = len(lines)
        start_ln = max(0, min(n_lines - 1, self._sel_cur_line if self._browsing_buffer else (n_lines - 1 if direction < 0 else 0)))
        start_col = max(0, self._sel_cur_col) if self._browsing_buffer else 0

        for step in range(n_lines + 1):
            idx = (start_ln + direction * step) % n_lines
            hay = lines[idx] if case_sens else lines[idx].lower()
            pos = -1
            if step == 0:
                if direction >= 0:
                    from_col = start_col + (1 if advance else 0)
                    pos = hay.find(needle, from_col)
                else:
                    lim = start_col if advance else len(hay)
                    pos = hay.rfind(needle, 0, lim) if lim > 0 else -1
            elif step == n_lines:
                pos = hay.find(needle) if direction >= 0 else hay.rfind(needle)
            else:
                pos = hay.find(needle) if direction >= 0 else hay.rfind(needle)
            if pos >= 0:
                self._browsing_buffer = True
                self._sel_cur_line = idx
                self._sel_cur_col = pos
                self._sel_anchor_line = idx
                self._sel_anchor_col = pos
                self._search_status = f"/{q} L{idx + 1}"
                self._render_viewer_locked()
                return True
        self._search_status = f"not found: {q}"
        self._render_viewer_locked()
        return False

    def _execute_search_query_locked(self, query: str) -> None:
        raw_q = query if query != "" else self._search_query
        next_mode = "scroll" if self.edit_mode != "vim" else "normal"
        if not raw_q:
            self.vim_state = next_mode
            self._search_status = ""
            return
        self._search_query = raw_q
        self.vim_state = next_mode
        self._find_next_match_locked(direction=self._search_dir, advance=False)

    def _execute_insert_action_locked(self, act: str, submitted: list[str] | None = None) -> bool:
        if not act:
            return False
        if act.startswith("/"):
            if self._comp_open:
                self._dismiss_comp_menu_locked()
            if submitted is not None:
                submitted.append(act)
            return True
        if act == "cursor_home":
            start, _ = self._current_line_bounds_locked()
            self._cursor = start
        elif act == "cursor_end":
            _, end = self._current_line_bounds_locked()
            self._cursor = end
        elif act == "cursor_left":
            self._cursor = max(0, self._cursor - 1)
        elif act == "cursor_right":
            if self._cursor < len(self._buf):
                self._cursor += 1
        elif act == "kill_to_end":
            self._snapshot_undo_locked()
            self._kill_buf = "".join(self._buf[self._cursor :])
            del self._buf[self._cursor :]
        elif act == "clear_line":
            self._snapshot_undo_locked()
            self._kill_buf = "".join(self._buf)
            self._buf.clear()
            self._cursor = 0
        elif act == "delete_word_back":
            self._snapshot_undo_locked()
            start = self._word_left(self._cursor)
            if start < self._cursor:
                self._kill_buf = "".join(self._buf[start : self._cursor])
                del self._buf[start : self._cursor]
                self._cursor = start
        elif act == "yank_kill":
            if self._kill_buf:
                self._snapshot_undo_locked()
                chars = list(self._kill_buf)
                self._buf[self._cursor : self._cursor] = chars
                self._cursor += len(chars)
        elif act == "history_prev":
            self._apply_escape_seq("[A")
        elif act == "history_next":
            self._apply_escape_seq("[B")
        elif act == "redraw":
            if self._active:
                self._setup_dock_locked(clear_screen=False)
        elif act == "word_left":
            self._cursor = self._word_left(self._cursor)
        elif act == "word_right":
            self._cursor = self._word_right(self._cursor)
        elif act == "delete_word_forward":
            end = self._word_right(self._cursor)
            if end > self._cursor:
                self._snapshot_undo_locked()
                self._kill_buf = "".join(self._buf[self._cursor : end])
                del self._buf[self._cursor : end]
        elif act == "undo":
            self._undo_edit_locked()
        elif act == "insert_newline":
            if self.vim_state == "insert":
                self._snapshot_undo_locked()
                self._buf.insert(self._cursor, "\n")
                self._cursor += 1
        elif act == "open_palette":
            self._open_palette_locked()
        else:
            return False
        return True

    def _submit_line_locked(self, submitted: list[str]) -> None:
        line = "".join(self._buf)
        was_search = self.vim_state == "search"
        was_command = self.vim_state == "command"
        self._buf.clear()
        self._cursor = 0
        self._vim_pending = ""
        if not was_search and not was_command and not line.strip():
            self.vim_state = "normal" if (was_command and self.edit_mode == "vim") else "insert"
            return
        if was_search:
            self._execute_search_query_locked(line[1:] if line[:1] in ("/", "?") else line)
            return
        if was_command and line.startswith(":"):
            translated = translate_ex_command(line)
            self.vim_state = "normal" if self.edit_mode == "vim" else "insert"
            if not translated:
                return
            line = translated
        else:
            self.vim_state = "normal" if (was_command and self.edit_mode == "vim") else "insert"
        self._hist_idx = len(self._history)
        if self._active:
            echo_line = f"{self.prompt_fn()}{line.splitlines()[0] if line else ''}"
            if "\n" in line:
                echo_line += f" ... (+{line.count(chr(10))} lines)"
            if self._dock_active:
                self._sync_resize_locked()
                self._raw_write(f"\x1b8{echo_line}\r\n\x1b7")
                self._draw_dock_locked()
            else:
                self._raw_write(f"\r\x1b[2K{echo_line}\n")
        self._record_history(line)
        clean_body = _ANSI_ALL_RE.sub("", line)
        use_color = not bool(getattr(self.console, "no_color", False)) and bool(
            getattr(self.console, "is_terminal", False)
            or getattr(self.console, "_force_terminal", False)
            or getattr(self.console, "color_system", None) is not None
        )
        for idx, sub_ln in enumerate(clean_body.splitlines() or [""]):
            pfx = "> " if idx == 0 else "  "
            c_pfx = "\x1b[1;34m>\x1b[0m " if (idx == 0 and use_color) else pfx
            self._append_feed_pair_locked(f"{pfx}{sub_ln}", f"{c_pfx}{sub_ln}" if use_color else None)
        if self._active:
            self._render_items.append(("echo", echo_line, None))
        submitted.append(line)

    def _apply_alt_key(self, ch: str, submitted: list[str] | None = None) -> None:
        probes = [f"\x1b{ch}", f"\x1b{ch.lower()}"]
        if ch == "\n":
            probes.append("\x1b\r")
        elif ch == "\x08":
            probes.append("\x1b\x7f")
        act = ""
        for seq in probes:
            act = self._keybinds.lookup("insert", seq)
            if act:
                break
        if act:
            self._execute_insert_action_locked(act, submitted)

    def _clamp_viewer_cursor_locked(self) -> None:
        lines = self._active_view_lines_locked()
        if not lines:
            self._sel_cur_line = 0
            self._sel_cur_col = 0
            self._scroll_top = 0
            return
        self._sel_cur_line = max(0, min(len(lines) - 1, self._sel_cur_line))
        cur_ln = lines[self._sel_cur_line]
        self._sel_cur_col = max(0, min(max(0, len(cur_ln) - 1), self._sel_cur_col))
        vp_h = max(1, self._feed_bottom - self._feed_top + 1)
        if self._sel_cur_line < self._scroll_top:
            self._scroll_top = self._sel_cur_line
        elif self._sel_cur_line >= self._scroll_top + vp_h:
            self._scroll_top = self._sel_cur_line - vp_h + 1
        max_top = max(0, len(lines) - vp_h)
        self._scroll_top = max(0, min(max_top, self._scroll_top))

    def _selected_span_locked(self) -> tuple[tuple[int, int], tuple[int, int]]:
        a = (self._sel_anchor_line, self._sel_anchor_col)
        b = (self._sel_cur_line, self._sel_cur_col)
        return (a, b) if a <= b else (b, a)

    def _extract_selected_text_locked(self) -> tuple[str, int, int]:
        lines = self._active_view_lines_locked()
        if not lines:
            return "", 1, 1
        (sl, sc), (el, ec) = self._selected_span_locked()
        sl = max(0, min(len(lines) - 1, sl))
        el = max(sl, min(len(lines) - 1, el))
        if self.vim_state == "visual":
            if sl == el:
                txt = lines[sl][sc : ec + 1]
            else:
                parts = [lines[sl][sc:]] + lines[sl + 1 : el] + [lines[el][: ec + 1]]
                txt = "\n".join(parts)
            return txt, sl + 1, el + 1
        if self.vim_state in ("normal", "scroll"):
            return lines[self._sel_cur_line], self._sel_cur_line + 1, self._sel_cur_line + 1
        return "\n".join(lines[sl : el + 1]), sl + 1, el + 1

    def _render_viewer_locked(self) -> None:
        if not (self._active and self._dock_active):
            return
        lines = self._active_view_lines_locked()
        colored_lines = self._active_view_colored_lines_locked()
        self._clamp_viewer_cursor_locked()
        vp_h = max(1, self._feed_bottom - self._feed_top + 1)
        cols = max(20, self._cols)
        (sl, sc), (el, ec) = self._selected_span_locked()
        visible_colored = colored_lines[self._scroll_top : self._scroll_top + vp_h]
        reupload = self._ensure_gfx_uploads_for_lines_locked(visible_colored)
        out: list[str] = []
        if reupload:
            out.append(reupload)
        term_row = self._feed_top
        idx = self._scroll_top
        while term_row <= self._feed_bottom:
            if idx >= len(lines):
                out.append(f"\x1b[{term_row};1H\x1b[2K\x1b[2m~\x1b[0m")
                term_row += 1
                idx += 1
                continue
            prefix = f"{idx + 1:>4}│ "
            cont_prefix = " " * (len(prefix) - 2) + "↪ "
            avail = max(8, cols - len(prefix) - 1)
            raw_c = colored_lines[idx] if idx < len(colored_lines) else lines[idx]
            wrapped_rows = _wrap_ansi_line(raw_c, avail)
            for sub_i, (p_chunk, c_chunk) in enumerate(wrapped_rows):
                if term_row > self._feed_bottom:
                    break
                gutter = prefix if sub_i == 0 else cont_prefix
                out.append(f"\x1b[{term_row};1H\x1b[2K")
                if self.vim_state == "visual_line" and sl <= idx <= el:
                    out.append(f"\x1b[36m{gutter}\x1b[0m\x1b[7m{p_chunk}\x1b[0m")
                elif self.vim_state == "visual" and sl <= idx <= el:
                    # Map logical selection columns onto this wrapped segment.
                    seg_start = sum(len(x[0]) for x in wrapped_rows[:sub_i])
                    seg_end = seg_start + len(p_chunk)
                    if idx == sl and idx == el:
                        l0, l1 = sc, ec + 1
                    elif idx == sl:
                        l0, l1 = sc, seg_end
                    elif idx == el:
                        l0, l1 = 0, ec + 1
                    else:
                        l0, l1 = seg_start, seg_end
                    c0 = max(0, min(len(p_chunk), l0 - seg_start))
                    c1 = max(c0, min(len(p_chunk), l1 - seg_start))
                    if c1 > c0:
                        out.append(
                            f"\x1b[36m{gutter}\x1b[0m"
                            f"{p_chunk[:c0]}\x1b[7m{p_chunk[c0:c1]}\x1b[0m{p_chunk[c1:]}"
                        )
                    else:
                        out.append(f"\x1b[36m{gutter}\x1b[0m{c_chunk}")
                elif idx == self._sel_cur_line and sub_i == 0:
                    if "\U0010EEEE" in c_chunk or "\U0010eeee" in c_chunk or "\x1b[48;2;" in c_chunk:
                        out.append(f"\x1b[1;36m{gutter}\x1b[0m{c_chunk}")
                    else:
                        cur_c = c_chunk.replace("\x1b[0m", "\x1b[0;4m")
                        out.append(f"\x1b[1;36m{gutter}\x1b[0m\x1b[4m{cur_c}\x1b[0m")
                elif self._search_query and (
                    (self._search_query in p_chunk)
                    if any(c.isupper() for c in self._search_query)
                    else (self._search_query.lower() in p_chunk.lower())
                ):
                    q = self._search_query
                    hay_m = p_chunk if any(c.isupper() for c in q) else p_chunk.lower()
                    n_m = q if any(c.isupper() for c in q) else q.lower()
                    pos = hay_m.find(n_m)
                    out.append(
                        f"\x1b[2m{gutter}\x1b[0m{p_chunk[:pos]}"
                        f"\x1b[30;43m{p_chunk[pos:pos + len(q)]}\x1b[0m"
                        f"{p_chunk[pos + len(q):]}"
                    )
                else:
                    out.append(f"\x1b[2m{gutter}\x1b[0m{c_chunk}")
                term_row += 1
            idx += 1
        with self._sync_frame_locked():
            self._raw_write("".join(out))
            self._draw_dock_locked()

    def _exit_viewer_locked(self, *, next_state: str = "normal", close_file: bool = True) -> None:
        if close_file:
            self._view_lines = []
            self._view_source = ""
        self._browsing_buffer = False
        self._vim_pending = ""
        self.vim_state = next_state if self.edit_mode == "vim" else "insert"
        if self._active and self._dock_active:
            with self._sync_frame_locked():
                self._gfx_live_ids.clear()
                self._raw_write(f"\x1b[r\x1b[2J\x1b[{self._feed_top};{self._feed_bottom}r")
                self._replay_feed_locked()
                self._draw_dock_locked()

    def open_file_viewer(self, path_label: str, text_lines: list[str], *, start_line: int = 1) -> None:
        """Load file/content lines into the LazyVim Normal/Visual buffer viewer."""
        with self._io_lock:
            self._view_lines = [ln.rstrip("\r\n") for ln in text_lines]
            self._view_source = path_label
            self._browsing_buffer = True
            max_idx = max(0, len(self._view_lines) - 1)
            target_idx = max(0, min(max_idx, int(start_line) - 1))
            self._sel_cur_line = target_idx
            self._sel_cur_col = 0
            self._sel_anchor_line = target_idx
            self._sel_anchor_col = 0
            self._scroll_top = max(0, target_idx - 3)
            self._vim_pending = ""
            self.vim_state = "normal" if self.edit_mode == "vim" else "scroll"
            self._render_viewer_locked()

    def _ensure_buffer_cursor_locked(self, *, page_up: bool = False) -> bool:
        lines = self._active_view_lines_locked()
        if not lines:
            return False
        vp_h = max(1, self._feed_bottom - self._feed_top + 1)
        if not self._browsing_buffer:
            self._sel_cur_line = len(lines) - 1
            if page_up:
                self._sel_cur_line = max(0, self._sel_cur_line - max(1, vp_h // 2))
            self._sel_cur_col = 0
            self._sel_anchor_line = self._sel_cur_line
            self._sel_anchor_col = 0
            self._scroll_top = max(0, len(lines) - vp_h)
            self._browsing_buffer = True
        return True

    def _enter_viewer_locked(self, mode: str = "normal", *, page_up: bool = False) -> bool:
        if not self._ensure_buffer_cursor_locked(page_up=page_up):
            return False
        if mode in ("visual", "visual_line"):
            self._sel_anchor_line = self._sel_cur_line
            self._sel_anchor_col = self._sel_cur_col
        self.vim_state = mode
        self._vim_pending = ""
        self._render_viewer_locked()
        return True

    def _move_buffer_cursor_locked(self, key: str) -> None:
        lines = self._active_view_lines_locked()
        if not lines:
            return
        vp_h = max(1, self._feed_bottom - self._feed_top + 1)
        half = max(1, vp_h // 2)
        if key == "j":
            self._sel_cur_line += 1
        elif key == "k":
            self._sel_cur_line -= 1
        elif key == "h":
            self._sel_cur_col = max(0, self._sel_cur_col - 1)
        elif key == "l":
            self._sel_cur_col += 1
        elif key in ("0", "^"):
            self._sel_cur_col = 0
        elif key == "$":
            cur_ln = lines[max(0, min(len(lines) - 1, self._sel_cur_line))]
            self._sel_cur_col = max(0, len(cur_ln) - 1)
        elif key == "w":
            cur_ln = lines[self._sel_cur_line]
            i = self._sel_cur_col
            while i < len(cur_ln) and not cur_ln[i].isspace():
                i += 1
            while i < len(cur_ln) and cur_ln[i].isspace():
                i += 1
            self._sel_cur_col = min(max(0, len(cur_ln) - 1), i) if cur_ln else 0
        elif key == "b":
            cur_ln = lines[self._sel_cur_line]
            i = min(self._sel_cur_col, len(cur_ln))
            while i > 0 and cur_ln[i - 1].isspace():
                i -= 1
            while i > 0 and not cur_ln[i - 1].isspace():
                i -= 1
            self._sel_cur_col = i
        elif key == "\x15":  # Ctrl+U
            self._sel_cur_line -= half
        elif key == "\x04":  # Ctrl+D
            self._sel_cur_line += half
        elif key == "gg":
            self._sel_cur_line = 0
            self._sel_cur_col = 0
        elif key == "G":
            self._sel_cur_line = len(lines) - 1
        self._render_viewer_locked()

    def _apply_escape_seq(self, seq: str) -> None:
        if seq == "[200~":
            self._in_paste = True
            self._paste_buf.clear()
            return
        if seq == "[201~":
            self._in_paste = False
            pasted = "".join(self._paste_buf)
            self._paste_buf.clear()
            self._insert_paste_text_locked(pasted)
            return
        if seq in ("[13;2u", "[13;5u", "[27;2;13~", "[27;5;13~") and self.vim_state == "insert":
            self._execute_insert_action_locked("insert_newline")
            return
        if seq == "[5~":  # PgUp
            if self._ensure_buffer_cursor_locked(page_up=True):
                if self.edit_mode != "vim":
                    self.vim_state = "scroll"
                self._render_viewer_locked()
            return
        if seq == "[6~":  # PgDn
            if self._browsing_buffer or self.vim_state in ("visual", "visual_line", "scroll"):
                self._move_buffer_cursor_locked("\x04")
            return
        if (self.edit_mode == "vim" and self.vim_state in ("normal", "visual", "visual_line")) or self.vim_state == "scroll":
            if seq in ("[A", "[B", "[C", "[D"):
                arrow_map = {"[A": "k", "[B": "j", "[C": "l", "[D": "h"}
                if self._ensure_buffer_cursor_locked():
                    self._move_buffer_cursor_locked(arrow_map[seq])
                return
        if self._comp_open:
            if seq == "[B":
                self._move_comp_selection_locked(1)
                return
            if seq in ("[A", "[Z"):
                self._move_comp_selection_locked(-1)
                return
        if seq == "[A":  # Up
            if self._move_cursor_vertical_locked(-1):
                return
            if not self._history:
                return
            if self._hist_idx == len(self._history):
                self._saved_draft = "".join(self._buf)
            if self._hist_idx > 0:
                self._hist_idx -= 1
                self._buf = list(self._history[self._hist_idx])
                self._cursor = len(self._buf)
        elif seq == "[B":  # Down
            if self._move_cursor_vertical_locked(1):
                return
            if self._hist_idx < len(self._history):
                self._hist_idx += 1
                if self._hist_idx == len(self._history):
                    self._buf = list(self._saved_draft)
                else:
                    self._buf = list(self._history[self._hist_idx])
                self._cursor = len(self._buf)
        elif seq == "[C":  # Right
            if self._cursor < len(self._buf):
                self._cursor += 1
                self._refresh_comp_menu_locked()
        elif seq == "[D":  # Left
            if self._cursor > 0:
                self._cursor -= 1
                self._refresh_comp_menu_locked()
        elif seq in ("[1;5C", "[5C", "OC"):  # Ctrl+Right
            self._cursor = self._word_right(self._cursor)
        elif seq in ("[1;5D", "[5D", "OD"):  # Ctrl+Left
            self._cursor = self._word_left(self._cursor)
        elif seq in ("[H", "OH", "[1~"):  # Home
            start, _ = self._current_line_bounds_locked()
            self._cursor = start
        elif seq in ("[F", "OF", "[4~"):  # End
            _, end = self._current_line_bounds_locked()
            self._cursor = end
        elif seq == "[3~":  # Delete forward
            if self._cursor < len(self._buf):
                self._snapshot_undo_locked()
                self._buf.pop(self._cursor)

    def _attach_selection_to_prompt_locked(self) -> None:
        txt, s1, e1 = self._extract_selected_text_locked()
        src = self._active_view_source_locked()
        ref = f"@{src}#L{s1}" if s1 == e1 else f"@{src}#L{s1}-{e1}"
        if txt:
            self._kill_buf = txt
        snippet = ref + " "
        self._snapshot_undo_locked()
        chars = list(snippet)
        self._buf[self._cursor : self._cursor] = chars
        self._cursor += len(chars)
        self._exit_viewer_locked(next_state="insert")

    def _enter_vim_normal_locked(self) -> None:
        if self.vim_state in ("visual", "visual_line"):
            self.vim_state = "normal" if self.edit_mode == "vim" else "insert"
            self._vim_pending = ""
            if self._browsing_buffer:
                self._render_viewer_locked()
            return
        if self.vim_state == "search":
            self._buf.clear()
            self._cursor = 0
            self._vim_pending = ""
            self.vim_state = "normal" if self.edit_mode == "vim" else "scroll"
            if self._browsing_buffer:
                self._render_viewer_locked()
            return
        if self.vim_state == "scroll":
            self._exit_viewer_locked(next_state="insert")
            return
        if self.edit_mode != "vim":
            if self.vim_state == "command":
                self._buf.clear()
                self._cursor = 0
                self.vim_state = "insert"
            return
        if self.vim_state == "command":
            self._buf.clear()
            self._cursor = 0
        self.vim_state = "normal"
        self._vim_pending = ""
        if self._active_view_lines_locked() and not self._browsing_buffer:
            self._sel_cur_line = len(self._active_view_lines_locked()) - 1
            self._sel_cur_col = 0

    def _dispatch_vim_action_locked(self, act: str, submitted: list[str]) -> bool:
        """Execute a bound Normal/Visual/Leader action or `/slash` command cleanly."""
        if not act:
            return False
        if act.startswith("/"):
            if self._browsing_buffer or self._view_lines:
                self._exit_viewer_locked(next_state="normal")
            self._buf.clear()
            self._cursor = 0
            submitted.append(act)
            return False

        in_visual = self.vim_state in ("visual", "visual_line")
        if act == "enter_command":
            if self._browsing_buffer and not self._view_lines:
                self._exit_viewer_locked(next_state="normal")
            self._snapshot_undo_locked()
            self._buf = [":"]
            self._cursor = 1
            self.vim_state = "command"
            return False
        if act == "open_palette":
            self._open_palette_locked()
            return False
        if act in ("find_forward", "find_backward"):
            self._search_dir = -1 if act == "find_backward" else 1
            self._search_status = ""
            self._snapshot_undo_locked()
            self._buf = ["?" if self._search_dir < 0 else "/"]
            self._cursor = 1
            self.vim_state = "search"
            return False
        if act == "find_next":
            if self._search_query:
                self._find_next_match_locked(direction=self._search_dir, advance=True)
            return False
        if act == "find_prev":
            if self._search_query:
                self._find_next_match_locked(direction=-self._search_dir, advance=True)
            return False

        if in_visual:
            if act == "attach_selection":
                self._attach_selection_to_prompt_locked()
                return False
            if act == "yank_selection":
                txt, _, _ = self._extract_selected_text_locked()
                self._kill_buf = txt
                _copy_to_system_clipboard(txt, self._raw_write if self._active else None)
                self.vim_state = "normal"
                self._render_viewer_locked()
                return False
            if act in ("visual", "visual_line"):
                self.vim_state = "normal" if self.vim_state == act else act
                self._render_viewer_locked()
                return False

        nav_keys = {
            "move_down": "j",
            "move_up": "k",
            "move_left": "h",
            "move_right": "l",
            "word_next": "w",
            "word_back": "b",
            "line_start": "0",
            "line_first_nonblank": "^",
            "line_end": "$",
            "half_page_up": "\x15",
            "half_page_down": "\x04",
            "top": "gg",
        }
        if act in nav_keys:
            page_up = act == "half_page_up"
            if self._ensure_buffer_cursor_locked(page_up=page_up):
                self._move_buffer_cursor_locked(nav_keys[act])
            return False
        if act == "bottom":
            if self._view_lines or in_visual:
                if self._ensure_buffer_cursor_locked():
                    self._move_buffer_cursor_locked("G")
            elif self._browsing_buffer:
                self._exit_viewer_locked(next_state="normal")
            return False

        if act in ("insert", "insert_bol", "append", "append_eol", "open_line"):
            if self._browsing_buffer or self._view_lines:
                self._exit_viewer_locked(next_state="insert")
            else:
                self.vim_state = "insert"
            if act == "insert_bol":
                self._cursor = 0
            elif act in ("append", "append_eol"):
                self._cursor = len(self._buf)
            return False
        if act == "quit_viewer":
            if self._browsing_buffer or self._view_lines:
                self._exit_viewer_locked(next_state="normal")
            return False
        if act == "undo":
            self._undo_edit_locked()
            return False
        if act in ("clear_line", "change_line"):
            if self._buf:
                self._snapshot_undo_locked()
                self._kill_buf = "".join(self._buf)
                self._buf.clear()
                self._cursor = 0
            if act == "change_line":
                if self._browsing_buffer or self._view_lines:
                    self._exit_viewer_locked(next_state="insert")
                else:
                    self.vim_state = "insert"
            return False
        if act in ("visual", "visual_line"):
            if self._ensure_buffer_cursor_locked():
                self._sel_anchor_line = self._sel_cur_line
                self._sel_anchor_col = self._sel_cur_col
                self.vim_state = act
                self._render_viewer_locked()
            return False
        if act == "yank_line":
            if self._ensure_buffer_cursor_locked():
                lines = self._active_view_lines_locked()
                if lines:
                    line_txt = lines[min(max(0, self._sel_cur_line), len(lines) - 1)]
                    self._kill_buf = line_txt
                    _copy_to_system_clipboard(line_txt, self._raw_write if self._active else None)
                    self._render_viewer_locked()
            return False
        return False

    def _handle_vim_normal_char(self, ch: str, submitted: list[str]) -> bool:
        """Configurable Vim Normal/Visual mode: `:` enters CMD, `/` and `?` enter Find, `i`/`a` enter Insert."""
        mode = "visual" if self.vim_state in ("visual", "visual_line") else "normal"

        if mode == "normal" and self._vim_pending == "leader":
            self._vim_pending = ""
            cmd = self._keybinds.lookup("leader", ch)
            if cmd:
                return self._dispatch_vim_action_locked(cmd, submitted)
            return False

        if self._vim_pending:
            seq = self._vim_pending + ch
            self._vim_pending = ""
            act = self._keybinds.lookup(mode, seq)
            if act:
                return self._dispatch_vim_action_locked(act, submitted)
            return False

        single_act = self._keybinds.lookup(mode, ch)
        if mode == "normal" and single_act == "leader_prefix":
            self._vim_pending = "leader"
            return False

        prefixes = self._keybinds.prefixes_for(mode)
        if ch in prefixes and not single_act:
            self._vim_pending = ch
            return False

        if single_act:
            return self._dispatch_vim_action_locked(single_act, submitted)
        return False

    @staticmethod
    def _extract_comp_context(before: str) -> tuple[bool, bool, str, int, str]:
        """Return `(active, from_colon, probe, replace_len, cur_tok)` for single/multiline cursor buffers."""
        raw = before or ""
        trailing_ws = bool(raw and raw[-1].isspace())
        cur_tok = "" if (not raw or trailing_ws) else raw.rsplit(maxsplit=1)[-1]
        active_line = raw.rsplit("\n", 1)[-1]
        stripped = active_line.lstrip()
        if stripped.lower().startswith(("/k ", "/palette ", "/? ", ":k ", ":palette ")):
            from_colon = stripped.startswith(":")
            probe = ("/" + stripped[1:]) if from_colon else stripped
            return True, from_colon, probe, len(stripped), cur_tok
        if cur_tok.startswith("@") or cur_tok.lower().startswith(("img:", "refs:")):
            return True, False, cur_tok, len(cur_tok), cur_tok
        if not stripped.startswith(("/", ":")):
            return False, False, "", 0, ""

        from_colon = stripped.startswith(":")
        probe = ("/" + stripped[1:]) if from_colon else stripped
        # Replace only the trailing token when past command head (including trailing spaces/tabs).
        has_arg_gap = any(ch.isspace() for ch in probe)
        replace_len = (0 if trailing_ws else len(cur_tok)) if has_arg_gap else len(stripped)
        return True, from_colon, probe, replace_len, cur_tok

    def _build_comp_candidates_locked(self, before: str) -> tuple[bool, list[str], list[tuple[str, str]], str, int, str]:
        active, from_colon, probe, replace_len, cur_tok = self._extract_comp_context(before)
        if not active:
            return from_colon, [], [], "", 0, ""
        matches = self.completer_fn(probe)
        hinted: list[tuple[str, str]] = []
        if matches and self._uses_default_completer:
            try:
                cur_cwd = self.cwd_fn() if self.cwd_fn is not None else None
                hinted = complete_slash_with_hints(probe, cwd=cur_cwd)
            except Exception:
                hinted = []
        if not hinted:
            hinted = [(m, "") for m in matches]
        return from_colon, matches, hinted, probe, replace_len, cur_tok

    def _open_palette_locked(self) -> None:
        """Open the live fuzzy command palette (`/k `) with floating popup immediately visible."""
        if self._browsing_buffer or self._view_lines:
            self._exit_viewer_locked(next_state="insert")
        cur_text = "".join(self._buf).strip()
        self._snapshot_undo_locked()
        if cur_text and not cur_text.startswith(("/", ":")):
            seed = f"/k {cur_text}"
        else:
            seed = "/k "
        self._buf = list(seed)
        self._cursor = len(self._buf)
        self.vim_state = "insert"
        self._vim_pending = ""
        self._comp_open = True
        self._refresh_comp_menu_locked()
        if self._comp_items and self._comp_idx < 0:
            self._comp_idx = 0
            self._render_comp_menu_locked()

    def _apply_comp_token_locked(self, candidate: str, *, before: str, from_colon: bool) -> None:
        _active, _fc, probe, replace_len, _cur_tok = self._extract_comp_context(before)
        low_probe = probe.lstrip().lower()
        if low_probe in ("/k", "/palette", "/?") or low_probe.startswith(("/k ", "/palette ", "/? ")):
            out_cmd = candidate
            if not out_cmd.endswith((" ", "=", ":", ">")) and " " not in out_cmd and "<" not in out_cmd:
                out_cmd += " "
            self._buf = list(out_cmd)
            self._cursor = len(self._buf)
            return
        is_top_cmd = not any(ch.isspace() for ch in probe)
        if from_colon and is_top_cmd and candidate.startswith("/"):
            out_tok = ":" + candidate.lstrip("/")
        else:
            out_tok = candidate
        start = max(0, self._cursor - replace_len)
        suffix = "" if out_tok.endswith(("/", ":")) else " "
        self._buf[start : self._cursor] = list(out_tok + suffix)
        self._cursor = start + len(out_tok) + len(suffix)

    def _render_comp_menu_locked(self) -> None:
        if not self._comp_open or not self._comp_items:
            return
        total = len(self._comp_items)
        cols = max(24, self._cols)
        vp_h = max(3, self._feed_bottom - self._feed_top + 1)
        max_vis = max(1, min(8, total, vp_h - 1))
        if self._comp_idx >= 0:
            if self._comp_idx < self._comp_scroll:
                self._comp_scroll = self._comp_idx
            elif self._comp_idx >= self._comp_scroll + max_vis:
                self._comp_scroll = self._comp_idx - max_vis + 1
        self._comp_scroll = max(0, min(max(0, total - max_vis), self._comp_scroll))
        vis_end = min(total, self._comp_scroll + max_vis)
        total_rows = max_vis + 1

        if not (self._active and self._dock_active):
            return

        start_row = max(self._feed_top, self._feed_bottom - total_rows + 1)
        out: list[str] = []
        if self._comp_drawn_rows > total_rows:
            clear_top = max(self._feed_top, self._feed_bottom - self._comp_drawn_rows + 1)
            for r in range(clear_top, start_row):
                out.append(f"\x1b[{r};1H\x1b[2K")

        pos_tag = f"{self._comp_idx + 1}/{total}" if self._comp_idx >= 0 else f"{self._comp_scroll + 1}..{vis_end}/{total}"
        buf_low = "".join(self._buf).lstrip().lower()
        is_pal = buf_low.startswith(("/k ", "/palette ", "/? ")) or buf_low in ("/k", "/palette", "/?")
        hdr_label = (
            f"─ Command Palette ({pos_tag} · type to filter · ↑↓ select · Enter pick · Esc close) ─"
            if is_pal
            else f"─ Complete ({pos_tag} · ↑↓/Tab select · Enter pick · Esc close) ─"
        )
        hdr_txt = _clip_plain_text(hdr_label, max(20, cols - 1))
        out.append(f"\x1b[{start_row};1H\x1b[2K\x1b[2;36m{hdr_txt}\x1b[0m")

        pad = min(34, max((len(c) for c, _h in self._comp_items[self._comp_scroll : vis_end]), default=8) + 2)
        for offset, item_idx in enumerate(range(self._comp_scroll, vis_end)):
            row = start_row + 1 + offset
            cand, h_txt = self._comp_items[item_idx]
            disp = (":" + cand.lstrip("/")) if (self._comp_from_colon and cand.startswith("/") and " " not in "".join(self._buf).lstrip()) else cand
            raw_line = f"{disp:<{pad}} {h_txt}" if h_txt else disp
            clipped = _clip_plain_text(raw_line, max(20, cols - 5))
            if item_idx == self._comp_idx:
                out.append(f"\x1b[{row};1H\x1b[2K\x1b[1;30;46m ▸ {clipped:<{max(10, cols - 4)}}\x1b[0m")
            else:
                out.append(f"\x1b[{row};1H\x1b[2K   \x1b[1m{clipped}\x1b[0m")

        with self._sync_frame_locked():
            self._comp_drawn_rows = total_rows
            self._raw_write("".join(out))
            self._draw_dock_locked()

    def _dismiss_comp_menu_locked(self, *, redraw: bool = True) -> None:
        was_open = self._comp_open
        had_rows = self._comp_drawn_rows
        self._comp_open = False
        self._comp_items = []
        self._comp_idx = -1
        self._comp_scroll = 0
        self._comp_from_colon = False
        self._comp_drawn_rows = 0
        if redraw and (was_open or had_rows > 0) and self._active and self._dock_active:
            if self._browsing_buffer or self.vim_state in ("visual", "visual_line", "scroll"):
                self._render_viewer_locked()
            else:
                with self._sync_frame_locked():
                    for r in range(self._feed_top, self._feed_bottom + 1):
                        self._raw_write(f"\x1b[{r};1H\x1b[2K")
                    self._replay_feed_locked()
                    self._draw_dock_locked()

    def _move_comp_selection_locked(self, delta: int) -> None:
        if not self._comp_open or not self._comp_items:
            return
        total = len(self._comp_items)
        if self._comp_idx < 0:
            self._comp_idx = 0 if delta >= 0 else (total - 1)
        else:
            self._comp_idx = (self._comp_idx + delta) % total
        self._render_comp_menu_locked()

    def _accept_comp_selection_locked(self) -> bool:
        if not self._comp_open or self._comp_idx < 0 or self._comp_idx >= len(self._comp_items):
            return False
        cand = self._comp_items[self._comp_idx][0]
        before = "".join(self._buf[: self._cursor])
        from_colon = self._comp_from_colon
        self._dismiss_comp_menu_locked()
        self._apply_comp_token_locked(cand, before=before, from_colon=from_colon)
        return True

    def _refresh_comp_menu_locked(self) -> None:
        if not self._comp_open:
            return
        before = "".join(self._buf[: self._cursor])
        active, from_colon, _probe, _repl, _tok = self._extract_comp_context(before)
        if not active:
            self._dismiss_comp_menu_locked()
            return
        from_colon, matches, hinted, _probe, _repl, _tok = self._build_comp_candidates_locked(before)
        if not matches:
            self._dismiss_comp_menu_locked()
            return
        self._comp_items = hinted
        self._comp_from_colon = from_colon
        low_p = _probe.lstrip().lower()
        self._comp_idx = 0 if (low_p.startswith(("/k ", "/palette ", "/? ")) and hinted) else -1
        self._comp_scroll = 0
        self._render_comp_menu_locked()

    def _handle_tab_locked(self) -> None:
        if self.vim_state == "search":
            return
        if self._comp_open and self._comp_items:
            self._move_comp_selection_locked(1)
            return

        before = "".join(self._buf[: self._cursor])
        from_colon, matches, hinted, probe, replace_len, cur_tok = self._build_comp_candidates_locked(before)
        if not matches:
            return
        if len(matches) == 1:
            self._apply_comp_token_locked(matches[0], before=before, from_colon=from_colon)
            return

        common = os.path.commonprefix(matches)
        # Expand only when the shared prefix strictly extends the active typed token (preserving @ quickfiles).
        if common and common.lower().startswith(cur_tok.lower()) and len(common) > len(cur_tok):
            is_top_cmd = not any(ch.isspace() for ch in probe)
            out_common = (":" + common.lstrip("/")) if (from_colon and is_top_cmd and common.startswith("/")) else common
            start = max(0, self._cursor - replace_len)
            self._buf[start : self._cursor] = list(out_common)
            self._cursor = start + len(out_common)
            before = "".join(self._buf[: self._cursor])
            from_colon, matches, hinted, _probe, _repl, _tok = self._build_comp_candidates_locked(before)

        self._comp_open = True
        self._comp_items = hinted
        self._comp_idx = -1
        self._comp_scroll = 0
        self._comp_from_colon = from_colon

        if self._active and self._dock_active:
            self._render_comp_menu_locked()
            return

        # Headless/non-dock fallback writes directly without polluting `_feed_lines`.
        cap = min(12, len(hinted))
        pad = min(22, max((len(c) for c, _h in hinted[:cap]), default=8) + 2)
        for cand, h_txt in hinted[:cap]:
            disp = (":" + cand.lstrip("/")) if (from_colon and cand.startswith("/")) else cand
            line_s = f"  {disp:<{pad}} {h_txt}" if h_txt else f"  {disp}"
            self._raw_write(_clip_plain_text(line_s, max(40, self._cols - 2)) + "\n")
        if len(hinted) > cap:
            self._raw_write(f"  ... (+{len(hinted) - cap} more)\n")

    def feed_text(self, chunk: str) -> list[str]:
        """Process decoded characters and return any submitted lines (collapsing pasted /plan blocks)."""
        submitted: list[str] = []
        with self._io_lock:
            # Handle non-bracketed pasted multi-line /plan blocks as one immediate submission.
            if (
                not self._buf
                and "\n" in chunk
                and "\x1b" not in chunk
                and chunk.lstrip().lower().startswith(("/plan ", "plan:"))
            ):
                block = chunk.replace("\r\n", "\n").replace("\r", "\n").strip()
                if block:
                    if self._active:
                        self.write_above_prompt(f"{self.prompt_fn()}{block.splitlines()[0]} ... (+pasted steps)")
                    submitted.append(block)
                    return submitted

            # Handle other non-bracketed multiline pastes (`\n` inside content) cleanly in editor buffer.
            if not self._in_paste and "\n" in chunk and "\x1b" not in chunk:
                norm_chunk = chunk.replace("\r\n", "\n").replace("\r", "\n")
                if "\n" in norm_chunk.rstrip("\n"):
                    self._insert_paste_text_locked(norm_chunk)
                    if self._active:
                        self._redraw_prompt_locked()
                    return submitted

            for ch in chunk:
                if self._in_paste:
                    if self._in_esc:
                        if ch == "\x1b":
                            self._esc_buf = ""
                            continue
                        self._esc_buf += ch
                        if self._esc_buf == "[201~":
                            self._in_esc = False
                            self._esc_buf = ""
                            self._apply_escape_seq("[201~")
                        elif not "[201~".startswith(self._esc_buf):
                            # Drop non-[201~ escape prefix safely without mutating live buffer/modes.
                            if len(self._esc_buf) == 1 and ch not in ("[", "O"):
                                self._in_esc = False
                                self._esc_buf = ""
                            elif (len(self._esc_buf) >= 2 and (ch.isalpha() or ch == "~")) or len(self._esc_buf) > 8:
                                self._in_esc = False
                                self._esc_buf = ""
                        continue
                    if ch == "\x1b":
                        self._in_esc = True
                        self._esc_buf = ""
                    else:
                        self._paste_buf.append(ch)
                    continue

                if self._in_esc:
                    self._esc_buf += ch
                    if len(self._esc_buf) == 1 and ch not in ("[", "O"):
                        self._apply_alt_key(ch, submitted)
                        self._in_esc = False
                        self._esc_buf = ""
                    elif len(self._esc_buf) >= 2 and (ch.isalpha() or ch == "~"):
                        self._apply_escape_seq(self._esc_buf)
                        self._in_esc = False
                        self._esc_buf = ""
                    elif len(self._esc_buf) > 8:
                        self._in_esc = False
                        self._esc_buf = ""
                    continue

                if ch == "\x1b":
                    self._in_esc = True
                    self._esc_buf = ""
                    continue
                if self.vim_state == "scroll":
                    if ch in ("q", "\r", "\n"):
                        self._exit_viewer_locked(next_state="insert")
                    elif ch in ("/", "?"):
                        self._search_dir = -1 if ch == "?" else 1
                        self._buf = [ch]
                        self._cursor = 1
                        self.vim_state = "search"
                    elif ch == "n" and self._search_query:
                        self._find_next_match_locked(direction=self._search_dir, advance=True)
                    elif ch == "N" and self._search_query:
                        self._find_next_match_locked(direction=-self._search_dir, advance=True)
                    elif ch in ("h", "j", "k", "l", "G", "\x15", "\x04"):
                        self._move_buffer_cursor_locked(ch)
                    continue
                if self.edit_mode == "vim" and self.vim_state in ("normal", "visual", "visual_line"):
                    if self._handle_vim_normal_char(ch, submitted):
                        break
                    continue
                if ch in ("\r", "\n"):
                    if self._comp_open:
                        if self._accept_comp_selection_locked():
                            continue
                        self._dismiss_comp_menu_locked()
                    self._submit_line_locked(submitted)
                    continue
                if ch == "\x04":  # Ctrl+D (or user custom binding when line non-empty)
                    custom_d = self._keybinds.lookup("insert", ch)
                    if custom_d:
                        self._execute_insert_action_locked(custom_d, submitted)
                        continue
                    if not self._buf:
                        self._eof = True
                        break
                    continue

                if ch in ("\x7f", "\x08"):  # Backspace
                    if self._cursor > 0:
                        self._snapshot_undo_locked()
                        self._buf.pop(self._cursor - 1)
                        self._cursor -= 1
                        if self.vim_state == "command" and not self._buf:
                            self.vim_state = "normal" if self.edit_mode == "vim" else "insert"
                        elif self.vim_state == "search" and not self._buf:
                            self.vim_state = "normal" if self.edit_mode == "vim" else "scroll"
                        self._refresh_comp_menu_locked()
                elif ch == "\t":
                    self._handle_tab_locked()
                elif ord(ch) < 32:
                    if self._comp_open and ch in ("\x15", "\x17", "\x0b"):
                        self._dismiss_comp_menu_locked()
                    act = self._keybinds.lookup("insert", ch)
                    if act:
                        self._execute_insert_action_locked(act, submitted)
                else:
                    self._snapshot_undo_locked()
                    self._buf.insert(self._cursor, ch)
                    self._cursor += 1
                    self._refresh_comp_menu_locked()

            # Programmatic feed_text("\x1b") without active fd closes popup first, else switches Vim / exits viewer.
            if self._fd is None and self._in_esc and not self._esc_buf:
                if self._comp_open:
                    self._in_esc = False
                    self._dismiss_comp_menu_locked()
                elif self.edit_mode == "vim" or self.vim_state in ("scroll", "visual", "visual_line", "search"):
                    self._in_esc = False
                    self._enter_vim_normal_locked()

            if self._active:
                self._redraw_prompt_locked()
        return submitted

    def poll_lines(self, timeout: float = 0.1) -> tuple[list[str], bool]:
        """Non-blockingly poll stdin for submitted lines; returns (lines, eof_reached)."""
        if self._fd is None:
            return [], True
        if self._resize_pending:
            with self._io_lock:
                self._sync_resize_locked()
        wait_t = (
            0.035
            if (self._in_esc and not self._esc_buf and (self.edit_mode == "vim" or self._comp_open))
            else max(0.0, timeout)
        )
        try:
            r, _, _ = select.select([self._fd], [], [], wait_t)
        except InterruptedError:
            r = []
            self._resize_pending = True
        if not r:
            with self._io_lock:
                if self._in_esc and not self._esc_buf and not self._in_paste:
                    self._in_esc = False
                    if self._comp_open:
                        self._dismiss_comp_menu_locked()
                        if self._active:
                            self._redraw_prompt_locked()
                    elif self.edit_mode == "vim" or self.vim_state in ("scroll", "visual", "visual_line", "search"):
                        self._enter_vim_normal_locked()
                        if self._active:
                            self._redraw_prompt_locked()
                if self._resize_pending:
                    self._sync_resize_locked()
            return [], self._eof
        try:
            raw = os.read(self._fd, 4096)
        except OSError:
            return [], True
        if not raw:
            return [], True
        text = self._decoder.decode(raw, final=False)
        lines = self.feed_text(text)
        return lines, self._eof

    def clear_buffer(self) -> None:
        with self._io_lock:
            self._buf.clear()
            self._cursor = 0
            self._redraw_prompt_locked()

    def set_prompt_buffer(self, text: str, *, cursor_at_end: bool = True, enter_insert: bool = False) -> None:
        """Replace editable bottom prompt buffer text without submitting (e.g., live /voice stream)."""
        raw = str(text or "").replace("\r", " ").replace("\n", " ")
        clean = "".join(ch for ch in raw if ch == " " or (ord(ch) >= 32 and ord(ch) != 0xFFFD))
        with self._io_lock:
            if enter_insert and (self._browsing_buffer or self.vim_state in ("visual", "visual_line", "scroll")):
                self._exit_viewer_locked(next_state="insert")
            elif enter_insert and self.edit_mode == "vim":
                self.vim_state = "insert"
            self._buf = list(clean)
            self._cursor = len(self._buf) if cursor_at_end else 0
            if self._active and not self._browsing_buffer:
                self._redraw_prompt_locked()

    def prompt_secret(self, label: str = "  sudo password: ") -> str:
        """Temporarily read a hidden password line cleanly when 's' is chosen."""
        with self._io_lock:
            if not self._active or self._fd is None:
                import getpass
                return getpass.getpass(label)
            if self._dock_active:
                self._raw_write(f"\x1b[{self._rows};1H\x1b[2K{label}")
            else:
                self._raw_write(f"\r\x1b[2K{label}")
            chars: list[str] = []
            while True:
                raw = os.read(self._fd, 64)
                if not raw:
                    break
                for ch in self._decoder.decode(raw, final=False):
                    if ch in ("\r", "\n"):
                        if not self._dock_active:
                            self._raw_write("\n")
                        self._redraw_prompt_locked()
                        return "".join(chars)
                    if ch in ("\x7f", "\x08") and chars:
                        chars.pop()
                    elif ch == "\x03":
                        if not self._dock_active:
                            self._raw_write("\n")
                        self._redraw_prompt_locked()
                        raise KeyboardInterrupt
                    elif ch >= " ":
                        chars.append(ch)
            self._redraw_prompt_locked()
            return "".join(chars)
