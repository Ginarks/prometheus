"""Non-blocking cbreak terminal I/O with sticky bottom prompt, history, and Tab completion."""

from __future__ import annotations

import atexit
import base64
import codecs
from collections import deque
from collections.abc import Callable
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

from rich.console import Console

from core.config import load_runtime_config
from engine.cmd_registry import complete_slash_line, complete_slash_with_hints
from engine.keybinds import DEFAULT_KEYBINDS, KeymapBindings, translate_ex_command
from ui.tui import DEFAULT_HISTORY_PATH

_ANSI_SGR_RE = re.compile(r"\x1b\[[0-9;]*m")
_ANSI_ALL_RE = re.compile(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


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


def _clip_plain_text(text: str, max_cols: int) -> str:
    """Flatten whitespace, strip ANSI escapes, and clip text safely to `max_cols`."""
    flat = " ".join(_ANSI_ALL_RE.sub("", str(text or "")).split())
    cap = max(1, int(max_cols))
    if len(flat) <= cap:
        return flat
    if cap >= 6:
        return flat[: cap - 3] + "..."
    return flat[:cap]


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
        self._in_paste: bool = False
        self._paste_buf: list[str] = []

        self._feed_lines: deque[str] = deque(maxlen=2000)
        self._render_items: deque[tuple[str, Any, str | None]] = deque(maxlen=400)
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
        if not self.history_path.is_file():
            return
        try:
            lines = self.history_path.read_text(encoding="utf-8", errors="replace").splitlines()
            self._history = [ln for ln in lines if ln.strip()][-self.max_history :]
            self._hist_idx = len(self._history)
        except OSError:
            self._history = []

    def save_history(self) -> None:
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

    def _active_view_source_locked(self) -> str:
        return self._view_source if self._view_lines else "chat"

    def _record_feed_item_locked(self, item: Any, *, style: str | None = None) -> None:
        self._render_items.append(("item", item, style))
        if isinstance(item, str):
            raw_lines = item.splitlines() or [""]
        else:
            buf = io.StringIO()
            tmp_con = Console(file=buf, width=max(20, self._cols - 2), no_color=True, legacy_windows=False)
            tmp_con.print(item)
            raw_lines = buf.getvalue().splitlines() or [""]
        for ln in raw_lines:
            self._feed_lines.append(_ANSI_ALL_RE.sub("", ln).rstrip())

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
                out_lines.extend(str(payload or "").rstrip("\n").splitlines())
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

    def _replay_feed_locked(self) -> None:
        """Repaint the visible feed tail inside [_feed_top .. _feed_bottom] without artifacts."""
        if not (self._active and self._dock_active):
            return
        vp_h = max(1, self._feed_bottom - self._feed_top + 1)
        cols = max(20, self._cols)
        lines = self._render_replay_lines_locked(cols)
        if not lines:
            self._raw_write(f"\x1b[{self._feed_top};1H\x1b7")
            return
        keep_n = max(1, vp_h - 1) if vp_h >= 2 else 1
        tail = lines[-keep_n:]
        out: list[str] = ["\x1b[?25l\x1b[?7l"]
        for row_off, raw_ln in enumerate(tail):
            term_row = self._feed_top + row_off
            if raw_ln.startswith("\x00RAW_GFX:") and raw_ln.endswith("\x00"):
                gfx_payload = raw_ln[9:-1]
                out.append(f"\x1b[{term_row};1H\x1b[2K{gfx_payload}\x1b[0m")
            else:
                out.append(f"\x1b[{term_row};1H\x1b[2K{raw_ln}\x1b[0m")
        cursor_row = min(self._feed_bottom, self._feed_top + len(tail))
        out.append(f"\x1b[{cursor_row};1H\x1b7\x1b[?7h\x1b[?25h")
        self._raw_write("".join(out))

    def clear_feed(self) -> None:
        """Clear both rendered history and on-screen feed cleanly."""
        with self._io_lock:
            self._render_items.clear()
            self._feed_lines.clear()
            self._stream_partial = ""
            self._last_stream_blank = False
            if self._active:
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
        self._feed_bottom = rows - 2
        self._dock_active = True

        # Reset DECSTBM first, clear entire screen cleanly so resized remnants cannot persist, then re-pin region.
        sync_prefix = "" if clear_screen else "\x1b[?2026h"
        self._raw_write(
            f"{sync_prefix}\x1b[?25l\x1b[r\x1b[2J\x1b[{self._feed_top};{self._feed_bottom}r\x1b[{self._feed_top};1H\x1b7"
        )
        try:
            if not clear_screen:
                if self._browsing_buffer or self.vim_state in ("visual", "visual_line", "scroll"):
                    self._render_viewer_locked()
                    return
                self._replay_feed_locked()
            self._draw_dock_locked()
        finally:
            if not clear_screen:
                self._raw_write("\x1b[?2026l")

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
                self._raw_write("\x1b[?2004l")
            if self._active and self._dock_active:
                sep_row = max(1, self._rows - 1)
                input_row = max(1, self._rows)
                self._raw_write(
                    f"\x1b[{sep_row};1H\x1b[2K"
                    f"\x1b[{input_row};1H\x1b[2K"
                    "\x1b[r\x1b8\r\n"
                )
                self._dock_active = False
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

    def _draw_dock_locked(self) -> None:
        """Draw separator + horizontally clipped input line pinned at terminal bottom."""
        if not self._active:
            return
        prompt = self.prompt_fn()
        if not self._dock_active:
            text = "".join(self._buf)
            self._raw_write(f"\r\x1b[2K{prompt}{text}")
            tail = len(self._buf) - self._cursor
            if tail > 0:
                self._raw_write(f"\x1b[{tail}D")
            return

        sep_row = self._rows - 1
        input_row = self._rows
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

        prompt_len = _visible_len(prompt)
        avail = max(4, cols - prompt_len - 1)
        start = 0 if self._cursor <= avail else self._cursor - avail
        vis_text = "".join(self._buf[start : start + avail])
        cursor_col = max(1, min(cols, prompt_len + (self._cursor - start) + 1))

        self._raw_write(
            "\x1b[?25l\x1b[?7l"
            f"{header_seq}"
            f"\x1b[{sep_row};1H\x1b[2K{rule_bar}"
            f"\x1b[{input_row};1H\x1b[2K{prompt}{vis_text}"
            f"\x1b[{input_row};{cursor_col}H"
            "\x1b[?7h\x1b[?25h"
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
            self._feed_lines.append("[inline preview rendered]")
            is_raw_gfx = ("\x1b_G" in payload) or ("\x1b]1337" in payload) or ("\x1bPq" in payload)
            if is_raw_gfx:
                self._render_items.append(("raw_gfx", payload, None))
            else:
                self._render_items.append(("raw_lines", payload, None))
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
        self._undo_buf = "".join(self._buf)
        self._undo_cur = self._cursor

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
            if submitted is not None:
                submitted.append(act)
            return True
        if act == "cursor_home":
            self._cursor = 0
        elif act == "cursor_end":
            self._cursor = len(self._buf)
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
        self._feed_lines.append(_ANSI_ALL_RE.sub("", f"> {line}"))
        if self._active:
            self._render_items.append(("echo", echo_line, None))
        submitted.append(line)

    def _apply_alt_key(self, ch: str, submitted: list[str] | None = None) -> None:
        act = (
            self._keybinds.lookup("insert", f"\x1b{ch}")
            or self._keybinds.lookup("insert", f"\x1b{ch.lower()}")
        )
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
        self._clamp_viewer_cursor_locked()
        vp_h = max(1, self._feed_bottom - self._feed_top + 1)
        cols = max(20, self._cols)
        (sl, sc), (el, ec) = self._selected_span_locked()
        out = ["\x1b[?25l"]
        for row_off in range(vp_h):
            term_row = self._feed_top + row_off
            idx = self._scroll_top + row_off
            out.append(f"\x1b[{term_row};1H\x1b[2K")
            if idx >= len(lines):
                out.append("\x1b[2m~\x1b[0m")
                continue
            prefix = f"{idx + 1:>4}│ "
            avail = max(8, cols - len(prefix) - 1)
            raw_ln = lines[idx][:avail]
            if self.vim_state == "visual_line" and sl <= idx <= el:
                out.append(f"\x1b[36m{prefix}\x1b[0m\x1b[7m{raw_ln}\x1b[0m")
            elif self.vim_state == "visual" and sl <= idx <= el:
                c0 = sc if idx == sl else 0
                c1 = (ec + 1) if idx == el else len(raw_ln)
                c0 = max(0, min(len(raw_ln), c0))
                c1 = max(c0, min(len(raw_ln), c1))
                out.append(
                    f"\x1b[36m{prefix}\x1b[0m"
                    f"{raw_ln[:c0]}\x1b[7m{raw_ln[c0:c1]}\x1b[0m{raw_ln[c1:]}"
                )
            elif idx == self._sel_cur_line:
                out.append(f"\x1b[1;36m{prefix}\x1b[0m\x1b[4m{raw_ln}\x1b[0m")
            elif self._search_query and (
                (self._search_query in raw_ln)
                if any(c.isupper() for c in self._search_query)
                else (self._search_query.lower() in raw_ln.lower())
            ):
                q = self._search_query
                hay_m = raw_ln if any(c.isupper() for c in q) else raw_ln.lower()
                n_m = q if any(c.isupper() for c in q) else q.lower()
                pos = hay_m.find(n_m)
                out.append(
                    f"\x1b[2m{prefix}\x1b[0m{raw_ln[:pos]}"
                    f"\x1b[30;43m{raw_ln[pos:pos + len(q)]}\x1b[0m"
                    f"{raw_ln[pos + len(q):]}"
                )
            else:
                out.append(f"\x1b[2m{prefix}\x1b[0m{raw_ln}")
        out.append("\x1b[?25h")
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
            self._raw_write(f"\x1b[?2026h\x1b[?25l\x1b[r\x1b[2J\x1b[{self._feed_top};{self._feed_bottom}r")
            try:
                self._replay_feed_locked()
                self._draw_dock_locked()
            finally:
                self._raw_write("\x1b[?2026l")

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
            pasted = "".join(self._paste_buf).replace("\r\n", "\n").replace("\r", "\n")
            self._paste_buf.clear()
            if pasted:
                self._snapshot_undo_locked()
                chars = list(pasted.rstrip("\n") if pasted.count("\n") <= 1 else pasted.strip("\n"))
                self._buf[self._cursor : self._cursor] = chars
                self._cursor += len(chars)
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
            if not self._history:
                return
            if self._hist_idx == len(self._history):
                self._saved_draft = "".join(self._buf)
            if self._hist_idx > 0:
                self._hist_idx -= 1
                self._buf = list(self._history[self._hist_idx])
                self._cursor = len(self._buf)
        elif seq == "[B":  # Down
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
        elif seq == "[D":  # Left
            if self._cursor > 0:
                self._cursor -= 1
        elif seq in ("[1;5C", "[5C", "OC"):  # Ctrl+Right
            self._cursor = self._word_right(self._cursor)
        elif seq in ("[1;5D", "[5D", "OD"):  # Ctrl+Left
            self._cursor = self._word_left(self._cursor)
        elif seq in ("[H", "OH", "[1~"):  # Home
            self._cursor = 0
        elif seq in ("[F", "OF", "[4~"):  # End
            self._cursor = len(self._buf)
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

    def _build_comp_candidates_locked(self, before: str) -> tuple[bool, list[str], list[tuple[str, str]], str, str]:
        stripped = before.lstrip()
        from_colon = stripped.startswith(":")
        probe = ("/" + stripped[1:]) if from_colon else before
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
        return from_colon, matches, hinted, probe, stripped

    def _apply_comp_token_locked(self, candidate: str, *, before: str, from_colon: bool) -> None:
        stripped = before.lstrip()
        probe = ("/" + stripped[1:]) if from_colon else before
        probe_stripped = probe.lstrip()
        parts = probe_stripped.split(maxsplit=1)
        if len(parts) == 2 or (parts and probe_stripped.endswith(" ")):
            tail = parts[1] if len(parts) == 2 else ""
            prefix = tail.split()[-1] if tail and not tail.endswith(" ") else ""
            replace_len = len(prefix)
            out_tok = candidate
        else:
            replace_len = len(stripped)
            out_tok = (":" + candidate.lstrip("/")) if (from_colon and candidate.startswith("/")) else candidate
        start = self._cursor - replace_len
        suffix = "" if out_tok.endswith("/") else " "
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
        out: list[str] = ["\x1b[?2026h\x1b[?25l\x1b[?7l"]
        if self._comp_drawn_rows > total_rows:
            clear_top = max(self._feed_top, self._feed_bottom - self._comp_drawn_rows + 1)
            for r in range(clear_top, start_row):
                out.append(f"\x1b[{r};1H\x1b[2K")

        pos_tag = f"{self._comp_idx + 1}/{total}" if self._comp_idx >= 0 else f"{self._comp_scroll + 1}..{vis_end}/{total}"
        hdr_txt = _clip_plain_text(
            f"─ Complete ({pos_tag} · ↑↓/Tab select · Enter pick · Esc close) ─",
            max(20, cols - 1),
        )
        out.append(f"\x1b[{start_row};1H\x1b[2K\x1b[2;36m{hdr_txt}\x1b[0m")

        pad = min(24, max((len(c) for c, _h in self._comp_items[self._comp_scroll : vis_end]), default=8) + 2)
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

        out.append("\x1b[?7h\x1b[?25h\x1b[?2026l")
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
                self._raw_write("\x1b[?2026h\x1b[?25l")
                try:
                    for r in range(self._feed_top, self._feed_bottom + 1):
                        self._raw_write(f"\x1b[{r};1H\x1b[2K")
                    self._replay_feed_locked()
                    self._draw_dock_locked()
                finally:
                    self._raw_write("\x1b[?2026l")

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
        stripped = before.lstrip()
        if not stripped or not (stripped.startswith(("/", ":")) or "@" in before.rsplit(maxsplit=1)[-1]):
            self._dismiss_comp_menu_locked()
            return
        from_colon, matches, hinted, _probe, _s = self._build_comp_candidates_locked(before)
        if not matches:
            self._dismiss_comp_menu_locked()
            return
        self._comp_items = hinted
        self._comp_from_colon = from_colon
        self._comp_idx = -1
        self._comp_scroll = 0
        self._render_comp_menu_locked()

    def _handle_tab_locked(self) -> None:
        if self.vim_state == "search":
            return
        if self._comp_open and self._comp_items:
            self._move_comp_selection_locked(1)
            return

        before = "".join(self._buf[: self._cursor])
        from_colon, matches, hinted, probe, stripped = self._build_comp_candidates_locked(before)
        if not matches:
            return
        if len(matches) == 1:
            self._apply_comp_token_locked(matches[0], before=before, from_colon=from_colon)
            return

        common = os.path.commonprefix(matches)
        cur_tok = probe.lstrip().split()[-1] if probe.strip() and not probe.endswith(" ") else ""
        if len(common) > len(cur_tok):
            out_common = (":" + common.lstrip("/")) if (from_colon and " " not in probe.lstrip()) else common
            raw_cur = stripped.split()[-1] if stripped and not stripped.endswith(" ") else ""
            start = self._cursor - len(raw_cur)
            self._buf[start : self._cursor] = list(out_common)
            self._cursor = start + len(out_common)
            before = "".join(self._buf[: self._cursor])
            from_colon, matches, hinted, _probe, _stripped = self._build_comp_candidates_locked(before)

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
            # Handle pasted multi-line blocks (e.g. /plan <goal>\n1. ...\n2. ...) as one submission.
            if (
                not self._buf
                and "\n" in chunk
                and chunk.lstrip().lower().startswith(("/plan ", "plan:"))
            ):
                block = chunk.replace("\r\n", "\n").replace("\r", "\n").strip()
                if block:
                    if self._active:
                        self.write_above_prompt(f"{self.prompt_fn()}{block.splitlines()[0]} ... (+pasted steps)")
                    submitted.append(block)
                    return submitted

            for ch in chunk:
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

                if self._in_paste:
                    if ch == "\x1b":
                        self._in_esc = True
                        self._esc_buf = ""
                    else:
                        self._paste_buf.append(ch)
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
                if self._in_esc and not self._esc_buf:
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
