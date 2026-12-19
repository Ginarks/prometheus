"""Non-blocking cbreak terminal I/O with sticky bottom prompt, history, and Tab completion."""

from __future__ import annotations

import atexit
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
from engine.cmd_registry import complete_slash_line
from ui.tui import DEFAULT_HISTORY_PATH

_ANSI_SGR_RE = re.compile(r"\x1b\[[0-9;]*m")
_ANSI_ALL_RE = re.compile(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def _visible_len(text: str) -> int:
    return len(_ANSI_SGR_RE.sub("", text or ""))


def default_slash_completer(line_before_cursor: str, *, cwd: str | None = None) -> list[str]:
    """Return matching slash commands, subcommands, `@path` refs, or `/settings <key> <value>` options."""
    return complete_slash_line(line_before_cursor, cwd=cwd)


_VIM_LEADER_ACTIONS: dict[str, str] = {
    "s": "/status",
    "d": "/diff",
    "p": "/preview",
    "o": "/open",
    "v": "/voice",
    "u": "/undo",
    "c": "/commit",
    "m": "/model",
    "g": "/settings",
    "h": "/history",
    "r": "/resume",
    "/": "/help",
}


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
        on_resize_fn: Callable[[int, int], None] | None = None,
    ) -> None:
        self.in_stream = sys.stdin if in_stream is None else in_stream
        self.out_stream = sys.stdout if out_stream is None else out_stream
        self.console = console or Console(file=self.out_stream)
        self.prompt_fn = prompt_fn or (lambda: f"{load_runtime_config().prompt_label}> ")
        self.status_line_fn = status_line_fn
        self.header_line_fn = header_line_fn
        self.cwd_fn = cwd_fn
        self.completer_fn = completer_fn or (
            lambda s: default_slash_completer(s, cwd=self.cwd_fn() if self.cwd_fn is not None else None)
        )
        self.on_resize_fn = on_resize_fn
        self.history_path = Path(history_path).expanduser()
        self.max_history = max_history
        self.edit_mode: str = "vim" if str(keymap).strip().lower() in ("vim", "vi", "modal") else "standard"
        self.vim_state: str = "insert"
        self._vim_pending: str = ""
        self._kill_buf: str = ""
        self._undo_buf: str = ""
        self._undo_cur: int = 0
        self._in_paste: bool = False
        self._paste_buf: list[str] = []

        self._feed_lines: deque[str] = deque(maxlen=2000)
        self._view_lines: list[str] = []
        self._view_source: str = ""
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

    def _record_feed_item_locked(self, item: Any) -> None:
        if isinstance(item, str):
            raw_lines = item.splitlines() or [""]
        else:
            buf = io.StringIO()
            tmp_con = Console(file=buf, width=max(40, self._cols - 2), no_color=True, legacy_windows=False)
            tmp_con.print(item)
            raw_lines = buf.getvalue().splitlines() or [""]
        for ln in raw_lines:
            self._feed_lines.append(_ANSI_ALL_RE.sub("", ln).rstrip())

    def _setup_dock_locked(self, *, clear_screen: bool) -> None:
        prev_rows = self._rows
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
        if rows < 6:
            if self._dock_active:
                self._raw_write("\x1b[r")
            self._dock_active = False
            self._feed_top = 1
            self._feed_bottom = rows
            return

        has_header = self.header_line_fn is not None and rows >= 8
        self._feed_top = 2 if has_header else 1
        self._feed_bottom = rows - 2
        if clear_screen:
            self._dock_active = True
            self._raw_write(f"\x1b[2J\x1b[{self._feed_top};{self._feed_bottom}r\x1b[{self._feed_top};1H\x1b7")
        else:
            # Erase old header/dock rows before shrinking/growing scroll region.
            if self._dock_active and prev_rows >= 2:
                self._raw_write(
                    f"\x1b[{prev_rows - 1};1H\x1b[2K\x1b[{prev_rows};1H\x1b[2K"
                )
            self._dock_active = True
            self._raw_write(
                f"\x1b[{self._feed_top};{self._feed_bottom}r\x1b[{self._feed_bottom};1H\x1b7"
            )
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
        self.out_stream.write(data)
        self.out_stream.flush()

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
            elif self.vim_state == "scroll":
                src_tag = self._view_source or "chat"
                v_badge = f"SCROLL {src_tag} L{self._sel_cur_line + 1}/{max(1, len(self._active_view_lines_locked()))}"
            elif self.vim_state == "normal":
                v_badge = "N"
            else:
                v_badge = "I"
            status_txt = f"[{v_badge}] {status_txt}".strip() if status_txt else f"[{v_badge}]"
        elif self.vim_state == "scroll":
            v_badge = f"SCROLL L{self._sel_cur_line + 1}/{max(1, len(self._active_view_lines_locked()))}"
            status_txt = f"[{v_badge}] {status_txt}".strip() if status_txt else f"[{v_badge}]"
        if status_txt:
            max_lbl = max(10, cols - 7)
            clipped = status_txt if len(status_txt) <= max_lbl else status_txt[: max_lbl - 3] + "..."
            lead = f"── {clipped} "
            fill = max(1, cols - _visible_len(lead) - 1)
            rule_bar = f"\x1b[2m── \x1b[0;36m{clipped}\x1b[0m \x1b[2m{'─' * fill}\x1b[0m"
        else:
            rule_bar = f"\x1b[2m{'─' * max(1, cols - 1)}\x1b[0m"

        header_seq = ""
        if self._feed_top == 2 and self.header_line_fn is not None:
            hdr_txt = ""
            try:
                try:
                    raw_hdr = self.header_line_fn(cols)  # type: ignore[call-arg]
                except TypeError:
                    raw_hdr = self.header_line_fn()
                hdr_txt = " ".join(str(raw_hdr or "").split())
            except Exception:
                hdr_txt = ""
            hdr_cap = max(10, cols - 2)
            hdr_vis = hdr_txt if len(hdr_txt) <= hdr_cap else hdr_txt[: hdr_cap - 3] + "..."
            pad_n = max(0, cols - len(hdr_vis) - 1)
            header_seq = f"\x1b[1;1H\x1b[2K\x1b[1;37;44m {hdr_vis}{' ' * pad_n}\x1b[0m"

        prompt_len = _visible_len(prompt)
        avail = max(8, cols - prompt_len - 1)
        start = 0 if self._cursor <= avail else self._cursor - avail
        vis_text = "".join(self._buf[start : start + avail])
        cursor_col = min(cols, prompt_len + (self._cursor - start) + 1)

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
            self._record_feed_item_locked(item)
            if self.vim_state in ("scroll", "visual", "visual_line"):
                self._draw_dock_locked()
                return
            if self._active and self._dock_active:
                self._raw_write("\x1b8")
                if isinstance(item, str):
                    self.console.print(item, style=style, highlight=False, markup=False)
                else:
                    self.console.print(item)
                self._raw_write("\x1b7")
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

    def _submit_line_locked(self, submitted: list[str]) -> None:
        line = "".join(self._buf)
        self._buf.clear()
        self._cursor = 0
        self._hist_idx = len(self._history)
        self.vim_state = "insert"
        self._vim_pending = ""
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
        submitted.append(line)

    def _apply_alt_key(self, ch: str, submitted: list[str] | None = None) -> None:
        if ch in ("v", "V") and submitted is not None:
            submitted.append("/voice")
            return
        if ch in ("b", "B"):
            self._cursor = self._word_left(self._cursor)
        elif ch in ("f", "F"):
            self._cursor = self._word_right(self._cursor)
        elif ch in ("d", "D"):
            end = self._word_right(self._cursor)
            if end > self._cursor:
                self._snapshot_undo_locked()
                self._kill_buf = "".join(self._buf[self._cursor : end])
                del self._buf[self._cursor : end]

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
        if self.vim_state == "scroll":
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
            else:
                out.append(f"\x1b[2m{prefix}\x1b[0m{raw_ln}")
        out.append("\x1b[?25h")
        self._raw_write("".join(out))
        self._draw_dock_locked()

    def _exit_viewer_locked(self, *, next_state: str = "normal") -> None:
        self._view_lines = []
        self._view_source = ""
        self._vim_pending = ""
        self.vim_state = next_state if self.edit_mode == "vim" else "insert"
        if self._active and self._dock_active:
            vp_h = max(1, self._feed_bottom - self._feed_top + 1)
            tail = list(self._feed_lines)[-vp_h:]
            cols = max(20, self._cols)
            out = ["\x1b[?25l"]
            for row_off in range(vp_h):
                term_row = self._feed_top + row_off
                out.append(f"\x1b[{term_row};1H\x1b[2K")
                if row_off < len(tail):
                    out.append(tail[row_off][: max(10, cols - 1)])
            last_row = self._feed_top + max(0, min(len(tail), vp_h) - 1)
            out.append(f"\x1b[{last_row};1H\r\n\x1b7\x1b[?25h")
            self._raw_write("".join(out))
            self._draw_dock_locked()

    def open_file_viewer(self, path_label: str, text_lines: list[str]) -> None:
        """Load file/content lines into the scrollable Vim Visual viewer."""
        with self._io_lock:
            self._view_lines = [ln.rstrip("\r\n") for ln in text_lines]
            self._view_source = path_label
            self._sel_cur_line = 0
            self._sel_cur_col = 0
            self._sel_anchor_line = 0
            self._sel_anchor_col = 0
            self._scroll_top = 0
            self._vim_pending = ""
            self.vim_state = "scroll"
            self._render_viewer_locked()

    def _enter_viewer_locked(self, mode: str = "scroll", *, page_up: bool = False) -> bool:
        lines = self._active_view_lines_locked()
        if not lines:
            return False
        vp_h = max(1, self._feed_bottom - self._feed_top + 1)
        if self.vim_state not in ("scroll", "visual", "visual_line"):
            self._sel_cur_line = len(lines) - 1
            if page_up:
                self._sel_cur_line = max(0, self._sel_cur_line - max(1, vp_h // 2))
            self._sel_cur_col = 0
            self._sel_anchor_line = self._sel_cur_line
            self._sel_anchor_col = 0
            self._scroll_top = max(0, len(lines) - vp_h)
        if mode in ("visual", "visual_line"):
            self._sel_anchor_line = self._sel_cur_line
            self._sel_anchor_col = self._sel_cur_col
        self.vim_state = mode
        self._vim_pending = ""
        self._render_viewer_locked()
        return True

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

    def _handle_viewer_char_locked(self, ch: str) -> None:
        lines = self._active_view_lines_locked()
        if not lines:
            self._exit_viewer_locked(next_state="normal")
            return
        if self._vim_pending == "g":
            self._vim_pending = ""
            if ch == "g":
                self._sel_cur_line = 0
                self._sel_cur_col = 0
                self._render_viewer_locked()
            return
        if ch == "g":
            self._vim_pending = "g"
            return
        if ch == "q":
            self._exit_viewer_locked(next_state="normal")
            return
        if ch in ("\r", "\n", "a"):
            self._attach_selection_to_prompt_locked()
            return
        if ch == "y":
            txt, _, _ = self._extract_selected_text_locked()
            self._kill_buf = txt
            self._exit_viewer_locked(next_state="normal")
            return
        if ch == "v":
            if self.vim_state == "visual":
                self.vim_state = "scroll"
            else:
                self._sel_anchor_line = self._sel_cur_line
                self._sel_anchor_col = self._sel_cur_col
                self.vim_state = "visual"
            self._render_viewer_locked()
            return
        if ch == "V":
            if self.vim_state == "visual_line":
                self.vim_state = "scroll"
            else:
                self._sel_anchor_line = self._sel_cur_line
                self._sel_anchor_col = self._sel_cur_col
                self.vim_state = "visual_line"
            self._render_viewer_locked()
            return

        vp_h = max(1, self._feed_bottom - self._feed_top + 1)
        half = max(1, vp_h // 2)
        if ch == "j":
            self._sel_cur_line += 1
        elif ch == "k":
            self._sel_cur_line -= 1
        elif ch == "h":
            self._sel_cur_col = max(0, self._sel_cur_col - 1)
        elif ch == "l":
            self._sel_cur_col += 1
        elif ch in ("0", "^"):
            self._sel_cur_col = 0
        elif ch == "$":
            cur_ln = lines[max(0, min(len(lines) - 1, self._sel_cur_line))]
            self._sel_cur_col = max(0, len(cur_ln) - 1)
        elif ch == "w":
            cur_ln = lines[self._sel_cur_line]
            i = self._sel_cur_col
            while i < len(cur_ln) and not cur_ln[i].isspace():
                i += 1
            while i < len(cur_ln) and cur_ln[i].isspace():
                i += 1
            self._sel_cur_col = min(max(0, len(cur_ln) - 1), i) if cur_ln else 0
        elif ch == "b":
            cur_ln = lines[self._sel_cur_line]
            i = min(self._sel_cur_col, len(cur_ln))
            while i > 0 and cur_ln[i - 1].isspace():
                i -= 1
            while i > 0 and not cur_ln[i - 1].isspace():
                i -= 1
            self._sel_cur_col = i
        elif ch == "\x15":  # Ctrl+U
            self._sel_cur_line -= half
        elif ch == "\x04":  # Ctrl+D
            self._sel_cur_line += half
        elif ch == "G":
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
            self._enter_viewer_locked("scroll", page_up=True)
            return
        if seq == "[6~":  # PgDn
            if self.vim_state in ("scroll", "visual", "visual_line"):
                self._handle_viewer_char_locked("\x04")
            return
        if self.vim_state in ("scroll", "visual", "visual_line"):
            if seq == "[A":
                self._handle_viewer_char_locked("k")
                return
            if seq == "[B":
                self._handle_viewer_char_locked("j")
                return
            if seq == "[C":
                self._handle_viewer_char_locked("l")
                return
            if seq == "[D":
                self._handle_viewer_char_locked("h")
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

    def _enter_vim_normal_locked(self) -> None:
        if self.vim_state in ("scroll", "visual", "visual_line"):
            self._exit_viewer_locked(next_state="normal")
            return
        if self.edit_mode != "vim":
            return
        self.vim_state = "normal"
        self._vim_pending = ""
        if self._cursor > 0 and self._cursor >= len(self._buf):
            self._cursor = max(0, len(self._buf) - 1)

    def _handle_vim_normal_char(self, ch: str, submitted: list[str]) -> bool:
        """Handle one key in Vim normal mode. Returns True if caller should break."""
        if self._vim_pending in (" ", ","):
            self._vim_pending = ""
            cmd = _VIM_LEADER_ACTIONS.get(ch)
            if cmd:
                self._buf.clear()
                self._cursor = 0
                submitted.append(cmd)
                return False
            return False

        if self._vim_pending == "g":
            self._vim_pending = ""
            if ch == "g":
                self._enter_viewer_locked("scroll")
                self._sel_cur_line = 0
                self._sel_cur_col = 0
                self._render_viewer_locked()
            return False

        if self._vim_pending in ("d", "c", "y"):
            op = self._vim_pending
            self._vim_pending = ""
            if ch == op:
                self._snapshot_undo_locked()
                self._kill_buf = "".join(self._buf)
                if op in ("d", "c"):
                    self._buf.clear()
                    self._cursor = 0
                if op == "c":
                    self.vim_state = "insert"
                return False
            if ch == "w" and op in ("d", "c"):
                end = self._word_right(self._cursor)
                if end > self._cursor:
                    self._snapshot_undo_locked()
                    self._kill_buf = "".join(self._buf[self._cursor : end])
                    del self._buf[self._cursor : end]
                if op == "c":
                    self.vim_state = "insert"
                return False
            if ch == "$" and op in ("d", "c"):
                self._snapshot_undo_locked()
                self._kill_buf = "".join(self._buf[self._cursor :])
                del self._buf[self._cursor :]
                if op == "c":
                    self.vim_state = "insert"
                return False
            return False

        if ch in ("d", "c", "y", ",", " ", "g"):
            self._vim_pending = ch
            return False
        if ch in ("v", "V"):
            self._enter_viewer_locked("visual_line" if ch == "V" else "visual")
            return False
        if ch in ("\x15", "\x02"):  # Ctrl+U / Ctrl+B scroll up in Normal
            self._enter_viewer_locked("scroll", page_up=True)
            return False
        if ch == "G":
            self._enter_viewer_locked("scroll")
            return False
        if ch == ":":
            self._snapshot_undo_locked()
            self._buf = ["/"]
            self._cursor = 1
            self.vim_state = "insert"
            return False
        if ch == "h":
            self._cursor = max(0, self._cursor - 1)
        elif ch == "l":
            if self._buf:
                self._cursor = min(len(self._buf) - 1, self._cursor + 1)
        elif ch in ("0", "^"):
            self._cursor = 0
        elif ch == "$":
            self._cursor = max(0, len(self._buf) - 1) if self._buf else 0
        elif ch == "w":
            nxt = self._word_right(self._cursor)
            self._cursor = min(max(0, len(self._buf) - 1), nxt) if self._buf else 0
        elif ch == "b":
            self._cursor = self._word_left(self._cursor)
        elif ch == "e":
            self._cursor = self._word_end(self._cursor)
        elif ch == "k":
            self._apply_escape_seq("[A")
            if self._buf:
                self._cursor = min(self._cursor, len(self._buf) - 1)
        elif ch == "j":
            self._apply_escape_seq("[B")
            if self._buf:
                self._cursor = min(self._cursor, len(self._buf) - 1)
        elif ch == "i":
            self.vim_state = "insert"
        elif ch == "a":
            if self._cursor < len(self._buf):
                self._cursor += 1
            self.vim_state = "insert"
        elif ch == "I":
            self._cursor = 0
            self.vim_state = "insert"
        elif ch == "A":
            self._cursor = len(self._buf)
            self.vim_state = "insert"
        elif ch == "x":
            if 0 <= self._cursor < len(self._buf):
                self._snapshot_undo_locked()
                self._kill_buf = self._buf.pop(self._cursor)
                if self._cursor >= len(self._buf) and self._cursor > 0:
                    self._cursor -= 1
        elif ch == "X":
            if self._cursor > 0:
                self._snapshot_undo_locked()
                self._kill_buf = self._buf.pop(self._cursor - 1)
                self._cursor -= 1
        elif ch == "D":
            self._snapshot_undo_locked()
            self._kill_buf = "".join(self._buf[self._cursor :])
            del self._buf[self._cursor :]
        elif ch == "C":
            self._snapshot_undo_locked()
            self._kill_buf = "".join(self._buf[self._cursor :])
            del self._buf[self._cursor :]
            self.vim_state = "insert"
        elif ch in ("p", "P") and self._kill_buf:
            self._snapshot_undo_locked()
            ins_at = min(len(self._buf), self._cursor + 1) if (ch == "p" and self._buf) else self._cursor
            chars = list(self._kill_buf)
            self._buf[ins_at:ins_at] = chars
            self._cursor = ins_at + max(0, len(chars) - 1)
        elif ch == "u":
            cur_s, cur_p = "".join(self._buf), self._cursor
            self._buf = list(self._undo_buf)
            self._cursor = min(len(self._buf), self._undo_cur)
            self._undo_buf, self._undo_cur = cur_s, cur_p
        return False

    def _handle_tab_locked(self) -> None:
        before = "".join(self._buf[: self._cursor])
        matches = self.completer_fn(before)
        if not matches:
            return
        if len(matches) == 1:
            completion = matches[0]
            stripped = before.lstrip()
            parts = stripped.split(maxsplit=1)
            if len(parts) == 2 or (parts and stripped.endswith(" ")):
                tail = parts[1] if len(parts) == 2 else ""
                prefix = tail.split()[-1] if tail and not tail.endswith(" ") else ""
                replace_len = len(prefix)
            else:
                replace_len = len(stripped)
            start = self._cursor - replace_len
            suffix = "" if completion.endswith("/") else " "
            self._buf[start : self._cursor] = list(completion + suffix)
            self._cursor = start + len(completion) + len(suffix)
            return

        common = os.path.commonprefix(matches)
        cur_tok = before.lstrip().split()[-1] if before.strip() and not before.endswith(" ") else ""
        if len(common) > len(cur_tok):
            start = self._cursor - len(cur_tok)
            self._buf[start : self._cursor] = list(common)
            self._cursor = start + len(common)
        self.write_above_prompt("  " + "  ".join(matches))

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
                if self.vim_state in ("scroll", "visual", "visual_line"):
                    self._handle_viewer_char_locked(ch)
                    continue
                if ch in ("\r", "\n"):
                    self._submit_line_locked(submitted)
                    continue
                if ch == "\x04":  # Ctrl+D
                    if not self._buf:
                        self._eof = True
                        break
                    continue
                if ch == "\x0c":  # Ctrl+L
                    if self._active:
                        self._setup_dock_locked(clear_screen=True)
                    continue

                if self.edit_mode == "vim" and self.vim_state == "normal":
                    if self._handle_vim_normal_char(ch, submitted):
                        break
                    continue

                if ch in ("\x7f", "\x08"):  # Backspace
                    if self._cursor > 0:
                        self._snapshot_undo_locked()
                        self._buf.pop(self._cursor - 1)
                        self._cursor -= 1
                elif ch == "\x01":  # Ctrl+A
                    self._cursor = 0
                elif ch == "\x02":  # Ctrl+B
                    self._cursor = max(0, self._cursor - 1)
                elif ch == "\x05":  # Ctrl+E
                    self._cursor = len(self._buf)
                elif ch == "\x06":  # Ctrl+F
                    if self._cursor < len(self._buf):
                        self._cursor += 1
                elif ch == "\x0b":  # Ctrl+K
                    self._snapshot_undo_locked()
                    self._kill_buf = "".join(self._buf[self._cursor :])
                    del self._buf[self._cursor :]
                elif ch == "\x0e":  # Ctrl+N
                    self._apply_escape_seq("[B")
                elif ch == "\x10":  # Ctrl+P
                    self._apply_escape_seq("[A")
                elif ch == "\x15":  # Ctrl+U
                    self._snapshot_undo_locked()
                    self._kill_buf = "".join(self._buf)
                    self._buf.clear()
                    self._cursor = 0
                elif ch == "\x17":  # Ctrl+W
                    self._snapshot_undo_locked()
                    start = self._word_left(self._cursor)
                    if start < self._cursor:
                        self._kill_buf = "".join(self._buf[start : self._cursor])
                        del self._buf[start : self._cursor]
                        self._cursor = start
                elif ch == "\x19" and self._kill_buf:  # Ctrl+Y
                    self._snapshot_undo_locked()
                    chars = list(self._kill_buf)
                    self._buf[self._cursor : self._cursor] = chars
                    self._cursor += len(chars)
                elif ch == "\t":
                    self._handle_tab_locked()
                elif ch >= " ":
                    self._snapshot_undo_locked()
                    self._buf.insert(self._cursor, ch)
                    self._cursor += 1

            # Programmatic feed_text("\x1b") without active fd switches Vim / exits viewer immediately.
            if self._fd is None and self._in_esc and not self._esc_buf and (
                self.edit_mode == "vim" or self.vim_state in ("scroll", "visual", "visual_line")
            ):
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
        wait_t = 0.035 if (self._in_esc and not self._esc_buf and self.edit_mode == "vim") else max(0.0, timeout)
        r, _, _ = select.select([self._fd], [], [], wait_t)
        if not r:
            with self._io_lock:
                if self._in_esc and not self._esc_buf:
                    self._in_esc = False
                    if self.edit_mode == "vim" or self.vim_state in ("scroll", "visual", "visual_line"):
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
