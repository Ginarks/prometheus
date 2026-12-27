"""Customizable Vim/Emacs keybind registry, canonical key parsing, and Ex `:` translation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

KEYBIND_MODES: tuple[str, ...] = ("normal", "visual", "insert", "leader")

# Canonical built-in defaults (mode -> {key_notation: action_or_command})
DEFAULT_KEYBINDS: dict[str, dict[str, str]] = {
    "normal": {
        ":": "enter_command",
        "/": "find_forward",
        "?": "find_backward",
        "n": "find_next",
        "N": "find_prev",
        "j": "move_down",
        "k": "move_up",
        "h": "move_left",
        "l": "move_right",
        "w": "word_next",
        "b": "word_back",
        "0": "line_start",
        "^": "line_first_nonblank",
        "$": "line_end",
        "<C-u>": "half_page_up",
        "<C-b>": "half_page_up",
        "<C-d>": "half_page_down",
        "gg": "top",
        "G": "bottom",
        "i": "insert",
        "I": "insert_bol",
        "a": "append",
        "A": "append_eol",
        "o": "open_line",
        "v": "visual",
        "V": "visual_line",
        "yy": "yank_line",
        "u": "undo",
        "dd": "clear_line",
        "cc": "change_line",
        "q": "quit_viewer",
        "<Space>": "leader_prefix",
        ",": "leader_prefix",
    },
    "visual": {
        "j": "move_down",
        "k": "move_up",
        "h": "move_left",
        "l": "move_right",
        "w": "word_next",
        "b": "word_back",
        "0": "line_start",
        "^": "line_first_nonblank",
        "$": "line_end",
        "<C-u>": "half_page_up",
        "<C-d>": "half_page_down",
        "gg": "top",
        "G": "bottom",
        "v": "visual",
        "V": "visual_line",
        "y": "yank_selection",
        "<CR>": "attach_selection",
        "a": "attach_selection",
        "n": "find_next",
        "N": "find_prev",
    },
    "insert": {
        "<C-a>": "cursor_home",
        "<C-e>": "cursor_end",
        "<C-b>": "cursor_left",
        "<C-f>": "cursor_right",
        "<C-k>": "kill_to_end",
        "<C-u>": "clear_line",
        "<C-w>": "delete_word_back",
        "<C-y>": "yank_kill",
        "<C-p>": "history_prev",
        "<C-n>": "history_next",
        "<C-l>": "redraw",
        "<C-z>": "undo",
        "<C-_>": "undo",
        "<C-g>": "open_palette",
        "<M-p>": "open_palette",
        "<M-v>": "/voice",
        "<M-1>": "/1",
        "<M-2>": "/2",
        "<M-3>": "/3",
        "<M-4>": "/4",
        "<M-CR>": "insert_newline",
        "<M-BS>": "delete_word_back",
        "<M-b>": "word_left",
        "<M-f>": "word_right",
        "<M-d>": "delete_word_forward",
    },
    "leader": {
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
        "t": "/tutor",
        "k": "/consolidate --dry-run",
        "<Space>": "open_palette",
        "1": "/1",
        "2": "/2",
        "3": "/3",
        "4": "/4",
        "a": "/actions",
        "w": "/power status",
        "i": "/incognito",
        "e": "/teach",
        "x": "/context",
        "l": "/var",
    },
}

VALID_BUILTIN_ACTIONS: frozenset[str] = frozenset(
    {
        "enter_command",
        "find_forward",
        "find_backward",
        "find_next",
        "find_prev",
        "move_down",
        "move_up",
        "move_left",
        "move_right",
        "word_next",
        "word_back",
        "line_start",
        "line_first_nonblank",
        "line_end",
        "half_page_up",
        "half_page_down",
        "top",
        "bottom",
        "insert",
        "insert_bol",
        "append",
        "append_eol",
        "open_line",
        "visual",
        "visual_line",
        "yank_line",
        "yank_selection",
        "attach_selection",
        "quit_viewer",
        "leader_prefix",
        "cursor_home",
        "cursor_end",
        "cursor_left",
        "cursor_right",
        "kill_to_end",
        "clear_line",
        "change_line",
        "undo",
        "insert_newline",
        "delete_word_back",
        "yank_kill",
        "history_prev",
        "history_next",
        "redraw",
        "word_left",
        "word_right",
        "delete_word_forward",
        "open_palette",
        "nop",
    }
)

_NAMED_KEYS_TO_RAW: dict[str, str] = {
    "<space>": " ",
    "<spc>": " ",
    "<cr>": "\r",
    "<enter>": "\r",
    "<return>": "\r",
    "<esc>": "\x1b",
    "<tab>": "\t",
    "<bs>": "\x7f",
    "<backspace>": "\x7f",
    "<c-_>": "\x1f",
    "<c-/>": "\x1f",
    "<m-cr>": "\x1b\r",
    "<m-enter>": "\x1b\r",
    "<m-return>": "\x1b\r",
    "<a-cr>": "\x1b\r",
    "<a-enter>": "\x1b\r",
    "<m-bs>": "\x1b\x7f",
    "<m-backspace>": "\x1b\x7f",
    "<a-bs>": "\x1b\x7f",
    "<a-backspace>": "\x1b\x7f",
}

_RAW_TO_DISPLAY: dict[str, str] = {
    " ": "<Space>",
    "\r": "<CR>",
    "\n": "<CR>",
    "\x1b": "<Esc>",
    "\t": "<Tab>",
    "\x7f": "<BS>",
    "\x1f": "<C-_>",
    "\x1b\r": "<M-CR>",
    "\x1b\n": "<M-CR>",
    "\x1b\x7f": "<M-BS>",
    "\x1b\x08": "<M-BS>",
}

# Canonical Vim Ex aliases translated cleanly to slash commands when submitted from `:`
EX_COMMAND_ALIASES: dict[str, str] = {
    "q": "/quit",
    "q!": "/quit",
    "qa": "/quit",
    "quit": "/quit",
    "exit": "/quit",
    "h": "/help",
    "help": "/help",
    "tut": "/tutor",
    "tutor": "/tutor",
    "set": "/settings",
    "settings": "/settings",
    "map": "/keybind",
    "bind": "/keybind",
    "keybind": "/keybind",
    "keys": "/keybind",
    "nmap": "/keybind set normal",
    "vmap": "/keybind set visual",
    "imap": "/keybind set insert",
    "lmap": "/keybind set leader",
    "unmap": "/keybind reset normal",
    "nunmap": "/keybind reset normal",
    "vunmap": "/keybind reset visual",
    "iunmap": "/keybind reset insert",
    "lunmap": "/keybind reset leader",
    "s": "/status",
    "d": "/diff",
    "e": "/exec",
    "w": "/swarm",
    "c": "/commit",
    "r": "/resume",
    "m": "/model",
    "p": "/preview",
    "o": "/open",
    "v": "/voice",
    "k": "/palette",
    "palette": "/palette",
    "a": "/actions",
    "actions": "/actions",
    "next": "/actions",
    "x": "/context",
    "l": "/var",
    "vars": "/var",
    "eco": "/power eco",
    "incog": "/incognito",
    "teach": "/teach",
    "codemap": "/codemap",
}


def key_notation_to_raw(token: str) -> str:
    """Convert Vim key notation (`<C-u>`, `<M-v>`, `<Space>`, `gg`, `:`) to internal raw string."""
    s = str(token or "")
    if not s:
        return ""
    low = s.lower()
    if low in _NAMED_KEYS_TO_RAW:
        return _NAMED_KEYS_TO_RAW[low]
    if low.startswith("<c-") and low.endswith(">") and len(low) == 5:
        letter = low[3]
        if "a" <= letter <= "z":
            return chr(ord(letter) - ord("a") + 1)
    if (low.startswith("<m-") or low.startswith("<a-")) and low.endswith(">") and len(low) == 5:
        return f"\x1b{s[3]}"
    # Allow multi-char normal sequences with `<Space>` prefix etc., or plain characters
    out = s
    for k, v in _NAMED_KEYS_TO_RAW.items():
        if k in out.lower():
            idx = out.lower().find(k)
            out = out[:idx] + v + out[idx + len(k) :]
    return out


def raw_to_key_notation(raw: str) -> str:
    """Convert internal raw key sequence back into readable Vim notation (`<C-u>`, `<Space>`, etc.)."""
    if raw in _RAW_TO_DISPLAY:
        return _RAW_TO_DISPLAY[raw]
    if len(raw) == 1 and 1 <= ord(raw) <= 26:
        return f"<C-{chr(ord('a') + ord(raw) - 1)}>"
    if len(raw) == 2 and raw[0] == "\x1b":
        return f"<M-{raw[1]}>"
    return raw


def normalize_keybind_mode(raw: str) -> str:
    cleaned = (raw or "").strip().lower()
    if cleaned in KEYBIND_MODES:
        return cleaned
    aliases = {"n": "normal", "v": "visual", "i": "insert", "l": "leader", "spc": "leader"}
    if cleaned in aliases:
        return aliases[cleaned]
    raise ValueError(f"Invalid keybind mode '{raw}' (valid: {', '.join(KEYBIND_MODES)})")


def normalize_keybinds_dict(raw: Any) -> dict[str, dict[str, str]]:
    """Sanitize persisted or user-supplied `{mode: {key: action_or_cmd}}` mapping."""
    if not isinstance(raw, dict):
        return {}
    clean: dict[str, dict[str, str]] = {}
    for raw_mode, table in raw.items():
        mode = str(raw_mode or "").strip().lower()
        if mode not in KEYBIND_MODES or not isinstance(table, dict):
            continue
        sub: dict[str, str] = {}
        for k, act in table.items():
            rk = raw_to_key_notation(key_notation_to_raw(str(k)))
            va = str(act or "").strip()
            if rk and va:
                sub[rk] = va
        if sub:
            clean[mode] = sub
    return clean


def translate_ex_command(line: str) -> str:
    """Translate a Vim `:` command line (e.g. `:help`, `:q`, `:set k=v`, `:nmap K /help`) to `/` form."""
    s = (line or "").strip()
    if not s.startswith(":"):
        return line
    body = s[1:].strip()
    if not body:
        return ""
    if body.startswith("/"):
        return body
    parts = body.split(maxsplit=1)
    head = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""
    if head in ("set", "settings") and "=" in rest and " " not in rest.split("=", 1)[0]:
        k, v = rest.split("=", 1)
        return f"/settings {k.strip()} {v.strip()}".strip()
    mapped = EX_COMMAND_ALIASES.get(head)
    if mapped:
        return f"{mapped} {rest}".strip() if rest else mapped
    return f"/{body}"


@dataclass
class KeymapBindings:
    """Effective runtime keymap combining `DEFAULT_KEYBINDS` with user overrides."""

    overrides: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.overrides = normalize_keybinds_dict(self.overrides)

    def effective_map(self, mode: str) -> dict[str, str]:
        """Return `{raw_sequence: action_or_slash_cmd}` with overrides applied and `nop` pruned."""
        base = DEFAULT_KEYBINDS.get(mode, {})
        merged_disp: dict[str, str] = dict(base)
        merged_disp.update(self.overrides.get(mode, {}))
        out: dict[str, str] = {}
        for disp_k, target in merged_disp.items():
            t = str(target or "").strip()
            if not t or t.lower() in ("nop", "unbind", "none"):
                continue
            rk = key_notation_to_raw(disp_k)
            if rk:
                out[rk] = t
        return out

    def prefixes_for(self, mode: str) -> set[str]:
        """Return first-char prefixes required by multi-character bindings in `mode`."""
        eff = self.effective_map(mode)
        out = {k[0] for k in eff if len(k) > 1}
        if mode == "normal":
            # Built-in leader_prefix bindings also act as 1-char prefix wait states
            for rk, act in eff.items():
                if act == "leader_prefix" and len(rk) == 1:
                    out.add(rk)
        return out

    def lookup(self, mode: str, raw_seq: str) -> str:
        return self.effective_map(mode).get(raw_seq, "")

    def set_binding(self, mode: str, key_token: str, target: str) -> tuple[str, str]:
        """Bind `key_token` in `mode` to a built-in action or `/command`."""
        m = normalize_keybind_mode(mode)
        rk = key_notation_to_raw(key_token)
        if not rk:
            raise ValueError("Empty key sequence")
        disp_k = raw_to_key_notation(rk)
        t = str(target or "").strip()
        if not t:
            raise ValueError("Target action or /command cannot be empty")
        if t.lower() not in ("nop", "unbind", "none") and not t.startswith("/") and t not in VALID_BUILTIN_ACTIONS:
            raise ValueError(
                f"Unknown action '{t}'. Pass a /command (starting with '/'), 'nop', or one of: "
                + ", ".join(sorted(VALID_BUILTIN_ACTIONS)[:12])
                + "..."
            )
        self.overrides.setdefault(m, {})[disp_k] = t
        return disp_k, t

    def reset_binding(self, mode: str | None = None, key_token: str | None = None) -> int:
        """Reset one key, one mode, or all overrides; returns number of removed overrides."""
        if mode is None:
            cnt = sum(len(v) for v in self.overrides.values())
            self.overrides.clear()
            return cnt
        m = normalize_keybind_mode(mode)
        if key_token is None:
            cnt = len(self.overrides.get(m, {}))
            self.overrides.pop(m, None)
            return cnt
        rk = key_notation_to_raw(key_token)
        disp_k = raw_to_key_notation(rk)
        tbl = self.overrides.get(m, {})
        if disp_k in tbl:
            del tbl[disp_k]
            if not tbl:
                self.overrides.pop(m, None)
            return 1
        return 0

    def display_rows(self, mode_filter: str = "") -> list[tuple[str, str, str, bool]]:
        """Return `(mode, key_notation, target, is_custom)` rows sorted cleanly."""
        modes = (normalize_keybind_mode(mode_filter),) if mode_filter else KEYBIND_MODES
        rows: list[tuple[str, str, str, bool]] = []
        for m in modes:
            base = DEFAULT_KEYBINDS.get(m, {})
            ovr = self.overrides.get(m, {})
            keys = list(dict.fromkeys([*base.keys(), *ovr.keys()]))
            for k in keys:
                if k in ovr:
                    rows.append((m, k, ovr[k], True))
                elif k in base:
                    rows.append((m, k, base[k], False))
        return rows

    def to_dict(self) -> dict[str, dict[str, str]]:
        return normalize_keybinds_dict(self.overrides)
