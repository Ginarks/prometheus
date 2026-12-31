"""Conversation-scoped Lego-brick variables (`[tool] var`, `/var`, `$VAR` expansion, auto asset bricks).

Lets both the user and the agent store reusable conversation state — such as art direction
(`STYLE`), color palettes (`PALETTE`), reference images (`REF`), base meshes (`BASE`), or
output directories (`OUT_DIR`) — and compose them across native tools (`$STYLE`, `${BASE}`)
and shell commands (injected safely via subprocess `env`, never string-interpolated into bash).

Security & KV-cache guarantees:
  - Strictly conversation-scoped (`state.conv_vars`); saved with the session, cleared on `/new`
    and `--incognito`, never written to `.env` or `os.environ`.
  - Denylist blocks OS/privilege/routing/credential variables (`PATH`, `LD_*`, `GIN_*`, `*_KEY`,
    `*_TOKEN`, `*_SECRET`, `*_PROXY`, etc.).
  - Rendered as a compact tray in per-turn context / `/do` state card (never mutating `msgs[0]`).
"""

from __future__ import annotations

import re
import shlex
from typing import Any

MAX_CONV_VARS = 24
MAX_CONV_VAR_VALUE_CHARS = 320

_VALID_VAR_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,31}$")
_VAR_REF_RE = re.compile(r"(?<!\\)(?:\$\{([A-Z][A-Z0-9_]{0,31})\}|\$([A-Z][A-Z0-9_]{0,31})\b)")

_BLOCKED_EXACT = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "PWD",
        "OLDPWD",
        "TMPDIR",
        "IFS",
        "ENV",
        "BASH_ENV",
        "PROMPT_COMMAND",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONSTARTUP",
        "NODE_OPTIONS",
        "GIT_SSH",
        "GIT_SSH_COMMAND",
        "EDITOR",
        "VISUAL",
        "NO_PROXY",
    }
)

_BLOCKED_PREFIXES = (
    "GIN_",
    "LD_",
    "DYLD_",
    "HF_",
    "TRANSFORMERS_",
    "HTTP_",
    "HTTPS_",
    "ALL_",
    "SUDO_",
    "SSH_",
    "SSL_",
    "CURL_",
    "REQUESTS_",
    "AWS_",
    "GCP_",
    "OPENAI_",
    "ANTHROPIC_",
    "NANOGPT_",
    "MIOPEN_",
    "ROCM_",
    "CUDA_",
    "HIP_",
    "PYTORCH_",
)

_BLOCKED_SUFFIXES = (
    "_KEY",
    "_TOKEN",
    "_SECRET",
    "_PASSWORD",
    "_PASSWD",
    "_CREDENTIAL",
    "_CREDENTIALS",
    "_PROXY",
)


def validate_var_name(raw_name: str) -> tuple[str, str]:
    """Normalize and validate a conversation variable name, returning `(CANONICAL_NAME, error_msg)`."""
    name = (raw_name or "").strip().lstrip("$").upper()
    if not name or not _VALID_VAR_NAME_RE.match(name):
        return "", f"invalid variable name '{raw_name}' (use A-Z, 0-9, _; must start with a letter, <= 32 chars)"
    if (
        name in _BLOCKED_EXACT
        or any(name.startswith(p) for p in _BLOCKED_PREFIXES)
        or any(name.endswith(s) for s in _BLOCKED_SUFFIXES)
    ):
        return "", f"reserved/protected variable name '{name}' cannot be set in conversation vars"
    return name, ""


def set_conv_var(store: dict[str, str], raw_name: str, raw_value: str) -> tuple[bool, str]:
    """Validate and set `NAME=value` inside `store` with bounded count and length."""
    name, err = validate_var_name(raw_name)
    if err:
        return False, err
    if name not in store and len(store) >= MAX_CONV_VARS:
        return False, f"conversation var limit reached ({MAX_CONV_VARS}); unset one first (`var unset <NAME>`)"
    val = " ".join((raw_value or "").replace("\r", " ").replace("\n", " ").split()).strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        val = val[1:-1].strip()
    if not val:
        return False, f"empty value for '{name}' (use `var unset {name}` to remove it)"
    if len(val) > MAX_CONV_VAR_VALUE_CHARS:
        val = val[:MAX_CONV_VAR_VALUE_CHARS].rstrip()
    store[name] = val
    return True, f"{name}={val}"


def unset_conv_var(store: dict[str, str], raw_name: str) -> tuple[bool, str]:
    """Remove a conversation variable by name (case-insensitive)."""
    name = (raw_name or "").strip().lstrip("$").upper()
    if name in store:
        del store[name]
        return True, f"unset {name}"
    return False, f"not set: {name}"


def expand_conv_vars(text: str, store: dict[str, str] | None) -> str:
    """Expand `$NAME` and `${NAME}` tokens for keys present in `store`, leaving unknown vars untouched."""
    if not text or not store or "$" not in text:
        return text

    def _repl(match: re.Match[str]) -> str:
        key = match.group(1) or match.group(2) or ""
        if key in store:
            return store[key]
        return match.group(0)

    return _VAR_REF_RE.sub(_repl, text)


def safe_subprocess_env(base_env: dict[str, str], store: dict[str, str] | None) -> dict[str, str]:
    """Return a copy of `base_env` overlaid with validated conversation vars for shell subprocesses."""
    if not store:
        return base_env
    merged = dict(base_env)
    for k, v in store.items():
        canon, err = validate_var_name(k)
        if not err and isinstance(v, str):
            merged[canon] = v
    return merged


def format_conv_vars_card(store: dict[str, str] | None) -> str:
    """Render active conversation vars as a compact context card (empty string when none set)."""
    if not store:
        return ""
    lines = ["# active conversation vars (Lego bricks — use $NAME or ${NAME} in tools & shell)"]
    for k, v in store.items():
        canon, err = validate_var_name(k)
        if not err and v:
            lines.append(f"{canon}={v}")
    return "\n".join(lines) if len(lines) > 1 else ""


_ASSET_OUT_RE = re.compile(
    r"^\[(?:img|3d|snap|decimate_glb|sculpt_glb|studio_char|gen_world|scene_compose)\]\s+(?:generated|assembled|grafted|captured|decimated|smoothed|wrote)\s+(\S+)",
    re.IGNORECASE,
)
_PREVIEW_OUT_RE = re.compile(r"\|\s*preview=([^\s(|]+)", re.IGNORECASE)


def auto_record_asset_vars(store: dict[str, str] | None, verb: str, output: str) -> None:
    """Auto-populate `$LAST_IMG`, `$LAST_3D`, `$LAST_PREVIEW`, `$LAST_SNAP` when asset tools succeed."""
    if store is None or not output or output.lstrip().lower().startswith("error:"):
        return
    first_line = output.strip().splitlines()[0] if output.strip() else ""
    m_out = _ASSET_OUT_RE.match(first_line)
    if m_out:
        path_val = m_out.group(1).strip().rstrip(".,;)")
        low_v = (verb or "").strip().lower()
        if low_v == "gen_img":
            store["LAST_IMG"] = path_val[:MAX_CONV_VAR_VALUE_CHARS]
        elif low_v in ("gen_3d", "gen_world", "scene_compose", "graft_glb", "assemble_glb", "anim_glb", "decimate_glb", "sculpt_glb", "studio_char"):
            store["LAST_3D"] = path_val[:MAX_CONV_VAR_VALUE_CHARS]
        elif low_v == "snap":
            store["LAST_SNAP"] = path_val[:MAX_CONV_VAR_VALUE_CHARS]
    m_prev = _PREVIEW_OUT_RE.search(first_line)
    if m_prev:
        store["LAST_PREVIEW"] = m_prev.group(1).strip().rstrip(".,;)")[:MAX_CONV_VAR_VALUE_CHARS]


def _parse_var_assignment(rest: str) -> tuple[str, str]:
    """Parse `NAME=value` or `NAME value` into `(name, value)`."""
    cleaned = (rest or "").strip()
    if not cleaned:
        return "", ""
    eq_idx = cleaned.find("=")
    sp_idx = cleaned.find(" ")
    if eq_idx > 0 and (sp_idx == -1 or eq_idx < sp_idx):
        return cleaned[:eq_idx].strip(), cleaned[eq_idx + 1 :].strip()
    parts = cleaned.split(None, 1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return parts[0].strip(), ""


def dispatch_native_var(text: str, *, state: Any = None) -> str | None:
    """Execute `[tool] var [list|get <NAME>|set <NAME>=<val>|<NAME>=<val>|unset <NAME>|clear]`."""
    stripped = (text or "").strip()
    low = stripped.lower()
    if low != "[tool] var" and not low.startswith("[tool] var "):
        return None
    if state is None:
        return "error: conversation vars unavailable without session state"
    store = getattr(state, "conv_vars", None)
    if not isinstance(store, dict):
        store = {}
        try:
            state.conv_vars = store
        except Exception:
            return "error: cannot initialize conv_vars on state"

    arg = stripped[10:].strip()
    if not arg or arg.lower() in ("ls", "list", "status"):
        if not store:
            return "[var] (no conversation vars set; use `var STYLE=...` or `var BASE=assets/hero.glb`)"
        from gintools.term_links import term_link

        lines = [f"[var] {len(store)}/{MAX_CONV_VARS} active:"]
        for k, v in store.items():
            dv = term_link(v, v) if (v.startswith("/") or v.startswith(("http://", "https://", "file://"))) else v
            lines.append(f"  {k}={dv}")
        return "\n".join(lines)

    parts = arg.split(None, 1)
    head = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""

    if head in ("clear", "reset"):
        n = len(store)
        store.clear()
        return f"[var] cleared {n} conversation var(s)"

    if head in ("unset", "rm", "del", "drop", "delete"):
        if not rest:
            return "error: usage: var unset <NAME>"
        ok, msg = unset_conv_var(store, rest)
        return f"[var] {msg}" if ok else f"error: {msg}"

    if head == "get":
        if not rest:
            return "error: usage: var get <NAME>"
        key = rest.strip().lstrip("$").upper()
        if key in store:
            return f"[var] {key}={store[key]}"
        return f"error: conversation var not set: {key}"

    assign_raw = rest if head == "set" else arg
    name, val = _parse_var_assignment(assign_raw)
    if not name:
        return "error: usage: var [list | NAME=value | get NAME | unset NAME | clear]"
    if not val and "=" not in assign_raw and head != "set":
        # Treat bare `[tool] var STYLE` as lookup!
        key = name.lstrip("$").upper()
        if key in store:
            return f"[var] {key}={store[key]}"
        return f"error: conversation var not set: {key}"
    # Expand existing vars in value too so `OUT=$OUT_DIR/hero.glb` composes like Lego bricks!
    expanded_val = expand_conv_vars(val, store)
    ok, msg = set_conv_var(store, name, expanded_val)
    return f"[var] set {msg}" if ok else f"error: {msg}"
