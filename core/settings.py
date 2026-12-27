"""Granular persistent user settings stored across launches in data/settings.json."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from core.config import GinConfig, get_env_first, get_explicit_env_first, load_runtime_config
from core.policy import normalize_autonomy
from core.state import DATA_DIR
from engine.hardware import normalize_spec_mode
from engine.keybinds import normalize_keybinds_dict
from engine.prompts import normalize_teach_mode
from engine.remote import (
    MAX_ONLINE_CTX_CEILING,
    MIN_ONLINE_CTX_FLOOR,
    ONLINE_SOFT_CTX_CAP,
    normalize_online_mode,
    normalize_remote_lane,
    normalize_remote_memory,
    normalize_remote_provider,
    normalize_require_vpn,
)
from engine.router import normalize_reasoning_effort, normalize_route_mode
from engine.server import normalize_prefer_device
from engine.vault import normalize_vault_key_cache

DEFAULT_SETTINGS_PATH = DATA_DIR / "settings.json"
VALID_PREVIEW_MODES = ("auto", "kitty", "iterm2", "sixel", "blocks", "off")
VALID_KEYMAPS = ("standard", "vim")
VALID_TTS_VOICES = ("auto", "male", "female", "off")
MAX_SUBTURNS_CEILING = 40
MAX_CHAT_SUBTURNS_CEILING = 30

_BOOL_TRUE = ("1", "true", "yes", "on")
_BOOL_FALSE = ("0", "false", "no", "off")

SETTINGS_GROUPS: dict[str, tuple[str, ...]] = {
    "ui": (
        "keymap",
        "preview_mode",
        "auto_preview",
        "preview_max_cols",
        "preview_max_rows",
        "show_thoughts",
        "teach_mode",
        "verbose",
        "default_cwd",
        "auto_save",
    ),
    "model": (
        "route_mode",
        "prefer_device",
        "spec_mode",
        "reasoning_effort",
        "chat_timeout",
        "ctx_compact_pct",
        "extra_tools",
    ),
    "exec": (
        "autonomy",
        "auto_test",
        "diff_critic",
        "static_lint",
        "max_subturns",
        "max_chat_subturns",
    ),
    "voice": (
        "voice_vad",
        "voice_silence_sec",
        "voice_max_sec",
        "tts_voice",
    ),
    "online": (
        "online_mode",
        "hybrid_swarm",
        "require_vpn",
        "remote_provider",
        "remote_lane",
        "remote_memory",
        "remote_model",
        "remote_swarm_model",
        "online_ctx_cap",
        "vpn_autorotate",
        "vpn_rotate_minutes",
    ),
    "vault": (
        "vault_enabled",
        "vault_key_cache",
        "vault_remote",
        "vault_auto_sync",
    ),
}

SETTING_ALIASES: dict[str, str] = {
    "vim": "keymap",
    "mode": "keymap",
    "edit_mode": "keymap",
    "compute": "prefer_device",
    "prefer": "prefer_device",
    "device": "prefer_device",
    "spec": "spec_mode",
    "reasoning": "reasoning_effort",
    "effort": "reasoning_effort",
    "reasoning_level": "reasoning_effort",
    "model": "route_mode",
    "route": "route_mode",
    "preview": "preview_mode",
    "cols": "preview_max_cols",
    "preview_cols": "preview_max_cols",
    "rows": "preview_max_rows",
    "preview_rows": "preview_max_rows",
    "thoughts": "show_thoughts",
    "teach": "teach_mode",
    "ctx_cap": "online_ctx_cap",
    "online_cap": "online_ctx_cap",
    "cwd": "default_cwd",
    "timeout": "chat_timeout",
    "compact": "ctx_compact_pct",
    "compact_pct": "ctx_compact_pct",
    "critic": "diff_critic",
    "lint": "static_lint",
    "subturns": "max_subturns",
    "chat_subturns": "max_chat_subturns",
    "vad": "voice_vad",
    "silence": "voice_silence_sec",
    "voice_silence": "voice_silence_sec",
    "voice_max": "voice_max_sec",
    "tts": "tts_voice",
    "voice": "tts_voice",
    "tools": "extra_tools",
    "online": "online_mode",
    "vpn": "require_vpn",
    "provider": "remote_provider",
    "lane": "remote_lane",
    "remote_mem": "remote_memory",
    "memory_privacy": "remote_memory",
    "api_model": "remote_model",
    "vault": "vault_enabled",
    "vault_cache": "vault_key_cache",
    "key_cache": "vault_key_cache",
    "sync_remote": "vault_remote",
    "rotate_vpn": "vpn_autorotate",
    "vpn_rotate": "vpn_autorotate",
    "rotate_minutes": "vpn_rotate_minutes",
}


def normalize_preview_mode(value: str | None) -> str:
    norm = (value or "auto").strip().lower()
    if norm in ("halfblock", "half-block", "ansi", "symbols"):
        return "blocks"
    return norm if norm in VALID_PREVIEW_MODES else "auto"


def normalize_keymap(value: str | None) -> str:
    norm = (value or "standard").strip().lower()
    if norm in ("vi", "vim", "modal", "1", "true", "on"):
        return "vim"
    if norm in ("standard", "default", "emacs", "off", "0", "false"):
        return "standard"
    return "standard"


def normalize_tts_voice(value: str | None) -> str:
    norm = (value or "auto").strip().lower()
    return norm if norm in VALID_TTS_VOICES else "auto"


def resolve_setting_key(raw_key: str) -> str | None:
    """Resolve canonical setting key or intuitive alias."""
    low = (raw_key or "").strip().lower().replace("-", "_")
    defaults = default_settings()
    if low in defaults:
        return low
    aliased = SETTING_ALIASES.get(low)
    return aliased if aliased in defaults else None


_SETTING_ENV_KEYS: dict[str, tuple[str, ...]] = {
    "autonomy": ("GIN_DEFAULT_AUTONOMY",),
    "prefer_device": ("GIN_COMPUTE_MODE", "GIN_PREFER_DEVICE"),
    "spec_mode": ("GIN_SPEC_MODE",),
    "reasoning_effort": ("GIN_REASONING_EFFORT",),
    "auto_test": ("GIN_AUTO_TEST",),
    "diff_critic": ("GIN_DIFF_CRITIC",),
    "static_lint": ("GIN_LINT",),
    "extra_tools": ("GIN_EXTRA_TOOLS",),
    "max_subturns": ("GIN_MAX_SUBTURNS",),
    "max_chat_subturns": ("GIN_MAX_CHAT_SUBTURNS",),
    "chat_timeout": ("GIN_CHAT_TIMEOUT",),
    "voice_vad": ("GIN_VOICE_VAD",),
    "voice_silence_sec": ("GIN_VOICE_SILENCE_SEC",),
    "voice_max_sec": ("GIN_VOICE_MAX_SEC",),
    "tts_voice": ("GIN_VOICE_MODE",),
    "online_mode": ("GIN_ONLINE_MODE",),
    "require_vpn": ("GIN_REQUIRE_VPN",),
    "remote_provider": ("GIN_REMOTE_PROVIDER",),
    "remote_lane": ("GIN_REMOTE_LANE",),
    "remote_memory": ("GIN_REMOTE_MEMORY",),
    "remote_model": ("GIN_REMOTE_MODEL",),
    "hybrid_swarm": ("GIN_HYBRID_SWARM",),
    "remote_swarm_model": ("GIN_REMOTE_MODEL_SWARM",),
    "online_ctx_cap": ("GIN_ONLINE_CTX_CAP",),
    "vault_key_cache": ("GIN_VAULT_KEY_CACHE",),
    "vault_remote": ("GIN_VAULT_REMOTE",),
}


def default_settings(cfg: GinConfig | None = None) -> dict[str, Any]:
    """Build defaults seeded from live shell env / `.env` + `config.toml`."""
    eff = cfg or load_runtime_config()
    return {
        "autonomy": eff.default_autonomy,
        "prefer_device": eff.prefer_device,
        "spec_mode": eff.spec_mode,
        "reasoning_effort": eff.reasoning_effort,
        "auto_test": bool(eff.auto_test),
        "diff_critic": bool(eff.diff_critic),
        "static_lint": bool(eff.static_lint),
        "extra_tools": bool(eff.extra_tools),
        "max_subturns": int(eff.max_subturns),
        "max_chat_subturns": int(eff.max_chat_subturns),
        "ctx_compact_pct": 65,
        "chat_timeout": float(eff.chat_timeout_seconds),
        "show_thoughts": False,
        "teach_mode": "off",
        "verbose": False,
        "route_mode": "auto",
        "keymap": "standard",
        "preview_mode": "auto",
        "auto_preview": True,
        "preview_max_cols": 68,
        "preview_max_rows": 24,
        "voice_vad": _coerce_bool(get_env_first("GIN_VOICE_VAD", default="1"), True),
        "voice_silence_sec": _coerce_float(get_env_first("GIN_VOICE_SILENCE_SEC", default="5.0"), 5.0, low=0.4, high=15.0),
        "voice_max_sec": _coerce_int(get_env_first("GIN_VOICE_MAX_SEC", default="0"), 0, low=0, high=86400),
        "tts_voice": normalize_tts_voice(get_env_first("GIN_VOICE_MODE", default="auto")),
        "online_mode": normalize_online_mode(get_env_first("GIN_ONLINE_MODE", default="offline")),
        "require_vpn": normalize_require_vpn(get_env_first("GIN_REQUIRE_VPN", default="mullvad")),
        "remote_provider": normalize_remote_provider(get_env_first("GIN_REMOTE_PROVIDER", default="nanogpt")),
        "remote_lane": normalize_remote_lane(get_env_first("GIN_REMOTE_LANE", default="coding")),
        "remote_memory": normalize_remote_memory(get_env_first("GIN_REMOTE_MEMORY", default="tee")),
        "remote_model": get_env_first("GIN_REMOTE_MODEL", default=""),
        "hybrid_swarm": _coerce_bool(get_env_first("GIN_HYBRID_SWARM", default="1"), True),
        "remote_swarm_model": get_env_first("GIN_REMOTE_MODEL_SWARM", default=""),
        "online_ctx_cap": _coerce_int(
            get_env_first("GIN_ONLINE_CTX_CAP", default=str(ONLINE_SOFT_CTX_CAP)),
            ONLINE_SOFT_CTX_CAP,
            low=MIN_ONLINE_CTX_FLOOR,
            high=MAX_ONLINE_CTX_CEILING,
        ),
        "vpn_autorotate": False,
        "vpn_rotate_minutes": 0,
        "vault_enabled": False,
        "vault_key_cache": normalize_vault_key_cache(get_env_first("GIN_VAULT_KEY_CACHE", default="boot")),
        "vault_remote": get_env_first("GIN_VAULT_REMOTE", default=""),
        "vault_auto_sync": False,
        "default_cwd": "",
        "auto_save": True,
        "keybinds": {},
    }


def _coerce_bool(val: Any, fallback: bool) -> bool:
    if isinstance(val, bool):
        return val
    txt = str(val or "").strip().lower()
    if txt in _BOOL_TRUE:
        return True
    if txt in _BOOL_FALSE:
        return False
    return fallback


def _coerce_int(val: Any, fallback: int, *, low: int, high: int) -> int:
    try:
        num = int(float(str(val).strip()))
    except (TypeError, ValueError):
        return fallback
    return max(low, min(high, num))


def _coerce_float(val: Any, fallback: float, *, low: float, high: float) -> float:
    try:
        num = float(str(val).strip())
    except (TypeError, ValueError):
        return fallback
    return round(max(low, min(high, num)), 2)


def _canonical_keys_present(raw: dict[str, Any] | None, known_keys: set[str]) -> set[str]:
    if not isinstance(raw, dict):
        return set()
    present: set[str] = set()
    for key in raw:
        canon = "prefer_device" if key == "compute_mode" else key
        if canon in known_keys:
            present.add(canon)
    return present


def _sanitize_raw_overrides(raw: dict[str, Any] | None, *, base: dict[str, Any]) -> dict[str, Any]:
    """Validate only explicitly provided, non-blank setting overrides (allowing '' clears for free strings)."""
    out: dict[str, Any] = {}
    if not isinstance(raw, dict):
        return out

    def _non_blank(key: str) -> str:
        val = raw.get(key)
        return str(val).strip() if val is not None else ""

    if _non_blank("autonomy"):
        out["autonomy"] = normalize_autonomy(_non_blank("autonomy"))
    raw_pref = _non_blank("prefer_device") or _non_blank("compute_mode")
    if raw_pref:
        out["prefer_device"] = normalize_prefer_device(raw_pref)
    if _non_blank("spec_mode"):
        out["spec_mode"] = normalize_spec_mode(_non_blank("spec_mode"))
    raw_reason = _non_blank("reasoning_effort") or _non_blank("reasoning")
    if raw_reason:
        out["reasoning_effort"] = normalize_reasoning_effort(raw_reason)

    for bkey in (
        "auto_test",
        "diff_critic",
        "static_lint",
        "extra_tools",
        "show_thoughts",
        "verbose",
        "auto_preview",
        "voice_vad",
        "hybrid_swarm",
        "vpn_autorotate",
        "vault_enabled",
        "vault_auto_sync",
        "auto_save",
    ):
        if bkey in raw and raw[bkey] is not None and str(raw[bkey]).strip() != "":
            out[bkey] = _coerce_bool(raw[bkey], base[bkey])

    int_specs = (
        ("max_subturns", 1, MAX_SUBTURNS_CEILING),
        ("max_chat_subturns", 1, MAX_CHAT_SUBTURNS_CEILING),
        ("ctx_compact_pct", 35, 90),
        ("preview_max_cols", 8, 200),
        ("preview_max_rows", 4, 80),
        ("voice_max_sec", 0, 86400),
        ("vpn_rotate_minutes", 0, 240),
        ("online_ctx_cap", MIN_ONLINE_CTX_FLOOR, MAX_ONLINE_CTX_CEILING),
    )
    for ikey, low, high in int_specs:
        if ikey in raw and raw[ikey] is not None and str(raw[ikey]).strip() != "":
            out[ikey] = _coerce_int(raw[ikey], base[ikey], low=low, high=high)

    float_specs = (
        ("chat_timeout", 5.0, 600.0),
        ("voice_silence_sec", 0.4, 15.0),
    )
    for fkey, low, high in float_specs:
        if fkey in raw and raw[fkey] is not None and str(raw[fkey]).strip() != "":
            out[fkey] = _coerce_float(raw[fkey], base[fkey], low=low, high=high)

    enum_normalizers = (
        ("preview_mode", normalize_preview_mode),
        ("keymap", normalize_keymap),
        ("teach_mode", normalize_teach_mode),
        ("tts_voice", normalize_tts_voice),
        ("route_mode", normalize_route_mode),
        ("online_mode", normalize_online_mode),
        ("require_vpn", normalize_require_vpn),
        ("remote_provider", normalize_remote_provider),
        ("remote_lane", normalize_remote_lane),
        ("remote_memory", normalize_remote_memory),
        ("vault_key_cache", normalize_vault_key_cache),
    )
    for ekey, norm_fn in enum_normalizers:
        txt = _non_blank(ekey)
        if txt:
            out[ekey] = norm_fn(txt)

    if "remote_model" in raw:
        out["remote_model"] = str(raw.get("remote_model") or "").strip()
    if "remote_swarm_model" in raw:
        out["remote_swarm_model"] = str(raw.get("remote_swarm_model") or "").strip()
    if "vault_remote" in raw:
        out["vault_remote"] = str(raw.get("vault_remote") or "").strip()

    cwd_val = _non_blank("default_cwd")
    if cwd_val:
        out["default_cwd"] = os.path.expanduser(cwd_val)
    if "keybinds" in raw:
        kb_raw = raw.get("keybinds")
        if isinstance(kb_raw, str):
            try:
                kb_raw = json.loads(kb_raw)
            except ValueError:
                kb_raw = {}
        out["keybinds"] = normalize_keybinds_dict(kb_raw)
    return out


def sanitize_settings(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and normalize loaded settings dictionary onto canonical keys."""
    base = default_settings()
    base.update(_sanitize_raw_overrides(raw, base=base))
    return base


def _has_explicit_env_override(key: str) -> bool:
    env_keys = _SETTING_ENV_KEYS.get(key)
    if not env_keys:
        return False
    if get_explicit_env_first(*env_keys):
        return True
    if key == "prefer_device" and get_explicit_env_first("GIN_AUTO_MOE").lower() in _BOOL_TRUE:
        return True
    return False


def _write_json_atomic(cfg_path: Path, payload: dict[str, Any]) -> None:
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cfg_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(cfg_path)


def load_raw_settings(path: str | os.PathLike[str] = DEFAULT_SETTINGS_PATH) -> dict[str, Any]:
    """Load only explicitly stored, validated overrides from settings JSON."""
    cfg_path = Path(path).expanduser()
    if not cfg_path.is_file():
        return {}
    try:
        loaded = json.loads(cfg_path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(loaded, dict):
        return {}
    return _sanitize_raw_overrides(loaded, base=default_settings())


def load_settings(
    path: str | os.PathLike[str] = DEFAULT_SETTINGS_PATH,
    *,
    apply_env_overrides: bool = True,
) -> dict[str, Any]:
    """Load effective settings: explicit shell env > settings.json > .env > config.toml > defaults."""
    out = default_settings()
    for key, val in load_raw_settings(path).items():
        if apply_env_overrides and _has_explicit_env_override(key):
            continue
        out[key] = val
    return out


def update_settings(path: str | os.PathLike[str], updates: dict[str, Any]) -> dict[str, Any]:
    """Merge explicit overrides into sparse settings JSON without freezing unrelated defaults."""
    cfg_path = Path(path).expanduser()
    defs = default_settings()
    existing = load_raw_settings(cfg_path)
    patch = _sanitize_raw_overrides(updates, base=defs)
    merged = {**existing, **patch}
    _write_json_atomic(cfg_path, merged)
    return {**defs, **merged}


def save_settings(
    path: str | os.PathLike[str],
    data: dict[str, Any],
    *,
    sparse: bool = True,
) -> dict[str, Any]:
    """Atomically write sanitized settings JSON (sparse overrides by default)."""
    cfg_path = Path(path).expanduser()
    defs = default_settings()
    patch = _sanitize_raw_overrides(data, base=defs)
    clean = {**defs, **patch}
    if not sparse:
        to_write = clean
    else:
        provided = _canonical_keys_present(data, set(defs.keys()))
        if set(defs.keys()).issubset(provided):
            existing = load_raw_settings(cfg_path)
            to_write = {k: v for k, v in patch.items() if v != defs.get(k) or k in existing}
        else:
            to_write = patch
    _write_json_atomic(cfg_path, to_write)
    return clean
