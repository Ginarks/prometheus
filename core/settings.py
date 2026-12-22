"""Granular persistent user settings stored across launches in data/settings.json."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from core.config import GinConfig, load_runtime_config
from core.policy import normalize_autonomy
from core.state import DATA_DIR
from engine.hardware import normalize_spec_mode
from engine.remote import (
    normalize_online_mode,
    normalize_remote_lane,
    normalize_remote_memory,
    normalize_remote_provider,
    normalize_require_vpn,
)
from engine.router import normalize_route_mode
from engine.server import normalize_prefer_device
from engine.vault import normalize_vault_key_cache

DEFAULT_SETTINGS_PATH = DATA_DIR / "settings.json"
VALID_PREVIEW_MODES = ("auto", "kitty", "iterm2", "sixel", "blocks", "off")
VALID_KEYMAPS = ("standard", "vim")
VALID_TTS_VOICES = ("auto", "male", "female", "off")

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
        "verbose",
        "default_cwd",
        "auto_save",
    ),
    "model": (
        "route_mode",
        "prefer_device",
        "spec_mode",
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
        "require_vpn",
        "remote_provider",
        "remote_lane",
        "remote_memory",
        "remote_model",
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
    "model": "route_mode",
    "route": "route_mode",
    "preview": "preview_mode",
    "cols": "preview_max_cols",
    "preview_cols": "preview_max_cols",
    "rows": "preview_max_rows",
    "preview_rows": "preview_max_rows",
    "thoughts": "show_thoughts",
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


def default_settings(cfg: GinConfig | None = None) -> dict[str, Any]:
    """Build defaults seeded from live `.env` + `config.toml` so uncustomized keys don't override env."""
    eff = cfg or load_runtime_config()
    return {
        "autonomy": eff.default_autonomy,
        "prefer_device": eff.prefer_device,
        "spec_mode": eff.spec_mode,
        "auto_test": bool(eff.auto_test),
        "diff_critic": bool(eff.diff_critic),
        "static_lint": bool(eff.static_lint),
        "extra_tools": bool(eff.extra_tools),
        "max_subturns": int(eff.max_subturns),
        "max_chat_subturns": int(eff.max_chat_subturns),
        "ctx_compact_pct": 65,
        "chat_timeout": float(eff.chat_timeout_seconds),
        "show_thoughts": False,
        "verbose": False,
        "route_mode": "auto",
        "keymap": "standard",
        "preview_mode": "auto",
        "auto_preview": True,
        "preview_max_cols": 52,
        "preview_max_rows": 18,
        "voice_vad": _coerce_bool(os.environ.get("GIN_VOICE_VAD", "1"), True),
        "voice_silence_sec": _coerce_float(os.environ.get("GIN_VOICE_SILENCE_SEC", "5.0"), 5.0, low=0.4, high=15.0),
        "voice_max_sec": _coerce_int(os.environ.get("GIN_VOICE_MAX_SEC", "0"), 0, low=0, high=86400),
        "tts_voice": normalize_tts_voice(os.environ.get("GIN_VOICE_MODE", "auto")),
        "online_mode": normalize_online_mode(os.environ.get("GIN_ONLINE_MODE", "offline")),
        "require_vpn": normalize_require_vpn(os.environ.get("GIN_REQUIRE_VPN", "mullvad")),
        "remote_provider": normalize_remote_provider(os.environ.get("GIN_REMOTE_PROVIDER", "nanogpt")),
        "remote_lane": normalize_remote_lane(os.environ.get("GIN_REMOTE_LANE", "coding")),
        "remote_memory": normalize_remote_memory(os.environ.get("GIN_REMOTE_MEMORY", "tee")),
        "remote_model": os.environ.get("GIN_REMOTE_MODEL", "").strip(),
        "vpn_autorotate": False,
        "vpn_rotate_minutes": 0,
        "vault_enabled": False,
        "vault_key_cache": normalize_vault_key_cache(os.environ.get("GIN_VAULT_KEY_CACHE", "boot")),
        "vault_remote": os.environ.get("GIN_VAULT_REMOTE", "").strip(),
        "vault_auto_sync": False,
        "default_cwd": "",
        "auto_save": True,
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


def sanitize_settings(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and normalize loaded settings dictionary onto canonical keys."""
    out = default_settings()
    if not isinstance(raw, dict):
        return out

    if raw.get("autonomy"):
        out["autonomy"] = normalize_autonomy(str(raw["autonomy"]))
    if raw.get("prefer_device") or raw.get("compute_mode"):
        out["prefer_device"] = normalize_prefer_device(str(raw.get("prefer_device") or raw.get("compute_mode")))
    if raw.get("spec_mode"):
        out["spec_mode"] = normalize_spec_mode(str(raw["spec_mode"]))

    for bkey in (
        "auto_test",
        "diff_critic",
        "static_lint",
        "extra_tools",
        "show_thoughts",
        "verbose",
        "auto_preview",
        "voice_vad",
        "vpn_autorotate",
        "vault_enabled",
        "vault_auto_sync",
        "auto_save",
    ):
        if bkey in raw:
            out[bkey] = _coerce_bool(raw[bkey], out[bkey])

    if "max_subturns" in raw:
        out["max_subturns"] = _coerce_int(raw["max_subturns"], out["max_subturns"], low=1, high=30)
    if "max_chat_subturns" in raw:
        out["max_chat_subturns"] = _coerce_int(raw["max_chat_subturns"], out["max_chat_subturns"], low=1, high=30)
    if "ctx_compact_pct" in raw:
        out["ctx_compact_pct"] = _coerce_int(raw["ctx_compact_pct"], out["ctx_compact_pct"], low=35, high=90)
    if "chat_timeout" in raw:
        out["chat_timeout"] = _coerce_float(raw["chat_timeout"], out["chat_timeout"], low=5.0, high=600.0)
    if "preview_max_cols" in raw:
        out["preview_max_cols"] = _coerce_int(raw["preview_max_cols"], out["preview_max_cols"], low=8, high=200)
    if "preview_max_rows" in raw:
        out["preview_max_rows"] = _coerce_int(raw["preview_max_rows"], out["preview_max_rows"], low=4, high=80)
    if "voice_silence_sec" in raw:
        out["voice_silence_sec"] = _coerce_float(raw["voice_silence_sec"], out["voice_silence_sec"], low=0.4, high=15.0)
    if "voice_max_sec" in raw:
        out["voice_max_sec"] = _coerce_int(raw["voice_max_sec"], out["voice_max_sec"], low=0, high=86400)

    if raw.get("preview_mode"):
        out["preview_mode"] = normalize_preview_mode(str(raw["preview_mode"]))
    if "keymap" in raw:
        out["keymap"] = normalize_keymap(str(raw["keymap"]))
    if "tts_voice" in raw:
        out["tts_voice"] = normalize_tts_voice(str(raw["tts_voice"]))
    if "route_mode" in raw:
        out["route_mode"] = normalize_route_mode(str(raw.get("route_mode") or "auto"))
    if "online_mode" in raw:
        out["online_mode"] = normalize_online_mode(str(raw.get("online_mode") or "offline"))
    if "require_vpn" in raw:
        out["require_vpn"] = normalize_require_vpn(str(raw.get("require_vpn") or "mullvad"))
    if "remote_provider" in raw:
        out["remote_provider"] = normalize_remote_provider(str(raw.get("remote_provider") or "nanogpt"))
    if "remote_lane" in raw:
        out["remote_lane"] = normalize_remote_lane(str(raw.get("remote_lane") or "coding"))
    if "remote_memory" in raw:
        out["remote_memory"] = normalize_remote_memory(str(raw.get("remote_memory") or "tee"))
    if "remote_model" in raw:
        out["remote_model"] = str(raw.get("remote_model") or "").strip()
    if "vpn_rotate_minutes" in raw:
        out["vpn_rotate_minutes"] = _coerce_int(raw["vpn_rotate_minutes"], out["vpn_rotate_minutes"], low=0, high=240)
    if "vault_key_cache" in raw:
        out["vault_key_cache"] = normalize_vault_key_cache(str(raw.get("vault_key_cache") or "boot"))
    if "vault_remote" in raw:
        out["vault_remote"] = str(raw.get("vault_remote") or "").strip()

    cwd_val = str(raw.get("default_cwd") or "").strip()
    if cwd_val:
        out["default_cwd"] = os.path.expanduser(cwd_val)
    return out


def load_settings(path: str | os.PathLike[str] = DEFAULT_SETTINGS_PATH) -> dict[str, Any]:
    """Load persisted settings JSON; return defaults when absent or invalid."""
    cfg_path = Path(path).expanduser()
    if not cfg_path.is_file():
        return default_settings()
    try:
        loaded = json.loads(cfg_path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return default_settings()
    return sanitize_settings(loaded if isinstance(loaded, dict) else None)


def save_settings(path: str | os.PathLike[str], data: dict[str, Any]) -> dict[str, Any]:
    """Atomically write sanitized permanent settings JSON to `path`."""
    cfg_path = Path(path).expanduser()
    clean = sanitize_settings(data)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cfg_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(clean, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(cfg_path)
    return clean
