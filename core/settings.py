"""Persistent user runtime settings stored across launches in data/settings.json."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from core.policy import normalize_autonomy
from core.state import DATA_DIR
from engine.hardware import normalize_spec_mode
from engine.router import normalize_route_mode
from engine.server import normalize_prefer_device

DEFAULT_SETTINGS_PATH = DATA_DIR / "settings.json"
VALID_PREVIEW_MODES = ("auto", "kitty", "iterm2", "sixel", "blocks", "off")

_BOOL_TRUE = ("1", "true", "yes", "on")
_BOOL_FALSE = ("0", "false", "no", "off")


def normalize_preview_mode(value: str | None) -> str:
    norm = (value or "auto").strip().lower()
    if norm in ("halfblock", "half-block", "ansi", "symbols"):
        return "blocks"
    return norm if norm in VALID_PREVIEW_MODES else "auto"


def default_settings() -> dict[str, Any]:
    return {
        "autonomy": "cautious",
        "prefer_device": "default",
        "spec_mode": "default",
        "auto_test": False,
        "show_thoughts": False,
        "verbose": False,
        "route_mode": "auto",
        "preview_mode": "auto",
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
    if "auto_test" in raw:
        out["auto_test"] = _coerce_bool(raw["auto_test"], out["auto_test"])
    if "show_thoughts" in raw:
        out["show_thoughts"] = _coerce_bool(raw["show_thoughts"], out["show_thoughts"])
    if "verbose" in raw:
        out["verbose"] = _coerce_bool(raw["verbose"], out["verbose"])
    if "auto_save" in raw:
        out["auto_save"] = _coerce_bool(raw["auto_save"], out["auto_save"])
    if raw.get("preview_mode"):
        out["preview_mode"] = normalize_preview_mode(str(raw["preview_mode"]))

    if "route_mode" in raw:
        out["route_mode"] = normalize_route_mode(str(raw.get("route_mode") or "auto"))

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
