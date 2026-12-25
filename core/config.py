"""Central runtime configuration loaded from env vars and optional config.toml."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tomllib
from typing import Any

from core.state import BASE_DIR

DEFAULT_CONFIG_PATH = BASE_DIR / "config.toml"


def _clean_str(val: Any, default: str) -> str:
    txt = str(val).strip() if val is not None else ""
    return txt or default


def get_env_first(*keys: str, default: str = "") -> str:
    """Return the first non-empty environment variable value among `keys`, or `default`."""
    for key in keys:
        raw = os.environ.get(key)
        if raw is not None and raw.strip():
            return raw.strip()
    return default


def get_explicit_env_first(*keys: str) -> str:
    """Return the first non-empty env var not solely populated by load_dotenv()."""
    from engine.chat_client import is_explicit_env

    for key in keys:
        if is_explicit_env(key):
            return os.environ[key].strip()
    return ""


def _first_not_blank(*vals: Any) -> Any:
    """Return first value that is not None/blank, preserving False and 0."""
    for val in vals:
        if val is None:
            continue
        if isinstance(val, (bool, int, float)):
            return val
        if str(val).strip() != "":
            return val
    return None


def _parse_int(val: Any, default: int, *, minimum: int = 0) -> int:
    if val is None or str(val).strip() == "":
        return default
    try:
        return max(minimum, int(val))
    except (TypeError, ValueError):
        return default


def _parse_float(val: Any, default: float, *, minimum: float = 0.0) -> float:
    if val is None or str(val).strip() == "":
        return default
    try:
        return max(minimum, float(val))
    except (TypeError, ValueError):
        return default


def _parse_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    txt = str(val or "").strip().lower()
    if not txt:
        return default
    if txt in ("1", "true", "yes", "on"):
        return True
    if txt in ("0", "false", "no", "off"):
        return False
    return default


def _load_toml_table(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    raw_path = str(path or os.environ.get("GIN_CONFIG_PATH") or DEFAULT_CONFIG_PATH).strip()
    if not raw_path:
        return {}
    cfg_path = Path(raw_path).expanduser()
    if not cfg_path.is_file():
        return {}
    try:
        data = tomllib.loads(cfg_path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


@dataclass(frozen=True, slots=True)
class GinConfig:
    """Resolved agent identity, UI labels, execution limits, and defaults."""

    agent_name: str = "prometheus"
    prompt_label: str = "gin"
    app_title: str = "gintools"
    version_label: str = "v5.2"
    persona_extra: str = ""
    default_autonomy: str = "cautious"
    prefer_device: str = "default"
    spec_mode: str = "default"
    reasoning_effort: str = "auto"
    auto_test: bool = False
    diff_critic: bool = True
    static_lint: bool = True
    extra_tools: bool = False
    max_subturns: int = 14
    max_chat_subturns: int = 8
    max_replans: int = 8
    max_depth: int = 3
    max_total_steps: int = 42
    max_cycles: int = 50
    exec_backoff_seconds: float = 1.0
    chat_timeout_seconds: float = 45.0


def load_runtime_config(config_path: str | os.PathLike[str] | None = None) -> GinConfig:
    """Load runtime config with precedence: environment variables > config.toml > defaults."""
    toml_raw = _load_toml_table(config_path)
    agent_sec = toml_raw.get("agent") if isinstance(toml_raw.get("agent"), dict) else {}
    limits_sec = toml_raw.get("limits") if isinstance(toml_raw.get("limits"), dict) else {}

    agent_name = _clean_str(_first_not_blank(get_env_first("GIN_AGENT_NAME"), agent_sec.get("name")), "prometheus")
    prompt_label = _clean_str(
        _first_not_blank(get_env_first("GIN_PROMPT"), agent_sec.get("prompt")),
        "gin",
    )
    app_title = _clean_str(_first_not_blank(get_env_first("GIN_APP_TITLE"), agent_sec.get("title")), "gintools")
    version_label = _clean_str(_first_not_blank(get_env_first("GIN_VERSION_LABEL"), agent_sec.get("version")), "v5.2")
    persona_extra = get_env_first("GIN_PERSONA", "GIN_SYSTEM_EXTRA", default=str(agent_sec.get("persona") or ""))
    default_autonomy = _clean_str(
        _first_not_blank(get_env_first("GIN_DEFAULT_AUTONOMY"), agent_sec.get("autonomy")),
        "cautious",
    ).lower()
    if default_autonomy not in ("cautious", "autonomous", "unleashed"):
        default_autonomy = "cautious"

    raw_prefer = _clean_str(
        _first_not_blank(
            get_env_first("GIN_COMPUTE_MODE", "GIN_PREFER_DEVICE"),
            agent_sec.get("compute_mode"),
            agent_sec.get("prefer_device"),
            agent_sec.get("prefer"),
        ),
        "",
    ).lower()
    if not raw_prefer and get_env_first("GIN_AUTO_MOE").lower() in ("1", "true", "yes", "on"):
        raw_prefer = "balanced"
    if raw_prefer == "auto":
        raw_prefer = "balanced"
    elif raw_prefer in ("cpu_only", "cpuonly"):
        raw_prefer = "cpu-only"
    prefer_device = raw_prefer if raw_prefer in ("default", "balanced", "gpu", "cpu", "cpu-only") else "default"

    from engine.hardware import normalize_spec_mode
    from engine.router import normalize_reasoning_effort

    raw_spec = _clean_str(
        _first_not_blank(get_env_first("GIN_SPEC_MODE"), agent_sec.get("spec_mode"), agent_sec.get("spec")),
        "default",
    )
    spec_mode = normalize_spec_mode(raw_spec)
    raw_reason = _clean_str(
        _first_not_blank(
            get_env_first("GIN_REASONING_EFFORT"),
            agent_sec.get("reasoning_effort"),
            agent_sec.get("reasoning"),
        ),
        "auto",
    )
    reasoning_effort = normalize_reasoning_effort(raw_reason)
    auto_test = _parse_bool(
        _first_not_blank(get_env_first("GIN_AUTO_TEST"), limits_sec.get("auto_test"), agent_sec.get("auto_test")),
        False,
    )
    diff_critic = _parse_bool(
        _first_not_blank(get_env_first("GIN_DIFF_CRITIC"), limits_sec.get("diff_critic"), agent_sec.get("diff_critic")),
        True,
    )
    static_lint = _parse_bool(
        _first_not_blank(get_env_first("GIN_LINT"), limits_sec.get("static_lint"), agent_sec.get("static_lint")),
        True,
    )
    extra_tools = _parse_bool(
        _first_not_blank(get_env_first("GIN_EXTRA_TOOLS"), limits_sec.get("extra_tools"), agent_sec.get("extra_tools")),
        False,
    )

    return GinConfig(
        agent_name=agent_name,
        prompt_label=prompt_label,
        app_title=app_title,
        version_label=version_label,
        persona_extra=persona_extra,
        default_autonomy=default_autonomy,
        prefer_device=prefer_device,
        spec_mode=spec_mode,
        reasoning_effort=reasoning_effort,
        auto_test=auto_test,
        diff_critic=diff_critic,
        static_lint=static_lint,
        extra_tools=extra_tools,
        max_subturns=_parse_int(_first_not_blank(get_env_first("GIN_MAX_SUBTURNS"), limits_sec.get("max_subturns")), 14, minimum=1),
        max_chat_subturns=_parse_int(
            _first_not_blank(get_env_first("GIN_MAX_CHAT_SUBTURNS"), limits_sec.get("max_chat_subturns")),
            8,
            minimum=1,
        ),
        max_replans=_parse_int(_first_not_blank(get_env_first("GIN_MAX_REPLANS"), limits_sec.get("max_replans")), 8, minimum=0),
        max_depth=_parse_int(_first_not_blank(get_env_first("GIN_MAX_DEPTH"), limits_sec.get("max_depth")), 3, minimum=0),
        max_total_steps=_parse_int(
            _first_not_blank(get_env_first("GIN_MAX_TOTAL_STEPS"), limits_sec.get("max_total_steps")),
            42,
            minimum=4,
        ),
        max_cycles=_parse_int(_first_not_blank(get_env_first("GIN_MAX_CYCLES"), limits_sec.get("max_cycles")), 50, minimum=1),
        exec_backoff_seconds=_parse_float(
            _first_not_blank(get_env_first("GIN_EXEC_BACKOFF"), limits_sec.get("exec_backoff_seconds")),
            1.0,
            minimum=0.0,
        ),
        chat_timeout_seconds=_parse_float(
            _first_not_blank(get_env_first("GIN_CHAT_TIMEOUT"), limits_sec.get("chat_timeout_seconds")),
            45.0,
            minimum=5.0,
        ),
    )
