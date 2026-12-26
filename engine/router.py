"""Three-tier model routing (xs / caveman / xl) with wrap-up and failure awareness."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Any

from core.policy import is_high_risk_command
from core.state import AgentState

TIER_XS = "xs"
TIER_CAVEMAN = "caveman"
TIER_XL = "xl"
TIERS: tuple[str, ...] = (TIER_XS, TIER_CAVEMAN, TIER_XL)

MODEL_XS = os.path.expanduser(
    "~/.cache/huggingface/hub/"
    "models--nokeepai--Mistral-5-Nano-95B-A7B-Unbound-GGUF/"
    "snapshots/b41572653d8f24d80f784654b3eb7c1d63f13447/MXFP4_MOE/"
    "Mistral-5-Nano-95B-A7B-Unbound-MXFP4_MOE-00001-of-00002.gguf"
)
MODEL_XL = MODEL_XS
MODEL_CAVEMAN = MODEL_XS

TIER_MODELS: dict[str, str] = {
    TIER_XS: MODEL_XS,
    TIER_CAVEMAN: MODEL_CAVEMAN,
    TIER_XL: MODEL_XL,
}

_ENV_TIER_KEYS: dict[str, tuple[str, ...]] = {
    TIER_XS: ("GIN_MODEL_FAST", "GIN_MODEL_XS", "GIN_MODEL_Q3"),
    TIER_CAVEMAN: ("GIN_MODEL_BALANCED", "GIN_MODEL_CAVEMAN", "GIN_MODEL_Q8"),
    TIER_XL: ("GIN_MODEL_BEST", "GIN_MODEL_XL", "GIN_MODEL_Q4"),
}


def get_tier_models(overrides: dict[str, str] | None = None) -> dict[str, str]:
    """Resolve xs/caveman/xl model paths with .env overrides and optional caller overrides."""
    resolved = dict(TIER_MODELS)
    for tier, env_keys in _ENV_TIER_KEYS.items():
        for key in env_keys:
            val = os.environ.get(key, "").strip()
            if val:
                resolved[tier] = os.path.expanduser(val)
                break
    if overrides:
        for tier, val in overrides.items():
            norm = resolve_tier_name(tier) or tier
            if norm in resolved and str(val or "").strip():
                resolved[norm] = os.path.expanduser(str(val).strip())
    return resolved

_FALLBACK_ORDER: dict[str, tuple[str, ...]] = {
    TIER_XL: (TIER_XL, TIER_CAVEMAN, TIER_XS),
    TIER_CAVEMAN: (TIER_CAVEMAN, TIER_XS, TIER_XL),
    TIER_XS: (TIER_XS, TIER_CAVEMAN, TIER_XL),
}

_ESCALATE_PATTERNS = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\brm\b",
        r"\bgit\s+reset\b",
        r"\bsystemctl\b",
        r"\bdrop\s+table\b",
        r"\btruncate\b",
        r"\b(kill|pkill|killall)\b",
    )
)


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """Structured routing output for a single step or turn."""

    tier: str
    model: str
    wrap_up: bool
    reason: str
    use_tools: bool = False
    tool_profile: str = "executor"
    temperature: float | None = None
    reasoning_effort: str | None = None


VALID_REASONING_EFFORTS: tuple[str, ...] = ("auto", "low", "high", "max", "off")


def normalize_reasoning_effort(value: str | None) -> str:
    """Normalize reasoning gear to 'auto' | 'low' | 'high' | 'max' | 'off'."""
    low = (value or "auto").strip().lower().replace("_", "-")
    if not low or low in ("default",):
        return "auto"
    if low in ("none", "disabled", "0", "false"):
        return "off"
    if low in ("xhigh", "maximum"):
        return "max"
    if low in ("medium", "med"):
        return "high"
    return low if low in VALID_REASONING_EFFORTS else "auto"


def resolve_reasoning_effort(
    tier: str,
    *,
    gear: str | None = None,
    wrap_up: bool = False,
    app_mode: str = "normal",
    attempt: int = 1,
) -> str | None:
    """Resolve effective reasoning_effort ('low'|'high'|'max'|None to omit) from gear/phase."""
    mode = normalize_reasoning_effort(gear or os.environ.get("GIN_REASONING_EFFORT", ""))
    if mode == "off":
        return None
    if mode != "auto":
        return mode

    norm = tier if tier in TIERS else TIER_CAVEMAN
    if wrap_up and attempt < 2:
        raw = os.environ.get("GIN_REASONING_EFFORT_WRAPUP", "").strip() or "low"
    elif app_mode in ("executor", "planner") or attempt >= 2 or norm in (TIER_CAVEMAN, TIER_XL):
        env_k = "GIN_REASONING_EFFORT_XL" if (app_mode == "planner" or norm == TIER_XL) else "GIN_REASONING_EFFORT_CAVEMAN"
        raw = os.environ.get(env_k, "").strip() or "high"
    else:
        raw = os.environ.get("GIN_REASONING_EFFORT_XS", "").strip() or "low"
    low = raw.lower()
    if low in ("", "off", "none", "default", "disabled"):
        return None
    return low


def estimate_tokens(msgs: list[dict[str, Any]] | None) -> int:
    """Fast character-based token estimate matching gintools.routing.count_tokens."""
    if not msgs:
        return 0
    total = sum(len(str(m.get("content") or "")) + 24 for m in msgs)
    return total // 3


def _norm_model_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (value or "").lower())


def resolve_tier_name(
    model_or_tier: str | None,
    tier_models: dict[str, str] | None = None,
) -> str | None:
    """Map a tier name, alias (fast/mid/best/q3/q4/q8), model path, basename, or alias stem to xs | caveman | xl."""
    raw = (model_or_tier or "").strip()
    if not raw:
        return None
    low = raw.lower()
    if low in ("xs", "q3", "fast"):
        return TIER_XS
    if low in ("caveman", "q8", "mid", "coding"):
        return TIER_CAVEMAN
    if low in ("xl", "q4", "best", "deep", "strong"):
        return TIER_XL

    base = os.path.basename(raw)
    lookup = tier_models or get_tier_models()
    for candidate_map in (lookup, TIER_MODELS):
        for tier, path in candidate_map.items():
            if raw == path or (base and base == os.path.basename(path)):
                return tier

    norm_raw = _norm_model_token(base or raw)
    if len(norm_raw) >= 4:
        for candidate_map in (lookup, TIER_MODELS):
            for tier, path in candidate_map.items():
                norm_cfg = _norm_model_token(os.path.basename(path))
                if norm_cfg and (norm_cfg.startswith(norm_raw) or norm_raw.startswith(norm_cfg)):
                    return tier
    return None


def normalize_route_mode(value: str | None) -> str:
    """Normalize routing mode/alias to 'auto' | 'xs' | 'caveman' | 'xl'."""
    low = (value or "auto").strip().lower()
    if not low or low == "auto":
        return "auto"
    tier = resolve_tier_name(low, tier_models={})
    return tier if tier in TIERS else "auto"


def _pick_available_tier(
    preferred: str,
    failed_tiers: set[str],
    tier_models: dict[str, str],
    reason: str,
) -> tuple[str, str, str]:
    order = _FALLBACK_ORDER.get(preferred, (preferred, TIER_CAVEMAN, TIER_XS, TIER_XL))
    for candidate in order:
        if candidate not in failed_tiers:
            if candidate == preferred:
                return candidate, tier_models[candidate], reason
            return candidate, tier_models[candidate], f"{reason} (fallback from {preferred})"
    raise RuntimeError("All model tiers (xs, caveman, xl) failed to load in this turn")


def _is_risky_step(step_text: str) -> bool:
    txt = (step_text or "").strip()
    if not txt:
        return False
    if is_high_risk_command(txt):
        return True
    return any(p.search(txt) for p in _ESCALATE_PATTERNS)


def route_step(
    state: AgentState,
    step_text: str = "",
    attempt: int = 1,
    subturn: int = 1,
    max_subturns: int = 6,
    is_final_step: bool = False,
    route_mode: str = "auto",
    app_mode: str = "normal",
    ctx_limit: int = 32768,
    stream_error: bool = False,
    tier_models: dict[str, str] | None = None,
) -> RouteDecision:
    """Compute tier, wrap_up flag, and reason for the current step/subturn."""
    models = tier_models or get_tier_models()
    failed = state.failed_tiers
    wrap_up = False if app_mode == "planner" else bool(max_subturns > 0 and subturn >= max_subturns - 1)
    active_tier = resolve_tier_name(state.active_server_model, tier_models=models)

    mode = (route_mode or "auto").strip().lower()
    reason_gear = getattr(state, "reasoning_effort", "auto")
    manual_tier = resolve_tier_name(mode) if mode != "auto" else None
    if manual_tier is not None:
        tier, model, reason = _pick_available_tier(
            manual_tier, failed, models, f"manual {manual_tier}"
        )
        return RouteDecision(
            tier=tier,
            model=model,
            wrap_up=wrap_up,
            reason=reason,
            reasoning_effort=resolve_reasoning_effort(
                tier, gear=reason_gear, wrap_up=wrap_up, app_mode=app_mode, attempt=attempt
            ),
        )

    # Keep active caveman server config on late wrap-up subturn unless errors/failures suggest escalation.
    if (
        wrap_up
        and not stream_error
        and state.tool_fail_streak < 2
        and attempt < 2
        and TIER_CAVEMAN not in failed
    ):
        if active_tier == TIER_CAVEMAN or (state.latched_caveman and active_tier is None):
            return RouteDecision(
                tier=TIER_CAVEMAN,
                model=models[TIER_CAVEMAN],
                wrap_up=True,
                reason="wrap-up (keep caveman)",
                reasoning_effort=resolve_reasoning_effort(
                    TIER_CAVEMAN, gear=reason_gear, wrap_up=True, app_mode=app_mode, attempt=attempt
                ),
            )

    preferred: str | None = None
    reason = ""

    if _is_risky_step(step_text):
        preferred = TIER_XL
        reason = "xl (risky op)"
    elif stream_error:
        preferred = TIER_XL
        reason = "escalate->xl (stream error)"
    elif state.tool_fail_streak >= 2 or attempt >= 2:
        if state.tool_fail_streak >= 2:
            reason = f"escalate->xl (fail_streak={state.tool_fail_streak})"
        else:
            reason = f"escalate->xl (attempt={attempt})"
        preferred = TIER_XL
    elif resolve_tier_name(state.auto_floor, tier_models={}) == TIER_XL:
        preferred = TIER_XL
        reason = "floor xl"
    elif state.latched_caveman:
        preferred = TIER_CAVEMAN
        reason = "latched caveman"
    elif app_mode == "executor":
        preferred = TIER_CAVEMAN
        reason = "executor->caveman"
    elif subturn >= 3:
        preferred = TIER_CAVEMAN
        reason = f"auto caveman (subturn {subturn})"
    elif ctx_limit > 0 and estimate_tokens(state.msgs) >= int(ctx_limit * 0.75):
        est = estimate_tokens(state.msgs)
        preferred = TIER_CAVEMAN
        reason = f"auto caveman (ctx {est}/{ctx_limit})"
    else:
        preferred = TIER_XS
        reason = "casual->xs" if app_mode == "casual" else "auto->xs"

    tier, model, final_reason = _pick_available_tier(preferred, failed, models, reason)
    return RouteDecision(
        tier=tier,
        model=model,
        wrap_up=wrap_up,
        reason=final_reason,
        reasoning_effort=resolve_reasoning_effort(
            tier, gear=reason_gear, wrap_up=wrap_up, app_mode=app_mode, attempt=attempt
        ),
    )


class ModelRouter:
    """Stateful-config wrapper around route_step for engine callers."""

    def __init__(
        self,
        tier_models: dict[str, str] | None = None,
        ctx_limit: int = 32768,
    ) -> None:
        self._explicit_overrides = dict(tier_models) if tier_models else None
        self.tier_models = get_tier_models(tier_models)
        self.ctx_limit = ctx_limit

    def refresh_tier_models(self, overrides: dict[str, str] | None = None) -> dict[str, str]:
        """Reload tier->model paths from environment overrides after `.env` changes."""
        if overrides is not None:
            self._explicit_overrides = dict(overrides) if overrides else None
        self.tier_models = get_tier_models(self._explicit_overrides)
        return dict(self.tier_models)

    def route(
        self,
        state: AgentState,
        step_text: str = "",
        attempt: int = 1,
        subturn: int = 1,
        max_subturns: int = 6,
        is_final_step: bool = False,
        route_mode: str = "auto",
        app_mode: str = "normal",
        ctx_limit: int | None = None,
        stream_error: bool = False,
    ) -> RouteDecision:
        return route_step(
            state=state,
            step_text=step_text,
            attempt=attempt,
            subturn=subturn,
            max_subturns=max_subturns,
            is_final_step=is_final_step,
            route_mode=route_mode,
            app_mode=app_mode,
            ctx_limit=self.ctx_limit if ctx_limit is None else ctx_limit,
            stream_error=stream_error,
            tier_models=self.tier_models,
        )
