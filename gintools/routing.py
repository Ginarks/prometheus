import re

import os

MODEL_XS = (
    "/home/ginarks/.cache/huggingface/hub/"
    "models--OS-Software--Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF/"
    "snapshots/a40207a104819012c92553a190b1ea2476cd6eef/"
    "Qwen4-35B-A3B-Uncensored-Heretic-v2-UD-IQ4_XS-00001-of-00002.gguf"
)
MODEL_XL = (
    "/home/ginarks/.cache/huggingface/hub/"
    "models--OS-Software--Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF/"
    "snapshots/a31d2884817f3a887bf3df014d9ac4106a287b18/"
    "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf"
)
MODEL_CAVEMAN = (
    "/home/ginarks/.cache/huggingface/hub/"
    "models--OS-Software--Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/"
    "snapshots/6e756eda6afacf513878395e435ba72364288f1d/"
    "Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-IQ4_XS-00001-of-00002.gguf"
)

IQ3_MODEL = MODEL_XS
Q4_MODEL = MODEL_XL
Q8_MODEL = MODEL_CAVEMAN

QWEN4_MODEL = MODEL_XS
QWEN4_LOCAL_ID = os.path.basename(MODEL_XS)

TIER_PATHS = {
    "xs": MODEL_XS,
    "xl": MODEL_XL,
    "caveman": MODEL_CAVEMAN,
}

APP_MODES = ("casual", "normal", "planner", "executor")
CASUAL_CTX = 4096
EXECUTOR_CTX = 16384

GEARS = [4096, 16384, 32768]
AUTO_FLOOR_Q3 = 0
AUTO_FLOOR_Q4 = 1

ESCALATE_PATTERNS = tuple(
    re.compile(p)
    for p in (
        r"\brm\b",
        r"\bgit\s+reset\b",
        r"\bsystemctl\b",
        r"\bdrop\s+table\b",
        r"\btruncate\b",
        r"\b(kill|pkill|killall)\b",
    )
)

_CASUAL_RE = re.compile(
    r"^\s*(salut|bonjour|coucou|yo|hey|hi|hello|ça va|ca va|merci|thanks|ok|okay|cool|lol|mdr)\b",
    re.IGNORECASE,
)


def classify_app_mode(user_text: str, active_plan_status: str = "idle", forced_mode: str | None = None) -> str:
    if forced_mode in APP_MODES:
        return forced_mode
    txt = (user_text or "").strip()
    low = txt.lower()
    if low.startswith(("plan:", "/plan ")):
        return "planner"
    if low in ("/exec", "/step", "execute plan", "continue plan") and active_plan_status in ("active", "blocked"):
        return "executor"
    if len(txt) <= 80 and _CASUAL_RE.match(txt) and not any(tok in low for tok in ("[tool]", "file", "code", "bug", "plan", "script")):
        return "casual"
    return "normal"
def should_auto_caveman(
    msgs: list[dict] | None = None,
    ctx_limit: int = 32768,
    tool_fail_streak: int = 0,
    step_subturns: int = 0,
    latched: bool = False,
) -> tuple[bool, str]:
    if latched:
        return True, "latched caveman"
    if tool_fail_streak >= 2:
        return True, f"auto caveman (fail streak {tool_fail_streak})"
    if step_subturns >= 3:
        return True, f"auto caveman (subturn {step_subturns})"
    if msgs and ctx_limit > 0:
        est_tokens = count_tokens(msgs)
        if est_tokens >= int(ctx_limit * 0.75):
            return True, f"auto caveman (ctx {est_tokens}/{ctx_limit})"
    return False, ""


def resolve_step_model(
    step_text: str,
    step_attempts: int,
    default_model: str,
    route_mode: str = "auto",
    auto_floor: int = AUTO_FLOOR_Q3,
    step_subturns: int = 1,
    tool_fail_streak: int = 0,
    latched_caveman: bool = False,
) -> tuple[str, str, int, bool]:
    """Per-step deterministic escalation:
    - /caveman locks to MODEL_CAVEMAN
    - attempt >= 2 or risky or auto_floor >= AUTO_FLOOR_Q4 escalates to MODEL_XL
    - auto caveman on subturn/failure pressure or latched
    - default: MODEL_CAVEMAN
    """
    if route_mode == "caveman":
        return MODEL_CAVEMAN, "manual caveman", auto_floor, True
    if route_mode == "q4":
        return MODEL_XL, "manual xl", AUTO_FLOOR_Q4, latched_caveman
    if route_mode == "q3":
        return MODEL_XS, "manual xs", auto_floor, latched_caveman

    low = (step_text or "").lower()
    risky = any(p.search(low) for p in ESCALATE_PATTERNS)

    if step_attempts >= 2 or risky or auto_floor >= AUTO_FLOOR_Q4:
        reason = f"escalate->xl (attempt {step_attempts})" if step_attempts >= 2 else "xl (risky/floor)"
        return MODEL_XL, reason, AUTO_FLOOR_Q4, latched_caveman

    use_cave, cave_reason = should_auto_caveman(
        msgs=None,
        ctx_limit=EXECUTOR_CTX,
        tool_fail_streak=tool_fail_streak,
        step_subturns=step_subturns,
        latched=latched_caveman,
    )
    if use_cave:
        return MODEL_CAVEMAN, cave_reason, auto_floor, True

    return MODEL_CAVEMAN, "executor->caveman", auto_floor, latched_caveman


def resolve_model(
    user_text: str,
    route_mode: str,
    last_tool_error: bool = False,
    stream_error: bool = False,
    auto_floor: int = AUTO_FLOOR_Q3,
    app_mode: str = "normal",
    msgs: list[dict] | None = None,
    ctx_limit: int = 32768,
    tool_fail_streak: int = 0,
    latched_caveman: bool = False,
) -> tuple[str, str, int]:
    if route_mode == "q3":
        return MODEL_XS, "manual xs", auto_floor
    if route_mode == "q4":
        return MODEL_XL, "manual xl", AUTO_FLOOR_Q4
    if route_mode == "q8":
        return MODEL_CAVEMAN, "manual q8", auto_floor
    if route_mode == "caveman":
        return MODEL_CAVEMAN, "manual caveman", auto_floor

    if app_mode == "executor":
        return MODEL_CAVEMAN, "executor->caveman", auto_floor

    lowered = (user_text or "").lower()
    if any(p.search(lowered) for p in ESCALATE_PATTERNS):
        return MODEL_XL, "q4 (risky op)", AUTO_FLOOR_Q4

    if last_tool_error:
        reason = "xs->xl (tool error)" if auto_floor == AUTO_FLOOR_Q3 else "hold xl (tool error)"
        return MODEL_XL, reason, AUTO_FLOOR_Q4

    if stream_error:
        return MODEL_XL, "xs->xl (error)", AUTO_FLOOR_Q4

    use_cave, cave_reason = should_auto_caveman(
        msgs=msgs,
        ctx_limit=ctx_limit,
        tool_fail_streak=tool_fail_streak,
        step_subturns=0,
        latched=latched_caveman,
    )
    if use_cave:
        return MODEL_CAVEMAN, cave_reason, auto_floor

    if app_mode == "casual" and auto_floor == AUTO_FLOOR_Q3:
        return MODEL_XS, "casual->xs", auto_floor

    if auto_floor == AUTO_FLOOR_Q4:
        return MODEL_XL, "floor q4", auto_floor
    return MODEL_XS, "auto->iq3", auto_floor


def handle_model_command(cmd: str, route_mode: str, ttl: int = 0) -> tuple[bool, str, int]:
    cleaned = cmd.strip().lower()
    args = cleaned.split()
    if not args:
        return False, route_mode, ttl
    op = args[0]
    if op not in ("/q3", "/q4", "/q8", "/caveman", "/auto"):
        return False, route_mode, ttl

    parsed_ttl = 0
    if len(args) > 1:
        try:
            parsed_ttl = max(0, int(args[1]))
        except ValueError:
            print(f"  [model] invalid TTL '{args[1]}', keeping {ttl}")
            parsed_ttl = ttl

    if op == "/q3":
        print(f"[model] locked to UD-IQ4_XS (ttl={parsed_ttl})")
        return True, "q3", parsed_ttl
    if op == "/q4":
        print(f"[model] locked to UD-Q4_K_XL (ttl={parsed_ttl})")
        return True, "q4", parsed_ttl
    if op == "/q8":
        print(f"[model] locked to q8 (ttl={parsed_ttl})")
        return True, "q8", parsed_ttl
    if op == "/caveman":
        print(f"[model] locked to caveman / Swift-Heretic (ttl={parsed_ttl})")
        return True, "caveman", parsed_ttl
    if op == "/auto":
        print("[model] auto routing enabled (UD-IQ4_XS default, UD-Q4_K_XL on risky/errors, auto caveman on tight ctx/retries)")
        return True, "auto", 0

    return False, route_mode, ttl


def count_tokens(msgs: list[dict]) -> int:
    total = sum(len(m.get("content") or "") + 24 for m in msgs)
    return total // 3


def clamp_gears(max_ctx: int | None = None) -> list[int]:
    if not max_ctx or max_ctx <= 0:
        return list(GEARS)
    allowed = [g for g in GEARS if g <= max_ctx]
    return allowed if allowed else [max_ctx]


def pick_gear(msgs: list[dict], app_mode: str = "normal", max_ctx: int | None = None) -> int:
    gears = clamp_gears(max_ctx)
    ceiling = gears[-1]
    if app_mode == "casual":
        return min(CASUAL_CTX, ceiling)
    if app_mode == "executor":
        return min(EXECUTOR_CTX, ceiling)
    needed = count_tokens(msgs) + 1500
    for g in gears:
        if needed <= g:
            return g
    return ceiling


def fit_messages_to_budget(
    msgs: list[dict],
    ctx_limit: int,
    max_tokens: int,
    margin: int = 512,
) -> list[dict]:
    """Ensure estimated prompt tokens + max_tokens + margin stays within ctx_limit."""
    if not msgs or ctx_limit <= 0:
        return list(msgs) if msgs else []
    msgs = list(msgs)
    budget = max(512, ctx_limit - max(128, max_tokens) - max(64, margin))
    if count_tokens(msgs) <= budget:
        return msgs

    # First pass: trim oldest tool results aggressively
    for idx in range(1, len(msgs) - 1):
        if count_tokens(msgs) <= budget:
            break
        m = msgs[idx]
        content = m.get("content") or ""
        if m.get("role") == "user" and content.startswith("tool result:\n") and len(content) > 400:
            body = content[len("tool result:\n"):]
            msgs[idx] = {**m, "content": f"tool result:\n[trimmed {len(body)} chars: {body[:160]}...]"}

    # Second pass: drop oldest non-system turns (keeping at least system + last user turn)
    while len(msgs) > 2 and count_tokens(msgs) > budget:
        msgs.pop(1)

    # Third pass: hard-truncate any single oversized message if still over budget
    while count_tokens(msgs) > budget:
        longest_idx = max(range(len(msgs)), key=lambda i: len(msgs[i].get("content") or ""))
        content = msgs[longest_idx].get("content") or ""
        if len(content) <= 400:
            break
        keep_chars = max(200, budget * 3)
        msgs[longest_idx] = {
            **msgs[longest_idx],
            "content": content[:keep_chars] + "\n...[truncated to fit context budget]",
        }

    return msgs


def trim_history(msgs: list[dict], keep_recent: int = 8, max_old_chars: int = 40000) -> None:
    cutoff = len(msgs) - keep_recent
    for i in range(1, cutoff):
        m = msgs[i]
        if m["role"] == "user" and isinstance(m.get("content"), str) and m["content"].startswith("tool result:\n"):
            body = m["content"][len("tool result:\n") :]
            if len(body) > max_old_chars:
                first_line = body.splitlines()[0][:100] if body.strip() else "(empty)"
                m["content"] = f"tool result:\n[trimmed {len(body)} chars | starts with: {first_line}]"
