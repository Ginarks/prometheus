import re

Q4_MODEL = "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_M.gguf"
Q8_MODEL = "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:Huihui-Qwen3.8-27B-abliterated-Q8_0.gguf"
IQ3_MODEL = "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:Huihui-Qwen3.8-27B-abliterated-UD-DW-IQ3_XXS.gguf"

QWEN4_MODEL = "hf.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF:Qwen4-35B-A3B-Q4_K_M.gguf"
QWEN4_LOCAL_ID = "qwen4-35b-a3b-ud-iq4xs"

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


def resolve_step_model(
    step_text: str,
    step_attempts: int,
    default_model: str,
    route_mode: str = "auto",
    auto_floor: int = AUTO_FLOOR_Q3,
) -> tuple[str, str, int]:
    """Per-step deterministic escalation:
    - attempt <= 1: normal/default model (retry with tool syntax recall on error)
    - attempt >= 2: escalate to higher capability model (Q4 / Qwen4)
    """
    if route_mode == "q8":
        return Q8_MODEL, "manual q8", auto_floor
    if route_mode == "q4":
        return Q4_MODEL, "manual q4", AUTO_FLOOR_Q4
    if route_mode == "q3":
        return IQ3_MODEL, "manual q3", auto_floor

    low = (step_text or "").lower()
    risky = any(p.search(low) for p in ESCALATE_PATTERNS)

    if step_attempts >= 2 or risky or auto_floor >= AUTO_FLOOR_Q4:
        target = Q4_MODEL if default_model == IQ3_MODEL else default_model
        reason = f"escalate->q4 (attempt {step_attempts})" if step_attempts >= 2 else "q4 (risky/floor)"
        return target, reason, AUTO_FLOOR_Q4

    return default_model, f"step:{default_model}", auto_floor


def resolve_model(
    user_text: str,
    route_mode: str,
    last_tool_error: bool = False,
    stream_error: bool = False,
    auto_floor: int = AUTO_FLOOR_Q3,
    app_mode: str = "normal",
) -> tuple[str, str, int]:
    if route_mode == "q3":
        return IQ3_MODEL, "manual q3", auto_floor
    if route_mode == "q4":
        return Q4_MODEL, "manual q4", AUTO_FLOOR_Q4
    if route_mode == "q8":
        return Q8_MODEL, "manual q8", auto_floor

    if app_mode == "casual" and not last_tool_error and not stream_error and auto_floor == AUTO_FLOOR_Q3:
        return IQ3_MODEL, "casual->iq3", auto_floor

    lowered = (user_text or "").lower()
    if any(p.search(lowered) for p in ESCALATE_PATTERNS):
        return Q4_MODEL, "q4 (risky op)", AUTO_FLOOR_Q4

    if last_tool_error:
        reason = "q3->q4 (tool error)" if auto_floor == AUTO_FLOOR_Q3 else "hold q4 (tool error)"
        return Q4_MODEL, reason, AUTO_FLOOR_Q4

    if stream_error:
        if auto_floor == AUTO_FLOOR_Q3:
            return Q4_MODEL, "q3->q4 (error)", AUTO_FLOOR_Q4
        return Q4_MODEL, "hold q4 (error, no auto-q8)", AUTO_FLOOR_Q4

    if auto_floor == AUTO_FLOOR_Q4:
        return Q4_MODEL, "floor q4", auto_floor
    return IQ3_MODEL, "auto->iq3", auto_floor


def handle_model_command(cmd: str, route_mode: str, ttl: int = 0) -> tuple[bool, str, int]:
    cleaned = cmd.strip().lower()
    args = cleaned.split()
    if not args:
        return False, route_mode, ttl
    op = args[0]
    if op not in ("/q3", "/q4", "/q8", "/auto"):
        return False, route_mode, ttl

    parsed_ttl = 0
    if len(args) > 1:
        try:
            parsed_ttl = max(0, int(args[1]))
        except ValueError:
            print(f"  [model] invalid TTL '{args[1]}', keeping {ttl}")
            parsed_ttl = ttl

    if op == "/q3":
        print(f"[model] locked to IQ3_XXS (ttl={parsed_ttl})")
        return True, "q3", parsed_ttl
    if op == "/q4":
        print(f"[model] locked to Q4_K_M (ttl={parsed_ttl})")
        return True, "q4", parsed_ttl
    if op == "/q8":
        print(f"[model] locked to Q8_0 (ttl={parsed_ttl})")
        return True, "q8", parsed_ttl
    if op == "/auto":
        print("[model] auto routing enabled (IQ3_XXS default, Q4_K_M on risky ops/errors; /q8 is manual)")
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
