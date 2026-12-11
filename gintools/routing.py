import re

Q4_MODEL = "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_M.gguf"
Q8_MODEL = "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:Huihui-Qwen3.8-27B-abliterated-Q8_0.gguf"
IQ3_MODEL = "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:Huihui-Qwen3.8-27B-abliterated-UD-DW-IQ3_XXS.gguf"

QWEN4_MODEL = "hf.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF:Qwen4-35B-A3B-Q4_K_M.gguf"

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


def resolve_model(
    user_text: str,
    route_mode: str,
    last_tool_error: bool = False,
    stream_error: bool = False,
    auto_floor: int = AUTO_FLOOR_Q3,
) -> tuple[str, str, int]:
    """3-gear ladder: q3 default -> q4 floor on q3 error or risky op.
    Q4 does the heavy lifting and holds its floor on its own errors (no auto q8).
    Q8 is MANUAL ONLY, via /q8 or /q8 N (TTL in replies), handled before routing.
    Returns (model, reason, new_auto_floor)."""
    if route_mode == "q3":
        return IQ3_MODEL, "manual q3", auto_floor
    if route_mode == "q4":
        return Q4_MODEL, "manual q4", auto_floor
    if route_mode == "q8":
        return Q8_MODEL, "manual q8", auto_floor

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
    total = sum(len(m.get("content") or "") for m in msgs)
    return total // 4

def pick_gear(msgs: list[dict]) -> int:
    needed = count_tokens(msgs) + 2000
    for g in GEARS:
        if needed <= g:
            return g
    return GEARS[-1]


def trim_history(msgs: list[dict], keep_recent: int = 8, max_old_chars: int = 40000) -> None:
    cutoff = len(msgs) - keep_recent
    for i in range(1, cutoff):
        m = msgs[i]
        if m["role"] == "user" and m["content"].startswith("tool result:\n"):
            body = m["content"][len("tool result:\n") :]
            if len(body) > max_old_chars:
                first_line = body.splitlines()[0][:100] if body.strip() else "(empty)"
                m["content"] = f"tool result:\n[trimmed {len(body)} chars | starts with: {first_line}]"
