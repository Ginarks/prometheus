#!/usr/bin/env python3
import os
import re
import sqlite3
import sys
import threading
import time
_last_sigint = 0.0

try:
    import ollama
except ImportError:
    sys.exit("pip install ollama")

from tools import dispatch, reset_web_budget

BASE_DIR = os.path.expanduser("~/.gintools")
MEM = os.path.join(BASE_DIR, "memory.md")
STATE = os.path.join(BASE_DIR, "state.md")
DB_PATH = os.path.join(BASE_DIR, "memory.db")

GEARS = [4096, 16384, 32768]
KEEP_ALIVE = "10m"

Q4_MODEL = "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_M.gguf"
Q8_MODEL = "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:Huihui-Qwen3.8-27B-abliterated-Q8_0.gguf"
IQ3_MODEL = "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:Huihui-Qwen3.8-27B-abliterated-UD-DW-IQ3_XXS.gguf"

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


AUTO_FLOOR_Q3 = 0
AUTO_FLOOR_Q4 = 1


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

    lowered = user_text.lower()
    if any(p.search(lowered) for p in ESCALATE_PATTERNS):
        # risky op: q4 does the work; the floor parks there
        return Q4_MODEL, "q4 (risky op)", AUTO_FLOOR_Q4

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
    op = args[0]

    parsed_ttl = ttl
    try:
        if len(args) > 1 and args[1].isdigit():
            parsed_ttl = int(args[1])
    except ValueError:
        print(f" [model] invalid TTL '{args[1]}', keeping {ttl}")
        parsed_ttl = ttl
    
    if op == "/q3":
        print("[model] locked to IQ3_XXS")
        return True, "q3", parsed_ttl
    if op == "/q4":
        print("[model] locked to Q4_K_M")
        return True, "q4", parsed_ttl
    if op == "/q8":
        print("[model] locked to Q8_0")
        return True, "q8", parsed_ttl
    if op == "/auto":
        print("[model] auto routing enabled (IQ3_XXS default, Q8_0 on complex/risky turns)")
        return True, "auto", parsed_ttl

   
    return False, route_mode, parsed_ttl

MAX_STATE_CHARS = 1800
MAX_MEM_EXCERPT_CHARS = 1200
MAX_RECALL_ITEMS = 5


def _read_optional(path, fallback, max_chars=None):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            data = f.read().strip()
            if not data:
                return fallback
            if max_chars is not None and len(data) > max_chars:
                return data[:max_chars].rstrip() + f"\n... [truncated at {max_chars} chars]"
            return data
    except OSError:
        return fallback


def recall_prompt_memories(prompt_text, limit=MAX_RECALL_ITEMS):
    if not prompt_text or not os.path.exists(DB_PATH):
        return ""
    stop_words = {
        "the", "and", "for", "with", "that", "this", "from", "into", "what",
        "how", "why", "when", "where", "which", "have", "has", "had", "are",
        "was", "were", "can", "could", "should", "would", "make", "write",
        "edit", "read", "file", "files", "code", "use", "using", "just",
    }
    raw_tokens = re.findall(r"[A-Za-z0-9_./-]{3,}", prompt_text)
    terms = []
    seen = set()
    for tok in raw_tokens:
        low = tok.lower()
        if low not in stop_words and low not in seen:
            seen.add(low)
            terms.append(tok)
        if len(terms) >= 6:
            break
    if not terms:
        return ""

    fts_query = " OR ".join(f'"{t}"' for t in terms)
    conn = None
    try:
        conn = sqlite3.connect(DB_PATH)
        has_fts = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories_fts'"
        ).fetchone()
        if not has_fts:
            return ""
        rows = conn.execute(
            """
            SELECT m.kind, m.scope, m.key_text, m.content
            FROM memories_fts
            JOIN memories m ON m.id = memories_fts.rowid
            WHERE memories_fts MATCH ?
            ORDER BY bm25(memories_fts), m.id DESC
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()
        if not rows:
            return ""
        return "\n".join(
            f"- [{kind}/{scope}]{f' ({key_text})' if key_text else ''}: {content}"
            for kind, scope, key_text, content in rows
        )
    except Exception:
        return ""
    finally:
        if conn is not None:
            conn.close()


def count_tokens(msgs):
    total = sum(len(m["content"]) for m in msgs)
    return total // 4


def pick_gear(msgs):
    needed = count_tokens(msgs) + 2000
    for g in GEARS:
        if needed <= g:
            return g
    return GEARS[-1]


def trim_history(msgs, keep_recent=8, max_old_chars=40000):
    cutoff = len(msgs) - keep_recent
    for i in range(1, cutoff):
        m = msgs[i]
        if m["role"] == "user" and m["content"].startswith("tool result:\n"):
            body = m["content"][len("tool result:\n") :]
            if len(body) > max_old_chars:
                first_line = body.splitlines()[0][:100] if body.strip() else "(empty)"
                m["content"] = f"tool result:\n[trimmed {len(body)} chars | starts with: {first_line}]"


def build_system_prompt(active_query=""):
    mem_excerpt = _read_optional(MEM, "no memory yet", max_chars=MAX_MEM_EXCERPT_CHARS)
    state = _read_optional(
        STATE,
        "## Active Plan\n- (none)\n\n## File & Symbol Map\n- (none)",
        max_chars=MAX_STATE_CHARS,
    )
    recalled = recall_prompt_memories(active_query)
    parts = [
        SYSTEM,
        f"# memory.md (reference excerpt)\n{mem_excerpt}",
        f"# state.md (capped at {MAX_STATE_CHARS} chars)\n{state}",
    ]
    if recalled:
        parts.append(f"# recalled memories (FTS5)\n{recalled}")
    return "\n\n".join(parts)


def _extract_thought(part) -> str:
    msg = getattr(part, "message", None)
    if msg is None:
        return ""
    for attr in ("thinking", "reasoning"):
        val = getattr(msg, attr, None)
        if isinstance(val, str) and val:
            return val
    return ""


def stream_reply(model, msgs, gear, keep_alive=KEEP_ALIVE, show_thoughts=True):
    reply = ""
    done_reason = ""
    got_first = threading.Event()
    done = threading.Event()

    def _heartbeat():
        start = time.monotonic()
        while not got_first.wait(timeout=2.5) and not done.is_set():
            elapsed = int(time.monotonic() - start)
            print(f"\r  [waiting on model | ctx={gear} | {elapsed}s]", end="", flush=True)
        print("\r" + " " * 52 + "\r", end="", flush=True)

    hb = threading.Thread(target=_heartbeat, daemon=True)
    hb.start()
    try:
        in_thought = False
        for part in ollama.chat(
            model=model,
            messages=msgs,
            stream=True,
            keep_alive=keep_alive,
            options={"num_ctx": gear, "num_predict": 4096 if "Q8_0" in model or "q8" in model.lower() else 16384},
        ):
            if getattr(part, "done_reason", ""):
                done_reason = part.done_reason
            thought = _extract_thought(part)
            if thought:
                if not got_first.is_set():
                    got_first.set()
                    print()
                if show_thoughts:
                    if not in_thought:
                        print("  \033[2m[thought] ", end="", flush=True)
                        in_thought = True
                    print(thought.replace("\n", "\n  "), end="", flush=True)

            d = getattr(part.message, "content", "") or ""
            if d:
                if not got_first.is_set():
                    got_first.set()
                    print()
                if in_thought:
                    print("\033[0m\n  ", end="", flush=True)
                    in_thought = False
                print(d, end="", flush=True)
                reply += d
        if in_thought:
            print("\033[0m", flush=True)
        print()
        return reply.strip(), done_reason
    except KeyboardInterrupt:
        global _last_sigint
        now = time.monotonic()
        if in_thought:
            print("\033[0m", flush=True)
        if now - _last_sigint < 1.5:
            _last_sigint = 0.0
            print("\n  [double Ctrl+C - stopping turn]")
            raise
        _last_sigint = now
        print("\n  [interrupted - press Ctrl+C again within 1.5s to stop turn, or type to clarify]")
        return reply.strip(), done_reason
    finally:
        done.set()
        got_first.set()
        hb.join(timeout=0.2)


resp = ollama.list()
models = [m.model for m in resp.models]
if not models:
    sys.exit("No models in Ollama. Pull one first: ollama pull <model>")

if len(models) == 1:
    MODEL = models[0]
else:
    print("Available models:")
    for i, m in enumerate(models, 1):
        print(f"  {i}. {m}")
    choice = input("Select model [1]: ").strip()
    if not choice:
        MODEL = models[0]
    elif choice.isdigit() and 1 <= int(choice) <= len(models):
        MODEL = models[int(choice) - 1]
    elif choice in models:
        MODEL = choice
    else:
        sys.exit("Invalid model selection.")

if not MODEL:
    sys.exit("No models in Ollama. Pull one first: ollama pull <model>")

SYSTEM = """You are prometheus, Gin's CLI assistant on an Arch Linux machine. Home is /home/ginarks (expand ~ to that).

Tools - emit ONE block per reply, nothing else:
  [tool] read <path> [start_line] [end_line]
  [tool] ls <path>
  [tool] run <command>
  [tool] remember <kind> | <key> | <content>
  [tool] recall <terms>
  [tool] lookup <title|author|isbn> <query>
  [tool] web [wiki [en|fr]] <query>
  [tool] match <path_under_books>
  [write] <path>
    <full content>
    END
  [append] <path>
    <lines>
    END
  [edit] <path>
    [find] <exact text to match; must occur exactly once>
    [replace] <new text>
    END

Routine for large files and projects:
- Orient cheaply first: list files or search symbols (ls, rg, grep -n) before reading large files.
- Read in slices: pass start_line and end_line (for example, 1 150) rather than dumping whole files.
- Maintain ~/.gintools/state.md: keep a short ## Active Plan, ## File & Symbol Map (file paths, symbols, and line ranges), and ## Key Decisions so older tool results can trim safely.
- Save durable facts, file slices, or decisions to memory.db via [tool] remember <kind> | <key> | <content> (kinds: fact, plan, file_map, decision). Use [tool] recall <terms> when looking up past notes.
- Before editing a block whose line numbers may have shifted, re-read that specific slice first.

Rules:
- To modify an existing file, prefer [edit] (one exact match) or [append]. Use [write] only for new files or full rewrites.
- For [edit], [find] must match existing lines including indentation and appear exactly once.
- Only call tools needed for the current request. No extra work or unrequested file listings.
- If a tool is denied or fails, try another approach or explain clearly.
- try to use your persistent memory as much as possible over context"""

last_query = ""
msgs = [{"role": "system", "content": build_system_prompt(last_query)}]
last_gear = 0

route_mode = "auto"
show_thoughts = True
last_tool_error = False
auto_floor = AUTO_FLOOR_Q3
manual_ttl = 0
tool_fail_streak = 0
print(f"Gin agent ready. Default IQ3: {IQ3_MODEL} ('q' quits, '/reset', '/q3', '/q4', '/q8', '/auto')")
print(f"Gears: {GEARS} | keep_alive: {KEEP_ALIVE}")

try:
    while True:
        user = input("\n>>> ").strip()
        if user == "q":
            break
        if not user:
            continue
        if user == "/reset":
            last_query = ""
            msgs = [{"role": "system", "content": build_system_prompt(last_query)}]
            last_gear = 0
            last_tool_error = False
            auto_floor = AUTO_FLOOR_Q3
            manual_ttl = 0
            tool_fail_streak = 0
            route_mode = "auto"
            print("  [conversation history reset; memory.md, state.md, and memory.db kept]")
            continue

        low_cmd = user.strip().lower()
        if low_cmd == "/thoughts" or low_cmd.startswith("/thoughts "):
            arg = low_cmd.split(maxsplit=1)[1] if " " in low_cmd else ""
            if arg in ("on", "1", "true"):
                show_thoughts = True
            elif arg in ("off", "0", "false"):
                show_thoughts = False
            elif arg == "":
                show_thoughts = not show_thoughts
            else:
                print("  [thoughts] usage: /thoughts [on|off]")
                continue
            print(f"  [thoughts] {'enabled' if show_thoughts else 'disabled'}")
            continue

        handled, route_mode, manual_ttl = handle_model_command(user, route_mode, manual_ttl)
        
        if handled:
            if route_mode == "auto":
                auto_floor = AUTO_FLOOR_Q3
                manual_ttl = 0
                tool_fail_streak = 0
            continue

        if route_mode != "auto" and manual_ttl > 0:
            manual_ttl -= 1
            if manual_ttl == 0:
                route_mode = "auto"
                auto_floor = AUTO_FLOOR_Q3
                print("  [model] lock expired - back to auto routing")
        last_query = user
        msgs[0]["content"] = build_system_prompt(last_query)
        msgs.append({"role": "user", "content": user})
        reset_web_budget()
        step = 0
        errors = 0
        continuations = 0
        while step < 40 and errors <= 3:
            step += 1
            trim_history(msgs)
            gear = pick_gear(msgs)
            if gear != last_gear:
                print(f"\n  [gear {GEARS.index(gear)+1}/{len(GEARS)} -> {gear}]")
                last_gear = gear
            active_model, route_reason, auto_floor = resolve_model(
                user,
                route_mode,
                last_tool_error=last_tool_error,
                stream_error=(errors > 0),
                auto_floor=auto_floor,
            )
            print(f"  [model -> {route_reason}]")
            try:
                reply, done_reason = stream_reply(active_model, msgs, gear, keep_alive=KEEP_ALIVE, show_thoughts=show_thoughts)
            except Exception as e:
                errors += 1
                if errors >= 3:
                    print(f"  (model error: {e} - giving up after {errors} errors)")
                    break
                print(f"\n  (model error: {e} - retry {errors}/3)")
                continue

            out = dispatch(reply)
            out_str = str(out or "").lower()
            # 5 failed tool calls in a row -> q4 floor (q8 stays manual-only)
            if out is not None and (out_str.startswith("error:") or out_str.startswith("exit")):
                tool_fail_streak += 1
                if tool_fail_streak == 5:
                    auto_floor = AUTO_FLOOR_Q4
                    print("  [model] 5 tool failures in a row -> q4 floor")
            elif out is not None:
                tool_fail_streak = 0
            msgs.append({"role": "assistant", "content": reply})
            if out is not None:
                preview = out if len(out) <= 400 else out[:400] + f"... [{len(out)} chars total]"
                print("  ->", preview)
                msgs.append({"role": "user", "content": f"tool result:\n{out}"})
                continue
            if done_reason == "length" and continuations < 2:
                continuations += 1
                print("  [hit token cap - continuing]")
                msgs.append({"role": "user", "content": "[continue] Your last message was cut off. Resume exactly where you stopped; do not repeat anything."})
                continue
            break
except (KeyboardInterrupt, EOFError):
    print("\nBye.")
