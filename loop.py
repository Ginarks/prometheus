#!/usr/bin/env python3
import sys
import threading
import time

_last_sigint = 0.0

try:
    import ollama
except ImportError:
    sys.exit("pip install ollama")

from gintools.audio import get_voice_mode, set_voice_mode
from gintools.memory import build_system_prompt
from gintools.routing import (
    AUTO_FLOOR_Q3,
    AUTO_FLOOR_Q4,
    GEARS,
    IQ3_MODEL,
    Q4_MODEL,
    Q8_MODEL,
    handle_model_command,
    pick_gear,
    resolve_model,
    trim_history,
)
from gintools.tools import close_gate_io, dispatch, reset_web_budget

# Load .env (BRAVE_API_KEY etc.) without overloading existing env vars
import os as _os
_env_file = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".env")
if _os.path.isfile(_env_file):
    for _line in open(_env_file):
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            _os.environ.setdefault(_k.strip(), _v.strip())

KEEP_ALIVE = "10m"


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
            options={"num_ctx": gear, "num_predict": 4096},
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


def _has_tool_failure(out: str | None) -> bool:
    if not out:
        return False
    for block in out.split("\n---\n"):
        low = block.strip().lower()
        if low.startswith(("error:", "exit", "sudo failed")):
            return True
    return False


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
  [tool] grep <pattern> [path]
  [tool] ls <path>
  [tool] run <command>
  [tool] remember <kind> | <key> | <content>
  [tool] recall <terms>
  [tool] lookup <title|author|isbn> <query>
  [tool] web [wiki [en|fr]] <query>
  [tool] match <path_under_books>
  [tool] fetch <url> [dest_path]
  [tool] speak <text or @file_path>
  [tool] see <image_path> [prompt]
  [tool] inv <add|use|find|list> ...
  [tool] note <add|find|read> ...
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
- Maintain ~/.gintools/data/state.md: keep a short ## Active Plan, ## File & Symbol Map (file paths, symbols, and line ranges), and ## Key Decisions so older tool results can trim safely.
- Save durable facts, file slices, or decisions to memory.db via [tool] remember <kind> | <key> | <content> (kinds: fact, plan, file_map, decision). Use [tool] recall <terms> when looking up past notes.
- Before editing a block whose line numbers may have shifted, re-read that specific slice first.

Rules:
- To modify an existing file, prefer [edit] (one exact match) or [append]. Use [write] only for new files or full rewrites.
- For [edit], [find] must match existing lines including indentation and appear exactly once.
- Only call tools needed for the current request. No extra work or unrequested file listings.
- If a tool is denied or fails, try another approach or explain clearly.
- try to use your persistent memory as much as possible over context"""

last_query = ""
msgs = [{"role": "system", "content": build_system_prompt(SYSTEM, last_query)}]
last_gear = 0

def ctx_step_cap(ctx: int) -> int:
    """Step cap by ctx tier (works for custom locked values too)."""
    if ctx <= GEARS[0]:
        return 30
    if ctx <= GEARS[1]:
        return 40
    return 50

route_mode = "auto"
ctx_lock = 0
show_thoughts = True
last_tool_error = False
auto_floor = AUTO_FLOOR_Q3
manual_ttl = 0
tool_fail_streak = 0
print(f"Gin agent ready. Default IQ3: {IQ3_MODEL} ('q' quits, '/reset', '/q3', '/q4', '/q8', '/auto', '/ctx [N|auto]')")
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
            msgs = [{"role": "system", "content": build_system_prompt(SYSTEM, last_query)}]
            last_gear = 0
            last_tool_error = False
            auto_floor = AUTO_FLOOR_Q3
            manual_ttl = 0
            tool_fail_streak = 0
            route_mode = "auto"
            ctx_lock = 0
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

        if low_cmd == "/voice" or low_cmd.startswith("/voice "):
            v_arg = low_cmd.split(maxsplit=1)[1].strip() if " " in low_cmd else ""
            if not v_arg:
                cur = get_voice_mode()
                print(f"  [voice] current={cur} (usage: /voice [female|male|auto])")
                continue
            try:
                saved = set_voice_mode(v_arg)
                print(f"  [voice] active mode set to {saved}")
            except ValueError as e:
                print(f"  [voice] {e}")
            continue

        if low_cmd == "/ctx" or low_cmd.startswith("/ctx "):
            arg = low_cmd.split(maxsplit=1)[1].strip() if " " in low_cmd else ""
            if arg == "":
                state = f"locked to {ctx_lock}" if ctx_lock else f"auto (ladder {GEARS})"
                print(f"  [ctx] {state} (usage: /ctx [N|auto])")
                continue
            if arg == "auto":
                ctx_lock = 0
                print("  [ctx] auto (context-sized gear ladder)")
                continue
            try:
                n = int(arg)
            except ValueError:
                print(f"  [ctx] invalid value '{arg}' (usage: /ctx [N|auto])")
                continue
            if n < 1024:
                print("  [ctx] min 1024")
                continue
            ctx_lock = n
            print(f"  [ctx] locked to {n} (step cap {ctx_step_cap(n)})")
            continue

        handled, route_mode, manual_ttl = handle_model_command(user, route_mode, manual_ttl)
        if handled:
            if route_mode == "auto":
                auto_floor = AUTO_FLOOR_Q3
                manual_ttl = 0
            tool_fail_streak = 0
            continue

        last_query = user
        msgs[0]["content"] = build_system_prompt(SYSTEM, last_query)
        msgs.append({"role": "user", "content": user})
        reset_web_budget()
        step = 0
        errors = 0
        continuations = 0
        while errors <= 3:
            trim_history(msgs)
            gear = ctx_lock or pick_gear(msgs)
            max_steps = ctx_step_cap(gear)
            if step >= max_steps:
                print(f"\n  [step cap reached for ctx={gear} ({max_steps} steps)]")
                break
            step += 1

            if gear != last_gear:
                if gear in GEARS:
                    print(f"\n  [gear {GEARS.index(gear)+1}/{len(GEARS)} -> {gear}]")
                else:
                    print(f"\n  [ctx locked -> {gear}]")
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
                reply, done_reason = stream_reply(
                    active_model,
                    msgs,
                    gear,
                    keep_alive=KEEP_ALIVE,
                    show_thoughts=show_thoughts,
                )
            except Exception as e:
                errors += 1
                if errors >= 3:
                    print(f"  (model error: {e} - giving up after {errors} errors)")
                    break
                print(f"\n  (model error: {e} - retry {errors}/3)")
                continue

            if route_mode != "auto" and manual_ttl > 0:
                manual_ttl -= 1
                if manual_ttl == 0:
                    route_mode = "auto"
                    auto_floor = AUTO_FLOOR_Q3
                    print("  [model] lock expired - back to auto routing")

            out = dispatch(reply)
            if out is not None:
                failed = _has_tool_failure(out)
                last_tool_error = failed
                if failed:
                    tool_fail_streak += 1
                    if auto_floor < AUTO_FLOOR_Q4:
                        auto_floor = AUTO_FLOOR_Q4
                    if tool_fail_streak >= 3 and tool_fail_streak % 3 == 0:
                        print(f"  [warn] {tool_fail_streak} consecutive tool failures; consider /reset or rephrasing")
                else:
                    tool_fail_streak = 0
                msgs.append({"role": "assistant", "content": reply})
                preview = out if len(out) <= 400 else out[:400] + f"... [{len(out)} chars total]"
                print("  ->", preview)
                msgs.append({"role": "user", "content": f"tool result:\n{out}"})
                continue

            msgs.append({"role": "assistant", "content": reply})
            if done_reason == "length" and continuations < 2:
                continuations += 1
                print("  [hit token cap - continuing]")
                msgs.append({
                    "role": "user",
                    "content": "[continue] Your last message was cut off. Resume exactly where you stopped; do not repeat anything.",
                })
                continue
            break
except (KeyboardInterrupt, EOFError):
    print("\nBye.")
finally:
    close_gate_io()
