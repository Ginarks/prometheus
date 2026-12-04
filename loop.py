#!/usr/bin/env python3
import os
import sys
import threading
import time

try:
    import ollama
except ImportError:
    sys.exit("pip install ollama")

from tools import dispatch

BASE_DIR = os.path.expanduser("~/.gintools")
MEM = os.path.join(BASE_DIR, "memory.md")
STATE = os.path.join(BASE_DIR, "state.md")

GEARS = [16384, 24576, 32768]
KEEP_ALIVE = "10m"


def _read_optional(path, fallback):
    try:
        with open(path) as f:
            data = f.read().strip()
            return data if data else fallback
    except OSError:
        return fallback


def count_tokens(msgs):
    total = sum(len(m["content"]) for m in msgs)
    return total // 4


def pick_gear(msgs):
    needed = count_tokens(msgs) + 2000
    for g in GEARS:
        if needed <= g:
            return g
    return GEARS[-1]


def trim_history(msgs, keep_recent=8, max_old_chars=400):
    cutoff = len(msgs) - keep_recent
    for i in range(1, cutoff):
        m = msgs[i]
        if m["role"] == "user" and m["content"].startswith("tool result:\n"):
            body = m["content"][len("tool result:\n") :]
            if len(body) > max_old_chars:
                first_line = body.splitlines()[0][:100] if body.strip() else "(empty)"
                m["content"] = f"tool result:\n[trimmed {len(body)} chars | starts with: {first_line}]"


def build_system_prompt():
    mem = _read_optional(MEM, "no memory yet")
    state = _read_optional(STATE, "## Plan\n- (none)\n\n## File Map\n- (none)")
    return f"{SYSTEM}\n\n# memory\n{mem}\n\n# state\n{state}"


def stream_reply(model, msgs, gear, keep_alive=KEEP_ALIVE):
    reply = ""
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
        for part in ollama.chat(
            model=model,
            messages=msgs,
            stream=True,
            keep_alive=keep_alive,
            options={"num_ctx": gear},
        ):
            d = part.message.content
            if d:
                if not got_first.is_set():
                    got_first.set()
                print(d, end="", flush=True)
                reply += d
        print()
        return reply.strip()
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

SYSTEM = """You are Gin's CLI assistant on an Arch Linux machine. Home is /home/ginarks (expand ~ to that).

Tools - emit ONE block per reply, nothing else:
  [tool] read <path> [start_line] [end_line]
  [tool] ls <path>
  [tool] run <command>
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
- Maintain ~/.gintools/state.md: keep a short ## Plan (upcoming and completed items) and ## File Map (file paths, symbols, and line ranges) so older tool results can trim safely.
- Before editing a block whose line numbers may have shifted, re-read that specific slice first.

Rules:
- To modify an existing file, prefer [edit] (one exact match) or [append]. Use [write] only for new files or full rewrites.
- For [edit], [find] must match existing lines including indentation and appear exactly once.
- Only call tools needed for the current request. No extra work or unrequested file listings.
- Never repeat the same tool call for the same path and range.
- If a tool is denied or fails, try another approach or explain clearly.
- When done, answer plainly with no tool block."""

msgs = [{"role": "system", "content": build_system_prompt()}]
last_gear = 0

print(f"Gin agent ready. Model: {MODEL} ('q' quits, '/reset' clears chat history)")
print(f"Gears: {GEARS} | keep_alive: {KEEP_ALIVE}")

try:
    while True:
        user = input("\n>>> ").strip()
        if user == "q":
            break
        if not user:
            continue
        if user == "/reset":
            msgs = [{"role": "system", "content": build_system_prompt()}]
            last_gear = 0
            print("  [conversation history reset; memory.md and state.md kept]")
            continue

        msgs[0]["content"] = build_system_prompt()
        msgs.append({"role": "user", "content": user})

        step = 0
        errors = 0
        while step < 40 and errors <= 3:
            step += 1
            trim_history(msgs)
            gear = pick_gear(msgs)
            if gear != last_gear:
                print(f"\n  [gear {GEARS.index(gear)+1}/{len(GEARS)} -> {gear}]")
                last_gear = gear
            try:
                reply = stream_reply(MODEL, msgs, gear, keep_alive=KEEP_ALIVE)
            except Exception as e:
                errors += 1
                if errors >= 3:
                    print(f"  (model error: {e} - giving up after {errors} errors)")
                    break
                print(f"\n  (model error: {e} - retry {errors}/3)")
                continue

            out = dispatch(reply)
            msgs.append({"role": "assistant", "content": reply})
            if out is not None:
                preview = out if len(out) <= 400 else out[:400] + f"... [{len(out)} chars total]"
                print("  ->", preview)
                msgs.append({"role": "user", "content": f"tool result:\n{out}"})
                continue
            break
except (KeyboardInterrupt, EOFError):
    print("\nBye.")
