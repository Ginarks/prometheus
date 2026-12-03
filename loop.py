#!/usr/bin/env python3
import sys, os
try:
    import ollama
except ImportError:
    sys.exit("pip install ollama")
from tools import dispatch

MEM = os.path.expanduser("~/.gintools/memory.md")

GEARS = [4096, 8192, 16384, 24576, 32768]

def pick_model():
    names = []
    for m in ollama.list().models:
        n = getattr(m, 'name', None) or getattr(m, 'model', None)
        if n: names.append(n)
    for n in names:
        if "qwen" in n.lower() or "huihui" in n.lower(): return n
    return names[0] if names else None

def count_tokens(msgs):
    total = sum(len(m["content"]) for m in msgs)
    return total // 4

def pick_gear(msgs):
    needed = count_tokens(msgs) + 2000
    for g in GEARS:
        if needed <= g:
            return g
    return GEARS[-1]

MODEL = pick_model()
if not MODEL:
    sys.exit("No models in Ollama. Pull one first: ollama pull <model>")

SYSTEM = """You are Gin's agent on an Arch box. Home is /home/ginarks (expand ~ to that).
Tools - emit ONE block per reply, nothing else:
  [tool] read <path>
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
Rules:
- To modify an existing file, PREFER [edit] (one exact match) or [append]. Use [write] only for new files or total rewrites.
- For [edit], [find] must copy the existing lines EXACTLY (spaces included) and appear exactly once. If unsure of the exact text, [read] the file first.
- Only call tools to complete THIS request. No extra work, no bonus ls.
- The instant you can answer, your reply must contain NO tool block.
- Never repeat the same tool call for the same path.
- If a tool is denied or errors, try a different approach or just ask.
When done, answer plainly with no tool block."""

mem = open(MEM).read() if os.path.exists(MEM) else "no memory yet"
msgs = [{"role":"system","content":SYSTEM + "\n\n# memory\n" + mem}]
last_gear = 0

print(f"Gin agent ready. Model: {MODEL}  ('q' quits)")
print(f"Gears: {GEARS}")
while True:
    user = input("\n> ").strip()
    if user == "q": break
    if not user:
        continue
    msgs.append({"role":"user","content":user})
    for step in range(8):
        gear = pick_gear(msgs)
        if gear != last_gear:
            print(f"\n  [gear {GEARS.index(gear)+1}/5 -> {gear}]")
            last_gear = gear
        try:
            reply = ""
            for part in ollama.chat(model=MODEL, messages=msgs, stream=True, options={"num_ctx":gear}):
                d = part.message.content
                if d: print(d, end="", flush=True); reply += d
            print(); reply = reply.strip()
        except Exception as e:
            print(f"\n  (model error: {e} - stopping this turn)")
            break
        out = dispatch(reply)
        msgs.append({"role":"assistant","content":reply})
        if out is not None:
            print("  ->", out[:300])
            msgs.append({"role":"user","content":f"tool result:\n{out}"})
            continue
        break
