#!/usr/bin/env python3
# Tool handlers for the Gin agent.
# loop.py owns the chat loop; this file owns what the agent may DO + the y/N gate.
# Add a tool = one branch in dispatch() + one line in the SYSTEM prompt.

import getpass
import os
import subprocess

ALLOW = os.path.expanduser("~/.gintools/allow.txt")


def _x(p):
    return os.path.expanduser(p.strip())


def _allowed(cmd):
    try:
        with open(ALLOW) as f:
            rules = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    except OSError:
        return False
    return any(cmd == r or cmd.startswith(r + " ") for r in rules)


def t_run_sudo(cmd, password):
    full = f"sudo -S {cmd}"
    r = subprocess.run(
        full,
        shell=True,
        capture_output=True,
        text=True,
        stdin=subprocess.PIPE,
        input=password + "\n",
    )
    out = (r.stdout + r.stderr).strip()
    if r.returncode != 0:
        return f"sudo FAILED [exit {r.returncode}]: {out[:1500] or '(no output)'}"
    return out[:1500] or "(no output)"


def _run_gated(cmd):
    print(f"  $ {cmd}   (y/N, 's' = with sudo, 'a' = always allow)? ", end="", flush=True)
    try:
        ans = input().strip().lower()
    except EOFError:
        print("  (stdin EOF - no input available; denied. If this is unexpected, check the terminal is attached.)")
        return "denied"
    if ans == "s":
        pw = getpass.getpass("  sudo password: ")
        return t_run_sudo(cmd, pw)
    if ans == "a":
        try:
            with open(ALLOW, "a") as f:
                f.write(cmd + "\n")
        except OSError:
            pass
        return t_run(cmd)
    if ans.startswith("y"):
        return t_run(cmd)
    return "denied"


def t_read(arg, default_limit=150, max_lines_per_call=300):
    parts = arg.strip().split()
    if not parts:
        return "error: missing path"
    p = _x(parts[0])
    start = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 1
    end = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else None

    try:
        with open(p) as f:
            lines = f.readlines()
    except Exception as e:
        return f"error: {e}"

    total = len(lines)
    if total == 0:
        return "(empty file)"

    start = max(1, min(start, total))
    if end is None:
        end = min(total, start + default_limit - 1)
    else:
        end = max(start, min(total, end))

    if end - start + 1 > max_lines_per_call:
        end = start + max_lines_per_call - 1

    sliced = lines[start - 1 : end]
    numbered = "".join(f"{i}: {line}" for i, line in enumerate(sliced, start=start))
    if numbered and not numbered.endswith("\n"):
        numbered += "\n"
    footer = f"--- [lines {start}-{end} of {total}] ---"
    return numbered + footer


def t_ls(p):
    p = _x(p)
    r = subprocess.run(["ls", "-la", p], capture_output=True, text=True)
    return (r.stdout or r.stderr)[:1500]


def t_run(cmd, timeout=120):
    print(f"  [running: {cmd}]", flush=True)
    try:
        r = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"error: command timed out after {timeout}s"
    out = (r.stdout + r.stderr).strip()
    tag = f"  [exit {r.returncode}]" if r.returncode else ""
    return (out or "(no output)") + tag


def _collect_until_end(lines, start_idx):
    collected = []
    for x in lines[start_idx:]:
        if x.strip() == "END":
            break
        collected.append(x)
    return "\n".join(collected)


def t_write(path, body):
    path = _x(path)
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w") as f:
            f.write(body)
        return f"wrote {path} ({len(body)} chars)"
    except Exception as e:
        return f"error: {e}"


def t_append(path, body):
    path = _x(path)
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "a") as f:
            f.write(("\n" + body) if body and not body.startswith("\n") else body)
        return f"appended {path} ({len(body)} chars)"
    except Exception as e:
        return f"error: {e}"


def t_edit(path, find, replace):
    path = _x(path)
    try:
        with open(path) as f:
            content = f.read()
    except Exception as e:
        return f"error: {e}"
    n = content.count(find)
    if n == 0:
        return "error: [find] not found - must match EXACTLY (spaces included)"
    if n > 1:
        return f"error: [find] matches {n} times - make it more specific"
    with open(path, "w") as f:
        f.write(content.replace(find, replace, 1))
    return f"edited {path} (1 exact match replaced)"


def dispatch(reply):
    lines = reply.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("[write] "):
            return t_write(l[8:].strip(), _collect_until_end(lines, i + 1))
        if l.startswith("[append] "):
            return t_append(l[9:].strip(), _collect_until_end(lines, i + 1))
        if l.startswith("[edit] "):
            path = l[7:].strip()
            find = rep = ""
            mode = None
            for x in lines[i + 1 :]:
                if x.strip() == "END":
                    break
                if x.startswith("[find]"):
                    mode = "find"
                    rest = x[6:][1:] if x[6:].startswith(" ") else x[6:]
                    if rest:
                        find = rest
                    continue
                if x.startswith("[replace]"):
                    mode = "replace"
                    rest = x[9:][1:] if x[9:].startswith(" ") else x[9:]
                    if rest:
                        rep = rest
                    continue
                if mode == "find":
                    find = (find + "\n" + x) if find else x
                elif mode == "replace":
                    rep = (rep + "\n" + x) if rep else x
            return t_edit(path, find, rep)

    for l in lines:
        if l.startswith("[tool] read "):
            return t_read(l[12:])
        if l.startswith("[tool] ls "):
            return t_ls(l[10:].strip())
        if l.startswith("[tool] run "):
            cmd = l[11:].strip()
            if _allowed(cmd):
                print(f"  $ {cmd}   (auto-allowed)")
                return t_run(cmd)
            return _run_gated(cmd)
    return None
