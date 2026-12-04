#!/usr/bin/env python3
# Tool handlers for the Gin agent.
# loop.py owns the chat loop; this file owns what the agent may DO + the y/N gate.
# Add a tool = one branch in dispatch() + one line in the SYSTEM prompt.
import os, subprocess, getpass

def _x(p): return os.path.expanduser(p.strip())

ALLOW = os.path.expanduser("~/.gintools/allow.txt")

def _allowed(cmd):
    try:
        with open(ALLOW) as f: 
            rules = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    except OSError:
        return False
    return any(cmd == r or cmd.startswith(r + " ") for r in rules)

def t_run_sudo(cmd, password):
    full = f"sudo -S {cmd}"
    r = subprocess.run(full, shell=True, capture_output=True, text=True, stdin=subprocess.PIPE, input=password + "\n")
    out = (r.stdout + r.stderr).strip()
    if r.returncode != 0:
        return f"sudo FAILED [exit {r.returncode}]: {out[:1500] or '(no output)'}"
    return out[:1500] or "(no output)"

def _run_gated(cmd):
    print(f"  $ {cmd}   (y/N, 's' = with sudo, 'a' = allways allow)? ", end="", flush=True)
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
        except OSError: pass
        return t_run(cmd)
    if ans.startswith("y"):
        return t_run(cmd)
    return "denied"

def t_read(p):
    p = _x(p)
    try:
        with open(p) as f: return f.read()
    except Exception as e: return f"error: {e}"

def t_ls(p):
    p = _x(p)
    r = subprocess.run(["ls","-la",p], capture_output=True, text=True)
    return (r.stdout or r.stderr)[:1500]

def t_run(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    out = (r.stdout + r.stderr).strip()
    tag = f"  [exit {r.returncode}]" if r.returncode else ""
    return (out or "(no output)") + tag

def t_write(path, body):
    path = _x(path)
    try:
        with open(path, "w") as f: f.write(body)
        return f"wrote {path} ({len(body)} chars)"
    except Exception as e: return f"error: {e}"

def t_append(path, body):
    path = _x(path)
    try:
        with open(path, "a") as f:
            f.write(("\n"+body) if body and not body.startswith("\n") else body)
        return f"appended {path} ({len(body)} chars)"
    except Exception as e: return f"error: {e}"

def t_edit(path, find, replace):
    path = _x(path)
    try:
        with open(path) as f: content = f.read()
    except Exception as e: return f"error: {e}"
    n = content.count(find)
    if n == 0:  return "error: [find] not found - must match EXACTLY (spaces included)"
    if n > 1:   return f"error: [find] matches {n} times - make it more specific"
    with open(path, "w") as f: f.write(content.replace(find, replace, 1))
    return f"edited {path} (1 exact match replaced)"

def dispatch(reply):
    lines = reply.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("[write] "):
            return t_write(l[8:].strip(),
                "\n".join(x for x in lines[i+1:] if x.strip() != "END"))
        if l.startswith("[append] "):
            return t_append(l[9:].strip(),
                "\n".join(x for x in lines[i+1:] if x.strip() != "END"))
        if l.startswith("[edit] "):
            path = l[7:].strip(); find = rep = ""; mode = None
            for x in lines[i+1:]:
                if x.strip() == "END": break
                if x.startswith("[find]"):
                    mode = "find"; rest = x[6:].strip()
                    if rest: find = rest
                    continue
                if x.startswith("[replace]"):
                    mode = "replace"; rest = x[9:].strip()
                    if rest: rep = rest
                    continue
                if mode == "find":    find = (find + "\n" + x) if find else x
                elif mode == "replace": rep = (rep + "\n" + x) if rep else x
            return t_edit(path, find, rep)
    for l in lines:
        if l.startswith("[tool] read "): return t_read(l[12:])
        if l.startswith("[tool] ls "):   return t_ls(l[10:])
        if l.startswith("[tool] run "):
            cmd = l[11:].strip()
            if _allowed(cmd):
                print(f"  $ {cmd}   (auto-allowed)")
                return t_run(cmd)
            return _run_gated(cmd)
    return None
