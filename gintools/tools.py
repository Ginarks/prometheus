#!/usr/bin/env python3
# Tool dispatcher + shell execution gate for the Gin agent.
# loop.py owns the chat loop; this file owns dispatch + shell y/N/s/a gating.

import getpass
import os
import subprocess

from .audio import t_speak
from .vision import t_see
from .inventory import t_inv
from .notes import t_note
from .files import t_append, t_edit, t_grep, t_ls, t_read, t_write
from .memory import t_recall, t_remember
from .web import reset_web_budget, t_fetch, t_lookup, t_match_book, t_web

ALLOW = os.path.expanduser("~/.gintools/data/allow.txt")


_CHAIN_TOKENS = ("&&", "||", ";", "|", "`", "$(")


def _has_chain_tokens(cmd):
    return any(tok in (cmd or "") for tok in _CHAIN_TOKENS)


def _allowed(cmd):
    c = (cmd or "").strip()
    if not c or _has_chain_tokens(c):
        return False
    try:
        with open(ALLOW) as f:
            rules = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    except OSError:
        return False
    return any(c == r or c.startswith(r + " ") for r in rules)


def t_run_sudo(cmd, password):
    full = f"sudo -S {cmd}"
    r = subprocess.run(
        full,
        shell=True,
        capture_output=True,
        text=True,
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
    except KeyboardInterrupt:
        print("\n  (interrupted at gate - denied)")
        return "denied"
    if ans == "s":
        try:
            pw = getpass.getpass("  sudo password: ")
        except (EOFError, KeyboardInterrupt):
            print("\n  (sudo password interrupted - denied)")
            return "denied"
        if not pw:
            print("  (empty sudo password - denied)")
            return "denied"
        return t_run_sudo(cmd, pw)
    if ans == "a":
        if _has_chain_tokens(cmd):
            print("  (chain/subshell command not saved to allow.txt; running once)")
        else:
            try:
                with open(ALLOW, "a") as f:
                    f.write(cmd + "\n")
            except OSError:
                pass
        return t_run(cmd)
    if ans.startswith("y"):
        return t_run(cmd)
    return "denied"


def t_run(cmd):
    try:
        r = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=60,
        )
        out = (r.stdout + r.stderr).strip()
        if r.returncode != 0:
            return f"exit {r.returncode}: {out[:1500] or '(no output)'}"
        return out[:1500] or "(no output)"
    except Exception as e:
        return f"error: {e}"


def _collect_until_end(lines, start_idx):
    collected = []
    for line in lines[start_idx:]:
        if line.strip() == "END":
            break
        collected.append(line)
    return "\n".join(collected)


_BLOCK_OPENERS = ("[tool]", "[write]", "[append]", "[edit]", "[find]", "[replace]")


def _normalize_lines(lines):
    """Join a bare block opener with the next line: '[tool]
run x' -> '[tool] run x'."""
    out = []
    i = 0
    while i < len(lines):
        if lines[i].strip() in _BLOCK_OPENERS and i + 1 < len(lines):
            out.append(lines[i].rstrip() + " " + lines[i + 1].strip())
            i += 2
        else:
            out.append(lines[i])
            i += 1
    return out


def _end_index(lines, start):
    for j in range(start, len(lines)):
        if lines[j].strip() == "END":
            return j
    return len(lines)


def _run_tool_line(l):
    if l.startswith("[tool] remember "):
        return t_remember(l[16:].strip())
    if l.startswith("[tool] recall "):
        return t_recall(l[14:].strip())
    if l.startswith("[tool] read "):
        return t_read(l[12:])
    if l.startswith("[tool] grep "):
        return t_grep(l[12:].strip())
    if l.startswith("[tool] ls "):
        return t_ls(l[10:].strip())
    if l.startswith("[tool] lookup "):
        return t_lookup(l[14:].strip())
    if l.startswith("[tool] web "):
        return t_web(l[11:].strip())
    if l.startswith("[tool] match "):
        return t_match_book(l[13:].strip())
    if l.startswith("[tool] fetch "):
        return t_fetch(l[13:].strip())
    if l.startswith("[tool] speak "):
        return t_speak(l[13:].strip())
    if l.startswith("[tool] see "):
        return t_see(l[11:].strip())
    if l.startswith("[tool] inv "):
        return t_inv(l[11:].strip())
    if l.startswith("[tool] note "):
        return t_note(l[12:].strip())
    if l.startswith("[tool] run "):
        cmd = l[11:].strip()
        if _allowed(cmd):
            print(f"  $ {cmd}   (auto-allowed)")
            return t_run(cmd)
        return _run_gated(cmd)
    return None


def dispatch(reply):
    """Execute every tool block in reply, in order. Returns joined output or None."""
    lines = _normalize_lines(reply.splitlines())
    results = []
    i = 0
    while i < len(lines):
        l = lines[i]
        if l.startswith("[write] "):
            end = _end_index(lines, i + 1)
            results.append(t_write(l[8:].strip(), _collect_until_end(lines, i + 1)))
            i = end + 1
        elif l.startswith("[append] "):
            end = _end_index(lines, i + 1)
            results.append(t_append(l[9:].strip(), _collect_until_end(lines, i + 1)))
            i = end + 1
        elif l.startswith("[edit] "):
            path = l[7:].strip()
            find = rep = ""
            mode = None
            end = _end_index(lines, i + 1)
            for x in lines[i + 1 : end]:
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
                        rep = rep if rep else rest
                    continue
                if mode == "find":
                    find = (find + "\n" + x) if find else x
                elif mode == "replace":
                    rep = (rep + "\n" + x) if rep else x
            results.append(t_edit(path, find, rep))
            i = end + 1
        else:
            r = _run_tool_line(l)
            if r is not None:
                results.append(r)
            i += 1
    return "\n---\n".join(results) if results else None
