#!/usr/bin/env python3
# Tool dispatcher + shell execution gate for the Gin agent.
# loop.py owns the chat loop; this file owns dispatch + shell y/N/s/a gating.

import getpass
import os
import re
import subprocess
import sys

from .audio import t_speak
from .vision import t_see
from .inventory import t_inv
from .notes import t_note
from .files import t_append, t_edit, t_grep, t_ls, t_read, t_write
from .memory import t_forget, t_recall, t_remember
from .web import reset_web_budget, t_fetch, t_img, t_lookup, t_match_book, t_web

ALLOW = os.path.expanduser("~/.gintools/data/allow.txt")

_CHAIN_OPS = ("&&", "||", ";", "|")
_UNSAFE_SHELL_TOKENS = ("`", "$(", "<(", ">(", "&", "\n", "\r")
_SUBSHELL_TOKENS = ("`", "$(", "<(", ">(")
_TOOL_LINE_VERB_RE = re.compile(r"^\[tool\]\s+([A-Za-z0-9_-]+)")

_TTY_STREAM = None
_TTY_OPEN_ATTEMPTED = False

def _scan_unquoted(cmd):
    s = cmd or ""
    quote = None
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\" and quote != "'":
            i += 2
            continue
        if quote:
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        matched = False
        for tok in ("$(", "<(", ">(", "&&", "||", ";", "|", "`", "&", "\n", "\r"):
            if s.startswith(tok, i):
                yield tok, i
                i += len(tok)
                matched = True
                break
        if not matched:
            i += 1


def _has_chain_tokens(cmd):
    return any(
        tok in _CHAIN_OPS or tok in _UNSAFE_SHELL_TOKENS
        for tok, _ in _scan_unquoted(cmd)
    )


def _has_subshell_tokens(cmd):
    return any(tok in _SUBSHELL_TOKENS for tok, _ in _scan_unquoted(cmd))


def _split_chain_segments(cmd):
    s = (cmd or "").strip()
    if not s:
        return []
    segments = []
    start = 0
    for tok, idx in _scan_unquoted(s):
        if tok in _CHAIN_OPS:
            seg = s[start:idx].strip()
            if seg:
                segments.append(seg)
            start = idx + len(tok)
    tail = s[start:].strip()
    if tail:
        segments.append(tail)
    return segments


def _normalize_rule(cmd):
    cleaned = " ".join((cmd or "").strip().split())
    if not cleaned or any(ord(ch) < 32 for ch in cleaned):
        return ""
    return cleaned


def _load_allow_rules():
    try:
        with open(ALLOW, encoding="utf-8") as f:
            rules = []
            seen = set()
            for line in f:
                s = line.strip()
                if s and not s.startswith("#"):
                    norm = _normalize_rule(s)
                    if norm and norm not in seen:
                        seen.add(norm)
                        rules.append(norm)
            return rules
    except OSError:
        return []

def _single_cmd_allowed(cmd, rules):
    c = (cmd or "").strip()
    if not c or _has_subshell_tokens(c):
        return False
    return any(c == r or c.startswith(r + " ") for r in rules)


def _allowed(cmd):
    c = (cmd or "").strip()
    if not c or _has_subshell_tokens(c):
        return False
    rules = _load_allow_rules()
    if not rules:
        return False
    segments = _split_chain_segments(c)
    if not segments:
        return False
    return all(_single_cmd_allowed(seg, rules) for seg in segments)


def _get_gate_streams():
    global _TTY_STREAM, _TTY_OPEN_ATTEMPTED
    if sys.stdin is not None and not sys.stdin.closed and sys.stdin.isatty():
        out = sys.stdout if (sys.stdout is not None and not sys.stdout.closed) else None
        return sys.stdin, out
    if not _TTY_OPEN_ATTEMPTED:
        _TTY_OPEN_ATTEMPTED = True
        try:
            _TTY_STREAM = open("/dev/tty", "r+", encoding="utf-8", errors="replace")
        except OSError:
            _TTY_STREAM = None
    if _TTY_STREAM is not None and not _TTY_STREAM.closed:
        return _TTY_STREAM, _TTY_STREAM
    return None, None


def close_gate_io():
    global _TTY_STREAM, _TTY_OPEN_ATTEMPTED
    if _TTY_STREAM is not None:
        try:
            _TTY_STREAM.close()
        except OSError:
            pass
        _TTY_STREAM = None
    _TTY_OPEN_ATTEMPTED = False


def _read_gate_line(prompt):
    in_s, out_s = _get_gate_streams()
    if in_s is None:
        raise EOFError("no interactive TTY or stdin available")
    if out_s is not None:
        out_s.write(prompt)
        out_s.flush()
    else:
        print(prompt, end="", flush=True)
    line = in_s.readline()
    if line == "":
        raise EOFError("EOF on gate input")
    return line.rstrip("\r\n")

def t_run_sudo(cmd, password):
    full = f"sudo -S {cmd}"
    try:
        r = subprocess.run(
            full,
            shell=True,
            capture_output=True,
            text=True,
            input=password + "\n",
            timeout=60,
        )
    except Exception as e:
        return f"sudo FAILED: {e}"
    out = (r.stdout + r.stderr).strip()
    if r.returncode != 0:
        return f"sudo FAILED [exit {r.returncode}]: {out[:1500] or '(no output)'}"
    return out[:1500] or "(no output)"


def _run_gated(cmd):
    prompt = f"  $ {cmd}   (Y/n, 's' = with sudo, 'a' = always allow)? "
    try:
        ans = _read_gate_line(prompt).strip().lower()
    except EOFError:
        print("  (no interactive TTY/stdin available - denied)")
        return "denied"
    except KeyboardInterrupt:
        print("\n  (interrupted at gate - denied)")
        return "denied"

    if ans == "s":
        in_s, out_s = _get_gate_streams()
        try:
            if in_s is sys.stdin and sys.stdin.isatty():
                pw = getpass.getpass("  sudo password: ")
            else:
                if out_s is not None:
                    out_s.write("  sudo password: ")
                    out_s.flush()
                pw = in_s.readline().rstrip("\r\n") if in_s is not None else ""
        except (EOFError, KeyboardInterrupt):
            print("\n  (sudo password interrupted - denied)")
            return "denied"
        if not pw:
            print("  (empty sudo password - denied)")
            return "denied"
        return t_run_sudo(cmd, pw)
    if ans == "a":
        norm_cmd = _normalize_rule(cmd)
        if not norm_cmd or _has_chain_tokens(norm_cmd) or _has_subshell_tokens(norm_cmd):
            print("  (chained/subshell or invalid command not saved to allow.txt; running once)")
        else:
            try:
                os.makedirs(os.path.dirname(ALLOW), exist_ok=True)
                existing = set(_load_allow_rules())
                if norm_cmd not in existing:
                    with open(ALLOW, "a", encoding="utf-8") as f:
                        f.write(norm_cmd + "\n")
            except OSError:
                pass
        return t_run(cmd)
    if ans in ("", "y", "yes"):
        return t_run(cmd)

    print("  (declined)")
    return "denied"

def _is_multiline_or_heredoc(cmd: str) -> bool:
    s = cmd or ""
    return "\n" in s or "\r" in s or bool(re.search(r"<<-?\s*['\"]?[A-Za-z_][A-Za-z0-9_]*['\"]?", s))


def _run_multiline_script(cmd: str, timeout: int = 60) -> str:
    import tempfile

    script_path = ""
    try:
        normalized = cmd.replace("\r\n", "\n").replace("\r", "\n")
        if not normalized.endswith("\n"):
            normalized += "\n"
        with tempfile.NamedTemporaryFile(
            mode="w",
            prefix="gin_run_",
            suffix=".sh",
            dir="/tmp",
            encoding="utf-8",
            delete=False,
        ) as tf:
            tf.write(normalized)
            script_path = tf.name

        chk = subprocess.run(
            ["bash", "-n", script_path],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=15,
        )
        if chk.returncode != 0:
            err = ((chk.stdout or "") + (chk.stderr or "")).strip() or "syntax check failed"
            return f"error: bash syntax check failed: {err[:1500]}"

        r = subprocess.run(
            ["bash", script_path],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
        )
        out = ((r.stdout or "") + (r.stderr or "")).strip()
        if r.returncode != 0:
            return f"exit {r.returncode}: {out[:1500] or '(no output)'}"
        return out[:1500] or "(no output)"
    except Exception as e:
        return f"error: {e}"
    finally:
        if script_path and os.path.exists(script_path):
            try:
                os.remove(script_path)
            except OSError:
                pass


def t_run(cmd):
    if _is_multiline_or_heredoc(cmd):
        return _run_multiline_script(cmd)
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
    """Join a bare block opener with the next line outside raw block bodies."""
    out = []
    i = 0
    in_raw_block = False
    while i < len(lines):
        stripped = lines[i].strip()
        if in_raw_block:
            out.append(lines[i])
            if stripped == "END":
                in_raw_block = False
            i += 1
            continue
        if stripped in _BLOCK_OPENERS and i + 1 < len(lines):
            joined = lines[i].rstrip() + " " + lines[i + 1].strip()
            out.append(joined)
            if joined.startswith(("[write] ", "[append] ", "[edit] ")):
                in_raw_block = True
            i += 2
        else:
            out.append(lines[i])
            if stripped.startswith(("[write] ", "[append] ", "[edit] ")):
                in_raw_block = True
            i += 1
    return out

def _end_index(lines, start):
    for j in range(start, len(lines)):
        if lines[j].strip() == "END":
            return j
    return len(lines)


PLAN_EXECUTING = False
PLAN_HANDLER = None

def set_plan_executing(active: bool) -> None:
    global PLAN_EXECUTING
    PLAN_EXECUTING = bool(active)

def set_plan_handler(fn) -> None:
    global PLAN_HANDLER
    PLAN_HANDLER = fn

def _t_plan(goal: str) -> str:
    goal = (goal or "").strip()
    if PLAN_EXECUTING:
        return "error: [tool] plan is disabled while executing a plan"
    if not goal:
        return "error: [tool] plan requires a goal"
    if PLAN_HANDLER is None:
        return "error: planner handler is not registered"
    return PLAN_HANDLER(goal)

def _clean_single_tool_arg(arg: str) -> str:
    s = (arg or "").strip()
    s = re.split(r"\s*\[tool\b|\s*<(?:/?tool_call|/?function|/?parameter|/?invoke)", s, maxsplit=1, flags=re.IGNORECASE)[0]
    s = re.sub(r"\s+\bEND\b\s*$", "", s)
    return s.strip()


def t_caveman(arg):
    raw = " ".join((arg or "").strip().split())
    if not raw:
        return "error: usage: caveman <text>"
    tokens = raw.split()
    drop = {"a", "an", "the", "is", "are", "was", "were", "to", "of", "in", "on", "for", "with", "that", "this", "just", "please"}
    kept = []
    for tok in tokens:
        low = tok.lower().strip(".,:;!?")
        if low in drop and not tok.startswith(("/", "~", "-", ".")):
            continue
        kept.append(tok)
    out = " ".join(kept) if kept else raw
    return out[:1500]


def _run_tool_line(l):
    l = re.sub(r"\s+\bEND\b\s*$", "", l or "")
    if l.startswith("[tool] remember "):
        return t_remember(l[16:].strip())
    if l.startswith("[tool] recall "):
        return t_recall(l[14:].strip())
    if l.startswith("[tool] forget "):
        return t_forget(l[14:].strip())
    if l.startswith("[tool] read "):
        return t_read(_clean_single_tool_arg(l[12:]))
    if l.startswith("[tool] grep "):
        return t_grep(_clean_single_tool_arg(l[12:]))
    if l.startswith("[tool] ls "):
        return t_ls(_clean_single_tool_arg(l[10:]))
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
    if l.startswith("[tool] img "):
        return t_img(l[11:].strip())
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
    if l.startswith("[tool] caveman "):
        return t_caveman(l[15:].strip())
    if l.startswith("[tool] plan "):
        return _t_plan(l[13:].strip())
    if l.startswith("[tool] pdf-fetch "):
        return t_fetch(l[17:].strip())
    if l.startswith("[tool] read-aloud "):
        return t_speak(l[18:].strip())
    return None

def dispatch(reply):
    """Execute every tool block in reply, in order. Returns joined output or None."""
    from gintools.memory import track_tool_outcome
    lines = _normalize_lines(reply.splitlines())
    results = []
    recorded = []
    i = 0
    while i < len(lines):
        l = lines[i]
        end = _end_index(lines, i + 1)
        if l.startswith("[write]"):
            res = t_write(l[7:].strip(), _collect_until_end(lines, i + 1))
            results.append(res)
            recorded.append(("write", res))
            i = end + 1
        elif l.startswith("[append]"):
            res = t_append(l[8:].strip(), _collect_until_end(lines, i + 1))
            results.append(res)
            recorded.append(("append", res))
            i = end + 1
        elif l.startswith("[edit]"):
            path = l[6:].strip()
            find = rep = ""
            mode = None
            end = _end_index(lines, i + 1)
            for x in lines[i + 1:end]:
                if x.startswith("[find]"):
                    mode = "find"
                    rest = x[6:]
                    if rest.startswith(" "):
                        rest = rest[1:]
                    if rest:
                        find = rest
                    continue
                if x.startswith("[replace]"):
                    mode = "replace"
                    rest = x[9:]
                    if rest.startswith(" "):
                        rest = rest[1:]
                    if rest:
                        rep = rest
                    continue
                if mode == "find":
                    find = (find + "\n" + x) if find else x
                elif mode == "replace":
                    rep = (rep + "\n" + x) if rep else x
            res = t_edit(path, find, rep)
            results.append(res)
            recorded.append(("edit", res))
            i = end + 1
        else:
            m_verb = _TOOL_LINE_VERB_RE.match(l.strip())
            r = _run_tool_line(l)
            if r is not None:
                t_name = m_verb.group(1).lower() if m_verb else "tool"
                results.append(r)
                recorded.append((t_name, r))
            i += 1
    for t_name, r in recorded:
        first_line = r.split("\n", 1)[0]
        if "error:" in first_line or "exit" in first_line:
            outcome = first_line[:60]
        else:
            outcome = "ok"
        track_tool_outcome(t_name, outcome, r[:100])
    return "\n---\n".join(results) if results else None

