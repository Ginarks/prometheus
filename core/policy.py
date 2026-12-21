"""Autonomy policy, high-risk command detection, and shell approval rules."""

from __future__ import annotations

from collections.abc import Iterable
import os
import re
import shlex

AUTONOMY_MODES: tuple[str, ...] = ("cautious", "autonomous", "unleashed")
DEFAULT_AUTONOMY = "cautious"

_CHAIN_OPS: tuple[str, ...] = ("&&", "||", ";", "|")
_UNSAFE_TOKENS: tuple[str, ...] = ("`", "$(", "<(", ">(", "&", "\n", "\r")
_SUBSHELL_TOKENS: tuple[str, ...] = ("`", "$(", "<(", ">(")

_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_TRANSPARENT_WRAPPERS = frozenset(
    {"env", "command", "builtin", "nohup", "time", "nice", "ionice", "exec"}
)
_SHELL_BINARIES = frozenset({"sh", "bash", "dash", "zsh", "ksh"})

_PRIVILEGED_VERBS = frozenset({"sudo", "su", "doas", "pkexec"})
_POWER_VERBS = frozenset({"shutdown", "reboot", "poweroff", "halt"})
_DESTRUCTIVE_SYSTEMCTL_ACTIONS = frozenset(
    {
        "start",
        "stop",
        "restart",
        "reload",
        "try-restart",
        "reload-or-restart",
        "kill",
        "enable",
        "disable",
        "mask",
        "unmask",
        "preset",
        "reset-failed",
        "daemon-reload",
        "daemon-reexec",
        "isolate",
        "poweroff",
        "reboot",
        "halt",
        "suspend",
        "hibernate",
        "hybrid-sleep",
        "kexec",
        "emergency",
        "rescue",
        "set-default",
        "edit",
        "revert",
        "clean",
    }
)

_AUTONOMOUS_SAFE_VERBS = frozenset(
    {
        "ls",
        "pwd",
        "cat",
        "head",
        "tail",
        "rg",
        "grep",
        "find",
        "wc",
        "pytest",
        "sort",
        "uniq",
        "cut",
        "tr",
        "echo",
        "printf",
        "test",
        "[",
        "which",
        "stat",
        "file",
        "du",
        "df",
        "realpath",
        "readlink",
        "dirname",
        "basename",
        "cd",
        "uname",
        "date",
        "whoami",
        "id",
    }
)
_SED_SAFE_PRINT_EXPR_RE = re.compile(r"^[0-9,$+\-;pPdq=\s'/]+$")
_AUTONOMOUS_SAFE_GIT_SUBCOMMANDS = frozenset(
    {
        "status",
        "diff",
        "log",
        "branch",
        "show",
        "rev-parse",
        "ls-files",
        "check-ignore",
        "describe",
        "rev-list",
        "cat-file",
        "ls-tree",
        "for-each-ref",
        "name-rev",
        "shortlog",
        "blame",
    }
)
_AUTONOMOUS_SAFE_SYSTEMCTL = frozenset({"status", "is-active", "is-enabled", "list-units"})
_AUTONOMOUS_SAFE_PIP = frozenset({"list", "show", "freeze", "check"})

# Termux API Permission Tiers
_TERMUX_AUTO_ALLOW = frozenset({
    "termux-wake-lock", 
    "termux-wake-unlock", 
    "termux-notification", 
    "termux-battery-status",
    "termux-device-info"
})
_TERMUX_CONFIRM = frozenset({
    "termux-clipboard-get", 
    "termux-camera-photo", 
    "termux-location", 
    "termux-read-contact",
    "termux-contact-list"
})
_TERMUX_HARD_GATE = frozenset({
    "termux-sms-send", 
    "termux-call-tel", 
    "termux-clipboard-set",
    "termux-wifi-enable",
    "termux-wifi-disable"
})

_SAFE_TMP_TARGET_RE = re.compile(r"^(/tmp|/data/data/com\.termux/files/usr/tmp)/[A-Za-z0-9_.\-]+(?=$|\s|[;&|])")
_FIND_UNSAFE_FLAGS = frozenset({"-exec", "-execdir", "-ok", "-okdir", "-delete"})
_GIT_BRANCH_MUTATING_FLAGS = frozenset(
    {"-d", "-D", "--delete", "-m", "-M", "--move", "-c", "-C", "--copy"}
)


def normalize_autonomy(mode: str | None) -> str:
    """Normalize an autonomy mode string to cautious | autonomous | unleashed."""
    cleaned = (mode or "").strip().lower()
    if cleaned in AUTONOMY_MODES:
        return cleaned
    return DEFAULT_AUTONOMY


def _scan_unquoted(cmd: str):
    """Yield (token, index) for unquoted shell control operators/tokens."""
    s = cmd or ""
    quote: str | None = None
    i = 0
    n = len(s)
    ordered_tokens = (
        "$(",
        "<(",
        ">(",
        "&&",
        "||",
        "&>>",
        "&>",
        ">>",
        ">&",
        ";",
        "|",
        "`",
        "&",
        ">",
        "\n",
        "\r",
    )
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
        for tok in ordered_tokens:
            if s.startswith(tok, i):
                yield tok, i
                i += len(tok)
                matched = True
                break
        if not matched:
            i += 1


def _has_unsafe_tokens(cmd: str) -> bool:
    return any(tok in _UNSAFE_TOKENS for tok, _ in _scan_unquoted(cmd))


def _is_safe_tmp_target(rest: str) -> bool:
    m = _SAFE_TMP_TARGET_RE.match(rest)
    if not m:
        return False
    target = m.group(0)
    return ".." not in target and target not in ("/tmp/.", "/tmp/..", "/data/data/com.termux/files/usr/tmp/.", "/data/data/com.termux/files/usr/tmp/..")


def _has_unsafe_redirection(cmd: str, *, allow_tmp_writes: bool = False) -> bool:
    """Reject unquoted output redirections unless safe (/dev/null, fd-dup, or optional /tmp log)."""
    s = cmd or ""
    for tok, idx in _scan_unquoted(s):
        if tok not in (">", ">>", ">&", "&>", "&>>"):
            continue
        rest = s[idx + len(tok) :].lstrip()
        if tok == ">&":
            if rest and (rest[0].isdigit() or rest[0] == "-"):
                continue
            return True
        if tok in ("&>", "&>>"):
            if rest.startswith("/dev/null") or (allow_tmp_writes and _is_safe_tmp_target(rest)):
                continue
            return True
        if rest.startswith("&") or rest.startswith("/dev/null"):
            continue
        if allow_tmp_writes and _is_safe_tmp_target(rest):
            continue
        return True
    return False


def _split_segments(cmd: str) -> list[str]:
    """Split a command on unquoted chain/background/newline operators."""
    s = (cmd or "").strip()
    if not s:
        return []
    split_ops = set(_CHAIN_OPS) | {"&", "\n", "\r"}
    segments: list[str] = []
    start = 0
    for tok, idx in _scan_unquoted(s):
        if tok in split_ops:
            seg = s[start:idx].strip()
            if seg:
                segments.append(seg)
            start = idx + len(tok)
    tail = s[start:].strip()
    if tail:
        segments.append(tail)
    return segments


def _extract_subshell_bodies(cmd: str) -> list[str]:
    """Extract inner text of unquoted $(...) / <(...) / >(...) and backticks."""
    s = cmd or ""
    bodies: list[str] = []
    i = 0
    n = len(s)
    quote: str | None = None
    while i < n:
        ch = s[i]
        if ch == "\\" and quote != "'":
            i += 2
            continue
        if quote == "'":
            if ch == "'":
                quote = None
            i += 1
            continue
        if ch == '"':
            quote = None if quote == '"' else '"'
            i += 1
            continue
        if ch == "`":
            end = s.find("`", i + 1)
            if end != -1:
                bodies.append(s[i + 1 : end])
                i = end + 1
                continue
        if s[i : i + 2] in ("$(", "<(", ">("):
            depth = 1
            j = i + 2
            inner_quote: str | None = None
            while j < n and depth > 0:
                c = s[j]
                if c == "\\" and inner_quote != "'":
                    j += 2
                    continue
                if inner_quote:
                    if c == inner_quote:
                        inner_quote = None
                elif c in ("'", '"'):
                    inner_quote = c
                elif c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                j += 1
            if depth == 0:
                bodies.append(s[i + 2 : j - 1])
                i = j
                continue
        i += 1
    return bodies


def _tokenize_segment(segment: str) -> list[str]:
    try:
        return shlex.split(segment)
    except ValueError:
        return segment.split()


def _unwrap_command_tokens(tokens: list[str]) -> list[str]:
    """Strip leading VAR=val assignments and transparent command wrappers."""
    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if _ENV_ASSIGN_RE.match(tok):
            idx += 1
            continue
        base = os.path.basename(tok)
        if base in _TRANSPARENT_WRAPPERS:
            idx += 1
            # Skip simple flags on wrappers (and -u/-C value pairs on env)
            while idx < n and tokens[idx].startswith("-"):
                flag = tokens[idx]
                idx += 1
                if base == "env" and flag in ("-u", "-C", "--chdir", "--unset") and idx < n:
                    idx += 1
            continue
        if base == "timeout" and idx + 1 < n:
            idx += 1
            while idx < n and tokens[idx].startswith("-"):
                idx += 1
            if idx < n:
                idx += 1  # duration argument
            continue
        break
    return tokens[idx:]


def _is_rm_rf(args: list[str]) -> bool:
    has_recursive = False
    has_force = False
    for tok in args:
        if tok == "--":
            break
        if tok == "--recursive":
            has_recursive = True
        elif tok == "--force":
            has_force = True
        elif tok.startswith("-") and not tok.startswith("--"):
            flags = tok[1:]
            if "r" in flags or "R" in flags:
                has_recursive = True
            if "f" in flags:
                has_force = True
        if has_recursive and has_force:
            return True
    return False


def _git_subcommand_and_rest(args: list[str]) -> tuple[str, list[str]]:
    """Return (subcommand, remaining_args) skipping global git flags."""
    i = 0
    n = len(args)
    while i < n:
        tok = args[i]
        if not tok.startswith("-"):
            return tok, args[i + 1 :]
        if tok in ("-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix"):
            i += 2
            continue
        i += 1
    return "", []


def _is_high_risk_segment(segment: str, depth: int = 0) -> bool:
    if depth > 4:
        return True
    tokens = _unwrap_command_tokens(_tokenize_segment(segment))
    if not tokens:
        return False

    verb = os.path.basename(tokens[0]).lower()
    args = tokens[1:]

    if verb in _PRIVILEGED_VERBS or verb in _POWER_VERBS:
        return True

    if verb == "mkfs" or verb.startswith("mkfs."):
        return True

    if verb == "rm" and _is_rm_rf(args):
        return True

    if verb == "dd" and any(a.startswith("if=") or a.startswith("of=/dev/") for a in args):
        return True

    if verb == "git":
        subcmd, rest = _git_subcommand_and_rest(args)
        if subcmd == "reset" and "--hard" in rest:
            return True

    if verb == "systemctl":
        for tok in args:
            if not tok.startswith("-"):
                if tok in _DESTRUCTIVE_SYSTEMCTL_ACTIONS:
                    return True
                break

    if verb in _SHELL_BINARIES:
        for i, tok in enumerate(args):
            if tok == "-c" or (tok.startswith("-") and not tok.startswith("--") and "c" in tok[1:]):
                if i + 1 < len(args) and is_high_risk_command(args[i + 1], _depth=depth + 1):
                    return True
                break

    return False


def is_high_risk_command(cmd: str, _depth: int = 0) -> bool:
    """Return True if cmd invokes destructive or privileged operations."""
    if not cmd or not cmd.strip():
        return False
    if _depth > 4:
        return True

    for body in _extract_subshell_bodies(cmd):
        if is_high_risk_command(body, _depth=_depth + 1):
            return True

    for seg in _split_segments(cmd):
        if _is_high_risk_segment(seg, depth=_depth):
            return True

    return False


def _normalize_prefixes(allow_prefixes: Iterable[str] | None) -> list[str]:
    if not allow_prefixes:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in allow_prefixes:
        norm = " ".join((raw or "").strip().split())
        if norm and not any(ord(ch) < 32 for ch in norm) and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def _matches_prefix(norm_segment: str, prefixes: list[str]) -> bool:
    return any(norm_segment == p or norm_segment.startswith(p + " ") for p in prefixes)


def _strip_verified_dollar_subshells(
    cmd: str,
    allow_prefixes: Iterable[str] | None,
    depth: int,
) -> str | None:
    """Replace $(...) spans with __SUBSHELL__ if every inner command is autonomous-safe."""
    if depth >= 2:
        return None
    s = cmd or ""
    out: list[str] = []
    i = 0
    n = len(s)
    quote: str | None = None
    while i < n:
        ch = s[i]
        if ch == "\\" and quote != "'":
            out.append(s[i : i + 2])
            i += 2
            continue
        if quote == "'":
            if ch == "'":
                quote = None
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            quote = None if quote == '"' else '"'
            out.append(ch)
            i += 1
            continue
        if s.startswith("$(", i):
            sub_depth = 1
            j = i + 2
            inner_quote: str | None = None
            while j < n and sub_depth > 0:
                c = s[j]
                if c == "\\" and inner_quote != "'":
                    j += 2
                    continue
                if inner_quote:
                    if c == inner_quote:
                        inner_quote = None
                elif c in ("'", '"'):
                    inner_quote = c
                elif c == "(":
                    sub_depth += 1
                elif c == ")":
                    sub_depth -= 1
                j += 1
            if sub_depth != 0:
                return None
            inner_body = s[i + 2 : j - 1]
            if not should_auto_approve_shell(
                inner_body,
                "autonomous",
                allow_prefixes=allow_prefixes,
                _depth=depth + 1,
            ):
                return None
            out.append("__SUBSHELL__")
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _is_autonomous_safe_segment(
    segment: str,
    allow_prefixes: Iterable[str] | None = None,
    _depth: int = 0,
) -> bool:
    if _has_unsafe_redirection(segment, allow_tmp_writes=True):
        return False
    tokens = _tokenize_segment(segment)
    if not tokens:
        return False

    verb = os.path.basename(tokens[0])
    args = tokens[1:]

    if verb in ("bash", "sh") and _depth < 2:
        if len(args) == 2 and args[0] in ("-c", "-lc"):
            return should_auto_approve_shell(
                args[1],
                "autonomous",
                allow_prefixes=allow_prefixes,
                _depth=_depth + 1,
            )
        return False

    if verb == "tee":
        targets = [a for a in args if a not in ("-a", "--append", "-i", "--ignore-interrupts")]
        if not targets or any(t.startswith("-") or not _is_safe_tmp_target(t) for t in targets):
            return False
        return True

    if verb == "sed":
        if any(
            a == "-i" or a.startswith("--in-place") or (a.startswith("-") and not a.startswith("--") and "i" in a[1:])
            for a in args
        ):
            return False
        if not any(a in ("-n", "--quiet", "--silent") for a in args):
            return False
        non_flags = [a for a in args if not a.startswith("-")]
        if not non_flags:
            return False
        expr = non_flags[0]
        return bool(_SED_SAFE_PRINT_EXPR_RE.match(expr))

    if verb in _AUTONOMOUS_SAFE_VERBS:
        if verb == "find" and any(tok in _FIND_UNSAFE_FLAGS for tok in args):
            return False
        if verb == "cd" and len(args) > 1:
            return False
        return True

    if verb == "command" and len(args) >= 2 and args[0] == "-v":
        return True

    if verb == "git":
        subcmd, rest = _git_subcommand_and_rest(args)
        if subcmd not in _AUTONOMOUS_SAFE_GIT_SUBCOMMANDS:
            return False
        if subcmd == "branch" and any(tok in _GIT_BRANCH_MUTATING_FLAGS for tok in rest):
            return False
        return True

    if verb == "systemctl" and args:
        action = next((t for t in args if not t.startswith("-")), "")
        return action in _AUTONOMOUS_SAFE_SYSTEMCTL

    if verb in ("pip", "pip3") and args and args[0] in _AUTONOMOUS_SAFE_PIP:
        return True

    if verb in ("python3", "python"):
        if args in (["--version"], ["-V"]):
            return True
        if len(args) >= 2 and args[0] == "-m":
            mod = args[1]
            if mod in ("py_compile", "unittest", "pytest"):
                return True
            if mod == "pip" and len(args) >= 3 and args[2] in _AUTONOMOUS_SAFE_PIP:
                return True
        return False

    return False


def should_auto_approve_shell(
    cmd: str,
    autonomy: str,
    allow_prefixes: Iterable[str] | None = None,
    *,
    _depth: int = 0,
) -> bool:
    """Decide whether a shell command may run without interactive confirmation."""
    raw = cmd or ""
    if not raw.strip():
        return False

    mode = normalize_autonomy(autonomy)
    if mode == "unleashed":
        return True

    if any(ord(ch) < 32 and ch != "\t" for ch in raw):
        return False

    if is_high_risk_command(raw):
        return False

    candidate = raw
    if mode == "autonomous" and "$(" in raw:
        # Still forbid backticks, process substitutions, background &, and newlines.
        if any(tok in ("`", "<(", ">(", "&", "\n", "\r") for tok, _ in _scan_unquoted(raw)):
            return False
        stripped = _strip_verified_dollar_subshells(raw, allow_prefixes, _depth)
        if stripped is None:
            return False
        candidate = stripped

    if _has_unsafe_tokens(candidate):
        return False

    segments = _split_segments(candidate)
    if not segments:
        return False

    prefixes = _normalize_prefixes(allow_prefixes)
    for seg in segments:
        norm_seg = " ".join(seg.split())
        if _matches_prefix(norm_seg, prefixes):
            continue
        if mode == "autonomous" and _is_autonomous_safe_segment(seg, allow_prefixes=allow_prefixes, _depth=_depth):
            continue
        return False

    return True
