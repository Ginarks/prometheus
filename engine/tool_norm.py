"""Tool-call syntax normalization and control-character sanitization."""

from __future__ import annotations

import json
import re
import shlex
from typing import Any

_TOOL_VERBS = (
    "run",
    "cd",
    "workdir",
    "read",
    "ls",
    "grep",
    "lookup",
    "web",
    "img",
    "match",
    "fetch",
    "speak",
    "see",
    "inv",
    "note",
    "remember",
    "recall",
    "forget",
    "caveman",
    "plan",
    "pdf-fetch",
    "read-aloud",
)

_FUNC_ALIASES = {
    "exec": "run",
    "shell": "run",
    "bash": "run",
    "sh": "run",
    "command": "run",
    "read_file": "read",
    "cat": "read",
    "write_file": "write",
    "edit_file": "edit",
    "append_file": "append",
    "list_dir": "ls",
    "list": "ls",
    "dir": "ls",
    "search": "grep",
    "ripgrep": "grep",
    "rg": "grep",
    "chdir": "cd",
    "workdir": "cd",
    "web_search": "web",
    "websearch": "web",
    "internet_search": "web",
    "fetch_url": "fetch",
    "open_url": "fetch",
    "get_url": "fetch",
    "download": "fetch",
}

_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])|[\x00-\x08\x0b-\x1f\x7f]")
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>.*?(?:</tool_call>|(?=<tool_call>)|$)", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|(?=<tool_call>)|$)", re.DOTALL | re.IGNORECASE)
_BARE_FUNC_BLOCK_RE = re.compile(r"<function=[^>]+>.*?(?:</function>|</tool_call>|(?=<function=)|$)", re.DOTALL | re.IGNORECASE)
_FUNC_RE = re.compile(r"<function=([^>\s/]+)>", re.IGNORECASE)
_PARAM_RE = re.compile(
    r"<parameter=([^>\s/]+)>\s*(.*?)\s*(?:</parameter>|</invoke>|(?=<parameter=)|(?=</function>)|$)",
    re.DOTALL | re.IGNORECASE,
)
_XML_JUNK_TAG_RE = re.compile(r"</?(?:tool|tool_call|function|parameter|invoke)[^>]*>", re.IGNORECASE)
_SHORTHAND_TOOL_RE = re.compile(
    r"^([ \t]*)\[(run|read|ls|grep|cd|workdir|web|fetch|lookup|pdf-fetch|note|remember|recall|forget|inv|see|speak|match|img)\][ \t]+(.+)$",
    re.MULTILINE | re.IGNORECASE,
)
_INLINE_BACKTICK_DIRECTIVE_RE = re.compile(
    r"`(\[(?:tool|write|append|edit|find|replace)\b[^`\n]*\])`",
    re.IGNORECASE,
)
_INLINE_BACKTICK_TOOL_LINE_RE = re.compile(
    r"`(\[(?:tool|write|append|edit)\]\s+[^`\n]+)`",
    re.IGNORECASE,
)
_VERB_TRAILING_TICK_RE = re.compile(
    r"^([ \t]*\[tool\]\s+[a-z][a-z0-9-]*)`+(?=\s|$)",
    re.MULTILINE | re.IGNORECASE,
)
_TOP_LEVEL_DIRECTIVE_RE = re.compile(r"^(?:\[(?:tool|write|append|edit)\](?:\s+|$)|\[run\]$)")
_BLOCK_OPENERS = ("[tool]", "[write]", "[append]", "[edit]", "[find]", "[replace]")
_EDIT_HEADER_RE = re.compile(r"^\[(?:write|edit|append)\]\s+([^\n]+)", re.IGNORECASE | re.MULTILINE)
_EDIT_RESULT_RE = re.compile(r"^(?:wrote|edited|appended)\s+([^\s(]+)", re.IGNORECASE | re.MULTILINE)


def strip_control_chars(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text or "")


def _format_parsed_call(fn_name: str, params: dict[str, Any]) -> str:
    verb = _FUNC_ALIASES.get(fn_name.strip().lower(), fn_name.strip().lower())
    norm_params = {str(k).strip().lower(): v for k, v in params.items()}

    def _p(*keys: str) -> str | None:
        for k in keys:
            if k in norm_params and norm_params[k] is not None:
                return str(norm_params[k])
        return None

    if verb == "write":
        path = (_p("path", "file_path", "file", "target") or "").strip()
        content = _p("content", "text", "body", "code")
        if path and content is not None:
            return f"\n[write] {path}\n{content}\nEND\n"
        return ""

    if verb == "append":
        path = (_p("path", "file_path", "file", "target") or "").strip()
        content = _p("content", "text", "body")
        if path and content is not None:
            return f"\n[append] {path}\n{content}\nEND\n"
        return ""

    if verb == "edit":
        path = (_p("path", "file_path", "file", "target") or "").strip()
        find = _p("find", "old", "old_text", "old_string", "search")
        replace = _p("replace", "new", "new_text", "new_string", "replacement")
        if path and find is not None and replace is not None:
            return f"\n[edit] {path}\n[find]\n{find}\n[replace]\n{replace}\nEND\n"
        return ""

    if verb == "grep":
        pat = (_p("pattern", "query", "regex", "term", "terms", "arg") or "").strip()
        path = (_p("path", "file_path", "dir", "directory", "target") or "").strip()
        if pat:
            pat_tok = shlex.quote(pat) if any(ch.isspace() for ch in pat) else pat
            return f"\n[tool] grep {pat_tok} {path}".strip()
        return ""

    if verb == "read":
        path = (_p("path", "file_path", "file", "target", "arg") or "").strip()
        start = (_p("start", "start_line", "offset") or "").strip()
        end = (_p("end", "end_line", "limit") or "").strip()
        if path:
            parts = [path]
            if start.isdigit():
                parts.append(start)
                if end.isdigit():
                    parts.append(end)
            return f"\n[tool] read {' '.join(parts)}"
        return ""

    if verb == "ls":
        path = (_p("path", "dir", "directory", "target", "arg") or ".").strip() or "."
        return f"\n[tool] ls {path}"

    if verb == "run":
        cmd_raw = str(
            _p("command", "cmd", "script", "code", "arg")
            or (next(iter(norm_params.values()), "") if norm_params else "")
        ).strip()
        if not cmd_raw:
            return ""
        if "\n" in cmd_raw:
            return f"\n[run]\n{cmd_raw}\nEND\n"
        cmd_single = " ".join(cmd_raw.split())
        return f"\n[tool] run {cmd_single}".strip() if cmd_single else ""

    if verb in _TOOL_VERBS:
        raw_val = _p(
            "command",
            "cmd",
            "url",
            "link",
            "path",
            "dir",
            "directory",
            "query",
            "topic",
            "terms",
            "arg",
        )
        if raw_val is None and norm_params:
            raw_val = str(next(iter(norm_params.values()), ""))
        val_str = " ".join(str(raw_val or "").split())
        if verb == "cd" and not val_str:
            val_str = "~"
        return f"\n[tool] {verb} {val_str}".strip() if val_str else ""

    return ""


def _xml_tool_call_to_bracket(match: re.Match[str]) -> str:
    body = (match.group(1) or "").strip()

    if body.startswith("{"):
        try:
            obj = json.loads(body)
            if isinstance(obj, dict):
                fn_name = str(obj.get("name") or obj.get("function") or "").strip().lower()
                args = obj.get("arguments") or obj.get("parameters") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {"arg": args}
                if isinstance(args, dict):
                    formatted = _format_parsed_call(fn_name, args)
                    if formatted:
                        return formatted
        except ValueError:
            pass

    fn_m = _FUNC_RE.search(body)
    fn_name = (fn_m.group(1) if fn_m else "").strip().lower()
    params = {k.strip().lower(): (v or "").strip() for k, v in _PARAM_RE.findall(body)}

    formatted = _format_parsed_call(fn_name, params)
    if formatted:
        return formatted

    if fn_name == "tool":
        for verb in _TOOL_VERBS:
            if verb in params and params[verb]:
                return f"[tool] {verb} {' '.join(params[verb].split())}"
        raw_inner = " ".join(re.sub(r"<[^>]+>", " ", body).split())
        if raw_inner:
            return f"[tool] {raw_inner}"

    return ""


def _rescue_malformed_tool_call(match: re.Match[str]) -> str:
    converted = _xml_tool_call_to_bracket(match)
    if converted.strip():
        return converted
    raw_inner = match.group(1) or ""
    expanded = re.sub(
        r"(END|</?tool_call>|<function[^>]*>|<parameter[^>]*>|</parameter>|</function>)",
        r"\n\1\n",
        raw_inner,
        flags=re.IGNORECASE,
    )
    cleaned = _XML_JUNK_TAG_RE.sub("", expanded)
    kept: list[str] = []
    seen: set[str] = set()
    for ln in cleaned.splitlines():
        item = ln.strip()
        if item.endswith("END") and item != "END":
            item = item[:-3].strip()
        if item.startswith("[tool] ") and item.endswith(">"):
            item = item[:-1].rstrip()
        if not item or item in ("END", "/tool_call", "tool_call"):
            continue
        if item.startswith(("[tool] ", "[write] ", "[append] ", "[edit] ", "[find] ", "[replace] ")):
            if item not in seen:
                seen.add(item)
                kept.append(item)
    return "\n" + "\n".join(kept) + "\n" if kept else ""


def normalize_tool_syntax(reply: str) -> str:
    """Normalize XML/JSON <tool_call> wrappers, markdown fences, and inline END markers."""
    unfenced = re.sub(
        r"```[a-zA-Z0-9_-]*\n(\[(?:tool|write|append|edit)\b.*?)\n```",
        r"\1",
        reply or "",
        flags=re.DOTALL,
    )
    stripped_bt = _INLINE_BACKTICK_TOOL_LINE_RE.sub(r"\1", unfenced)
    stripped_bt = _INLINE_BACKTICK_DIRECTIVE_RE.sub(r"\1", stripped_bt)
    stripped_md = re.sub(
        r"\*{1,2}(\[(?:tool|write|append|edit|find|replace)\b[^\n]*?)\*{1,2}",
        r"\1",
        stripped_bt,
    )
    stripped_md = _VERB_TRAILING_TICK_RE.sub(r"\1", stripped_md)
    converted = _TOOL_CALL_BLOCK_RE.sub(_rescue_malformed_tool_call, stripped_md)
    converted = _BARE_FUNC_BLOCK_RE.sub(_rescue_malformed_tool_call, converted)
    cleaned = _TOOL_CALL_TAG_RE.sub("", converted).strip()
    cleaned = _XML_JUNK_TAG_RE.sub("", cleaned)
    normalized = _SHORTHAND_TOOL_RE.sub(
        lambda m: f"{m.group(1)}[tool] {m.group(2).lower()} {m.group(3).strip()}",
        cleaned,
    )
    normalized = re.sub(
        r"(?<!^)(?<!\n)(\[(?:tool|write|append|edit|find|replace)\b)",
        r"\n\1",
        normalized,
        flags=re.MULTILINE,
    )
    normalized = re.sub(r"[ \t]+(\[(?:tool|write|append|edit|find|replace)\])", r"\n\1", normalized)
    normalized = re.sub(r"[ \t]+(END)(?=\s|$)", r"\n\1", normalized)
    normalized = re.sub(r"([^\n\s])END\s*$", r"\1\nEND", normalized, flags=re.MULTILINE)
    normalized = _VERB_TRAILING_TICK_RE.sub(r"\1", normalized)
    lines = normalized.splitlines()
    out_lines: list[str] = []
    in_block = False
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        s = line.strip()
        if s == "[run]" or s.startswith(("[write] ", "[append] ", "[edit] ", "[run] ")):
            if in_block:
                out_lines.append("END")
            in_block = True
            out_lines.append(line)
        elif in_block:
            if (
                s != "END"
                and _TOP_LEVEL_DIRECTIVE_RE.match(line)
                and not any(ln.strip() == "END" for ln in lines[idx:])
            ):
                # Unclosed block followed by a top-level directive: close cleanly before it.
                out_lines.append("END")
                in_block = False
                continue
            out_lines.append(line)
            if s == "END":
                in_block = False
        elif s.startswith("[tool] run "):
            raw_cmd = s[11:].strip()
            merged_end: int | None = None
            try:
                shlex.split(raw_cmd)
            except ValueError:
                acc = [raw_cmd]
                for look_i in range(idx + 1, len(lines)):
                    if _TOP_LEVEL_DIRECTIVE_RE.match(lines[look_i]):
                        break
                    acc.append(lines[look_i])
                    try:
                        shlex.split("\n".join(acc))
                        merged_end = look_i
                        break
                    except ValueError:
                        continue
            if merged_end is not None:
                out_lines.append("[run]")
                out_lines.append(raw_cmd)
                out_lines.extend(lines[idx + 1 : merged_end + 1])
                out_lines.append("END")
                idx = merged_end + 1
                continue
            out_lines.append(line[:-3].rstrip() if s.endswith(" END") else line)
        elif s == "END" and out_lines and out_lines[-1].lstrip().startswith("[tool] "):
            idx += 1
            continue
        elif s.startswith("[tool] ") and s.endswith(" END"):
            out_lines.append(line[: line.rfind("END")].rstrip())
        else:
            out_lines.append(line)
        idx += 1
    return "\n".join(out_lines).strip()


def normalize_block_lines(lines: list[str]) -> list[str]:
    out: list[str] = []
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
            if joined.lstrip().startswith(("[write] ", "[append] ", "[edit] ")):
                in_raw_block = True
            i += 2
        else:
            out.append(lines[i])
            if stripped == "[run]" or stripped.startswith(("[write] ", "[append] ", "[edit] ", "[run] ")):
                in_raw_block = True
            i += 1
    return out


def find_end_idx(lines: list[str], start: int) -> int:
    for idx in range(start, len(lines)):
        if lines[idx].strip() == "END":
            return idx
    for idx in range(start, len(lines)):
        if _TOP_LEVEL_DIRECTIVE_RE.match(lines[idx]):
            return idx
    return len(lines)
