"""Tool-call syntax normalization and control-character sanitization."""

from __future__ import annotations

import json
import re
import shlex
import shutil
from typing import Any

from engine.tool_registry import FUNC_ALIASES, SHORTHAND_VERBS, TOOL_VERBS

_TOOL_VERBS = TOOL_VERBS
_FUNC_ALIASES = FUNC_ALIASES

_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])|[\x00-\x08\x0b-\x1f\x7f]")
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>.*?(?:</tool_call>|(?=<tool_call>)|$)", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|(?=<tool_call>)|$)", re.DOTALL | re.IGNORECASE)
_BARE_FUNC_BLOCK_RE = re.compile(r"<function(?:=|\[)[^>\]\s]+[\]>].*?(?:</function>|</tool_call>|</tool\]|(?=<function(?:=|\[))|$)", re.DOTALL | re.IGNORECASE)
_BARE_INVOKE_BLOCK_RE = re.compile(r"<invoke\s+name=[\"'][^\"']+[\"']\s*>.*?(?:</invoke>|</tool_call>|(?=<invoke\s)|$)", re.DOTALL | re.IGNORECASE)
_FUNC_RE = re.compile(r"<(?:function=|function\[|invoke\s+name=[\"'])([^>\"'\s/\]]+)[\"']?[\]>]", re.IGNORECASE)
_PARAM_RE = re.compile(
    r"<parameter=([^>\s/]+)>(.*?)(?:</parameter>|</invoke>|(?=<parameter=)|(?=<parameter\s+name=)|(?=</function>)|$)",
    re.DOTALL | re.IGNORECASE,
)
_NAMED_PARAM_RE = re.compile(
    r"<parameter\s+name=[\"']([^\"']+)[\"']\s*>(.*?)(?:</parameter>|</invoke>|(?=<parameter)|(?=</function>)|$)",
    re.DOTALL | re.IGNORECASE,
)
_PRESERVE_INDENT_PARAMS = frozenset(
    {
        "content",
        "text",
        "body",
        "code",
        "find",
        "old",
        "old_str",
        "old_text",
        "old_string",
        "search",
        "replace",
        "new",
        "new_str",
        "new_text",
        "new_string",
        "replacement",
        "command",
        "cmd",
        "script",
    }
)
_XML_JUNK_TAG_RE = re.compile(
    r"</?(?:tool|tool_call|tool_use_id|tool_call_id|call_id|id|function|parameter|invoke|think|thinking|thought|reasoning)[^>]*>",
    re.IGNORECASE,
)
_HTML_BR_RE = re.compile(r"</?br\s*/?>", re.IGNORECASE)
_HTML_BR_TAIL_RE = re.compile(r"(?:\s*</?br\s*/?>)+\s*$", re.IGNORECASE)


def _strip_unquoted_br_tags(text: str) -> str:
    """Strip stray LLM `<br>` / `</br>` tags from shell/`[tool]` lines while keeping quoted HTML literals."""
    s = _HTML_BR_TAIL_RE.sub("", text or "")
    if "<br" not in s.lower() and "</br" not in s.lower():
        return s
    out: list[str] = []
    in_sq = False
    in_dq = False
    esc = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if esc:
            out.append(ch)
            esc = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            out.append(ch)
            esc = True
            i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            out.append(ch)
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            out.append(ch)
            i += 1
            continue
        if not in_sq and not in_dq and ch == "<":
            m_br = _HTML_BR_RE.match(s, i)
            if m_br:
                i = m_br.end()
                continue
        out.append(ch)
        i += 1
    return "".join(out)
_TOOL_CALL_ID_RE = re.compile(r"\b(?:toolu|call)_[A-Za-z0-9_-]{10,}\b")
_BROKEN_XML_TAIL_RE = re.compile(
    r"(?:\s*(?:</?(?:tool_call|function|parameter|invoke|tool_?|fun)\b[^>]*|</?tool\]|\[/?tool\]))+$",
    re.IGNORECASE,
)


def _strip_inline_tag_tails(text: str) -> str:
    cleaned = _TOOL_CALL_ID_RE.sub("", text or "")
    cleaned = _BROKEN_XML_TAIL_RE.sub("", cleaned)
    cleaned = re.sub(r"</?(?:tool_call|function|parameter|invoke|tool_?|fun)[A-Za-z0-9_=\-\]]*$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()
_SHORTHAND_TOOL_RE = re.compile(
    rf"^([ \t]*)\[({'|'.join(re.escape(v) for v in SHORTHAND_VERBS)})\][ \t]+(.+)$",
    re.MULTILINE | re.IGNORECASE,
)
_INLINE_BACKTICK_DIRECTIVE_RE = re.compile(
    r"^([ \t]*)`(\[(?:tool|write|append|edit|find|replace)\b[^`\n]*\])`[ \t]*$",
    re.MULTILINE | re.IGNORECASE,
)
_INLINE_BACKTICK_TOOL_LINE_RE = re.compile(
    r"^([ \t]*)`(\[(?:tool|write|append|edit)\]\s+[^`\n]+)`[ \t]*$",
    re.MULTILINE | re.IGNORECASE,
)
_VERB_TRAILING_TICK_RE = re.compile(
    r"^([ \t]*\[tool\]\s+[a-z][a-z0-9-]*)[\]`,:;]+(?=\s|$)",
    re.MULTILINE | re.IGNORECASE,
)
_TOOL_CAT_RE = re.compile(
    r"^([ \t]*)\[tool\][ \t]+cat(?:[ \t]+(.*))?$",
    re.MULTILINE | re.IGNORECASE,
)
_TOP_LEVEL_DIRECTIVE_RE = re.compile(r"^(?:\[(?:tool|write|append|edit)\](?:\s+|$)|\[run\]$)")
_SHELL_ALIAS_BRACKET_RE = re.compile(
    r"^([ \t]*)\[(mkdir|touch|python3?|pytest)\][ \t]+(.+)$",
    re.MULTILINE | re.IGNORECASE,
)
_TOOL_SHELL_ALIAS_RE = re.compile(
    r"^([ \t]*)\[tool\][ \t]+(mkdir|touch|python|pytest)(?:[ \t]+(.*))?$",
    re.MULTILINE | re.IGNORECASE,
)
_HEREDOC_START_RE = re.compile(
    r"(?<!<)<<(?!<)(-?)\s*(?:'([A-Za-z_][A-Za-z0-9_-]*)'|\"([A-Za-z_][A-Za-z0-9_-]*)\"|([A-Za-z_][A-Za-z0-9_-]*))"
)


def strip_duplicate_run_prefix(cmd: str) -> str:
    """Strip an accidental leading 'run ' token from a shell command unless a 'run' binary exists."""
    cleaned = (cmd or "").strip()
    if not cleaned:
        return cleaned
    if shutil.which("run") is None:
        while True:
            m = re.match(r"^run[ \t]+(.+)$", cleaned, re.DOTALL)
            if not m:
                break
            cleaned = m.group(1).strip()
    if re.match(r"^(?:command|cmd)=", cleaned):
        try:
            toks = shlex.split(cleaned, posix=True)
        except ValueError:
            toks = []
        if len(toks) == 1 and re.match(r"^(?:command|cmd)=", toks[0]):
            inner = toks[0].split("=", 1)[1].strip()
            if inner:
                cleaned = inner
    return cleaned


def _find_unquoted_heredocs(line: str) -> list[tuple[bool, str]]:
    """Find unquoted <<DELIM or <<-DELIM heredoc markers on a single shell line."""
    found: list[tuple[bool, str]] = []
    in_sq = False
    in_dq = False
    esc = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if esc:
            esc = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            esc = True
            i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            i += 1
            continue
        if not in_sq and not in_dq and ch == "<" and i + 1 < n and line[i + 1] == "<":
            if i + 2 < n and line[i + 2] == "<":
                i += 3
                continue
            m = _HEREDOC_START_RE.match(line, i)
            if m:
                strip_tabs = m.group(1) == "-"
                delim = m.group(2) or m.group(3) or m.group(4) or ""
                if delim:
                    found.append((strip_tabs, delim))
                i = m.end()
                continue
        i += 1
    return found


def find_unclosed_heredoc(cmd: str) -> str | None:
    """Return the delimiter name if cmd starts a shell heredoc without a closing delimiter line."""
    pending: list[tuple[bool, str]] = []
    for raw_line in (cmd or "").splitlines():
        ln = raw_line.rstrip("\r")
        if pending:
            strip_tabs, delim = pending[0]
            candidate = ln.lstrip("\t") if strip_tabs else ln
            if candidate == delim:
                pending.pop(0)
            continue
        pending.extend(_find_unquoted_heredocs(ln))
    return pending[0][1] if pending else None


def _clean_xml_param(key: str, raw_val: str) -> str:
    """Clean XML parameter text while preserving horizontal indentation on code/multiline fields."""
    val = raw_val or ""
    if not val.strip():
        return ""
    if key.strip().lower() in _PRESERVE_INDENT_PARAMS:
        val = re.sub(r"^(?:[ \t]*\r?\n)+", "", val)
        val = re.sub(r"(?:\r?\n[ \t]*)+$", "", val)
        return val
    return val.strip()
_CLOSING_SINGLE_TAG_RE = re.compile(
    r"\[/(?:tool|run|read|ls|grep|cd|workdir|web|fetch|lookup|pdf-fetch|note|remember|recall|forget|inv|see|speak|match|img)\]",
    re.IGNORECASE,
)
_CLOSING_BLOCK_TAG_RE = re.compile(r"\[/(?:write|append|edit|run)\]\s*$", re.IGNORECASE)
_BLOCK_OPENERS = ("[tool]", "[write]", "[append]", "[edit]", "[find]", "[replace]")
_EDIT_HEADER_RE = re.compile(r"^\[(?:write|edit|append)\]\s+([^\n]+)", re.IGNORECASE | re.MULTILINE)
_EDIT_RESULT_RE = re.compile(r"^(?:wrote|edited|appended)\s+([^\s(]+)", re.IGNORECASE | re.MULTILINE)


def strip_control_chars(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text or "")


_PATH_PARAM_KEYS = frozenset({"path", "file_path", "target_file", "filename", "file", "target", "dir", "directory", "base_path", "base", "in_path", "out", "out_path"})
_INT_PARAM_KEYS = frozenset({"start", "start_line", "offset", "end", "end_line", "limit"})


def _heal_scalar_arg(val: Any, *, key: str = "") -> Any:
    """Unwrap JSON-encoded scalars and strip schema/path debris uniformly before dispatch."""
    low_k = key.strip().lower()
    if low_k in _PRESERVE_INDENT_PARAMS:
        if isinstance(val, str):
            s = val.strip()
            if len(s) >= 2 and s.startswith('"') and s.endswith('"'):
                try:
                    decoded = json.loads(s)
                    if isinstance(decoded, str):
                        return decoded
                except ValueError:
                    pass
        return val
    cur = val
    for _ in range(2):
        if not isinstance(cur, str):
            break
        s = cur.strip()
        if not s:
            return ""
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
            try:
                cur = json.loads(s)
                continue
            except ValueError:
                pass
        if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
            cur = s[1:-1]
            continue
        break
    if isinstance(cur, float) and cur.is_integer() and low_k in _INT_PARAM_KEYS:
        return str(int(cur))
    if isinstance(cur, int) and not isinstance(cur, bool):
        return str(cur)
    if isinstance(cur, str):
        s = cur.strip()
        if low_k in _INT_PARAM_KEYS and re.fullmatch(r"\d+\.0+", s):
            return s.split(".", 1)[0]
        if low_k in _PATH_PARAM_KEYS:
            s = re.sub(r"^(?:path|file_path|file|dir|directory)\s*=\s*", "", s, flags=re.IGNORECASE).strip()
            s = s.rstrip(",")
            if s.startswith("<") and s.endswith(">") and " " not in s:
                s = s[1:-1].strip()
            if s.startswith("`") and s.endswith("`") and len(s) > 2:
                s = s[1:-1].strip()
            s = s.rstrip(",")
        return s
    return cur


def _heal_tool_params(params: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested arguments/parameters wrappers and heal individual fields."""
    work = dict(params or {})
    for wrap_k in ("arguments", "parameters", "args"):
        inner = work.get(wrap_k)
        if inner is not None:
            if isinstance(inner, str):
                try:
                    inner = json.loads(inner)
                except ValueError:
                    inner = None
            if isinstance(inner, dict):
                work.pop(wrap_k, None)
                for ik, iv in inner.items():
                    work.setdefault(ik, iv)
    return {
        str(k).strip().lower(): _heal_scalar_arg(v, key=str(k))
        for k, v in work.items()
    }


def _format_parsed_call(fn_name: str, params: dict[str, Any]) -> str:
    verb = _FUNC_ALIASES.get(fn_name.strip().lower(), fn_name.strip().lower())
    norm_params = _heal_tool_params(params)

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
        path = (_p("path", "file_path", "target_file", "filename", "file", "target") or "").strip()
        find = _p("find", "old", "old_str", "old_text", "old_string", "search")
        replace = _p("replace", "new", "new_str", "new_text", "new_string", "replacement")
        if find is not None and replace is None:
            split_m = re.split(r"\r?\n\[replace\][ \t]*\r?\n", find, maxsplit=1, flags=re.IGNORECASE)
            if len(split_m) == 2:
                find = split_m[0]
                replace = re.sub(r"\r?\nEND[ \t]*$", "", split_m[1])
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

    if verb == "read_sym":
        path = (_p("path", "file_path", "file", "target", "arg") or "").strip()
        sym = (_p("symbol", "name", "member") or "").strip()
        if path and sym:
            return f"\n[tool] read_sym {path} {sym}"
        return ""

    if verb == "refs":
        sym = (_p("symbol", "name", "query", "target", "arg") or "").strip()
        path = (_p("path", "file_path", "dir") or "").strip()
        if sym:
            return f"\n[tool] refs {sym} {path}".strip()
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

    if verb == "diag":
        path = (_p("path", "dir", "directory", "target", "arg") or "").strip()
        return f"\n[tool] diag {path}".strip()

    if verb == "scout":
        q = (_p("query", "pattern", "task", "arg") or "").strip()
        return f"\n[tool] scout {q}".strip() if q else ""

    if verb == "swarm":
        arg = (_p("arg", "query", "task", "mode", "goal") or "status").strip()
        return f"\n[tool] swarm {arg}".strip()

    if verb == "prior_art":
        arg = (_p("arg", "spec") or "").strip()
        q = (_p("query", "q", "topic", "terms") or "").strip()
        mode = (_p("mode", "source") or "").strip()
        bucket = (_p("bucket", "category") or "").strip()
        repo = (_p("repo", "repository") or "").strip()
        limit = (_p("limit", "top") or "").strip()
        if arg and not q:
            return f"\n[tool] prior_art {arg}"
        segs: list[str] = []
        if q:
            segs.append(q)
        if mode and mode.lower() not in ("offline", "local"):
            segs.append(mode)
        if bucket:
            segs.append(f"bucket:{bucket}")
        if repo:
            segs.append(f"repo:{repo}")
        if limit and limit.isdigit():
            segs.append(f"limit:{limit}")
        return f"\n[tool] prior_art {' | '.join(segs)}".strip()

    if verb == "escalate":
        goal = (_p("goal", "task", "arg", "prompt") or "").strip()
        return f"\n[tool] escalate {goal}".strip() if goal else ""

    if verb == "run":
        cmd_raw = str(
            _p("command", "cmd", "script", "code", "arg")
            or (next(iter(norm_params.values()), "") if norm_params else "")
        ).strip()
        cmd_raw = strip_duplicate_run_prefix(cmd_raw)
        if not cmd_raw:
            return ""
        if "\n" in cmd_raw:
            return f"\n[run]\n{cmd_raw}\nEND\n"
        cmd_single = " ".join(cmd_raw.split())
        return f"\n[tool] run {cmd_single}".strip() if cmd_single else ""

    if verb in ("gen_img", "gen_3d", "snap", "anim_glb", "assemble_glb", "graft_glb", "decimate_glb", "sculpt_glb"):
        arg = (_p("arg", "prompt", "spec", "url", "path") or "").strip()
        out = (_p("out", "path", "file_path") or "").strip()
        if verb in ("assemble_glb", "graft_glb"):
            base_p = (_p("base_path", "base", "in_path", "path") or "").strip()
            parts = (_p("parts", "arg", "spec") or "").strip()
            out_p = (_p("out", "out_path") or "").strip()
            if base_p and parts:
                segs = [base_p] + ([out_p] if out_p else []) + [parts]
                return f"\n[tool] {verb} {' | '.join(segs)}"
            if arg:
                return f"\n[tool] {verb} {arg}"
            return ""
        if verb == "anim_glb":
            inp = (_p("in_path", "path", "arg") or "").strip()
            preset = (_p("preset", "style", "anim") or "bob").strip()
            out_p = (_p("out", "out_path") or "").strip()
            if inp:
                parts = [inp, preset] + ([out_p] if out_p else [])
                return f"\n[tool] anim_glb {' | '.join(parts)}"
            return ""
        if verb == "snap":
            url = (_p("url", "arg", "path") or "").strip()
            out_p = (_p("out", "file_path") or "").strip()
            if url and out_p and "|" not in url:
                return f"\n[tool] snap {url} | {out_p}"
            return f"\n[tool] snap {url}" if url else ""
        if verb == "gen_3d":
            if not arg:
                return ""
            low_arg = arg.lower()
            if low_arg in ("setup-human", "setup_human", "install-mpfb", "setup-mpfb"):
                return f"\n[tool] gen_3d {arg}"
            segs = [arg]
            if out and "|" not in arg:
                segs.append(out)
            preset = (_p("preset", "style", "mode") or "").strip()
            image = (_p("image", "img", "ref", "reference") or "").strip()
            pose = (_p("pose") or "").strip()
            hair = (_p("hair") or "").strip()
            anim = (_p("anim", "animation") or "").strip()
            rig_raw = norm_params.get("rig")
            if preset and preset.lower() not in low_arg:
                segs.append(preset)
            if image and "img:" not in low_arg and "image:" not in low_arg:
                segs.append(f"img:{image}")
            if pose and "pose:" not in low_arg:
                segs.append(f"pose:{pose}")
            if hair and "hair:" not in low_arg:
                segs.append(f"hair:{hair}")
            if anim and "anim:" not in low_arg:
                segs.append(f"anim:{anim}")
            if rig_raw is False or (isinstance(rig_raw, str) and rig_raw.strip().lower() in ("false", "0", "no", "off")):
                if "no-rig" not in low_arg:
                    segs.append("no-rig")
            return f"\n[tool] gen_3d {' | '.join(segs)}"
        if verb == "gen_img":
            if not arg:
                return ""
            segs = [arg]
            if out and "|" not in arg:
                segs.append(out)
            size = (_p("size", "dims", "dimensions") or "").strip()
            mode = (_p("mode", "style") or "").strip()
            if size and size.lower() not in arg.lower():
                segs.append(size)
            if mode and mode.lower() not in arg.lower():
                segs.append(mode)
            return f"\n[tool] gen_img {' | '.join(segs)}"
        if arg and out and "|" not in arg:
            return f"\n[tool] {verb} {arg} | {out}"
        if arg:
            return f"\n[tool] {verb} {arg}"
        return ""

    if verb == "see":
        arg = (_p("arg", "spec") or "").strip()
        path = (_p("path", "image", "image_path", "file", "file_path", "target") or "").strip()
        mode = (_p("mode", "detail", "level") or "").strip()
        zoom = (_p("zoom", "crop", "view", "angle") or "").strip()
        compare = (_p("compare", "compare_path", "other", "vs") or "").strip()
        question = (_p("question", "prompt", "query") or "").strip()
        if path:
            segs = [path]
            low_p = path.lower()
            if mode and mode.lower() not in low_p:
                segs.append(mode)
            if zoom and "zoom:" not in low_p and "crop:" not in low_p:
                segs.append(f"zoom:{zoom}")
            if compare and "compare:" not in low_p:
                segs.append(f"compare:{compare}")
            if question:
                segs.append(question)
            return f"\n[tool] see {' | '.join(segs)}"
        if arg:
            return f"\n[tool] see {arg}"
        return ""

    if verb == "var":
        arg = (_p("arg", "spec") or "").strip()
        act = (_p("action", "op") or "").strip().lower()
        name = (_p("name", "key", "var") or "").strip()
        val = (_p("value", "val") or "").strip()
        if name and val:
            return f"\n[tool] var {name}={val}"
        if act in ("unset", "rm", "del", "drop", "delete") and name:
            return f"\n[tool] var unset {name}"
        if act == "get" and name:
            return f"\n[tool] var get {name}"
        if act in ("list", "ls", "clear", "reset"):
            return f"\n[tool] var {act}"
        if arg:
            return f"\n[tool] var {arg}"
        if name:
            return f"\n[tool] var get {name}"
        return "\n[tool] var list"

    if verb.startswith("mcp_"):
        return f"\n[tool] {verb} {json.dumps(norm_params, ensure_ascii=False)}".strip()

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
    raw = match.group(1) if match.lastindex else match.group(0)
    body = (raw or "").strip()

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

    body_fixed = re.sub(r"</?(?:think|thinking|thought|reasoning|tool_use_id|tool_call_id|call_id|id)[^>]*>", "", body, flags=re.IGNORECASE)
    body_fixed = _TOOL_CALL_ID_RE.sub("", body_fixed)
    body_fixed = re.sub(r"<function\[([A-Za-z_][A-Za-z0-9_-]*)\]", r"<function=\1>", body_fixed, flags=re.IGNORECASE)
    body_fixed = re.sub(r"<(function|parameter)=([A-Za-z_][A-Za-z0-9_]*)\]", r"<\1=\2>", body_fixed, flags=re.IGNORECASE)
    body_fixed = re.sub(r"<parameter>\s*(?=<parameter=)", "", body_fixed, flags=re.IGNORECASE)
    body_fixed = re.sub(
        r"<parameter=([^\s<>\]]+)\s*</parameter>",
        lambda m: (
            f"<parameter=path>{m.group(1)}</parameter>"
            if ("/" in m.group(1) or "." in m.group(1))
            else ""
        ),
        body_fixed,
        flags=re.IGNORECASE,
    )
    body_fixed = re.sub(r"<parameter=\[find\][ \t]*", "<parameter=find>", body_fixed, flags=re.IGNORECASE)
    body_fixed = re.sub(r"<parameter=\[replace\][ \t]*", "<parameter=replace>", body_fixed, flags=re.IGNORECASE)
    body_fixed = re.sub(r"(?:\[/tool\]|</tool\]|</tool_|</fun(?:ction)?$)", "", body_fixed, flags=re.IGNORECASE)
    fn_m = _FUNC_RE.search(body_fixed)
    fn_name = (fn_m.group(1) if fn_m else "").strip().lower()
    raw_params = [*_PARAM_RE.findall(body_fixed), *_NAMED_PARAM_RE.findall(body_fixed)]
    params = {
        k.strip().lower(): _clean_xml_param(k, v)
        for k, v in raw_params
        if k.strip().lower() not in ("id", "tool_call_id", "tool_use_id", "call_id")
    }

    formatted = _format_parsed_call(fn_name, params)
    if formatted:
        return formatted

    if fn_name in ("write", "append") and fn_m is not None and (not params or "content" not in params):
        tail_raw = _strip_inline_tag_tails(body_fixed[fn_m.end() :])
        tail_raw = re.sub(r"^<parameter=path>[^<\n]*</parameter>\s*", "", tail_raw, flags=re.IGNORECASE)
        tail_lines = tail_raw.splitlines()
        if tail_lines:
            head_toks = tail_lines[0].strip().split(maxsplit=1)
            raw_tok = head_toks[0].strip() if head_toks else ""
            path_cand = (
                params.get("path", "").strip()
                or (raw_tok[1:-1] if raw_tok.startswith("<") and raw_tok.endswith(">") else raw_tok)
            )
            if path_cand and ("/" in path_cand or "." in path_cand):
                inline_tail = [head_toks[1]] if (not params.get("path") and len(head_toks) > 1) else (tail_lines if params.get("path") else [])
                body_rest = inline_tail if params.get("path") else (([head_toks[1]] if len(head_toks) > 1 else []) + tail_lines[1:])
                cleaned_body = _XML_JUNK_TAG_RE.sub("", "\n".join(body_rest))
                cleaned_body = re.sub(r"\r?\nEND[ \t]*$", "", cleaned_body).rstrip()
                if cleaned_body:
                    return f"\n[{fn_name}] {path_cand}\n{cleaned_body}\nEND\n"

    if fn_name in ("tool", ""):
        for verb in _TOOL_VERBS:
            if verb in params and params[verb]:
                return f"[tool] {verb} {' '.join(params[verb].split())}"
        if any(k in params for k in ("content", "text", "body")):
            return _format_parsed_call("write", params)
        if any(k in params for k in ("find", "old", "old_str", "old_text", "replace", "new", "new_str")):
            return _format_parsed_call("edit", params)
        if any(k in params for k in ("command", "cmd", "script", "code")):
            return _format_parsed_call("run", params)
        if any(k in params for k in ("path", "file_path", "file", "target")):
            return _format_parsed_call("read", params)
        inline_src = body_fixed[fn_m.end() :] if (fn_name == "tool" and fn_m is not None) else body
        raw_inner = " ".join(_strip_inline_tag_tails(re.sub(r"<[^>]+>", " ", inline_src)).split())
        raw_inner = re.sub(r"\s+END$", "", raw_inner).strip()
        if raw_inner:
            if raw_inner.startswith("[tool] "):
                return raw_inner
            first_tok = raw_inner.split(maxsplit=1)[0].lower()
            if first_tok in _TOOL_VERBS or first_tok in _FUNC_ALIASES:
                verb_norm = _FUNC_ALIASES.get(first_tok, first_tok)
                rest_arg = raw_inner[len(first_tok) :].strip()
                return f"[tool] {verb_norm} {rest_arg}".strip()

    return ""


def _rescue_malformed_tool_call(match: re.Match[str]) -> str:
    converted = _xml_tool_call_to_bracket(match)
    if converted.strip():
        return converted
    raw_inner = (match.group(1) if match.lastindex else match.group(0)) or ""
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
    stripped_bt = _INLINE_BACKTICK_TOOL_LINE_RE.sub(r"\1\2", unfenced)
    stripped_bt = _INLINE_BACKTICK_DIRECTIVE_RE.sub(r"\1\2", stripped_bt)
    stripped_md = re.sub(
        r"^([ \t]*)\*{1,2}(\[(?:tool|write|append|edit|find|replace)\b[^\n]*?)\*{1,2}[ \t]*$",
        r"\1\2",
        stripped_bt,
        flags=re.MULTILINE,
    )
    stripped_md = _VERB_TRAILING_TICK_RE.sub(r"\1", stripped_md)
    converted = _TOOL_CALL_BLOCK_RE.sub(_rescue_malformed_tool_call, stripped_md)
    converted = _BARE_FUNC_BLOCK_RE.sub(_rescue_malformed_tool_call, converted)
    converted = _BARE_INVOKE_BLOCK_RE.sub(_rescue_malformed_tool_call, converted)
    cleaned = _TOOL_CALL_TAG_RE.sub("", converted).strip()
    cleaned = _XML_JUNK_TAG_RE.sub("", cleaned)
    normalized = _SHORTHAND_TOOL_RE.sub(
        lambda m: f"{m.group(1)}[tool] {m.group(2).lower()} {m.group(3).strip()}",
        cleaned,
    )
    normalized = _SHELL_ALIAS_BRACKET_RE.sub(
        lambda m: f"{m.group(1)}[tool] run {m.group(2).lower()} {m.group(3).strip()}",
        normalized,
    )
    normalized = _TOOL_SHELL_ALIAS_RE.sub(
        lambda m: f"{m.group(1)}[tool] run {m.group(2).lower()}{' ' + m.group(3).strip() if (m.group(3) or '').strip() else ''}",
        normalized,
    )

    def _rewrite_cat(m: re.Match[str]) -> str:
        indent = m.group(1)
        arg = (m.group(2) or "").strip()
        if not arg:
            return f"{indent}[tool] read"
        if not arg.startswith("-") and not any(ch in arg for ch in "|><;&$*?\n"):
            parts = arg.split()
            if len(parts) == 1:
                return f"{indent}[tool] read {parts[0]}"
        return f"{indent}[tool] run cat {arg}"

    normalized = _TOOL_CAT_RE.sub(_rewrite_cat, normalized)
    normalized = re.sub(
        r"^([ \t]*)\[tool\][ \t]+((?:~?/|(?:\./)?[A-Za-z0-9_.-]+/)[A-Za-z0-9_./-]*|[A-Za-z0-9_.-]+\.(?:py|md|txt|json|toml|sh|yaml|yml))([ \t]+\d+(?:[ \t]+\d+)?)?[ \t]*$",
        lambda m: f"{m.group(1)}[tool] read {m.group(2)}{m.group(3) or ''}",
        normalized,
        flags=re.MULTILINE | re.IGNORECASE,
    )
    normalized = re.sub(
        r"^([ \t]*)\[tool\][ \t]+(write|append|edit)(?=[ \t]+\S|[ \t]*$)",
        lambda m: f"{m.group(1)}[{m.group(2).lower()}]",
        normalized,
        flags=re.MULTILINE | re.IGNORECASE,
    )
    normalized = re.sub(
        r"^([ \t]*)\[tool\][ \t]+run[ \t]*$",
        lambda m: f"{m.group(1)}[run]",
        normalized,
        flags=re.MULTILINE | re.IGNORECASE,
    )
    # Keep directives strictly line-start anchored; do not split prose mentions.
    normalized = "\n".join(
        ln
        if ln.lstrip().startswith("[tool] ")
        else re.sub(r"[ \t]+(END)[ \t]*$", r"\n\1", ln)
        for ln in normalized.splitlines()
    )
    normalized = "\n".join(
        ln
        if ln.lstrip().startswith("[tool] ")
        else re.sub(r"([^\n\s])END\s*$", r"\1\nEND", ln)
        for ln in normalized.splitlines()
    )
    normalized = _VERB_TRAILING_TICK_RE.sub(r"\1", normalized)
    lines = normalized.splitlines()
    out_lines: list[str] = []
    in_block = False
    in_run_block = False
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        s = line.strip()
        if s == "[run]" or s.startswith(("[write] ", "[append] ", "[edit] ", "[run] ")):
            if in_block:
                out_lines.append("END")
            in_block = True
            in_run_block = s == "[run]" or s.startswith("[run] ")
            out_lines.append(_strip_unquoted_br_tags(line) if in_run_block else line)
        elif in_block:
            m_close_blk = _CLOSING_BLOCK_TAG_RE.search(line)
            if m_close_blk and not any(ln.strip() == "END" for ln in lines[idx:]):
                prefix = line[: m_close_blk.start()].rstrip()
                if prefix:
                    out_lines.append(_strip_unquoted_br_tags(prefix) if in_run_block else prefix)
                out_lines.append("END")
                in_block = False
                in_run_block = False
                idx += 1
                continue
            if (
                s != "END"
                and _TOP_LEVEL_DIRECTIVE_RE.match(line)
                and not any(ln.strip() == "END" for ln in lines[idx:])
            ):
                # Unclosed block followed by a top-level directive: close cleanly before it.
                out_lines.append("END")
                in_block = False
                in_run_block = False
                continue
            if s == "END":
                out_lines.append("END")
                in_block = False
                in_run_block = False
            else:
                out_lines.append(_strip_unquoted_br_tags(line) if in_run_block else line)
        elif s.startswith("[tool] "):
            cleaned_line = _TOOL_CALL_ID_RE.sub("", _CLOSING_SINGLE_TAG_RE.sub("", line))
            cleaned_line = _strip_unquoted_br_tags(cleaned_line).rstrip()
            cleaned_line = re.sub(r"[ \t]{2,}", " ", cleaned_line).rstrip()
            cleaned_s = cleaned_line.strip()
            if cleaned_s in ("[tool]", "[tool] read", "[tool] run"):
                idx += 1
                continue
            if cleaned_s.endswith(" END"):
                cleaned_line = cleaned_line[:-3].rstrip()
                cleaned_s = cleaned_line.strip()
            elif re.search(r"(?<=[a-z0-9_/.>\]\)\'\"])END$", cleaned_s):
                cleaned_line = re.sub(r"END[ \t]*$", "", cleaned_line).rstrip()
                cleaned_s = cleaned_line.strip()
            if cleaned_s.startswith("[tool] run "):
                raw_cmd = strip_duplicate_run_prefix(cleaned_s[11:].strip())
                merged_end: int | None = None
                heredocs = _find_unquoted_heredocs(raw_cmd)
                if heredocs:
                    strip_tabs, delim = heredocs[0]
                    for look_i in range(idx + 1, len(lines)):
                        if _TOP_LEVEL_DIRECTIVE_RE.match(lines[look_i]):
                            break
                        cand = lines[look_i].lstrip("\t") if strip_tabs else lines[look_i].rstrip("\r")
                        if cand == delim:
                            merged_end = look_i
                            break
                if merged_end is None:
                    try:
                        shlex.split(raw_cmd)
                    except ValueError:
                        acc = [raw_cmd]
                        for look_i in range(idx + 1, len(lines)):
                            if _TOP_LEVEL_DIRECTIVE_RE.match(lines[look_i]):
                                break
                            cand_ln = _CLOSING_SINGLE_TAG_RE.sub("", lines[look_i])
                            acc.append(cand_ln)
                            try:
                                shlex.split("\n".join(acc))
                                merged_end = look_i
                                break
                            except ValueError:
                                continue
                if merged_end is not None:
                    out_lines.append("[run]")
                    out_lines.append(raw_cmd)
                    out_lines.extend(_CLOSING_SINGLE_TAG_RE.sub("", ln) for ln in lines[idx + 1 : merged_end + 1])
                    out_lines.append("END")
                    idx = merged_end + 1
                    continue
                out_lines.append(f"[tool] run {raw_cmd}" if raw_cmd else "[tool] run")
                idx += 1
                continue
            final_tl = cleaned_line[:-3].rstrip() if cleaned_s.endswith(" END") else cleaned_line
            m_pt = re.match(
                r"^([ \t]*\[tool\]\s+(?:read|ls|cd|diag|read_sym))\s+(?:path|file_path|file|dir|directory)\s*=\s*(.+)$",
                final_tl,
                re.IGNORECASE,
            )
            if m_pt:
                raw_rest = m_pt.group(2).strip()
                m_tok = re.match(r"^(\"[^\"]+\"|'[^']+'|\S+)(?:\s+(.*))?$", raw_rest)
                if m_tok:
                    healed_path = _heal_scalar_arg(m_tok.group(1), key="path")
                    tail = (m_tok.group(2) or "").strip()
                    final_tl = f"{m_pt.group(1)} {healed_path}" + (f" {tail}" if tail else "")
                else:
                    final_tl = f"{m_pt.group(1)} {_heal_scalar_arg(raw_rest, key='path')}"
            out_lines.append(final_tl)
        elif s == "END" and out_lines and out_lines[-1].lstrip().startswith("[tool] "):
            idx += 1
            continue
        elif _CLOSING_SINGLE_TAG_RE.fullmatch(s) or _HTML_BR_RE.fullmatch(s):
            idx += 1
            continue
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
