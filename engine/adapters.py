"""Adapters wiring llama-server streaming, tool normalization, and policy gating."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import difflib
import getpass
import inspect
import json
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from core.policy import _has_unsafe_tokens, _split_segments
from core.state import BASE_DIR, DATA_DIR, AgentState, atomic_write_text
from engine.context import DEFAULT_STATE_PATH
from engine.executor import (
    StepExecutor,
    ToolExecution,
    evaluate_shell_policy,
    has_tool_failure,
)
from engine.router import RouteDecision, estimate_tokens, resolve_tier_name
from engine.server import DEFAULT_LLAMA_URL, LlamaServerManager

DEFAULT_ALLOW_PATH = DATA_DIR / "allow.txt"
DEFAULT_GRAMMAR_PATH = DATA_DIR / "gintools.gbnf"

GINTOOLS_GBNF = r"""
root ::= line ( "\n" line )*
line ::= tool-line | header-line | marker-line | text-line
tool-line ::= "[tool] " tool-verb " " arg-text
tool-verb ::= "read" | "grep" | "ls" | "run" | "cd" | "workdir" | "remember" | "recall" | "forget" | "lookup" | "web" | "img" | "match" | "fetch" | "speak" | "see" | "inv" | "note" | "plan" | "caveman" | "pdf-fetch" | "read-aloud"
header-line ::= "[write] " path-text | "[append] " path-text | "[edit] " path-text | "[find]" | "[replace]"
marker-line ::= "END"
arg-text ::= [^\n]+
path-text ::= [^\n]+
text-line ::= [^\n]+
""".strip()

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
    r"^([ \t]*)\[(run|read|ls|grep|cd|workdir)\][ \t]+(.+)$",
    re.MULTILINE | re.IGNORECASE,
)
_BLOCK_OPENERS = ("[tool]", "[write]", "[append]", "[edit]", "[find]", "[replace]")
_EDIT_HEADER_RE = re.compile(r"^\[(?:write|edit|append)\]\s+([^\n]+)", re.IGNORECASE | re.MULTILINE)
_EDIT_RESULT_RE = re.compile(r"^(?:wrote|edited|appended)\s+([^\s(]+)", re.IGNORECASE | re.MULTILINE)


class LlamaChatError(RuntimeError):
    """Raised when llama-server streaming fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ContextOverflowError(LlamaChatError):
    """Raised on HTTP 400 prompt/context size errors from llama-server."""


class ChatInterrupted(KeyboardInterrupt):
    """Raised when the user interrupts active model streaming."""


def strip_control_chars(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text or "")


def load_dotenv(paths: Sequence[str | os.PathLike[str]] | None = None) -> None:
    """Populate missing os.environ values from .env files."""
    targets = list(paths) if paths is not None else [BASE_DIR / ".env", Path.home() / ".gintools" / ".env"]
    seen: set[Path] = set()
    for raw_path in targets:
        path = Path(raw_path).expanduser().resolve()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if not key:
                continue
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            elif " #" in val:
                val = val.split(" #", 1)[0].strip()
            os.environ.setdefault(key, val)


def get_llama_ctx() -> int:
    try:
        val = int(os.environ.get("GIN_LLAMA_CTX", "32768"))
    except ValueError:
        val = 32768
    return max(1024, val)


def get_gbnf_grammar(grammar_path: str | os.PathLike[str] = DEFAULT_GRAMMAR_PATH) -> str:
    enabled = os.environ.get("GIN_LLAMA_GRAMMAR", "0").strip().lower() in ("1", "true", "yes", "on")
    if not enabled:
        return ""
    custom = Path(grammar_path).expanduser()
    if custom.is_file():
        try:
            content = custom.read_text(encoding="utf-8", errors="replace").strip()
            if content:
                return content
        except OSError:
            pass
    return GINTOOLS_GBNF


def _fit_messages_for_ctx(
    msgs: Sequence[dict[str, Any]],
    ctx_limit: int,
    max_tokens: int,
    margin: int = 1024,
) -> list[dict[str, Any]]:
    out = [dict(m) for m in msgs]
    if not out or ctx_limit <= 0:
        return out
    budget = max(512, ctx_limit - max(128, max_tokens) - max(64, margin))
    if estimate_tokens(out) <= budget:
        return out

    # Trim oldest tool results first, preserving index 0 (system) and index 1 (State Card / prompt).
    for idx in range(2, len(out) - 1):
        if estimate_tokens(out) <= budget:
            break
        m = out[idx]
        content = str(m.get("content") or "")
        if m.get("role") == "user" and content.startswith("tool result:\n") and len(content) > 320:
            body = content[len("tool result:\n") :]
            out[idx] = {**m, "content": f"tool result:\n[trimmed {len(body)} chars: {body[:140]}...]"}

    while len(out) > 2 and estimate_tokens(out) > budget:
        out.pop(2)

    if estimate_tokens(out) > budget and len(out) >= 2:
        longest_idx = max(range(len(out)), key=lambda i: len(str(out[i].get("content") or "")))
        content = str(out[longest_idx].get("content") or "")
        keep_chars = max(240, budget * 2)
        if len(content) > keep_chars:
            out[longest_idx] = {
                **out[longest_idx],
                "content": content[:keep_chars] + "\n...[truncated to fit context budget]",
            }
    return out


def stream_llama_chat(
    base_url: str,
    model_id: str,
    messages: Sequence[dict[str, Any]],
    *,
    max_tokens: int = 1024,
    grammar: str = "",
    show_thoughts: bool = True,
    suppress_stream: bool = False,
    timeout: float = 45.0,
    on_first_token: Callable[[], None] | None = None,
    on_token: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    stream_out: Any = None,
) -> tuple[str, str]:
    """Stream a /v1/chat/completions response from llama-server."""
    out_stream = None if (suppress_stream or on_token is not None) else (sys.stdout if stream_out is None else stream_out)
    payload: dict[str, Any] = {
        "model": model_id or "default",
        "messages": list(messages),
        "max_tokens": int(max_tokens),
        "stream": True,
    }
    if grammar:
        payload["grammar"] = grammar

    url = base_url.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "gintools/2.0"},
        method="POST",
    )

    reply = ""
    done_reason = ""
    in_thought = False

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                if cancel_event is not None and cancel_event.is_set():
                    raise ChatInterrupted("cancelled")
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                chunk = json.loads(data_str)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    done_reason = str(ch0["finish_reason"])
                delta = ch0.get("delta") or {}

                thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if thought:
                    if on_first_token is not None:
                        on_first_token()
                    if show_thoughts and out_stream is not None:
                        if not in_thought:
                            out_stream.write("  \033[2m[thought] ")
                            in_thought = True
                        out_stream.write(str(thought).replace("\n", "\n  "))
                        out_stream.flush()

                content = delta.get("content") or ""
                if content:
                    if on_first_token is not None:
                        on_first_token()
                    if in_thought and out_stream is not None:
                        out_stream.write("\033[0m\n  ")
                        in_thought = False
                    if on_token is not None and not suppress_stream:
                        on_token(str(content))
                    elif out_stream is not None:
                        out_stream.write(str(content))
                        out_stream.flush()
                    reply += str(content)
                    if len(reply) > 450 and (
                        re.search(
                            r"(?:</tool>|<parameter|</parameter|<function|</function|</invoke|<content|END){5,}",
                            reply[-260:],
                            flags=re.IGNORECASE,
                        )
                        or re.search(r"(.{6,28}?)(?:\1){5,}", reply[-260:])
                    ):
                        done_reason = "repeat_loop"
                        break
    except KeyboardInterrupt as exc:
        if in_thought and out_stream is not None:
            out_stream.write("\033[0m\n")
            out_stream.flush()
        raise ChatInterrupted("stream interrupted") from exc
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace").strip()
        except OSError:
            body = str(exc)
        low = body.lower()
        if exc.code == 400 and any(tok in low for tok in ("context", "exceed", "n_ctx", "too long")):
            raise ContextOverflowError(f"HTTP 400 context overflow: {body[:300]}", status_code=400) from exc
        raise LlamaChatError(f"HTTP {exc.code}: {body[:300]}", status_code=exc.code) from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise LlamaChatError(f"llama-server stream failed: {exc}") from exc

    if in_thought and out_stream is not None:
        out_stream.write("\033[0m")
    if out_stream is not None and reply:
        out_stream.write("\n")
        out_stream.flush()

    return reply.strip(), done_reason or "stop"


def make_chat_fn(
    state: AgentState,
    server_manager: LlamaServerManager,
    *,
    show_thoughts: bool | Callable[[], bool] = True,
    use_heartbeat: bool | Callable[[], bool] = True,
    suppress_stream: bool | Callable[[], bool] = False,
    on_token: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    timeout: float = 45.0,
    stream_out: Any = None,
) -> Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]]:
    """Build a StepExecutor-compatible chat_fn wired to LlamaServerManager and /v1/chat/completions."""

    def _chat(messages: list[dict[str, Any]], decision: RouteDecision) -> tuple[str, str]:
        if cancel_event is not None and cancel_event.is_set():
            raise ChatInterrupted("cancelled")
        thoughts_enabled = bool(show_thoughts() if callable(show_thoughts) else show_thoughts)
        heartbeat_enabled = bool(use_heartbeat() if callable(use_heartbeat) else use_heartbeat)
        stream_suppressed = bool(suppress_stream() if callable(suppress_stream) else suppress_stream)
        # Ensure requested tier is active if called outside StepExecutor or when server isn't up.
        active_tier = resolve_tier_name(state.active_server_model)
        if active_tier != decision.tier or not server_manager.check_health():
            if not (decision.wrap_up and active_tier is not None and server_manager.check_health()):
                server_manager.ensure_tier(state, decision.tier)

        eff_ctx = get_llama_ctx()
        max_tok = min(1536, max(384, eff_ctx // 5))
        if decision.wrap_up:
            max_tok = min(max_tok, 1024)
        margin = 1536 if eff_ctx <= 8192 else 1024
        fitted = _fit_messages_for_ctx(messages, ctx_limit=eff_ctx, max_tokens=max_tok, margin=margin)
        grammar = get_gbnf_grammar()
        model_id = state.active_server_model or decision.model

        got_first = threading.Event()
        done = threading.Event()
        out_stream = sys.stdout if stream_out is None else stream_out

        def _mark_first() -> None:
            if not got_first.is_set():
                got_first.set()

        def _heartbeat() -> None:
            start = time.monotonic()
            while not got_first.wait(timeout=2.5) and not done.is_set():
                if out_stream is not None:
                    elapsed = int(time.monotonic() - start)
                    out_stream.write(f"\r  [waiting on {decision.tier} | {elapsed}s]")
                    out_stream.flush()
            if out_stream is not None and not got_first.is_set():
                out_stream.write("\r" + " " * 48 + "\r")
                out_stream.flush()

        hb = threading.Thread(target=_heartbeat, daemon=True) if heartbeat_enabled else None
        if hb is not None:
            hb.start()

        try:
            try:
                return stream_llama_chat(
                    server_manager.base_url,
                    model_id,
                    fitted,
                    max_tokens=max_tok,
                    grammar=grammar,
                    show_thoughts=thoughts_enabled,
                    suppress_stream=stream_suppressed,
                    timeout=timeout,
                    on_first_token=_mark_first,
                    on_token=on_token,
                    cancel_event=cancel_event,
                    stream_out=out_stream,
                )
            except ContextOverflowError:
                # Compact aggressively once and retry before surfacing error to executor.
                shrunk = _fit_messages_for_ctx(
                    fitted,
                    ctx_limit=max(1024, int(eff_ctx * 0.65)),
                    max_tokens=min(max_tok, 768),
                    margin=1024,
                )
                return stream_llama_chat(
                    server_manager.base_url,
                    model_id,
                    shrunk,
                    max_tokens=min(max_tok, 768),
                    grammar=grammar,
                    show_thoughts=thoughts_enabled,
                    suppress_stream=stream_suppressed,
                    timeout=timeout,
                    on_first_token=_mark_first,
                    on_token=on_token,
                    cancel_event=cancel_event,
                    stream_out=out_stream,
                )
        finally:
            done.set()
            got_first.set()
            if hb is not None:
                hb.join(timeout=0.2)

    return _chat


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

    if verb in _TOOL_VERBS:
        raw_val = _p(
            "command",
            "cmd",
            "path",
            "dir",
            "directory",
            "query",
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
    stripped_md = re.sub(
        r"\*{1,2}(\[(?:tool|write|append|edit|find|replace)\b[^\n]*?)\*{1,2}",
        r"\1",
        unfenced,
    )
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
    # Remove trailing standalone END markers on single-line [tool] calls.
    lines = normalized.splitlines()
    out_lines: list[str] = []
    in_block = False
    for line in lines:
        s = line.strip()
        if s.startswith(("[write] ", "[append] ", "[edit] ")):
            in_block = True
            out_lines.append(line)
        elif in_block:
            out_lines.append(line)
            if s == "END":
                in_block = False
        elif s == "END" and out_lines and out_lines[-1].lstrip().startswith("[tool] "):
            continue
        elif s.startswith("[tool] ") and s.endswith(" END"):
            out_lines.append(line[: line.rfind("END")].rstrip())
        else:
            out_lines.append(line)
    return "\n".join(out_lines).strip()


def load_allow_prefixes(allow_path: str | os.PathLike[str] = DEFAULT_ALLOW_PATH) -> list[str]:
    """Load non-comment shell allow prefixes from data/allow.txt."""
    path = Path(allow_path).expanduser()
    if not path.is_file():
        return []
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    prefixes: list[str] = []
    seen: set[str] = set()
    for line in raw_lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        norm = " ".join(s.split())
        if norm and not any(ord(ch) < 32 for ch in norm) and norm not in seen:
            seen.add(norm)
            prefixes.append(norm)
    return prefixes


def save_allow_prefix(
    cmd: str,
    allow_path: str | os.PathLike[str] = DEFAULT_ALLOW_PATH,
) -> bool:
    """Persist a safe single command prefix atomically to data/allow.txt."""
    norm = " ".join((cmd or "").strip().split())
    if not norm or any(ord(ch) < 32 for ch in norm):
        return False
    if _has_unsafe_tokens(norm) or len(_split_segments(norm)) != 1:
        return False

    path = Path(allow_path).expanduser()
    existing_lines: list[str] = []
    if path.is_file():
        try:
            existing_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            existing_lines = []
    existing_rules = set(load_allow_prefixes(path))
    if norm in existing_rules:
        return True
    updated = "\n".join([*existing_lines, norm]).lstrip("\n") + "\n"
    atomic_write_text(path, updated)
    return True


def _default_confirm_gate(prompt: str) -> str:
    try:
        from gintools import tools as _tools
        if hasattr(_tools, "_read_gate_line"):
            return _tools._read_gate_line(prompt)
    except Exception:
        pass
    return input(prompt)


def _default_sudo_password(prompt: str = "  sudo password: ") -> str:
    try:
        from gintools import tools as _tools
        if hasattr(_tools, "_get_gate_streams"):
            in_s, out_s = _tools._get_gate_streams()
            if in_s is sys.stdin and sys.stdin is not None and sys.stdin.isatty():
                return getpass.getpass(prompt)
            if in_s is not None:
                if out_s is not None:
                    out_s.write(prompt)
                    out_s.flush()
                return in_s.readline().rstrip("\r\n")
    except Exception:
        pass
    return getpass.getpass(prompt)


def change_directory(path_arg: str, state: AgentState) -> str:
    """Validate and update state.cwd relative to current state.cwd or home (~)."""
    cleaned = (path_arg or "").strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    if not cleaned or cleaned == "~":
        target = Path.home().resolve()
    else:
        expanded = Path(cleaned).expanduser()
        if expanded.is_absolute():
            target = expanded.resolve()
        else:
            base = Path(state.cwd).expanduser() if (state.cwd or "").strip() else Path.cwd()
            target = (base / expanded).resolve()

    if not target.exists():
        return f"error: directory does not exist: {target}"
    if not target.is_dir():
        return f"error: not a directory: {target}"
    state.cwd = str(target)
    return state.cwd


@contextmanager
def _pushd(target_cwd: str | None):
    """Temporarily chdir to target_cwd when provided, restoring original cwd on exit."""
    if not target_cwd:
        yield
        return
    prev = os.getcwd()
    if os.path.abspath(prev) == os.path.abspath(target_cwd):
        yield
        return
    os.chdir(target_cwd)
    try:
        yield
    finally:
        try:
            os.chdir(prev)
        except OSError:
            pass


def _fn_accepts_cwd(fn: Any) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return "cwd" in sig.parameters


def _run_tool_in_cwd(
    tools_module: Any,
    cmd: str,
    state: AgentState,
    *,
    sudo_pw: str | None = None,
) -> str:
    target_cwd = (state.cwd or "").strip()
    if sudo_pw is None:
        fn = tools_module.t_run
        if target_cwd and _fn_accepts_cwd(fn):
            return str(fn(cmd, cwd=target_cwd))
        if target_cwd and not os.path.isdir(target_cwd):
            return f"error: working directory does not exist: {target_cwd}"
        with _pushd(target_cwd if target_cwd and os.path.isdir(target_cwd) else None):
            return str(fn(cmd))

    fn = tools_module.t_run_sudo
    if target_cwd and _fn_accepts_cwd(fn):
        return str(fn(cmd, sudo_pw, cwd=target_cwd))
    if target_cwd and not os.path.isdir(target_cwd):
        return f"error: working directory does not exist: {target_cwd}"
    with _pushd(target_cwd if target_cwd and os.path.isdir(target_cwd) else None):
        return str(fn(cmd, sudo_pw))


def execute_shell_with_policy(
    cmd: str,
    state: AgentState,
    *,
    tools_module: Any = None,
    allow_path: str | os.PathLike[str] = DEFAULT_ALLOW_PATH,
    confirm_fn: Callable[[str], str] | None = None,
    sudo_password_fn: Callable[[], str] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> str:
    """Evaluate shell policy with allow.txt and gate interactive approval when required."""
    if tools_module is None:
        from gintools import tools as tools_module

    emit_log = log_fn or print
    prefixes = load_allow_prefixes(allow_path)
    approved, high_risk = evaluate_shell_policy(cmd, state, allow_prefixes=prefixes)
    if approved:
        emit_log(f"  $ {cmd}   (auto-allowed:{state.autonomy})")
        return _run_tool_in_cwd(tools_module, cmd, state)

    prompt = f"  $ {cmd}   (Y/n, 's' = with sudo, 'a' = always allow)? "
    ask = confirm_fn or _default_confirm_gate
    try:
        ans = ask(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        emit_log("  (shell gate cancelled - denied)")
        return "denied"

    if ans == "s":
        pw_fn = sudo_password_fn or _default_sudo_password
        try:
            pw = pw_fn()
        except (EOFError, KeyboardInterrupt):
            emit_log("  (sudo password cancelled - denied)")
            return "denied"
        if not pw:
            emit_log("  (empty sudo password - denied)")
            return "denied"
        return _run_tool_in_cwd(tools_module, cmd, state, sudo_pw=pw)

    if ans == "a":
        if high_risk or not save_allow_prefix(cmd, allow_path=allow_path):
            emit_log("  (high-risk, chained, or subshell command not saved to allow.txt; running once)")
        return _run_tool_in_cwd(tools_module, cmd, state)

    if ans in ("", "y", "yes"):
        return _run_tool_in_cwd(tools_module, cmd, state)

    emit_log("  (declined)")
    return "denied"


def _normalize_block_lines(lines: list[str]) -> list[str]:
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
            if stripped.startswith(("[write] ", "[append] ", "[edit] ")):
                in_raw_block = True
            i += 1
    return out


def _find_end_idx(lines: list[str], start: int) -> int:
    for idx in range(start, len(lines)):
        if lines[idx].strip() == "END":
            return idx
    return len(lines)


def _track_outcome_safe(tool_name: str, result: str) -> None:
    try:
        from gintools.memory import track_tool_outcome
        first_line = (result or "").split("\n", 1)[0]
        outcome = first_line[:60] if ("error:" in first_line or "exit" in first_line) else "ok"
        track_tool_outcome(tool_name, outcome, (result or "")[:100])
    except Exception:
        pass


def _normalize_ls_line(line: str) -> str:
    """Strip ls flags (e.g. -la) so gintools.files.t_ls receives a clean directory path."""
    raw_arg = line[len("[tool] ls") :].strip() if line.startswith("[tool] ls") else ""
    if not raw_arg:
        return "[tool] ls ."
    try:
        toks = shlex.split(raw_arg)
    except ValueError:
        toks = raw_arg.split()
    targets = [t for t in toks if not t.startswith("-") or os.path.exists(os.path.expanduser(t))]
    target = targets[0] if targets else "."
    return f"[tool] ls {target}"


def _parse_edit_block_parts(block: str) -> tuple[str, str, str] | None:
    """Extract (path, find_text, replace_text) from a normalized [edit] ... END block."""
    lines = (block or "").splitlines()
    if not lines or not lines[0].strip().lower().startswith("[edit] "):
        return None
    path_str = lines[0].strip()[7:].strip()
    if lines[-1].strip() == "END":
        body = lines[1:-1]
    else:
        body = lines[1:]

    find_idx = next((idx for idx, ln in enumerate(body) if ln.strip().lower() == "[find]"), None)
    rep_idx = next((idx for idx, ln in enumerate(body) if ln.strip().lower() == "[replace]"), None)
    if find_idx is None or rep_idx is None or rep_idx <= find_idx:
        return None
    find_text = "\n".join(body[find_idx + 1 : rep_idx])
    replace_text = "\n".join(body[rep_idx + 1 :])
    return path_str, find_text, replace_text


def _resolve_block_path(path_str: str, cwd: str | None) -> Path:
    exp = os.path.expanduser(path_str.strip())
    p = Path(exp)
    if not p.is_absolute() and cwd:
        return Path(cwd) / p
    return p


def _closest_file_snippet(file_lines: list[str], find_lines: list[str], path_str: str) -> str:
    """Return a short line-numbered snippet around the closest match in file_lines."""
    if not file_lines or not find_lines:
        return ""
    tokens = {
        tok
        for tok in re.findall(r"[A-Za-z0-9_]{3,}", "\n".join(find_lines))
    }
    stripped_file = [ln.strip() for ln in file_lines]
    k = max(1, min(len(find_lines), len(file_lines)))

    # Fast pre-filter by token hits to stay O(N) on large files.
    scores: list[tuple[int, int]] = []
    if tokens:
        for i in range(0, len(stripped_file) - k + 1):
            win = " ".join(stripped_file[i : i + k])
            hits = sum(1 for t in tokens if t in win)
            if hits:
                scores.append((hits, i))
    if not scores:
        return ""

    top_candidates = [idx for _, idx in sorted(scores, key=lambda x: (-x[0], x[1]))[:8]]
    target_joined = "\n".join(ln.strip() for ln in find_lines)
    best_idx = top_candidates[0]
    best_ratio = -1.0
    for idx in top_candidates:
        cand_joined = "\n".join(stripped_file[idx : idx + k])
        ratio = difflib.SequenceMatcher(None, target_joined, cand_joined).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_idx = idx

    if best_ratio < 0.25:
        return ""
    lo = max(0, best_idx - 1)
    hi = min(len(file_lines), best_idx + k + 2, lo + 10)
    snippet = "\n".join(f"{ln_no}: {file_lines[ln_no - 1]}" for ln_no in range(lo + 1, hi + 1))
    return f"closest lines near {path_str}:{lo + 1}-{hi}:\n{snippet}"


def _smart_dispatch_block(block: str, push_target: str | None, tools_module: Any) -> Any:
    """Dispatch [write]/[append]/[edit], rescuing unique rstrip mismatches and adding line hints."""
    with _pushd(push_target):
        res = tools_module.dispatch(block)

    if not (isinstance(res, str) and "[find] not found" in res.lower()):
        return res

    parsed = _parse_edit_block_parts(block)
    if parsed is None:
        return res
    path_str, find_text, replace_text = parsed
    target = _resolve_block_path(path_str, push_target)
    if not target.is_file():
        return res
    try:
        if target.stat().st_size > 2 * 1024 * 1024:
            return res
        content = target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return res

    file_lines = content.splitlines()
    find_lines = find_text.splitlines()
    if not find_lines or len(find_lines) > len(file_lines):
        return res

    # Stage A: rescue strictly unique trailing-whitespace differences safely.
    k = len(find_lines)
    find_rstrip = [ln.rstrip() for ln in find_lines]
    file_rstrip = [ln.rstrip() for ln in file_lines]
    match_starts = [
        i for i in range(len(file_lines) - k + 1)
        if file_rstrip[i : i + k] == find_rstrip
    ]
    if len(match_starts) == 1:
        idx = match_starts[0]
        exact_find = "\n".join(file_lines[idx : idx + k])
        rescued_block = f"[edit] {path_str}\n[find]\n{exact_find}\n[replace]\n{replace_text}\nEND"
        with _pushd(push_target):
            rescued_res = tools_module.dispatch(rescued_block)
        if isinstance(rescued_res, str) and "edited " in rescued_res.lower():
            return f"{rescued_res} [whitespace-normalized]"
        return rescued_res

    # Stage B: give closest numbered lines directly so next subturn can edit without extra read.
    snippet = _closest_file_snippet(file_lines, find_lines, path_str)
    if snippet:
        return f"{res}\n{snippet}"
    return res


def make_tool_fn(
    *,
    tools_module: Any = None,
    allow_path: str | os.PathLike[str] = DEFAULT_ALLOW_PATH,
    confirm_fn: Callable[[str], str] | None = None,
    sudo_password_fn: Callable[[], str] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> Callable[[str, AgentState], ToolExecution | None]:
    """Build a StepExecutor-compatible tool_fn normalizing tool tags and enforcing shell policy."""

    def _tool_fn(reply: str, state: AgentState) -> ToolExecution | None:
        nonlocal tools_module
        if tools_module is None:
            from gintools import tools as tools_module

        normalized = normalize_tool_syntax(reply)
        if not normalized:
            return None

        lines = _normalize_block_lines(normalized.splitlines())
        results: list[str] = []
        last_sig = ""
        action_count = 0
        max_actions_per_reply = 4
        i = 0
        while i < len(lines):
            stripped = lines[i].strip()
            active_cwd = (state.cwd or "").strip()
            push_target = active_cwd if active_cwd and os.path.isdir(active_cwd) else None

            if stripped.startswith(("[write]", "[append]", "[edit]")):
                end = _find_end_idx(lines, i + 1)
                block = "\n".join(lines[i : min(end + 1, len(lines))])
                if block == last_sig:
                    i = end + 1
                    continue
                if action_count >= max_actions_per_reply:
                    results.append("[notice: capped at 4 tool actions per turn; continue in next step]")
                    break
                last_sig = block
                action_count += 1
                res = _smart_dispatch_block(block, push_target, tools_module)
                if res is not None:
                    results.append(str(res))
                i = end + 1
                continue

            is_single_tool = (
                stripped.startswith("[tool] ")
                or stripped in ("[tool] cd", "[tool] workdir", "[tool] ls")
            )
            if is_single_tool:
                if stripped == last_sig:
                    i += 1
                    continue
                if action_count >= max_actions_per_reply:
                    results.append("[notice: capped at 4 tool actions per turn; continue in next step]")
                    break
                last_sig = stripped
                action_count += 1

            if stripped.startswith("[tool] cd ") or stripped == "[tool] cd":
                arg = stripped[10:].strip() if len(stripped) > 10 else ""
                res = change_directory(arg, state)
                _track_outcome_safe("cd", res)
                results.append(res)
                i += 1
                continue

            if stripped.startswith("[tool] workdir ") or stripped == "[tool] workdir":
                arg = stripped[15:].strip() if len(stripped) > 15 else ""
                res = change_directory(arg, state)
                _track_outcome_safe("workdir", res)
                results.append(res)
                i += 1
                continue

            if stripped.startswith("[tool] run "):
                cmd = stripped[11:].strip()
                res = execute_shell_with_policy(
                    cmd,
                    state,
                    tools_module=tools_module,
                    allow_path=allow_path,
                    confirm_fn=confirm_fn,
                    sudo_password_fn=sudo_password_fn,
                    log_fn=log_fn,
                )
                _track_outcome_safe("run", res)
                results.append(res)
                i += 1
                continue

            if stripped == "[tool] ls" or stripped.startswith("[tool] ls "):
                with _pushd(push_target):
                    clean_ls = _normalize_ls_line(stripped)
                    res = tools_module.dispatch(clean_ls)
                if res is not None:
                    results.append(str(res))
                i += 1
                continue

            if stripped.startswith("[tool] "):
                with _pushd(push_target):
                    res = tools_module.dispatch(stripped)
                if res is not None:
                    results.append(str(res))
                else:
                    verb_parts = stripped[7:].strip().split(maxsplit=1)
                    bad_verb = verb_parts[0] if verb_parts else ""
                    results.append(
                        f"error: unknown tool verb '{bad_verb}'; "
                        "use [tool] run <cmd>, read, ls, grep, cd, write, edit, or append"
                    )
            i += 1

        if not results:
            return None

        joined = "\n---\n".join(results)
        edited: list[str] = []
        seen: set[str] = set()
        for pat, text in ((_EDIT_HEADER_RE, normalized), (_EDIT_RESULT_RE, joined)):
            for m in pat.finditer(text):
                raw_p = m.group(1).strip().strip("'\"")
                if not raw_p:
                    continue
                exp_p = os.path.expanduser(raw_p)
                if not os.path.isabs(exp_p) and (state.cwd or "").strip():
                    p = str((Path(state.cwd) / exp_p).resolve())
                else:
                    p = exp_p
                if p not in seen:
                    seen.add(p)
                    edited.append(p)

        return ToolExecution(
            output=joined,
            failed=has_tool_failure(joined),
            edited_paths=edited,
        )

    return _tool_fn


def is_temp_path(path: str) -> bool:
    """Return True if path points to /tmp, /var/tmp, or system temp directory."""
    raw = (path or "").strip()
    if not raw:
        return True
    expanded = os.path.expanduser(raw)
    tmp_prefixes = ("/tmp/", "/var/tmp/", os.path.realpath("/tmp") + "/")
    sys_tmp = tempfile.gettempdir().rstrip("/") + "/"
    if expanded in ("/tmp", "/var/tmp", sys_tmp.rstrip("/")):
        return True
    return expanded.startswith(tmp_prefixes) or expanded.startswith(sys_tmp)


def filter_durable_paths(paths: Iterable[str]) -> list[str]:
    """Keep only durable (non-temp) file paths, preserving order."""
    out: list[str] = []
    seen: set[str] = set()
    for p in paths:
        cleaned = (p or "").strip()
        if cleaned and not is_temp_path(cleaned) and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


class DurableStepExecutor(StepExecutor):
    """StepExecutor subclass that filters temporary /tmp paths before syncing state.md."""

    def _persist(self, plan: dict[str, Any], verified_paths: Sequence[str] = ()) -> None:
        durable = filter_durable_paths(verified_paths)
        super()._persist(plan, verified_paths=durable)


@dataclass
class V2Runtime:
    """Convenience bundle returned by build_runtime() for CLI and integration callers."""

    state: AgentState
    server_manager: LlamaServerManager
    executor: DurableStepExecutor
    chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]]
    tool_fn: Callable[[str, AgentState], ToolExecution | None]
