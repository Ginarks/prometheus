"""Streaming llama-server client, context fitting, and dotenv/grammar helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from core.state import BASE_DIR, DATA_DIR, AgentState
from engine.router import RouteDecision, estimate_tokens, resolve_tier_name
from engine.server import LlamaServerManager
from engine.tool_norm import _format_parsed_call

DEFAULT_GRAMMAR_PATH = DATA_DIR / "gintools.gbnf"

GINTOOLS_GBNF = r"""
root ::= line ( "\n" line )*
line ::= tool-line | header-line | marker-line | text-line
tool-line ::= "[tool] " tool-verb " " arg-text
tool-verb ::= "read" | "read_sym" | "refs" | "grep" | "ls" | "run" | "cd" | "workdir" | "remember" | "recall" | "forget" | "lookup" | "web" | "img" | "match" | "fetch" | "speak" | "see" | "preview" | "gen_img" | "gen_3d" | "inv" | "note" | "plan" | "caveman" | "pdf-fetch" | "read-aloud"
header-line ::= "[write] " path-text | "[append] " path-text | "[edit] " path-text | "[find]" | "[replace]"
marker-line ::= "END"
arg-text ::= [^\n]+
path-text ::= [^\n]+
text-line ::= [^\n]+
""".strip()


class LlamaChatError(RuntimeError):
    """Raised when llama-server streaming fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ContextOverflowError(LlamaChatError):
    """Raised on HTTP 400 prompt/context size errors from llama-server."""


class ChatInterrupted(KeyboardInterrupt):
    """Raised when the user interrupts active model streaming."""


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
    from core.config import get_env_first

    try:
        val = int(get_env_first("GIN_LLM_CTX", "GIN_LLAMA_CTX", default="32768"))
    except ValueError:
        val = 32768
    return max(1024, val)


def get_gbnf_grammar(grammar_path: str | os.PathLike[str] = DEFAULT_GRAMMAR_PATH) -> str:
    from core.config import get_env_first

    enabled = get_env_first("GIN_LLM_GRAMMAR", "GIN_LLAMA_GRAMMAR", default="0").lower() in ("1", "true", "yes", "on")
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


def _tool_schema(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(required),
            },
        },
    }


EXECUTOR_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    _tool_schema(
        "read",
        "Read line-numbered file content.",
        {
            "path": {"type": "string"},
            "start": {"type": "integer"},
            "end": {"type": "integer"},
        },
        ("path",),
    ),
    _tool_schema(
        "read_sym",
        "Read line-numbered implementation of a class, method, or function (`Symbol` or `Class.method`).",
        {
            "path": {"type": "string"},
            "symbol": {"type": "string"},
        },
        ("path", "symbol"),
    ),
    _tool_schema(
        "refs",
        "Find AST definitions, imports, calls, and references to a symbol across the repo.",
        {"symbol": {"type": "string"}, "path": {"type": "string"}},
        ("symbol",),
    ),
    _tool_schema(
        "ls",
        "List files and sizes in a directory.",
        {"path": {"type": "string"}},
    ),
    _tool_schema(
        "grep",
        "Search regex pattern across files.",
        {"pattern": {"type": "string"}, "path": {"type": "string"}},
        ("pattern",),
    ),
    _tool_schema(
        "cd",
        "Change working directory.",
        {"path": {"type": "string"}},
        ("path",),
    ),
    _tool_schema(
        "run",
        "Run a shell command (python3 -m unittest, py_compile, CLI checks, etc.).",
        {"command": {"type": "string"}},
        ("command",),
    ),
    _tool_schema(
        "write",
        "Create or overwrite a complete file with content.",
        {"path": {"type": "string"}, "content": {"type": "string"}},
        ("path", "content"),
    ),
    _tool_schema(
        "append",
        "Append new code or text cleanly to the end of an existing file.",
        {"path": {"type": "string"}, "content": {"type": "string"}},
        ("path", "content"),
    ),
    _tool_schema(
        "edit",
        "Replace an exact unique block in a file.",
        {
            "path": {"type": "string"},
            "find": {"type": "string"},
            "replace": {"type": "string"},
        },
        ("path", "find", "replace"),
    ),
)

CHAT_EXTRA_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    _tool_schema(
        "web",
        "Search public docs or the web (e.g. 'mdn Array.map', 'pypi httpx', or plain keywords).",
        {"query": {"type": "string"}},
        ("query",),
    ),
    _tool_schema(
        "fetch",
        "Fetch and read a web page URL.",
        {"url": {"type": "string"}},
        ("url",),
    ),
    _tool_schema(
        "lookup",
        "Look up book metadata by title, author, or ISBN.",
        {"query": {"type": "string"}},
        ("query",),
    ),
    _tool_schema(
        "match",
        "Match a book cover image against OpenLibrary results.",
        {"query": {"type": "string"}},
        ("query",),
    ),
    _tool_schema(
        "img",
        "Search Wikimedia Commons public images.",
        {"query": {"type": "string"}},
        ("query",),
    ),
    _tool_schema(
        "note",
        "Manage persistent notes: 'add <title> | <body>', 'find <query>', 'read <slug>', or 'rm <slug>'.",
        {"arg": {"type": "string"}},
        ("arg",),
    ),
    _tool_schema(
        "remember",
        "Save a long-term memory entry: '<category> | <key> | <value>'.",
        {"arg": {"type": "string"}},
        ("arg",),
    ),
    _tool_schema(
        "recall",
        "Search saved long-term memories by keyword.",
        {"query": {"type": "string"}},
        ("query",),
    ),
    _tool_schema(
        "forget",
        "Delete a saved long-term memory by key or query.",
        {"arg": {"type": "string"}},
        ("arg",),
    ),
    _tool_schema(
        "inv",
        "Manage persistent inventory: 'add|use|find|list|rm <args>'.",
        {"arg": {"type": "string"}},
        ("arg",),
    ),
    _tool_schema(
        "see",
        "Inspect an image file: '<image_path> | <question>'.",
        {"arg": {"type": "string"}},
        ("arg",),
    ),
    _tool_schema(
        "speak",
        "Speak short text aloud via local TTS.",
        {"arg": {"type": "string"}},
        ("arg",),
    ),
    _tool_schema(
        "preview",
        "Render an image or .glb 3D preview inline in the user's terminal (pass path, or omit for latest asset).",
        {"path": {"type": "string"}},
        (),
    ),
    _tool_schema(
        "gen_img",
        "Generate a 2D image via configured diffusion/ComfyUI backend (yields LLM VRAM): '<prompt> | <out.png>'.",
        {"prompt": {"type": "string"}, "out": {"type": "string"}},
        ("prompt",),
    ),
    _tool_schema(
        "gen_3d",
        "Generate a 3D mesh (.glb/.stl/.obj) + preview PNG via headless Blender or GIN_3D_CMD: '<prompt_or_script> | <out.glb>'.",
        {"prompt": {"type": "string"}, "out": {"type": "string"}},
        ("prompt",),
    ),
)

CHAT_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = EXECUTOR_TOOL_SCHEMAS + CHAT_EXTRA_TOOL_SCHEMAS


def format_openai_tool_calls(
    tool_calls: Sequence[dict[str, Any]],
    *,
    truncated: bool = False,
) -> str:
    """Convert assembled OpenAI delta.tool_calls entries into canonical bracket blocks."""
    blocks: list[str] = []
    for tc in tool_calls:
        name = str(tc.get("name") or "").strip()
        raw_args = str(tc.get("arguments") or "").strip()
        if not name:
            continue
        parsed_args: dict[str, Any] | None = None
        if raw_args:
            try:
                loaded = json.loads(raw_args)
                if isinstance(loaded, dict):
                    parsed_args = loaded
            except ValueError:
                parsed_args = None
        elif not truncated:
            parsed_args = {}

        if parsed_args is not None:
            formatted = _format_parsed_call(name, parsed_args).strip()
            if formatted:
                blocks.append(formatted)
                continue

        if truncated:
            blocks.append(f"<tool_call><function={name}>{raw_args}")
        else:
            blocks.append(f"<tool_call><function={name}>{raw_args}</function></tool_call>")
    return "\n".join(blocks).strip()


def stream_llama_chat(
    base_url: str,
    model_id: str,
    messages: Sequence[dict[str, Any]],
    *,
    max_tokens: int = 1024,
    grammar: str = "",
    tools: Sequence[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    show_thoughts: bool = True,
    suppress_stream: bool = False,
    timeout: float = 45.0,
    on_first_token: Callable[[], None] | None = None,
    on_token: Callable[[str], None] | None = None,
    on_tps: Callable[[float, int, bool], None] | None = None,
    on_tool_calls: Callable[[int], None] | None = None,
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
    if grammar and not tools:
        payload["grammar"] = grammar
    if tools:
        payload["tools"] = list(tools)
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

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
    first_tok_ts: float | None = None
    gen_chunks = 0
    last_tps_emit = 0.0
    final_tps: float | None = None
    final_tokens: int | None = None
    tc_buf: dict[int, dict[str, str]] = {}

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
                timings = chunk.get("timings")
                if isinstance(timings, dict) and timings.get("predicted_per_second"):
                    try:
                        final_tps = float(timings["predicted_per_second"])
                        if timings.get("predicted_n") is not None:
                            final_tokens = int(timings["predicted_n"])
                    except (TypeError, ValueError):
                        pass
                usage = chunk.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                    try:
                        final_tokens = int(usage["completion_tokens"])
                    except (TypeError, ValueError):
                        pass
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    done_reason = str(ch0["finish_reason"])
                delta = ch0.get("delta") or {}

                thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if thought:
                    if first_tok_ts is None:
                        first_tok_ts = time.monotonic()
                    gen_chunks += 1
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
                    if first_tok_ts is None:
                        first_tok_ts = time.monotonic()
                    gen_chunks += 1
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

                tc_deltas = delta.get("tool_calls") or []
                saw_tc = False
                if isinstance(tc_deltas, list):
                    for tc in tc_deltas:
                        if not isinstance(tc, dict):
                            continue
                        try:
                            idx = int(tc.get("index", 0))
                        except (TypeError, ValueError):
                            idx = 0
                        entry = tc_buf.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc.get("id"):
                            entry["id"] = str(tc["id"])
                        fn = tc.get("function") or {}
                        if isinstance(fn, dict):
                            if fn.get("name"):
                                entry["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                entry["arguments"] += str(fn["arguments"])
                        if first_tok_ts is None:
                            first_tok_ts = time.monotonic()
                        gen_chunks += 1
                        saw_tc = True
                        if on_first_token is not None:
                            on_first_token()

                if (thought or content or saw_tc) and on_tps is not None and first_tok_ts is not None and gen_chunks >= 2:
                    now_t = time.monotonic()
                    elapsed = now_t - first_tok_ts
                    if elapsed >= 0.15 and (now_t - last_tps_emit) >= 0.25:
                        last_tps_emit = now_t
                        try:
                            on_tps(gen_chunks / elapsed, gen_chunks, True)
                        except Exception:
                            pass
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
        finally:
            try:
                exc.close()
            except Exception:
                pass
        low = body.lower()
        if exc.code == 400 and any(tok in low for tok in ("context", "exceed", "n_ctx", "too long")):
            raise ContextOverflowError(f"HTTP 400 context overflow: {body[:300]}", status_code=400) from exc
        raise LlamaChatError(f"HTTP {exc.code}: {body[:300]}", status_code=exc.code) from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise LlamaChatError(f"llama-server stream failed: {exc}") from exc
    finally:
        if on_tps is not None:
            tok_n = final_tokens if final_tokens is not None else gen_chunks
            elapsed = (time.monotonic() - first_tok_ts) if first_tok_ts is not None else 0.0
            rate = (
                final_tps
                if final_tps is not None
                else ((tok_n / elapsed) if (first_tok_ts is not None and elapsed > 0.02 and tok_n > 0) else 0.0)
            )
            try:
                on_tps(rate, tok_n, False)
            except Exception:
                pass

    if tc_buf:
        assembled = [tc_buf[k] for k in sorted(tc_buf)]
        if on_tool_calls is not None:
            try:
                on_tool_calls(len(assembled))
            except Exception:
                pass
        tool_text = format_openai_tool_calls(assembled, truncated=(done_reason == "length"))
        if tool_text:
            reply = f"{reply.rstrip()}\n{tool_text}".strip() if reply.strip() else tool_text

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
    on_tps: Callable[[float, int, bool], None] | None = None,
    on_tool_mode: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    timeout: float = 45.0,
    stream_out: Any = None,
) -> Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]]:
    """Build a StepExecutor-compatible chat_fn wired to LlamaServerManager and /v1/chat/completions."""
    tools_supported = True
    last_reported_mode: str | None = None

    def _report_tool_mode(mode: str) -> None:
        nonlocal last_reported_mode
        if on_tool_mode is None or mode == last_reported_mode:
            return
        last_reported_mode = mode
        try:
            on_tool_mode(mode)
        except Exception:
            pass

    def _chat(messages: list[dict[str, Any]], decision: RouteDecision) -> tuple[str, str]:
        nonlocal tools_supported
        if cancel_event is not None and cancel_event.is_set():
            raise ChatInterrupted("cancelled")
        thoughts_enabled = bool(show_thoughts() if callable(show_thoughts) else show_thoughts)
        heartbeat_enabled = bool(use_heartbeat() if callable(use_heartbeat) else use_heartbeat)
        stream_suppressed = bool(suppress_stream() if callable(suppress_stream) else suppress_stream)
        active_tier = resolve_tier_name(state.active_server_model)
        if not (decision.wrap_up and active_tier is not None and server_manager.check_health()):
            server_manager.ensure_tier(state, decision.tier)

        eff_ctx = get_llama_ctx()
        max_tok = min(3072, max(1024, eff_ctx // 4))
        if decision.wrap_up:
            max_tok = min(max_tok, 1536)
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

        use_native_tools = (
            tools_supported
            and bool(getattr(decision, "use_tools", False))
            and os.environ.get("GIN_NATIVE_TOOLS", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        tool_profile = str(getattr(decision, "tool_profile", "executor") or "executor").strip().lower()
        active_schemas = CHAT_TOOL_SCHEMAS if tool_profile in ("chat", "all", "full") else EXECUTOR_TOOL_SCHEMAS
        saw_native_tc = False

        def _mark_native_tc(_count: int) -> None:
            nonlocal saw_native_tc
            saw_native_tc = True
            _report_tool_mode("native_tool_calls")

        def _invoke(msgs_payload: list[dict[str, Any]], tok_limit: int, allow_tools: bool) -> tuple[str, str]:
            res = stream_llama_chat(
                server_manager.base_url,
                model_id,
                msgs_payload,
                max_tokens=tok_limit,
                grammar=grammar,
                tools=active_schemas if allow_tools else None,
                tool_choice="auto" if allow_tools else None,
                show_thoughts=thoughts_enabled,
                suppress_stream=stream_suppressed,
                timeout=timeout,
                on_first_token=_mark_first,
                on_token=on_token,
                on_tps=on_tps,
                on_tool_calls=_mark_native_tc if allow_tools else None,
                cancel_event=cancel_event,
                stream_out=out_stream,
            )
            if allow_tools and not saw_native_tc and last_reported_mode is None:
                _report_tool_mode("text_reply")
            return res

        try:
            try:
                return _invoke(fitted, max_tok, use_native_tools)
            except ContextOverflowError:
                shrunk = _fit_messages_for_ctx(
                    fitted,
                    ctx_limit=max(1024, int(eff_ctx * 0.65)),
                    max_tokens=min(max_tok, 768),
                    margin=1024,
                )
                return _invoke(shrunk, min(max_tok, 768), use_native_tools)
            except LlamaChatError as exc:
                if use_native_tools and exc.status_code == 400:
                    tools_supported = False
                    _report_tool_mode("fallback_400")
                    return _invoke(fitted, max_tok, False)
                raise
        finally:
            done.set()
            got_first.set()
            if hb is not None:
                hb.join(timeout=0.2)

    return _chat
