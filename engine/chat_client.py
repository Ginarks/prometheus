"""Streaming llama-server client, context fitting, and dotenv/grammar helpers."""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Callable, Iterator, Sequence
import inspect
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
from engine.remote import (
    maybe_autorotate_vpn,
    open_remote_request,
    resolve_remote_target,
    sanitize_messages_for_remote,
    should_strip_remote_memories,
)
from engine.router import RouteDecision, estimate_tokens, resolve_tier_name
from engine.server import LlamaServerManager
from engine.tool_norm import _format_parsed_call
from engine.tool_registry import build_openai_tool_schemas, gbnf_tool_verb_rule

DEFAULT_GRAMMAR_PATH = DATA_DIR / "gintools.gbnf"

GINTOOLS_GBNF = f"""
root ::= line ( "\\n" line )*
line ::= tool-line | header-line | marker-line | text-line
tool-line ::= "[tool] " tool-verb " " arg-text
tool-verb ::= {gbnf_tool_verb_rule()}
header-line ::= "[write] " path-text | "[append] " path-text | "[edit] " path-text | "[find]" | "[replace]"
marker-line ::= "END"
arg-text ::= [^\\n]+
path-text ::= [^\\n]+
text-line ::= [^\\n]+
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


_THREAD_TPS_LOCAL = threading.local()
_REASONING_EFFORT_LOCK = threading.Lock()
_REASONING_EFFORT_UNSUPPORTED: set[str] = set()
_CACHE_STATS_LOCK = threading.Lock()
_CACHE_STATS: dict[str, int] = {
    "cache_read": 0,
    "fresh_input": 0,
    "cache_write": 0,
    "calls": 0,
}


def record_prompt_cache_usage(cache_read: int = 0, fresh_input: int = 0, cache_write: int = 0) -> None:
    """Accumulate observed KV-cache token counts cleanly across local and remote turns."""
    cr = max(0, int(cache_read or 0))
    fi = max(0, int(fresh_input or 0))
    cw = max(0, int(cache_write or 0))
    if cr == 0 and fi == 0 and cw == 0:
        return
    with _CACHE_STATS_LOCK:
        _CACHE_STATS["cache_read"] += cr
        _CACHE_STATS["fresh_input"] += fi
        _CACHE_STATS["cache_write"] += cw
        _CACHE_STATS["calls"] += 1


def get_prompt_cache_stats() -> dict[str, Any]:
    """Return session prompt cache counters and weighted hit rate when cache reads > 0."""
    with _CACHE_STATS_LOCK:
        cr = _CACHE_STATS["cache_read"]
        fi = _CACHE_STATS["fresh_input"]
        cw = _CACHE_STATS["cache_write"]
        calls = _CACHE_STATS["calls"]
    denom = cr + fi + cw
    hit_rate = (cr / denom) if (cr > 0 and denom > 0) else None
    return {
        "cache_read": cr,
        "fresh_input": fi,
        "cache_write": cw,
        "total_prompt": denom,
        "calls": calls,
        "hit_rate": hit_rate,
    }


def reset_prompt_cache_stats() -> None:
    with _CACHE_STATS_LOCK:
        _CACHE_STATS["cache_read"] = 0
        _CACHE_STATS["fresh_input"] = 0
        _CACHE_STATS["cache_write"] = 0
        _CACHE_STATS["calls"] = 0


def _extract_prompt_cache_counts(chunk: dict[str, Any]) -> tuple[int, int, int] | None:
    """Extract `(cache_read, fresh_input, cache_write)` from llama.cpp `timings` or OpenAI `usage`."""
    if not isinstance(chunk, dict):
        return None
    timings = chunk.get("timings")
    if isinstance(timings, dict) and (timings.get("cache_n") is not None or timings.get("prompt_n") is not None):
        try:
            cr = max(0, int(timings.get("cache_n") or 0))
            fi = max(0, int(timings.get("prompt_n") or 0))
            if cr > 0 or fi > 0:
                return (cr, fi, 0)
        except (TypeError, ValueError):
            pass
    usage = chunk.get("usage")
    if isinstance(usage, dict):
        try:
            if any(k in usage for k in ("cache_read_input_tokens", "cache_creation_input_tokens")):
                cr = max(0, int(usage.get("cache_read_input_tokens") or 0))
                cw = max(0, int(usage.get("cache_creation_input_tokens") or 0))
                fi = max(0, int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0))
                if cr > 0 or fi > 0 or cw > 0:
                    return (cr, fi, cw)
            if usage.get("prompt_tokens") is not None:
                pt = max(0, int(usage.get("prompt_tokens") or 0))
                details = usage.get("prompt_tokens_details")
                cached = max(0, int(details.get("cached_tokens") or 0)) if isinstance(details, dict) else 0
                cr = min(pt, cached) if pt > 0 else cached
                fi = max(0, pt - cr)
                if cr > 0 or fi > 0:
                    return (cr, fi, 0)
        except (TypeError, ValueError):
            pass
    return None


@contextmanager
def thread_tps_observer(cb: Callable[[float, int, bool], None] | None) -> Iterator[None]:
    """Temporarily attach a per-thread `(tps, tokens, active)` observer for parallel Swarm soldiers."""
    prev = getattr(_THREAD_TPS_LOCAL, "on_tps", None)
    _THREAD_TPS_LOCAL.on_tps = cb
    try:
        yield
    finally:
        _THREAD_TPS_LOCAL.on_tps = prev


_DOTENV_VALUES: dict[str, str] = {}


def is_explicit_env(key: str) -> bool:
    """Return True when `key` is non-empty in os.environ and not solely from load_dotenv()."""
    raw = os.environ.get(key)
    if raw is None or not raw.strip():
        return False
    return key not in _DOTENV_VALUES or raw != _DOTENV_VALUES[key]


def load_dotenv(
    paths: Sequence[str | os.PathLike[str]] | None = None,
    *,
    override: bool = False,
) -> None:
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
            if key not in os.environ or (
                override
                and key in _DOTENV_VALUES
                and os.environ.get(key) == _DOTENV_VALUES[key]
            ):
                os.environ[key] = val
                _DOTENV_VALUES[key] = val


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


EXECUTOR_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = build_openai_tool_schemas(scope="executor")
CORE_CHAT_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = EXECUTOR_TOOL_SCHEMAS + build_openai_tool_schemas(
    scope="chat",
    include_extras=False,
)
CHAT_EXTRA_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = build_openai_tool_schemas(scope="chat", include_extras=True)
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
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    show_thoughts: bool = True,
    suppress_stream: bool = False,
    timeout: float = 45.0,
    on_first_token: Callable[[], None] | None = None,
    on_token: Callable[[str], None] | None = None,
    on_tps: Callable[[float, int, bool], None] | None = None,
    on_tool_calls: Callable[[int], None] | None = None,
    cancel_event: threading.Event | None = None,
    stream_out: Any = None,
    api_key: str = "",
    require_vpn: str = "off",
) -> tuple[str, str]:
    """Stream a /v1/chat/completions response from local llama-server or remote OpenAI API."""
    out_stream = None if (suppress_stream or on_token is not None) else (sys.stdout if stream_out is None else stream_out)
    cleaned_base = base_url.rstrip("/")
    is_remote_req = bool(api_key or require_vpn != "off")
    payload: dict[str, Any] = {
        "model": model_id or "default",
        "messages": list(messages),
        "max_tokens": int(max_tokens),
        "stream": True,
    }

    if is_remote_req:
        # NanoGPT prompt caching controls for remote affinity.
        payload["prompt_caching"] = {
            "enabled": True,
            "ttl": "1h",
        }
    if grammar and not tools and not api_key and require_vpn == "off":
        payload["grammar"] = grammar
    if temperature is not None:
        payload["temperature"] = float(temperature)
    eff_reasoning = str(reasoning_effort or "").strip().lower()
    with _REASONING_EFFORT_LOCK:
        reasoning_blocked = cleaned_base in _REASONING_EFFORT_UNSUPPORTED
    if eff_reasoning and eff_reasoning not in ("default", "off", "none", "disabled") and not reasoning_blocked:
        payload["reasoning_effort"] = eff_reasoning
    if tools:
        payload["tools"] = list(tools)
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

    url = (cleaned_base if cleaned_base.endswith("/v1") else f"{cleaned_base}/v1") + "/chat/completions"
    headers = {"Content-Type": "application/json", "User-Agent": "gintools/2.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    eff_on_tps = getattr(_THREAD_TPS_LOCAL, "on_tps", None) or on_tps
    reply = ""
    done_reason = ""
    in_thought = False
    first_tok_ts: float | None = None
    gen_chunks = 0
    last_tps_emit = 0.0
    final_tps: float | None = None
    final_tokens: int | None = None
    final_cache_counts: tuple[int, int, int] | None = None
    tc_buf: dict[int, dict[str, str]] = {}

    # stickyProvider: true for heavy remote contexts, retry once on 503 (cache consistency)
    current_sticky = True if (len(messages) > 20) else False

    def perform_request(sticky: bool):
        if is_remote_req and "prompt_caching" in payload:
            payload["prompt_caching"]["stickyProvider"] = sticky

        req_inner = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        return open_remote_request(req_inner, timeout=timeout, require_vpn=require_vpn) if is_remote_req else urllib.request.urlopen(req_inner, timeout=timeout)

    def open_with_fallbacks():
        try:
            return perform_request(current_sticky)
        except urllib.error.HTTPError as e:
            if is_remote_req and e.code == 503 and "fallback_blocked_for_cache_consistency" in getattr(e, "msg", ""):
                return perform_request(False)
            if e.code in (400, 422) and "reasoning_effort" in payload:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace")
                except OSError:
                    err_body = ""
                low_err = err_body.lower()
                is_ctx_err = any(tok in low_err for tok in ("context", "exceed", "n_ctx", "too long"))
                mentions_reasoning = "reasoning_effort" in low_err or (
                    "reasoning" in low_err and any(k in low_err for k in ("unknown", "unsupported", "invalid", "extra", "unrecognized"))
                )
                if not is_ctx_err and (mentions_reasoning or not tools):
                    try:
                        e.close()
                    except Exception:
                        pass
                    with _REASONING_EFFORT_LOCK:
                        _REASONING_EFFORT_UNSUPPORTED.add(cleaned_base)
                    payload.pop("reasoning_effort", None)
                    return perform_request(current_sticky)
                # Preserve body for outer error handler if it wasn't a reasoning_effort error.
                raise LlamaChatError(
                    (f"HTTP {e.code} context overflow: {err_body[:300]}" if is_ctx_err else f"HTTP {e.code}: {err_body[:300]}"),
                    status_code=e.code,
                ) if err_body else e
            raise

    try:
        ctx_open = open_with_fallbacks()

        with ctx_open as resp:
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
                c_counts = _extract_prompt_cache_counts(chunk)
                if c_counts is not None:
                    final_cache_counts = c_counts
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

                if (thought or content or saw_tc) and eff_on_tps is not None and first_tok_ts is not None and gen_chunks >= 2:
                    now_t = time.monotonic()
                    elapsed = now_t - first_tok_ts
                    if elapsed >= 0.15 and (now_t - last_tps_emit) >= 0.25:
                        last_tps_emit = now_t
                        try:
                            eff_on_tps(gen_chunks / elapsed, gen_chunks, True)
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
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
        raise LlamaChatError(f"LLM stream failed: {exc}") from exc
    finally:
        if final_cache_counts is not None:
            record_prompt_cache_usage(*final_cache_counts)
        if eff_on_tps is not None:
            tok_n = final_tokens if final_tokens is not None else gen_chunks
            elapsed = (time.monotonic() - first_tok_ts) if first_tok_ts is not None else 0.0
            rate = (
                final_tps
                if final_tps is not None
                else ((tok_n / elapsed) if (first_tok_ts is not None and elapsed > 0.02 and tok_n > 0) else 0.0)
            )
            try:
                eff_on_tps(rate, tok_n, False)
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
    on_route: Callable[..., None] | None = None,
    cancel_event: threading.Event | None = None,
    timeout: float | Callable[[], float] = 45.0,
    stream_out: Any = None,
    mcp_manager: Any = None,
    include_extra_tools: bool | Callable[[], bool] = True,
    online_mode: str | Callable[[], str] = "offline",
    require_vpn: str | Callable[[], str] = "mullvad",
    remote_provider: str | Callable[[], str] = "nanogpt",
    remote_lane: str | Callable[[], str] = "coding",
    remote_memory: str | Callable[[], str] = "tee",
    remote_model: str | Callable[[], str] = "",
    hybrid_swarm: bool | Callable[[], bool] = True,
    remote_swarm_model: str | Callable[[], str] = "",
    vpn_autorotate: bool | Callable[[], bool] = False,
    vpn_rotate_minutes: int | Callable[[], int] = 0,
) -> Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]]:
    """Build a StepExecutor-compatible chat_fn wired to LlamaServerManager and /v1/chat/completions."""
    tools_supported = True
    on_route_takes_4 = False
    if on_route is not None:
        try:
            sig = inspect.signature(on_route)
            params = list(sig.parameters.values())
            on_route_takes_4 = len(params) >= 4 or any(
                p.kind == inspect.Parameter.VAR_POSITIONAL for p in params
            )
        except (TypeError, ValueError):
            on_route_takes_4 = False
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
        eff_online = str(online_mode() if callable(online_mode) else online_mode or "offline")
        eff_vpn = str(require_vpn() if callable(require_vpn) else require_vpn or "mullvad")
        eff_provider = str(remote_provider() if callable(remote_provider) else remote_provider or "nanogpt")
        eff_lane = str(remote_lane() if callable(remote_lane) else remote_lane or "coding")
        eff_remote_mem = str(remote_memory() if callable(remote_memory) else remote_memory or "tee").strip().lower()
        eff_remote_model = str(remote_model() if callable(remote_model) else remote_model or "")
        eff_hybrid_swarm = bool(hybrid_swarm() if callable(hybrid_swarm) else hybrid_swarm)
        eff_swarm_model = str(remote_swarm_model() if callable(remote_swarm_model) else remote_swarm_model or "")
        eff_autorotate = bool(vpn_autorotate() if callable(vpn_autorotate) else vpn_autorotate)
        eff_rotate_mins = int(vpn_rotate_minutes() if callable(vpn_rotate_minutes) else vpn_rotate_minutes or 0)
        from engine.swarm import is_in_swarm_soldier

        remote_target = resolve_remote_target(
            decision.tier,
            online_mode=eff_online,
            require_vpn=eff_vpn,
            provider=eff_provider,
            lane=eff_lane,
            remote_model_override=eff_remote_model,
            is_swarm=is_in_swarm_soldier(),
            hybrid_swarm=eff_hybrid_swarm,
            swarm_model_override=eff_swarm_model,
        )

        if remote_target is not None:
            if not remote_target.api_key:
                raise LlamaChatError(
                    f"remote mode active ({remote_target.reason}) but no API key set "
                    "(configure GIN_REMOTE_API_KEY or NANOGPT_API_KEY in .env)"
                )
            eff_ctx = max(get_llama_ctx(), 65536)
            tok_cap = 12288
            max_tok = 3072 if decision.wrap_up else tok_cap
            margin = 1024
            sanitized_msgs, _redacted = sanitize_messages_for_remote(
                messages,
                strip_memories=should_strip_remote_memories(eff_remote_mem, remote_target.model_id),
            )
            fitted = _fit_messages_for_ctx(sanitized_msgs, ctx_limit=eff_ctx, max_tokens=max_tok, margin=margin)
            target_url = remote_target.base_url
            model_id = remote_target.model_id
            grammar = ""
            api_key = remote_target.api_key
            req_vpn = remote_target.require_vpn
            if eff_autorotate and eff_rotate_mins > 0:
                maybe_autorotate_vpn(req_vpn, autorotate=True, interval_minutes=eff_rotate_mins)
        else:
            if not (decision.wrap_up and active_tier is not None and server_manager.check_health()):
                server_manager.ensure_tier(state, decision.tier)
            live_ctx = int(getattr(server_manager, "live_n_ctx", 0) or 0)
            eff_ctx = live_ctx if live_ctx >= 1024 else get_llama_ctx()
            # Allow headroom for thinking tokens + complete multi-line file writes on >=16k contexts.
            tok_cap = 6144 if eff_ctx >= 16384 else (4096 if eff_ctx >= 12288 else 3072)
            max_tok = min(tok_cap, max(1024, eff_ctx // 4))
            if decision.wrap_up:
                wrap_cap = 3072 if eff_ctx >= 16384 else 1536
                max_tok = min(max_tok, wrap_cap)
            margin = 1536 if eff_ctx <= 8192 else 1024
            fitted = _fit_messages_for_ctx(messages, ctx_limit=eff_ctx, max_tokens=max_tok, margin=margin)
            grammar = get_gbnf_grammar()
            target_url = server_manager.base_url
            model_id = state.active_server_model or decision.model
            api_key = ""
            req_vpn = "off"

        if on_route is not None:
            try:
                eff_r = getattr(decision, "reasoning_effort", None)
                if on_route_takes_4:
                    on_route(remote_target is not None, model_id, decision.tier, eff_r)
                else:
                    on_route(remote_target is not None, model_id, decision.tier)
            except Exception:
                pass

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
        extras_enabled = bool(include_extra_tools() if callable(include_extra_tools) else include_extra_tools)
        if tool_profile in ("chat", "all", "full"):
            active_schemas = CHAT_TOOL_SCHEMAS if (extras_enabled or tool_profile == "full") else CORE_CHAT_TOOL_SCHEMAS
            active_tb = str(getattr(state, "active_toolbox", "auto") or "auto").strip()
            if active_tb and active_tb.lower() != "all":
                last_user_txt = ""
                for msg in reversed(messages):
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        c = msg.get("content")
                        if isinstance(c, str) and not c.lstrip().startswith("tool result:"):
                            last_user_txt = c
                            break
                from engine.toolboxes import filter_schemas_for_toolbox

                active_schemas = filter_schemas_for_toolbox(
                    active_schemas,
                    active_tb,
                    prompt_text=last_user_txt,
                )
        else:
            active_schemas = EXECUTOR_TOOL_SCHEMAS
        if mcp_manager is not None and tool_profile in ("chat", "all", "full"):
            extra_mcp = mcp_manager.openai_tool_schemas()
            if extra_mcp:
                active_schemas = active_schemas + extra_mcp
        saw_native_tc = False

        def _mark_native_tc(_count: int) -> None:
            nonlocal saw_native_tc
            saw_native_tc = True
            _report_tool_mode("native_tool_calls")

        def _invoke(msgs_payload: list[dict[str, Any]], tok_limit: int, allow_tools: bool) -> tuple[str, str]:
            eff_timeout = float(timeout() if callable(timeout) else timeout)
            if remote_target is not None:
                eff_timeout = max(eff_timeout, 90.0)
            res = stream_llama_chat(
                target_url,
                model_id,
                msgs_payload,
                max_tokens=tok_limit,
                grammar=grammar,
                tools=active_schemas if allow_tools else None,
                tool_choice="auto" if allow_tools else None,
                temperature=getattr(decision, "temperature", None),
                reasoning_effort=getattr(decision, "reasoning_effort", None),
                show_thoughts=thoughts_enabled,
                suppress_stream=stream_suppressed,
                timeout=eff_timeout,
                on_first_token=_mark_first,
                on_token=on_token,
                on_tps=on_tps,
                on_tool_calls=_mark_native_tc if allow_tools else None,
                cancel_event=cancel_event,
                stream_out=out_stream,
                api_key=api_key,
                require_vpn=req_vpn,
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
                low_e = str(exc).lower()
                if (
                    remote_target is not None
                    and eff_autorotate
                    and req_vpn == "mullvad"
                    and any(tok in low_e for tok in ("name resolution", "timed out", "connection refused", "[vpn-guard]", "blocked"))
                ):
                    ok_rot, _rot_msg = maybe_autorotate_vpn(req_vpn, autorotate=True, on_stall=True)
                    if ok_rot:
                        return _invoke(fitted, max_tok, use_native_tools)
                raise
        finally:
            done.set()
            got_first.set()
            if hb is not None:
                hb.join(timeout=0.2)

    return _chat
