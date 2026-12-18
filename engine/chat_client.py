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
