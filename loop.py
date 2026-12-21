#!/usr/bin/env python3
import json
import os
from core.sessions import StepInterrupted
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from gintools.memory import build_system_prompt, recall_prompt_memories

_last_sigint = 0.0


try:
    import ollama
except ImportError:
    ollama = None

from gintools.plan_state import (
    PLAN_PATH,
    default_plan,
    format_prior_summaries,
    load_plan,
    mark_step_done,
    next_pending_step,
    record_step_error,
    save_plan,
)
from core.swarm import Swarm
from gintools.routing import (
    AUTO_FLOOR_Q3,
    AUTO_FLOOR_Q4,
    CASUAL_CTX,
    EXECUTOR_CTX,
    GEARS,
    IQ3_MODEL,
    Q4_MODEL,
    Q8_MODEL,
    QWEN4_LOCAL_ID,
    QWEN4_MODEL,
    classify_app_mode,
    clamp_gears,
    fit_messages_to_budget,
    handle_model_command,
    pick_gear,
    resolve_model,
    resolve_step_model,
    trim_history,
)
from gintools.routing import MODEL_CAVEMAN, MODEL_XL, MODEL_XS, TIER_PATHS
from gintools.tools import (
    close_gate_io,
    dispatch,
    reset_web_budget,
    set_plan_executing,
    set_plan_handler,
)
from core.swarm import Swarm, Agent

KEEP_ALIVE = "10m"
DEFAULT_LLAMA_URL = "http://127.0.0.1:8080"

GINTOOLS_GBNF = r"""
root ::= line ( "\n" line )*
line ::= tool-line | header-line | marker-line | text-line
tool-line ::= "[tool] " tool-verb " " arg-text
tool-verb ::= "read" | "grep" | "ls" | "run" | "remember" | "recall" | "forget" | "lookup" | "web" | "img" | "match" | "fetch" | "speak" | "see" | "inv" | "note" | "plan" | "caveman" | "pdf-fetch" | "read-aloud"
header-line ::= "[write] " path-text | "[append] " path-text | "[edit] " path-text | "[find]" | "[replace]"
marker-line ::= "END"
arg-text ::= [^\n]+
path-text ::= [^\n]+
text-line ::= [^\n]+
""".strip()

def _get_gbnf_grammar() -> str:
    enabled = os.environ.get("GIN_LLAMA_GRAMMAR", "0").strip().lower() in ("1", "true", "yes", "on")
    if not enabled:
        return ""
    custom_path = Path.home() / ".gintools" / "data" / "gintools.gbnf"
    if custom_path.is_file():
        try:
            content = custom_path.read_text(encoding="utf-8", errors="replace").strip()
            if content:
                return content
        except OSError:
            pass
    return GINTOOLS_GBNF

def _load_dotenv_file(path: Path) -> None:
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return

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


def _load_env() -> None:
    repo_env = Path(__file__).resolve().parent / ".env"
    home_env = Path.home() / ".gintools" / ".env"
    for env_path in (home_env, repo_env):
        _load_dotenv_file(env_path)


def _llama_server_online(base_url: str) -> tuple[bool, str]:
    url = base_url.rstrip("/") + "/v1/models"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "gintools/1.0"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        items = data.get("data") or []
        model_id = (items[0].get("id") if items and isinstance(items[0], dict) else "") or QWEN4_LOCAL_ID
        return True, model_id
    except Exception:
        return False, ""


def _maybe_start_llama_server(llama_url: str) -> tuple[bool, str]:
    autostart = os.environ.get("GIN_LLAMA_AUTOSTART", "0").strip().lower() in ("1", "true", "yes", "on")
    cmd_str = os.environ.get("GIN_LLAMA_CMD", "").strip()
    if not autostart or not cmd_str:
        return False, ""

    import shlex
    import subprocess

    try:
        timeout_s = max(5.0, float(os.environ.get("GIN_LLAMA_START_TIMEOUT", "30")))
    except ValueError:
        timeout_s = 30.0

    log_path = Path.home() / ".gintools/data/llama-server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [llama] starting server: {cmd_str}")
    argv = shlex.split(cmd_str)
    mmproj_path = os.environ.get("GIN_MMPROJ", "").strip()
    if mmproj_path and os.path.isfile(mmproj_path) and "--mmproj" not in argv:
        argv.extend(["--mmproj", mmproj_path])
    if os.environ.get("GIN_MMPROJ_NO_OFFLOAD", "").strip().lower() in ("1", "true", "yes", "on") and "--no-mmproj-offload" not in argv:
        argv.append("--no-mmproj-offload")

    try:
        with open(log_path, "a", encoding="utf-8") as log_f:
            subprocess.Popen(
                argv,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
    except Exception as e:
        print(f"  [llama] autostart failed: {e}")
        return False, ""

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ok, model_id = _llama_server_online(llama_url)
        if ok:
            print("  [llama] server ready")
            return True, model_id
        time.sleep(0.5)

    print(f"  [llama] timed out waiting for {llama_url} (see {log_path})")
    return False, ""


def _switch_llama_tier_model(llama_url: str, target_model: str, current_model_id: str) -> str:
    if not target_model or target_model == current_model_id:
        return current_model_id
    tier_key = "xs"
    for k, p_val in TIER_PATHS.items():
        if target_model == p_val or os.path.basename(target_model) == os.path.basename(p_val):
            tier_key = k
            break
    env_override = os.environ.get(f"GIN_LLAMA_CMD_{tier_key.upper()}", "").strip()
    base_cmd = env_override or os.environ.get("GIN_LLAMA_CMD", "").strip()
    if not base_cmd:
        return current_model_id
    import shlex
    import subprocess
    import urllib.parse

    parsed = urllib.parse.urlparse(llama_url)
    port = str(parsed.port or 8080)
    subprocess.run(["pkill", "-f", f"llama-server.*--port {port}"], check=False)
    time.sleep(0.4)
    argv = shlex.split(base_cmd)
    if not env_override and "-m" in argv:
        idx = argv.index("-m")
        if idx + 1 < len(argv):
            argv[idx + 1] = target_model
    old_autostart = os.environ.get("GIN_LLAMA_AUTOSTART")
    old_cmd = os.environ.get("GIN_LLAMA_CMD")
    os.environ["GIN_LLAMA_AUTOSTART"] = "1"
    os.environ["GIN_LLAMA_CMD"] = shlex.join(argv)
    try:
        ok, new_id = _maybe_start_llama_server(llama_url)
        return (new_id or target_model) if ok else current_model_id
    finally:
        if old_autostart is None:
            os.environ.pop("GIN_LLAMA_AUTOSTART", None)
        else:
            os.environ["GIN_LLAMA_AUTOSTART"] = old_autostart
        if old_cmd is None:
            os.environ.pop("GIN_LLAMA_CMD", None)
        else:
            os.environ["GIN_LLAMA_CMD"] = old_cmd


def _choose_backend(llama_url: str) -> tuple[str, str]:
    pref = os.environ.get("GIN_BACKEND", "auto").strip().lower()
    if pref == "ollama":
        return ("ollama", "") if ollama is not None else ("llama", "")

    llama_ok, llama_id = _llama_server_online(llama_url)
    if not llama_ok and pref in ("auto", "llama"):
        started_ok, started_id = _maybe_start_llama_server(llama_url)
        if started_ok:
            llama_ok, llama_id = True, started_id

    if pref == "llama":
        if llama_ok:
            return "llama", llama_id
        return ("ollama", "") if ollama is not None else ("llama", llama_id)

    # auto: prefer llama-server when reachable, otherwise Ollama
    if llama_ok:
        return "llama", llama_id
    if ollama is not None:
        return "ollama", ""
    return "llama", llama_id


def _extract_thought(part) -> str:
    msg = getattr(part, "message", None)
    if msg is None:
        return ""
    for attr in ("thinking", "reasoning"):
        val = getattr(msg, attr, None)
        if isinstance(val, str) and val:
            return val
    return ""


def _stream_llama_server(base_url: str, model_id: str, msgs: list[dict], max_tokens: int, show_thoughts: bool, on_first_token):
    reply = ""
    done_reason = ""
    in_thought = False
    payload = {
        "model": model_id or QWEN4_LOCAL_ID,
        "messages": msgs,
        "max_tokens": max_tokens,
        "stream": True,
    }
    grammar = _get_gbnf_grammar()
    if grammar:
        payload["grammar"] = grammar
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "gintools/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        for raw_line in resp:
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
                done_reason = ch0["finish_reason"]
            delta = ch0.get("delta") or {}
            thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if thought:
                on_first_token()
                if show_thoughts:
                    if not in_thought:
                        print("  \033[2m[thought] ", end="", flush=True)
                        in_thought = True
                    print(thought.replace("\n", "\n  "), end="", flush=True)
            content = delta.get("content") or ""
            if content:
                on_first_token()
                if in_thought:
                    print("\033[0m\n  ", end="", flush=True)
                    in_thought = False
                print(content, end="", flush=True)
                reply += content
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
    if in_thought:
        print("\033[0m", flush=True)
    print()
    return reply.strip(), done_reason or "stop"


def stream_reply(
    model,
    msgs,
    gear,
    backend="ollama",
    llama_url=DEFAULT_LLAMA_URL,
    llama_model_id=QWEN4_LOCAL_ID,
    keep_alive=KEEP_ALIVE,
    show_thoughts=True,
    swarm: Swarm = None,
):
    reply = ""
    done_reason = ""
    got_first = threading.Event()
    done = threading.Event()

    def _mark_first():
        if not got_first.is_set():
            got_first.set()
            print()

    def _heartbeat():
        start = time.monotonic()
        while not got_first.wait(timeout=2.5) and not done.is_set():
            elapsed = int(time.monotonic() - start)
            print(f"\r  [waiting on model | ctx={gear} | {elapsed}s]", end="", flush=True)
        print("\r" + " " * 52 + "\r", end="", flush=True)

    if swarm:
        active_agent = swarm.agents[swarm.active_id] if isinstance(swarm.active_id, int) else next((a for a in swarm.agents if a.id == swarm.active_id), None)
        if active_agent:
            persona_prompt = f"Current Persona: {active_agent.persona}\n\n"
            if msgs and msgs[0].get("role") == "system":
                msgs[0]["content"] = persona_prompt + msgs[0]["content"]
            else:
                msgs.insert(0, {"role": "system", "content": persona_prompt})

    hb = threading.Thread(target=_heartbeat, daemon=True)
    hb.start()
    try:
        if backend == "llama":
            try:
                llama_ctx = int(os.environ.get("GIN_LLAMA_CTX", "32768"))
            except ValueError:
                llama_ctx = 32768
            eff_ctx = max(1024, min(int(gear or llama_ctx), llama_ctx))
            max_tok = min(1536, max(384, eff_ctx // 5))
            budget_margin = 1536 if eff_ctx <= 8192 else 1024
            msgs = fit_messages_to_budget(msgs, ctx_limit=eff_ctx, max_tokens=max_tok, margin=budget_margin)
            return _stream_llama_server(
                llama_url,
                llama_model_id,
                msgs,
                max_tokens=max_tok,
                show_thoughts=show_thoughts,
                on_first_token=_mark_first,
            )

        if ollama is None:
            raise RuntimeError("ollama package not installed")

        in_thought = False
        for part in ollama.chat(
            model=model,
            messages=msgs,
            stream=True,
            keep_alive=keep_alive,
            options={"num_ctx": gear, "num_predict": 4096},
        ):
            if getattr(part, "done_reason", ""):
                done_reason = part.done_reason
            thought = _extract_thought(part)
            if thought:
                _mark_first()
                if show_thoughts:
                    if not in_thought:
                        print("  \033[2m[thought] ", end="", flush=True)
                        in_thought = True
                    print(thought.replace("\n", "\n  "), end="", flush=True)

            part_msg = getattr(part, "message", None)
            d = (getattr(part_msg, "content", "") or "") if part_msg is not None else ""
            if d:
                _mark_first()
                if in_thought:
                    print("\033[0m\n  ", end="", flush=True)
                    in_thought = False
                print(d, end="", flush=True)
                reply += d
        if in_thought:
            print("\033[0m", flush=True)
        print()
        return reply.strip(), done_reason
    except KeyboardInterrupt:
        global _last_sigint
        now = time.monotonic()
        if backend != "llama" and "in_thought" in locals() and in_thought:
            print("\033[0m", flush=True)
        if now - _last_sigint < 1.5:
            _last_sigint = 0.0
            print("\n  [double Ctrl+C - stopping turn]")
            raise StepInterrupted("double Ctrl+C")
        _last_sigint = now
        print("\n  [interrupted - press Ctrl+C again within 1.5s to stop turn, or type to clarify]")
        raise StepInterrupted("single Ctrl+C")
    finally:
        done.set()
        got_first.set()
        hb.join(timeout=0.2)


_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])|[\x00-\x08\x0b-\x1f\x7f]")
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>.*?(?:</tool_call>|$)", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL | re.IGNORECASE)
_FUNC_RE = re.compile(r"<function=([^>\s/]+)>", re.IGNORECASE)
_PARAM_RE = re.compile(
    r"<parameter=([^>\s/]+)>\s*(.*?)\s*(?:</parameter>|</invoke>|$)",
    re.DOTALL | re.IGNORECASE,
)
_SHORTHAND_TOOL_RE = re.compile(
    r"^([ \t]*)\[(run|read|ls|grep)\][ \t]+(.+)$",
    re.MULTILINE | re.IGNORECASE,
)

_TOOL_VERBS = (
    "run", "read", "ls", "grep", "lookup", "web", "img", "match",
    "fetch", "speak", "see", "inv", "note", "remember", "recall", "forget",
)


def _strip_control_chars(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text or "")


def _sanitize_reply_for_dispatch(reply: str) -> str:
    cleaned = _TOOL_CALL_TAG_RE.sub("", reply or "")
    return cleaned.strip()

def _xml_tool_call_to_bracket(match: re.Match) -> str:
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
                    except Exception:
                        args = {"arg": args}
                if isinstance(args, dict):
                    if fn_name == "write" and args.get("path") and args.get("content") is not None:
                        return f"\n[write] {str(args['path']).strip()}\n{str(args['content'])}\nEND\n"
                    if fn_name in _TOOL_VERBS:
                        val = (
                            args.get("command")
                            or args.get("cmd")
                            or args.get("path")
                            or args.get("query")
                            or args.get("terms")
                            or args.get("arg")
                            or next(iter(args.values()), "")
                        )
                        val_str = " ".join(str(val or "").split())
                        return f"\n[tool] {fn_name} {val_str}".strip() if val_str else ""
        except Exception:
            pass

    fn_m = _FUNC_RE.search(body)
    fn_name = (fn_m.group(1) if fn_m else "").strip().lower()
    params = {
        k.strip().lower(): (v or "").strip()
        for k, v in _PARAM_RE.findall(body)
    }

    if fn_name == "write" and params.get("path") and params.get("content"):
        return f"\n[write] {params['path']}\n{params['content']}\nEND\n"

    if fn_name in _TOOL_VERBS:
        val = " ".join((
            params.get("command")
            or params.get("cmd")
            or params.get("path")
            or params.get("query")
            or params.get("terms")
            or params.get("arg")
            or next(iter(params.values()), "")
        ).split())
        return f"\n[tool] {fn_name} {val}".strip() if val else ""

    if fn_name == "tool":
        for verb in _TOOL_VERBS:
            if verb in params and params[verb]:
                return f"[tool] {verb} {' '.join(params[verb].split())}"
        raw_inner = " ".join(re.sub(r"<[^>]+>", " ", body).split())
        if raw_inner:
            return f"[tool] {raw_inner}"

    return ""



_XML_JUNK_TAG_RE = re.compile(r"</?(?:function|parameter|invoke)[^>]*>", re.IGNORECASE)


def _rescue_malformed_tool_call(match: re.Match) -> str:
    converted = _xml_tool_call_to_bracket(match)
    if converted.strip():
        return converted
    raw_inner = match.group(1) or ""
    # Split concatenated tag/END sequences onto separate lines before filtering
    expanded = re.sub(r"(END|</?tool_call>|<function[^>]*>|<parameter[^>]*>|</parameter>|</function>)", r"\n\1\n", raw_inner, flags=re.IGNORECASE)
    cleaned = _XML_JUNK_TAG_RE.sub("", expanded)
    kept = []
    seen = set()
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


_BARE_FUNC_BLOCK_RE = re.compile(r"<function=[^>]+>.*?(?:</function>|</tool_call>|$)", re.DOTALL | re.IGNORECASE)


def _normalize_tool_syntax(reply: str) -> str:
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
    return normalized

def _has_tool_failure(out: str | None) -> bool:
    if not out:
        return False
    for block in out.split('\n---\n'):
        low = block.strip().lower()
        if low.startswith(("error:", "exit", "sudo failed")):
            return True
    return False

def _parse_plan_steps(raw_text: str) -> list[str]:
    steps = []
    for line in (raw_text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        m = re.match(r"^(?:step\s*\d+[:.)-]?|\d+[.)]|[-*])\s+(.+)$", s, flags=re.IGNORECASE)
        if m:
            item = " ".join(m.group(1).strip().split())
            if item:
                steps.append(item)
    return steps[:10]


def _select_initial_model(backend: str, llama_model_id: str) -> str:
    if backend == "llama":
        return llama_model_id or QWEN4_MODEL
    if ollama is None:
        return IQ3_MODEL
    try:
        resp = ollama.list()
        models = [m.model for m in (resp.models or [])]
        if not models:
            return IQ3_MODEL
        if len(models) == 1:
            return IQ3_MODEL if IQ3_MODEL in models else models[0]
        print("Available models:")
        for i, m in enumerate(models, 1):
            print(f"  {i}. {m}")
        try:
            choice = input("Select model [1]: ").strip()
        except (EOFError, KeyboardInterrupt):
            sys.exit("\nModel selection cancelled.")
        if not choice:
            return IQ3_MODEL if IQ3_MODEL in models else models[0]
        if choice.isdigit() and 1 <= int(choice) <= len(models):
            return models[int(choice) - 1]
        if choice in models:
            return choice
        sys.exit("Invalid model selection.")
    except Exception:
        return IQ3_MODEL


SYSTEM = """You are prometheus, Gin's CLI assistant on an Arch Linux machine. Home is /home/ginarks (expand ~ to that).

Tools (you may emit one or more blocks per reply when helpful):
  [tool] read <path> [start_line] [end_line]
  [tool] grep <pattern> [path]
  [tool] ls <path>
  [tool] run <command>
  [tool] remember <kind> | <key> | <content>
  [tool] recall <terms>
  [tool] forget <terms>
  [tool] lookup <title|author|isbn> <query>
  [tool] web [wiki [en|fr]] <query>
  [tool] img <query>
  [tool] match <path_under_books>
  [tool] fetch <url> [dest_path]
  [tool] speak <text or @file_path>
  [tool] see <image_path> [prompt]
  [tool] inv <add|use|find|list|rm> ...
  [tool] note <add|find|read|rm> ...
  [write] <path>
    <full content>
    END
  [append] <path>
    <lines>
    END
  [edit] <path>
    [find] <exact text to match; must occur exactly once>
    [replace] <new text>
    END

Routine for large files and projects:
- Orient cheaply first: list files or search symbols (ls, rg, grep -n) before reading large files.
- Read in slices: pass start_line and end_line (for example, 1 150) rather than dumping whole files.
- Maintain ~/.gintools/data/state.md: keep a short ## Active Plan, ## File & Symbol Map (file paths, symbols, and line ranges), and ## Key Decisions so older tool results can trim safely.
- Save durable facts, file slices, or decisions to memory.db via [tool] remember <kind> | <key> | <content> (kinds: fact, plan, file_map, decision). Use [tool] recall <terms> when looking up past notes or tool syntax.
- Before editing a block whose line numbers may have shifted, re-read that specific slice first.

Rules:
- To modify an existing file, prefer [edit] (one exact match) or [append]. Use [write] only for new files or full rewrites.
- For [edit], [find] must match existing lines including indentation and appear exactly once.
- If unsure of a tool's syntax or after a tool error, run [tool] recall tool <name> to check the format.
- If a tool is denied or fails, try again/another approach or explain clearly.
- try to use your persistent memory as much as possible over context"""

CASUAL_SYSTEM = """You are prometheus, Gin's CLI assistant on an Arch Linux machine.
Reply concisely and naturally. Only emit [tool] remember / [tool] note / [tool] inv blocks if Gin explicitly asks to store, note, or track something."""

EXECUTOR_SYSTEM = """You are prometheus executing ONE plan step on Arch Linux. Home: /home/ginarks.
Few words. Direct action only. No fluff. No filler.
End with a short 1-line result + key paths.
Never use << heredocs or quote-heavy python3 -c "..." in [tool] run; write /tmp/step.py via [write] ... END and run python3 /tmp/step.py.

Tools:
  [tool] read <path> [start_line] [end_line]
  [tool] grep <pattern> [path]
  [tool] ls <path>
  [tool] run <command>
  [tool] remember <kind> | <key> | <content>
  [tool] recall <terms>
  [tool] note <add|find|read|rm> ...
  [tool] caveman <text>
  [write] <path>\n<content>\nEND
  [edit] <path>\n[find] <exact>\n[replace] <new>\nEND"""


def _extract_step_artifacts(text: str) -> list[str]:
    paths = []
    seen = set()
    for m in re.finditer(r"(/(?:tmp|home/ginarks)/[A-Za-z0-9_./-]+)", text or ""):
        p = m.group(1).rstrip(".,:;)")
        if p not in seen:
            seen.add(p)
            paths.append(p)
    return paths[:8]


def _update_step_scratchpad(plan: dict, step_id: int, summary_text: str) -> None:
    scratch = list(plan.get("scratchpad") or [])
    artifacts = _extract_step_artifacts(summary_text)
    compact = " ".join((summary_text or "").strip().split())[:220]
    art_str = f" [paths: {', '.join(artifacts)}]" if artifacts else ""
    entry = f"Step {step_id}: {compact}{art_str}"
    scratch = [s for s in scratch if not s.startswith(f"Step {step_id}:")]
    scratch.append(entry)
    plan["scratchpad"] = scratch[-10:]


def _build_step_messages(plan: dict, step: dict, error_hint: str = "") -> list[dict]:
    prior = format_prior_summaries(plan)
    scratch = plan.get("scratchpad") or []
    prompt_parts = [
        f"Goal: {plan.get('goal') or '(unspecified)'}",
        f"Prior completed steps:\n{prior}",
    ]
    if scratch:
        prompt_parts.append("Step scratchpad (paths & key findings):\n" + "\n".join(f"- {x}" for x in scratch))
    prompt_parts.append(f"Current step (#{step['id']}): {step['instruction']}")
    if error_hint:
        prompt_parts.append(
            f"Previous attempt in this step failed:\n{error_hint}\n"
            "Fix only this step using exact gintools syntax."
        )
    return [
        {"role": "system", "content": EXECUTOR_SYSTEM},
        {"role": "user", "content": "\n\n".join(prompt_parts)},
    ]


def _compact_step_subturns(step_msgs: list[dict], keep_latest_results: int = 1) -> None:
    """Collapse older tool results inside a multi-subturn step so low-context gears stay lean."""
    result_indices = [
        idx for idx, m in enumerate(step_msgs)
        if m.get("role") == "user" and isinstance(m.get("content"), str) and m["content"].startswith("tool result:\n")
    ]
    if len(result_indices) <= keep_latest_results:
        return
    for idx in result_indices[:-keep_latest_results]:
        body = step_msgs[idx]["content"][len("tool result:\n"):]
        artifacts = _extract_step_artifacts(body)
        first_line = " ".join((body.splitlines()[0] if body.strip() else "(output)").split())[:100]
        art_note = f" [paths: {', '.join(artifacts)}]" if artifacts else ""
        step_msgs[idx] = {
            **step_msgs[idx],
            "content": f"tool result:\n[compacted {len(body)} chars: {first_line}]{art_note}",
        }


def _wipe_and_reload_context(query: str = "") -> list[dict]:
    """Wipe in-memory chat history and rebuild system prompt from fresh disk memory/state."""
    fresh_query = (query or "").strip()
    return [{"role": "system", "content": build_system_prompt(SYSTEM_BASE, fresh_query)}]


def _run_write_memory_phase(
    plan: dict,
    default_model: str,
    route_mode: str,
    auto_floor: int,
    backend: str,
    llama_url: str,
    llama_model_id: str,
) -> None:
    """Consolidate durable plan outcomes into memory/notes without saving /tmp scratch noise."""
    goal = (plan.get("goal") or "").strip()
    steps = plan.get("steps") or []
    scratch = plan.get("scratchpad") or []
    if not goal or not steps:
        return

    step_lines = []
    for s in steps:
        sid = s.get("id")
        inst = (s.get("instruction") or "").strip()
        summ = " ".join(((s.get("summary") or s.get("status") or "")).strip().split())[:180]
        step_lines.append(f"- Step {sid} ({inst}): {summ}")

    prompt_parts = [
        f"Completed Goal: {goal}",
        "Steps:\n" + "\n".join(step_lines),
    ]
    if scratch:
        prompt_parts.append("Scratchpad:\n" + "\n".join(f"- {x}" for x in scratch[-6:]))

    mem_msgs = [
        {
            "role": "system",
            "content": (
                "You are prometheus in WRITE-MEMORY consolidation mode. "
                "Review the completed plan and emit ONLY [tool] remember <kind> | <key> | <content> "
                "or [tool] note add <title> | <body> for durable decisions, verified facts, or persistent paths. "
                "Do NOT store transient /tmp scratch files or temporary intermediate steps. "
                "If nothing durable is worth saving, reply with 'NO_DURABLE_MEMORY'."
            ),
        },
        {"role": "user", "content": "\n\n".join(prompt_parts)},
    ]

    m_name, _, _, _ = resolve_step_model(
        goal,
        step_attempts=1,
        default_model=default_model,
        route_mode=route_mode,
        auto_floor=auto_floor,
    )    
    print("  [write-memory] consolidating durable outcomes...")
    try:
        reply, _ = stream_reply(
            m_name,
            mem_msgs,
            EXECUTOR_CTX,
            backend=backend,
            llama_url=llama_url,
            llama_model_id=llama_model_id,
            keep_alive=KEEP_ALIVE,
            show_thoughts=False,
            swarm=swarm if 'swarm' in globals() else None,
        )
    except Exception as e:
        print(f"  [write-memory] skipped ({e})")
        return

    out = dispatch(_normalize_tool_syntax(reply or ""))
    if out:
        preview = out if len(out) <= 300 else out[:300] + f"... [{len(out)} chars total]"
        print("  [write-memory] ->", preview)


def _run_executor_loop(
    plan: dict,
    default_model: str,
    route_mode: str,
    auto_floor: int,
    backend: str,
    llama_url: str,
    llama_model_id: str,
    show_thoughts: bool,
) -> tuple[dict, int]:
    set_plan_executing(True)
    try:
        while True:
            step = next_pending_step(plan)
            if not step:
                plan["status"] = "done"
                plan["current_step"] = 0
                save_plan(plan)
                print(f"\n  [plan complete] {plan.get('goal') or ''}")
                _run_write_memory_phase(
                    plan,
                    default_model=default_model,
                    route_mode=route_mode,
                    auto_floor=auto_floor,
                    backend=backend,
                    llama_url=llama_url,
                    llama_model_id=llama_model_id,
                )
                save_plan(plan)
                globals()["msgs"] = _wipe_and_reload_context(plan.get("goal") or globals().get("last_query", ""))
                globals()["last_gear"] = 0
                print("  [context] wiped and reloaded from memory/state")
                return plan, auto_floor

            save_plan(plan)
            step_id = step["id"]
            print(f"\n  [executor step {step_id}/{len(plan['steps'])}] {step['instruction']}")

            step_done = False
            error_hint = ""
            step_subturns = 0
            xml_retries = 0
            # Subturn cap from GIN_MAX_SUBTURNS (.env) via core.config, not hardcoded.
            try:
                from core.config import load_runtime_config
                _cfg = load_runtime_config()
                max_subturns = getattr(_cfg, "max_subturns", 14) or 14
            except Exception:
                max_subturns = 14
            step_msgs = _build_step_messages(plan, step, error_hint=error_hint)
            executed_any_tool = False

            while step_subturns < max_subturns:
                step_subturns += 1
                cur_attempts = int(step.get("attempts") or 0) + 1
                step_model, reason, auto_floor, step_latched_cave = resolve_step_model(
                    step["instruction"],
                    step_attempts=cur_attempts,
                    default_model=default_model,
                    route_mode=route_mode,
                    auto_floor=auto_floor,
                    step_subturns=step_subturns,
                    tool_fail_streak=globals().get("tool_fail_streak", 0),
                    latched_caveman=globals().get("latched_caveman", False),
                )
                globals()["latched_caveman"] = step_latched_cave
                if backend == "llama" and step_model != llama_model_id:
                    llama_model_id = _switch_llama_tier_model(llama_url, step_model, llama_model_id)                
                if error_hint and not executed_any_tool:
                    step_msgs = _build_step_messages(plan, step, error_hint=error_hint)
                print(f"  [step {step_id} attempt {cur_attempts} -> {reason}]")

                try:
                    reply, done_reason = stream_reply(
                        step_model,
                        step_msgs,
                        EXECUTOR_CTX,
                        backend=backend,
                        llama_url=llama_url,
                        llama_model_id=llama_model_id,
                        keep_alive=KEEP_ALIVE,
                        show_thoughts=show_thoughts,
                        swarm=swarm if 'swarm' in globals() else None,
                    )
                except StepInterrupted:
                    print(f"\n  [step {step_id} interrupted by user]")
                    if 'swarm' in globals() and swarm:
                        # Reconcile the active agent's branch history upon interruption
                        # to ensure consistent state recovery.
                        active_id = swarm.active_id
                        if active_id:
                            # We use the current step_msgs as the most recent history slice
                            swarm.reconcile_branches(active_id, [step_msgs])
                            save_swarm_snapshot(swarm, "current_session")
                    return plan, auto_floor
                except Exception as e:
                    err_msg = f"model error: {e}"
                    if "exceeds the available context size" in err_msg.lower():
                        _compact_step_subturns(step_msgs, keep_latest_results=0)
                        step_msgs = _build_step_messages(plan, step, error_hint="Context exceeded; compacted history.")
                        print(f"  [ctx] server rejected prompt size -> compacted step {step_id} context")
                    attempts_now = record_step_error(plan, step_id, err_msg, block_step=(cur_attempts >= 2))
                    save_plan(plan)
                    if attempts_now >= 2:
                        print(f"  [step {step_id} blocked after attempt {attempts_now}] {err_msg}")
                        return plan, auto_floor
                    error_hint = err_msg
                    print(f"  [step {step_id} retry 1/1 after error] {err_msg}")
                    continue

                reset_web_budget()
                had_xml_tool_call = bool(re.search(r"<tool_call>", reply or "", flags=re.IGNORECASE))
                sanitized_reply = _normalize_tool_syntax(reply)
                out = dispatch(sanitized_reply)
                if out is not None:
                    executed_any_tool = True
                    preview = out if len(out) <= 400 else out[:400] + f"... [{len(out)} chars total]"
                    print("  ->", preview)
                    if _has_tool_failure(out):
                        print(f"  [step {step_id} tool returned non-fatal status/miss; feeding output to model]")
                        try:
                            from gintools.memory import suggest_fixes
                            fixes = suggest_fixes(limit=2)
                            if fixes:
                                error_hint = " | ".join(f.replace("[suggest] ", "") for f in fixes)[:300]
                        except Exception:
                            pass
                    step_msgs.append({"role": "assistant", "content": sanitized_reply or reply})
                    step_msgs.append({"role": "user", "content": f"tool result:\n{out[:1200]}"})
                    _compact_step_subturns(step_msgs, keep_latest_results=1)
                    continue

                if had_xml_tool_call and not sanitized_reply:
                    xml_retries += 1
                    error_hint = (
                        "Never use <tool_call>, <function=...>, <parameter=...>, or <invoke> XML tags. "
                        "Output plain bracket lines like [tool] read <path>, [tool] run <cmd>, or "
                        "[write] <path>\n<content>\nEND."
                    )
                    if xml_retries <= 2:
                        print(f"  [step {step_id} XML-only tool call stripped -> syntax retry {xml_retries}/2]")
                        continue
                    attempts_now = record_step_error(
                        plan, step_id, "used <tool_call> XML without [tool]/[write] syntax", block_step=(cur_attempts >= 2)
                    )
                    save_plan(plan)
                    if attempts_now >= 2:
                        print(f"  [step {step_id} blocked after syntax retries]")
                        return plan, auto_floor
                    continue

                if not reply:
                    attempts_now = record_step_error(plan, step_id, "empty model reply", block_step=(cur_attempts >= 2))
                    save_plan(plan)
                    if attempts_now >= 2:
                        return plan, auto_floor
                    error_hint = "empty reply; provide concrete action or completion summary"
                    continue

                if done_reason == "length" and step_subturns < max_subturns:
                    error_hint = f"Partial output truncated:\n{reply[-500:]}"
                    continue

                mark_step_done(plan, step_id, reply)
                _update_step_scratchpad(plan, step_id, reply)
                save_plan(plan)
                print(f"  [step {step_id} done]")
                step_done = True
                break
            if not step_done:
                record_step_error(plan, step_id, "step exceeded subturn cap", block_step=True)
                save_plan(plan)
                print(f"  [step {step_id} blocked]")
                return plan, auto_floor

    finally:
        set_plan_executing(False)

_load_env()
llama_url = os.environ.get("GIN_LLAMA_SERVER_URL", DEFAULT_LLAMA_URL).strip() or DEFAULT_LLAMA_URL
BACKEND, LLAMA_MODEL_ID = _choose_backend(llama_url)
MODEL = _select_initial_model(BACKEND, LLAMA_MODEL_ID)

SYSTEM_BASE = SYSTEM
last_query = ""
msgs = [{"role": "system", "content": build_system_prompt(SYSTEM_BASE, last_query)}]
last_gear = 0

GEAR_STEP_CAPS = {
    4096: 30,
    16384: 40,
    32768: 50,
}

route_mode = "auto"
prev_route_mode = "auto"
forced_app_mode = None
show_thoughts = True
last_tool_error = False
auto_floor = AUTO_FLOOR_Q3
manual_ttl = 0
tool_fail_streak = 0
clean_tool_streak = 0
latched_caveman = False
plan_state = load_plan(PLAN_PATH)
swarm = load_swarm_snapshot("current_session")
swarm = load_swarm_snapshot("current_session")

_PREPLAN_MAX_CHARS = 1800
_PREPLAN_FILE_MAX_CHARS = 600
_TEXT_EXTS = {
    ".txt", ".md", ".py", ".sh", ".json", ".toml", ".yaml", ".yml",
    ".ini", ".cfg", ".conf", ".csv", ".log", ".html",
}


def _build_preplan_context(goal: str) -> str:
    """Read-only, bounded inspection of memory, referenced paths, and plan state before planning."""
    sections: list[str] = []

    try:
        recalled = recall_prompt_memories(goal or "", limit=4)
        if recalled:
            sections.append("Relevant memories:\n" + recalled.strip())
    except Exception:
        pass

    raw_paths = re.findall(r"(~/(?:[A-Za-z0-9_./-]+)|/(?:home/ginarks|etc|opt|srv|var/log)/[A-Za-z0-9_./-]+)", goal or "")
    seen_paths: set[str] = set()
    path_notes: list[str] = []
    for raw_p in raw_paths:
        clean_p = raw_p.rstrip(".,:;)")
        if clean_p.startswith("/tmp/"):
            continue
        exp_p = os.path.expanduser(clean_p)
        if exp_p in seen_paths:
            continue
        seen_paths.add(exp_p)
        p_obj = Path(exp_p)
        if not p_obj.exists():
            path_notes.append(f"- {clean_p}: missing")
            continue
        if p_obj.is_dir():
            try:
                entries = sorted(x.name + ("/" if x.is_dir() else "") for x in p_obj.iterdir())[:15]
                path_notes.append(f"- {clean_p}/: dir ({', '.join(entries) if entries else 'empty'})")
            except OSError as e:
                path_notes.append(f"- {clean_p}/: unreadable ({e})")
        elif p_obj.is_file():
            try:
                size = p_obj.stat().st_size
                if p_obj.suffix.lower() in _TEXT_EXTS and size <= 32768:
                    excerpt = p_obj.read_text(encoding="utf-8", errors="replace")[:_PREPLAN_FILE_MAX_CHARS].strip()
                    excerpt = " ".join(excerpt.split())
                    path_notes.append(f"- {clean_p} ({size}B): {excerpt}")
                else:
                    path_notes.append(f"- {clean_p}: file ({size}B)")
            except OSError as e:
                path_notes.append(f"- {clean_p}: unreadable ({e})")

    if path_notes:
        sections.append("Referenced paths:\n" + "\n".join(path_notes[:6]))

    try:
        prior = load_plan(PLAN_PATH)
        if prior.get("goal") and prior.get("status") not in ("", "idle"):
            sections.append(
                f"Last plan: status={prior.get('status')} | goal={prior.get('goal')[:120]}"
            )
    except Exception:
        pass

    if not sections:
        return ""
    joined = "\n\n".join(sections)
    if len(joined) > _PREPLAN_MAX_CHARS:
        joined = joined[:_PREPLAN_MAX_CHARS].rstrip() + "\n... [pre-plan context capped]"
    return joined


def _tool_plan_handler(goal: str) -> str:
    g = (goal or "").strip()
    if not g:
        return "error: [tool] plan requires a goal"
    msgs = [
        {
            "role": "system",
            "content": (
                "You are prometheus in PLANNER mode. Break the user's goal into 3 to 6 direct, non-branching "
                "execution steps using gintools syntax: "
                "[tool] fetch <url> [dest_path], [tool] read <path> [start] [end], [write] <path>...END, "
                "[edit] <path>...END, [tool] run <cmd>, [tool] speak <text or @file>, "
                "[tool] remember <kind> | <key> | <content>, [tool] recall <terms>. "
                "Do not add fallback or retry steps. Output ONLY a numbered list (1. ..., 2. ...)."
            ),
        },
        {"role": "user", "content": (
            f"Goal: {g}\n\nRead-only pre-plan context (do not treat as executed steps):\n"
            f"{_build_preplan_context(g) or '(none)'}"
        )},
    ]
    m_name, _, _ = resolve_model(
        g,
        route_mode,
        last_tool_error=last_tool_error,
        stream_error=False,
        auto_floor=max(auto_floor, AUTO_FLOOR_Q4),
        app_mode="planner",
    )
    reply, _ = stream_reply(
        m_name,
        msgs,
        4096,
        backend=BACKEND,
        llama_url=llama_url,
        llama_model_id=LLAMA_MODEL_ID,
        keep_alive=KEEP_ALIVE,
        show_thoughts=False,
    )
    steps = _parse_plan_steps(reply or "")
    if not steps:
        return (reply or "").strip() or "error: planner produced no steps"
    return "\n".join(f"{idx}. {step}" for idx, step in enumerate(steps, 1))

set_plan_handler(_tool_plan_handler)


print(
    f"Gin agent ready [backend={BACKEND}, model={MODEL}] "
    "('q' quits, '/reset', '/plan <goal>', '/exec', '/mode <casual|normal|planner|executor>', '/q3', '/q4', '/q8', '/auto')"
)
print(f"Gears: {GEARS} | keep_alive: {KEEP_ALIVE}")

def _parse_socks_host_port(raw_val: str) -> tuple[str, int] | None:
    val = (raw_val or "").strip()
    if not val:
        return None
    val = re.sub(r"^socks5h?://", "", val, flags=re.IGNORECASE).strip()
    if "/" in val:
        val = val.split("/", 1)[0].strip()
    if ":" not in val:
        return None
    host, port_str = val.rsplit(":", 1)
    host = host.strip().strip("[]")
    try:
        port = int(port_str.strip())
    except ValueError:
        return None
    if not host or not (1 <= port <= 65535):
        return None
    return host, port

def _startup_health_check():
    """Check llama.cpp and configured GINTOOLS_WEB_PROXY SOCKS endpoint at startup."""
    import socket

    health_url = llama_url.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(health_url, timeout=3) as resp:
            if resp.status == 200:
                print("  [health] llama.cpp OK")
            else:
                print(f"  [health] llama.cpp status {resp.status}")
    except Exception as e:
        print(f"  [health] llama.cpp check failed: {e}")

    proxy_raw = os.environ.get("GINTOOLS_WEB_PROXY", "").strip()
    target = _parse_socks_host_port(proxy_raw)
    if not target:
        print("  [health] GINTOOLS_WEB_PROXY not set (Tor check skipped)")
        return

    host, port = target
    try:
        with socket.create_connection((host, port), timeout=2.0):
            print(f"  [health] Tor proxy OK ({host}:{port})")
    except Exception as e:
        print(f"  [health] Tor proxy check failed ({host}:{port}): {e}")

_startup_health_check()

from core.sessions import StepInterrupted

while True:
    try:
        _raw_user = input("\n>>> ")
        user = _strip_control_chars(_raw_user).strip()
        if user == "q":
            break
        if not user:
            continue

        if user == "/reset":
            last_query = ""
            msgs = [{"role": "system", "content": build_system_prompt(SYSTEM_BASE, last_query)}]
            last_gear = 0
            last_tool_error = False
            auto_floor = AUTO_FLOOR_Q3
            manual_ttl = 0
            tool_fail_streak = 0
            clean_tool_streak = 0
            route_mode = "auto"
            forced_app_mode = None
            print("  [conversation history reset; memory.md, state.md, plan.json, and memory.db kept]")
            continue

        low_cmd = user.lower()
        if low_cmd == "/thoughts" or low_cmd.startswith("/thoughts "):
            arg = low_cmd.split(maxsplit=1)[1] if " " in low_cmd else ""
            if arg in ("on", "1", "true"):
                show_thoughts = True
            elif arg in ("off", "0", "false"):
                show_thoughts = False
            elif arg == "":
                show_thoughts = not show_thoughts
            else:
                print("  [thoughts] usage: /thoughts [on|off]")
                continue
            print(f"  [thoughts] {'enabled' if show_thoughts else 'disabled'}")
            continue

        if low_cmd in ("/help", "/h"):
            print("""
  === GINTOOLS COMMANDS ===
  /q3, /q4, /caveman  switch model tier (/q3=XS default, /q4=XL escalation, /caveman=Swift-Heretic)  
  /auto             back to auto-routing
  /mode <mode>      force app mode: casual|normal|planner|executor|auto
  /plan <goal>      create an execution plan, then run it step by step
  /reset            clear chat history (keeps memory.md, state.md, memory.db)
  /help, /h         show this list
  /stats            tool usage stats, failure patterns, fix suggestions
  q                 quit
  =========================
  Plain messages go to the model. Tools (read/ls/run/remember/etc.) are
  emitted by the model and executed automatically.
""")
            continue

    except StepInterrupted as e:
        print(f"\n  [loop] Step interrupted: {e}")
        print("  [loop] Recovering state...")
        continue

        if low_cmd == "/stats":
            try:
                from gintools.memory import get_tool_analytics, get_pattern_warnings, suggest_fixes
                analytics = get_tool_analytics()
                warnings = get_pattern_warnings(limit=5)
                fixes = suggest_fixes(limit=3)
                print("\n  === TOOL ANALYTICS ===")
                for line in analytics:
                    print("  " + line)
                print("\n  === FAILURE PATTERNS ===")
                for w in warnings:
                    print("  " + w)
                print("\n  === FIX SUGGESTIONS ===")
                for f in fixes:
                    print("  " + f)
                print()
            except Exception as e:
                print(f"  [stats error] {e}")
            continue

        if low_cmd == "/mode" or low_cmd.startswith("/mode "):
            arg = low_cmd.split(maxsplit=1)[1].strip() if " " in low_cmd else ""
            if arg in ("casual", "normal", "planner", "executor"):
                forced_app_mode = arg
                print(f"  [mode] forced to {forced_app_mode}")
            elif arg in ("auto", "clear", "off"):
                forced_app_mode = None
                print("  [mode] automatic mode classification restored")
            else:
                print("  [mode] usage: /mode <casual|normal|planner|executor|auto>")
            continue

        prior_mode = route_mode
        handled, route_mode, manual_ttl = handle_model_command(user, route_mode, manual_ttl)
        if handled:
            if route_mode == "auto":
                prev_route_mode = "auto"
                auto_floor = AUTO_FLOOR_Q3
                manual_ttl = 0
                latched_caveman = False
            elif manual_ttl > 0 and prior_mode != route_mode:
                prev_route_mode = prior_mode
            tool_fail_streak = 0
            clean_tool_streak = 0
            continue

        app_mode = classify_app_mode(
            user,
            active_plan_status=plan_state.get("status", "idle"),
            forced_mode=forced_app_mode,
        )
        print(f"  [app_mode -> {app_mode}]")

        if app_mode == "executor":
            if plan_state.get("status") not in ("active", "blocked"):
                print("  [plan] no active plan; use '/plan <goal>' or 'plan: <goal>' first.")
                continue
            if plan_state.get("status") == "blocked":
                plan_state["status"] = "active"
                for st in (plan_state.get("steps") or []):
                    if st.get("status") == "blocked":
                        st["status"] = "pending"
                        st["attempts"] = 0
                save_plan(plan_state)
            plan_state, auto_floor = _run_executor_loop(
                plan_state,
                default_model=MODEL,
                route_mode=route_mode,
                auto_floor=auto_floor,
                backend=BACKEND,
                llama_url=llama_url,
                llama_model_id=LLAMA_MODEL_ID,
                show_thoughts=show_thoughts,
            )
            continue

        if app_mode == "planner":
            goal = re.sub(r"^(?:/plan\s+|plan:\s*)", "", user, flags=re.IGNORECASE).strip() or user
            preplan_ctx = _build_preplan_context(goal)
            if preplan_ctx:
                print("  [pre-plan] loaded bounded read-only context")
            planner_msgs = [
                {
                    "role": "system",
                    "content": (
                        "You are prometheus in PLANNER mode. Break the user's goal into 3 to 7 concrete, "
                        "ordered execution steps. Output ONLY a numbered list (1. ..., 2. ...), concise and actionable. "
                        "Use existing files/paths from pre-plan context when relevant rather than recreating them blindly."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Goal: {goal}\n\nRead-only pre-plan context (reference only):\n"
                        f"{preplan_ctx or '(none)'}"
                    ),
                },
            ]
            planner_model, route_reason, auto_floor = resolve_model(
                goal,
                route_mode,
                last_tool_error=last_tool_error,
                stream_error=False,
                auto_floor=max(auto_floor, AUTO_FLOOR_Q4),
                app_mode="planner",
            )
            print(f"  [planner model -> {route_reason}]")
            plan_reply, _ = stream_reply(
                planner_model,
                planner_msgs,
                4096,
                backend=BACKEND,
                llama_url=llama_url,
                llama_model_id=LLAMA_MODEL_ID,
                keep_alive=KEEP_ALIVE,
                show_thoughts=False,
            )
            parsed_steps = _parse_plan_steps(plan_reply)
            if not parsed_steps:
                parsed_steps = [goal]
            plan_state = default_plan(goal=goal, steps=parsed_steps)
            save_plan(plan_state)
            print(f"  [plan saved -> {PLAN_PATH} ({len(parsed_steps)} steps)]")
            ans = input("  Execute plan now? [Y/n]: ").strip().lower()
            if ans in ("", "y", "yes"):
                plan_state, auto_floor = _run_executor_loop(
                    plan_state,
                    default_model=MODEL,
                    route_mode=route_mode,
                    auto_floor=auto_floor,
                    backend=BACKEND,
                    llama_url=llama_url,
                    llama_model_id=LLAMA_MODEL_ID,
                    show_thoughts=show_thoughts,
                )
            continue

        last_query = user
        if app_mode == "casual":
            msgs = [{"role": "system", "content": CASUAL_SYSTEM}, {"role": "user", "content": user}]
        else:
            msgs[0]["content"] = build_system_prompt(SYSTEM_BASE, last_query)
            msgs.append({"role": "user", "content": user})

        reset_web_budget()
        step = 0
        errors = 0
        continuations = 0
        while errors <= 3:
            if app_mode != "casual":
                trim_history(msgs)
            active_max_ctx = None
            if BACKEND == "llama":
                try:
                    active_max_ctx = int(os.environ.get("GIN_LLAMA_CTX", "32768"))
                except ValueError:
                    active_max_ctx = 32768
            gear = pick_gear(msgs, app_mode=app_mode, max_ctx=active_max_ctx)
            active_gears = clamp_gears(active_max_ctx)
            max_steps = 4 if app_mode == "casual" else GEAR_STEP_CAPS.get(gear, 40)
            if step >= max_steps:
                print(f"\n  [step cap reached for ctx={gear} ({max_steps} steps)]")
                break
            step += 1
            if gear != last_gear:
                g_idx = active_gears.index(gear) + 1 if gear in active_gears else len(active_gears)
                print(f"\n  [gear {g_idx}/{len(active_gears)} -> {gear}]")
                last_gear = gear
            active_model, route_reason, auto_floor = resolve_model(
                user,
                route_mode,
                last_tool_error=last_tool_error,
                stream_error=(errors > 0),
                auto_floor=auto_floor,
                app_mode=app_mode,
                msgs=msgs,
                ctx_limit=(active_max_ctx or gear),
                tool_fail_streak=tool_fail_streak,
                latched_caveman=latched_caveman,
            )
            if BACKEND == "llama" and active_model != LLAMA_MODEL_ID:
                LLAMA_MODEL_ID = _switch_llama_tier_model(llama_url, active_model, LLAMA_MODEL_ID)            
            if (
                route_mode == "auto"
                and app_mode != "casual"
                and not last_tool_error
                and errors == 0
                and auto_floor == AUTO_FLOOR_Q3
                and BACKEND == "ollama"
            ):
                active_model = MODEL
                route_reason = f"startup:{MODEL}"

            print(f"  [model -> {route_reason}]")
            try:
                reply, done_reason = stream_reply(
                    active_model,
                    msgs,
                    gear,
                    backend=BACKEND,
                    llama_url=llama_url,
                    llama_model_id=LLAMA_MODEL_ID,
                    keep_alive=KEEP_ALIVE,
                    show_thoughts=show_thoughts,
                )
            except Exception as e:
                err_s = str(e).lower()
                if "context size" in err_s:
                    msgs = fit_messages_to_budget(
                        msgs,
                        ctx_limit=max(1024, int(gear * 0.75)),
                        max_tokens=1024,
                        margin=256,
                    )
                    print("\n  [ctx] prompt too big -> compacted history, retrying")
                    continue
                errors += 1
                if errors >= 3:
                    print(f"  (model error: {e} - giving up after {errors} errors)")
                    break
                print(f"\n  (model error: {e} - retry {errors}/3)")
                continue

            if route_mode != "auto" and manual_ttl > 0:
                manual_ttl -= 1
                if manual_ttl == 0:
                    route_mode = prev_route_mode
                    prev_route_mode = "auto"
                    if route_mode == "auto" and not last_tool_error and errors == 0:
                        auto_floor = AUTO_FLOOR_Q3
                    print(f"  [model] lock expired - mode={route_mode}, floor={auto_floor}")
            had_xml_tool_call = bool(
                re.search(r"<tool_call>|<function=", reply or "", flags=re.IGNORECASE)
            )
            sanitized_reply = _normalize_tool_syntax(reply)
            if had_xml_tool_call and not sanitized_reply and errors < 2:
                errors += 1
                print(f"  [XML tool call stripped -> syntax retry {errors}/2]")
                msgs.append({
                    "role": "user",
                    "content": (
                        "Syntax error: never output <tool_call> XML or JSON tool blocks. "
                        "Use [tool] <verb> <arg> or [write] <path> ... END."
                    ),
                })
                continue

            out = dispatch(sanitized_reply)
            if out is not None:
                failed = _has_tool_failure(out)
                last_tool_error = failed
                if failed:
                    clean_tool_streak = 0
                    tool_fail_streak += 1
                    if tool_fail_streak >= 2 and auto_floor < AUTO_FLOOR_Q4:
                        auto_floor = AUTO_FLOOR_Q4
                    if tool_fail_streak >= 3 and tool_fail_streak % 3 == 0:
                        print(f"  [warn] {tool_fail_streak} consecutive tool failures; consider /reset or rephrasing")
                else:
                    tool_fail_streak = 0
                    if manual_ttl == 0 and auto_floor > AUTO_FLOOR_Q3:
                        clean_tool_streak += 1
                        if clean_tool_streak >= 2:
                            auto_floor = AUTO_FLOOR_Q3
                            clean_tool_streak = 0
                msgs.append({"role": "assistant", "content": reply})
                preview = out if len(out) <= 400 else out[:400] + f"... [{len(out)} chars total]"
                print("  ->", preview)
                result_msg = f"tool result:\n{out}"
                if failed:
                    try:
                        from gintools.memory import suggest_fixes
                        fixes = suggest_fixes(limit=2)
                        if fixes:
                            result_msg += "\n" + "\n".join(f for f in fixes)
                    except Exception:
                        pass
                msgs.append({"role": "user", "content": result_msg})
                continue

            if reply:
                msgs.append({"role": "assistant", "content": reply})
            if done_reason == "length" and continuations < 2:
                continuations += 1
                print("  [hit token cap - continuing]")
                msgs.append({
                    "role": "user",
                    "content": "[continue] Your last message was cut off. Resume exactly where you stopped; do not repeat anything.",
                })
                continue
            break

# Orphaned exception block removed to fix SyntaxError.
