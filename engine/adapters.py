"""Adapters wiring shell policy, native/legacy tool dispatch, and runtime helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import getpass
import inspect
import os
from pathlib import Path
import re
import select
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

from core.policy import _has_unsafe_tokens, _split_segments
from core.state import BASE_DIR, DATA_DIR, AgentState, atomic_write_text
from engine.sandbox import build_bwrap_argv, is_bwrap_available
from engine.chat_client import (
    DEFAULT_GRAMMAR_PATH,
    GINTOOLS_GBNF,
    ChatInterrupted,
    ContextOverflowError,
    LlamaChatError,
    _fit_messages_for_ctx,
    get_gbnf_grammar,
    get_llama_ctx,
    load_dotenv,
    make_chat_fn,
    stream_llama_chat,
)
from engine.executor import (
    StepExecutor,
    ToolExecution,
    evaluate_shell_policy,
    has_tool_failure,
)
from engine.asset_ops import dispatch_native_asset
from engine.fs_ops import dispatch_native_block_or_line, native_edit
from engine.hooks import run_hooks
from engine.lsp_ops import dispatch_native_lsp
from engine.media_ops import dispatch_native_media
from engine.memory_ops import dispatch_native_memory, track_tool_outcome
from engine.prior_art import dispatch_native_prior_art
from engine.router import RouteDecision
from engine.scout import dispatch_native_scout
from engine.server import LlamaServerManager
from engine.store_ops import dispatch_native_store
from engine.trace_log import TraceRecorder
from engine.web_ops import dispatch_native_web, reset_web_budget
from engine.tool_norm import (
    _EDIT_HEADER_RE,
    _EDIT_RESULT_RE,
    _FUNC_ALIASES,
    _TOOL_VERBS,
    _format_parsed_call,
    _rescue_malformed_tool_call,
    _xml_tool_call_to_bracket,
    find_end_idx as _find_end_idx,
    find_unclosed_heredoc,
    normalize_block_lines as _normalize_block_lines,
    normalize_tool_syntax,
    strip_control_chars,
    strip_duplicate_run_prefix,
)

DEFAULT_ALLOW_PATH = DATA_DIR / "allow.txt"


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
    return input(prompt)


def _default_sudo_password(prompt: str = "  sudo password: ") -> str:
    return getpass.getpass(prompt)


_STDLIB_SUBPROCESS_RUN = subprocess.run


def _run_subprocess_bounded(
    cmd_or_argv: str | list[str],
    *,
    shell: bool = False,
    input_text: str | None = None,
    cwd: str | None = None,
    timeout: int = 60,
    env: dict[str, str] | None = None,
) -> tuple[int, str]:
    """Run a shell/command without hanging if backgrounded (&) children inherit stdout."""
    popen_kw: dict[str, Any] = {
        "shell": shell,
        "stdin": subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "cwd": cwd,
        "start_new_session": True,
    }
    if env is not None:
        popen_kw["env"] = env
    proc = subprocess.Popen(cmd_or_argv, **popen_kw)
    if proc.stdin is not None and input_text is not None:
        try:
            proc.stdin.write(input_text.encode("utf-8"))
            proc.stdin.flush()
        except OSError:
            pass
        try:
            proc.stdin.close()
        except OSError:
            pass

    fd = proc.stdout.fileno() if proc.stdout is not None else None
    chunks: list[bytes] = []
    deadline = time.monotonic() + max(1.0, float(timeout))
    exited_at: float | None = None

    try:
        while True:
            rc = proc.poll()
            now = time.monotonic()
            if now >= deadline:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                raise subprocess.TimeoutExpired(cmd_or_argv, timeout)

            if fd is None:
                if rc is not None:
                    break
                time.sleep(0.02)
                continue

            wait_slice = min(0.05, max(0.005, deadline - now))
            readable, _, _ = select.select([fd], [], [], wait_slice)
            if readable:
                data = os.read(fd, 8192)
                if not data:
                    break
                chunks.append(data)
                continue

            if rc is not None:
                if exited_at is None:
                    exited_at = time.monotonic()
                elif (time.monotonic() - exited_at) >= 0.08:
                    # Foreground exited and pipe stayed idle; stop waiting on orphaned `&` grandchildren.
                    break
    finally:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=1.0)
        except Exception:
            pass

    rc = proc.returncode if proc.returncode is not None else 0
    out = b"".join(chunks).decode("utf-8", errors="replace").strip()
    return rc, out


def _exec_shell_cmd(
    cmd_or_argv: str | list[str],
    *,
    shell: bool = False,
    input_text: str | None = None,
    cwd: str | None = None,
    timeout: int = 60,
    env: dict[str, str] | None = None,
) -> tuple[int, str]:
    """Dispatch through stdlib-bounded runner unless tests patched subprocess.run."""
    if subprocess.run is _STDLIB_SUBPROCESS_RUN:
        return _run_subprocess_bounded(
            cmd_or_argv,
            shell=shell,
            input_text=input_text,
            cwd=cwd,
            timeout=timeout,
            env=env,
        )
    kw: dict[str, Any] = {
        "shell": shell,
        "capture_output": True,
        "text": True,
        "cwd": cwd,
        "timeout": timeout,
    }
    if env is not None:
        kw["env"] = env
    if input_text is not None:
        kw["input"] = input_text
    else:
        kw["stdin"] = subprocess.DEVNULL
    r = subprocess.run(cmd_or_argv, **kw)
    return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()


def _script_tmpdir() -> str:
    """Writable temp dir for generated shell scripts.

    On Termux/Android ``/tmp`` is root-owned and unwritable, so prefer
    ``$TMPDIR`` (Termux sets it to ``$PREFIX/tmp``), then the standard
    tempfile location, then the user's cache dir.
    """
    for cand in (os.environ.get("TMPDIR"), "/data/data/com.termux/files/usr/tmp"):
        if cand and os.path.isdir(cand) and os.access(cand, os.W_OK):
            return cand
    try:
        probe = tempfile.gettempdir()
        if probe and os.path.isdir(probe) and os.access(probe, os.W_OK):
            return probe
    except Exception:
        pass
    fallback = Path.home() / ".cache" / "prometheus" / "tmp"
    try:
        fallback.mkdir(parents=True, exist_ok=True)
        return str(fallback)
    except Exception:
        return "."


def _run_shell_native(
    cmd: str,
    *,
    cwd: str | None = None,
    sudo_pw: str | None = None,
    timeout: int = 60,
    sandbox: str = "off",
    extra_env: dict[str, str] | None = None,
) -> str:
    """Execute a shell command natively with explicit cwd (thread-safe, no os.chdir)."""
    from engine.conv_vars import safe_subprocess_env

    eff_env = safe_subprocess_env(dict(os.environ), extra_env) if extra_env else None
    target_cwd = (cwd or "").strip() or None
    if target_cwd and not os.path.isdir(target_cwd):
        return f"error: working directory does not exist: {target_cwd}"
    use_bwrap = str(sandbox or "").strip().lower() == "bwrap"
    if use_bwrap and not is_bwrap_available():
        return "error: sandbox='bwrap' requested, but 'bwrap' binary was not found on PATH"
    unclosed_delim = find_unclosed_heredoc(cmd)
    if unclosed_delim:
        return (
            f"error: unclosed heredoc '{unclosed_delim}' in shell command; "
            "use [write] <path> ... END instead"
        )

    if sudo_pw is not None:
        if use_bwrap:
            return "error: sudo is disabled while bwrap sandbox is active"
        raw_cmd = cmd.lstrip()
        if raw_cmd.startswith("sudo "):
            raw_cmd = raw_cmd[5:].lstrip()
        elif raw_cmd == "sudo":
            raw_cmd = ""
        try:
            rc, out = _exec_shell_cmd(
                ["sudo", "-S", "-k", "sh", "-c", raw_cmd],
                input_text=f"{sudo_pw}\n",
                cwd=target_cwd,
                timeout=timeout,
            )
            if rc != 0:
                return f"exit {rc}: {out[:1800] or '(no output)'}"
            return out[:3600] or "(no output)"
        except Exception as exc:
            return f"error: {exc}"

    is_multiline = ("\n" in (cmd or "")) or bool(re.search(r"<<-?\s*['\"]?[A-Za-z_]", cmd or ""))
    if is_multiline:
        script_path: str | None = None
        try:
            body = cmd if cmd.endswith("\n") else cmd + "\n"
            with tempfile.NamedTemporaryFile(
                mode="w",
                prefix="gin_run_",
                suffix=".sh",
                dir=_script_tmpdir(),
                encoding="utf-8",
                delete=False,
            ) as tf:
                tf.write(body)
                script_path = tf.name
            chk = subprocess.run(
                ["bash", "-n", script_path],
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                cwd=target_cwd,
                timeout=15,
            )
            if chk.returncode != 0:
                err = ((chk.stdout or "") + (chk.stderr or "")).strip() or "syntax check failed"
                return f"error: bash syntax check failed: {err[:1500]}"
            if use_bwrap:
                rc, out = _exec_shell_cmd(
                    build_bwrap_argv(["bash", "-s"], cwd=target_cwd),
                    input_text=body,
                    cwd=target_cwd,
                    timeout=timeout,
                    env=eff_env,
                )
            else:
                rc, out = _exec_shell_cmd(
                    ["bash", script_path],
                    cwd=target_cwd,
                    timeout=timeout,
                    env=eff_env,
                )
            if rc != 0:
                return f"exit {rc}: {out[:1800] or '(no output)'}"
            return out[:3600] or "(no output)"
        except Exception as exc:
            return f"error: {exc}"
        finally:
            if script_path and os.path.exists(script_path):
                try:
                    os.remove(script_path)
                except OSError:
                    pass

    try:
        if use_bwrap:
            rc, out = _exec_shell_cmd(
                build_bwrap_argv(["sh", "-c", cmd], cwd=target_cwd),
                cwd=target_cwd,
                timeout=timeout,
                env=eff_env,
            )
        else:
            rc, out = _exec_shell_cmd(
                cmd,
                shell=True,
                cwd=target_cwd,
                timeout=timeout,
                env=eff_env,
            )
        if rc != 0:
            return f"exit {rc}: {out[:1800] or '(no output)'}"
        return out[:3600] or "(no output)"
    except Exception as exc:
        return f"error: {exc}"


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
    emit_log = log_fn or print
    prefixes = load_allow_prefixes(allow_path)
    approved, high_risk = evaluate_shell_policy(cmd, state, allow_prefixes=prefixes)

    def _exec(pw: str | None = None) -> str:
        if tools_module is not None:
            return _run_tool_in_cwd(tools_module, cmd, state, sudo_pw=pw)
        conv_vars = getattr(state, "conv_vars", None) or None
        return _run_shell_native(
            cmd,
            cwd=(state.cwd or "").strip() or None,
            sudo_pw=pw,
            sandbox=getattr(state, "sandbox", "off"),
            extra_env=conv_vars,
        )

    if approved:
        emit_log(f"  $ {cmd}   (auto-allowed:{state.autonomy})")
        return _exec()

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
        return _exec(pw)

    if ans == "a":
        if high_risk or not save_allow_prefix(cmd, allow_path=allow_path):
            emit_log("  (high-risk, chained, or subshell command not saved to allow.txt; running once)")
        return _exec()

    if ans in ("", "y", "yes"):
        return _exec()

    emit_log("  (declined)")
    return "denied"


def _track_outcome_safe(tool_name: str, result: str) -> None:
    try:
        first_line = (result or "").split("\n", 1)[0]
        outcome = first_line[:60] if ("error:" in first_line or "exit" in first_line) else "ok"
        track_tool_outcome(tool_name, outcome, (result or "")[:100])
    except Exception:
        pass


_INSPECTION_SHELL_RE = re.compile(
    r"^(?:cd\s+\S+\s*&&\s*)?(?:cat|ls|sed|head|tail|awk|grep|rg|wc|find|stat|pwd)\b",
    re.IGNORECASE,
)


def _is_inspection_shell_cmd(cmd: str) -> bool:
    low = (cmd or "").strip().lower()
    clean_cmd = re.sub(r"\b[12]?>(?:/dev/null|&\d)|>=", " ", low)
    if not low or ">" in clean_cmd or any(tok in low for tok in ("py_compile", "unittest", "pytest", "python")):
        return False
    return bool(_INSPECTION_SHELL_RE.match(low))


def _normalize_ls_line(line: str) -> str:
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


def make_tool_fn(
    *,
    tools_module: Any = None,
    allow_path: str | os.PathLike[str] = DEFAULT_ALLOW_PATH,
    confirm_fn: Callable[[str], str] | None = None,
    sudo_password_fn: Callable[[], str] | None = None,
    log_fn: Callable[[str], None] | None = None,
    server_manager: Any = None,
    mcp_manager: Any = None,
    chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]] | None = None,
    router: Any = None,
    session_id_fn: Callable[[], str] | None = None,
    max_subturns_fn: Callable[[], int] | int | None = None,
    online_mode_fn: Callable[[], str] | None = None,
    hybrid_swarm_fn: Callable[[], bool] | None = None,
    require_vpn_fn: Callable[[], str] | None = None,
) -> Callable[[str, AgentState], ToolExecution | None]:
    """Build a StepExecutor-compatible tool_fn using native fs_ops, policy gate, and legacy fallback."""
    custom_tools = tools_module
    trace_recorder = TraceRecorder.from_env(session_id_fn=session_id_fn)

    def _trace_observe_safe(verb_name: str, action_text: str, out_text: str, cwd_val: str | None, *, is_incog: bool = False) -> None:
        if trace_recorder is None or is_incog:
            return
        try:
            trace_recorder.observe(verb_name, action_text, out_text, cwd=cwd_val)
        except Exception:
            pass

    def _track_safe(verb_name: str, result: str, *, is_incog: bool = False) -> None:
        if is_incog:
            return
        _track_outcome_safe(verb_name, result)

    def _tool_fn(reply: str, state: AgentState) -> ToolExecution | None:
        normalized = normalize_tool_syntax(reply)
        if not normalized:
            return None

        lines = _normalize_block_lines(normalized.splitlines())
        results: list[str] = []
        last_sig = ""
        action_count = 0
        only_inspections = True
        max_actions_per_reply = max(1, int(os.environ.get("GIN_MAX_TOOL_ACTIONS", "12") or 12))
        i = 0

        while i < len(lines):
            stripped = lines[i].strip()
            active_cwd = (state.cwd or "").strip()
            push_target = active_cwd if active_cwd and os.path.isdir(active_cwd) else None

            is_incog = bool(getattr(state, "incognito", False))

            def _pre_hook(verb_name: str, action_text: str) -> str | None:
                allowed, note = run_hooks(
                    "PreToolUse",
                    verb=verb_name,
                    action=action_text,
                    cwd=active_cwd or None,
                )
                if not allowed:
                    return f"error: {note}"
                return None

            def _post_hook(verb_name: str, action_text: str, out_text: str) -> str:
                _trace_observe_safe(verb_name, action_text, out_text, active_cwd or None, is_incog=is_incog)
                _, note = run_hooks(
                    "PostToolUse",
                    verb=verb_name,
                    action=action_text,
                    cwd=active_cwd or None,
                    output=out_text,
                )
                return f"{out_text}\n{note}" if note else out_text

            if stripped == "[run]" or stripped.startswith("[run] "):
                only_inspections = False
                end = _find_end_idx(lines, i + 1)
                has_end = end < len(lines) and lines[end].strip() == "END"
                if not has_end and end >= len(lines):
                    results.append(
                        "error: missing closing END for [run] block; end the block with 'END' on its own line"
                    )
                    i = end
                    continue
                head_tail = stripped[5:].strip()
                body_lines = ([head_tail] if head_tail else []) + lines[i + 1 : end]
                cmd_body = strip_duplicate_run_prefix("\n".join(body_lines).strip())
                slice_end = end + 1 if has_end else end
                if cmd_body == last_sig:
                    i = slice_end
                    continue
                if action_count >= max_actions_per_reply:
                    results.append(f"[notice: capped at {max_actions_per_reply} tool actions per turn; continue in next step]")
                    break
                last_sig = cmd_body
                action_count += 1
                unclosed_delim = find_unclosed_heredoc(cmd_body)
                if unclosed_delim:
                    res = (
                        f"error: unclosed heredoc '{unclosed_delim}' in [run] block; "
                        "use [write] <path> ... END instead"
                    )
                else:
                    blocked = _pre_hook("run", cmd_body)
                    if blocked:
                        res = blocked
                    else:
                        res = execute_shell_with_policy(
                            cmd_body,
                            state,
                            tools_module=custom_tools,
                            allow_path=allow_path,
                            confirm_fn=confirm_fn,
                            sudo_password_fn=sudo_password_fn,
                            log_fn=log_fn,
                        )
                        res = _post_hook("run", cmd_body, res)
                _track_outcome_safe("run", res)
                results.append(res)
                i = slice_end
                continue

            if stripped.startswith(("[write]", "[append]", "[edit]")):
                only_inspections = False
                end = _find_end_idx(lines, i + 1)
                has_end = end < len(lines) and lines[end].strip() == "END"
                if not has_end and end >= len(lines):
                    results.append(
                        "error: missing closing END for [write]/[edit] block; end the block with 'END' on its own line"
                    )
                    i = end
                    continue
                slice_end = end + 1 if has_end else end
                block = "\n".join(lines[i:slice_end])
                if block == last_sig:
                    i = slice_end
                    continue
                if action_count >= max_actions_per_reply:
                    results.append(f"[notice: capped at {max_actions_per_reply} tool actions per turn; continue in next step]")
                    break
                last_sig = block
                action_count += 1
                verb = stripped[1:].split("]", 1)[0].lower()
                blocked = _pre_hook(verb, block)
                if blocked:
                    _track_safe(verb, blocked, is_incog=is_incog)
                    results.append(blocked)
                elif custom_tools is None:
                    res = dispatch_native_block_or_line(block, cwd=active_cwd or None)
                    if res is not None:
                        res = _post_hook(verb, block, res)
                        _track_safe(verb, res, is_incog=is_incog)
                        results.append(res)
                else:
                    with _pushd(push_target):
                        res = custom_tools.dispatch(block)
                    if res is not None:
                        results.append(_post_hook(verb, block, str(res)))
                i = slice_end
                continue

            is_single_tool = (
                stripped.startswith("[tool] ")
                or stripped in (
                    "[tool] cd",
                    "[tool] workdir",
                    "[tool] ls",
                    "[tool] read",
                    "[tool] read_sym",
                    "[tool] refs",
                    "[tool] grep",
                    "[tool] diag",
                    "[tool] scout",
                    "[tool] swarm",
                    "[tool] prior_art",
                    "[tool] stone",
                    "[tool] philosopher_stone",
                    "[tool] preview",
                    "[tool] web",
                    "[tool] fetch",
                    "[tool] pdf-fetch",
                    "[tool] lookup",
                )
            )
            if is_single_tool:
                if stripped == last_sig:
                    i += 1
                    continue
                if action_count >= max_actions_per_reply:
                    results.append(f"[notice: capped at {max_actions_per_reply} tool actions per turn; continue in next step]")
                    break
                last_sig = stripped
                action_count += 1

            if stripped.startswith("[tool] cd ") or stripped == "[tool] cd" or stripped.startswith("[tool] workdir ") or stripped == "[tool] workdir":
                from engine.conv_vars import expand_conv_vars

                only_inspections = False
                is_wd = stripped.startswith("[tool] workdir")
                raw_cd = stripped[15:].strip() if is_wd else (stripped[10:].strip() if len(stripped) > 10 else "")
                raw_cd = expand_conv_vars(raw_cd, getattr(state, "conv_vars", None))
                dir_part = raw_cd
                chain_cmd = ""
                for sep in ("&&", ";"):
                    if sep in raw_cd:
                        dir_part, chain_cmd = raw_cd.split(sep, 1)
                        dir_part = dir_part.strip()
                        chain_cmd = chain_cmd.strip()
                        break
                cd_res = change_directory(dir_part, state)
                _track_safe("workdir" if is_wd else "cd", cd_res, is_incog=is_incog)
                if chain_cmd and not cd_res.startswith("error:"):
                    cmd_res = execute_shell_with_policy(
                        chain_cmd,
                        state,
                        tools_module=custom_tools,
                        allow_path=allow_path,
                        confirm_fn=confirm_fn,
                        sudo_password_fn=sudo_password_fn,
                        log_fn=log_fn,
                    )
                    _track_safe("run", cmd_res, is_incog=is_incog)
                    _trace_observe_safe("run", chain_cmd, cmd_res, (state.cwd or "").strip() or None, is_incog=is_incog)
                    results.append(f"{cd_res}\n{cmd_res}")
                else:
                    results.append(cd_res)
                i += 1
                continue

            if stripped.startswith("[tool] run "):
                cmd = strip_duplicate_run_prefix(stripped[11:].strip())
                if not _is_inspection_shell_cmd(cmd):
                    only_inspections = False
                unclosed_delim = find_unclosed_heredoc(cmd)
                if unclosed_delim:
                    res = (
                        f"error: unclosed heredoc '{unclosed_delim}' in [tool] run command; "
                        "use [write] <path> ... END instead"
                    )
                    _track_safe("run", res, is_incog=is_incog)
                    results.append(res)
                    i += 1
                    continue
                try:
                    # posix=False: quotes are token joins, not POSIX unescaping.
                    # Avoids false "unclosed quote" on apostrophes in words
                    # (echo don't) and adjacent quoted segments ('a'b'), while
                    # still raising ValueError on a genuinely unterminated quote.
                    shlex.split(cmd, posix=False)
                except ValueError:
                    import tempfile
                    _ts = f"{tempfile.gettempdir().rstrip('/')}/script.py"
                    res = (
                        "error: unclosed quote in [tool] run command; "
                        f"write multi-line scripts with [write] {_ts} ... END then run python3 {_ts}"
                    )
                    _track_safe("run", res, is_incog=is_incog)
                    results.append(res)
                    i += 1
                    continue
                blocked = _pre_hook("run", cmd)
                if blocked:
                    res = blocked
                else:
                    res = execute_shell_with_policy(
                        cmd,
                        state,
                        tools_module=custom_tools,
                        allow_path=allow_path,
                        confirm_fn=confirm_fn,
                        sudo_password_fn=sudo_password_fn,
                        log_fn=log_fn,
                    )
                    res = _post_hook("run", cmd, res)
                _track_safe("run", res, is_incog=is_incog)
                results.append(res)
                i += 1
                continue

            if custom_tools is None:
                from engine.conv_vars import auto_record_asset_vars, dispatch_native_var, expand_conv_vars

                tool_toks = stripped.split()
                cand_verb = tool_toks[1].split("(", 1)[0].strip().lower() if len(tool_toks) >= 2 and tool_toks[0] == "[tool]" else ""
                eff_line = (
                    expand_conv_vars(stripped, getattr(state, "conv_vars", None))
                    if cand_verb != "var"
                    else stripped
                )
                cand_arg = eff_line[len("[tool]") :].strip() if cand_verb else eff_line
                blocked = _pre_hook(cand_verb, cand_arg) if cand_verb else None
                if blocked:
                    _track_safe(cand_verb, blocked, is_incog=is_incog)
                    results.append(blocked)
                    i += 1
                    continue
                native_res = dispatch_native_var(eff_line, state=state)
                if native_res is None:
                    from engine.worker import dispatch_native_bg_task

                    native_res = dispatch_native_bg_task(eff_line, state=state, cwd=active_cwd or None)
                if native_res is None:
                    native_res = dispatch_native_block_or_line(eff_line, cwd=active_cwd or None)
                if native_res is None:
                    native_res = dispatch_native_lsp(eff_line, cwd=active_cwd or None)
                if native_res is None:
                    native_res = dispatch_native_scout(eff_line, cwd=active_cwd or None, state=state)
                if native_res is None and (eff_line == "[tool] swarm" or eff_line.startswith("[tool] swarm ")):
                    from engine.swarm import dispatch_native_swarm

                    eff_swarm_subturns: int | None = None
                    if callable(max_subturns_fn):
                        try:
                            eff_swarm_subturns = max(1, int(max_subturns_fn()))
                        except Exception:
                            eff_swarm_subturns = None
                    elif max_subturns_fn is not None:
                        eff_swarm_subturns = max(1, int(max_subturns_fn))

                    eff_online = (
                        str(online_mode_fn()).strip().lower()
                        if callable(online_mode_fn)
                        else os.environ.get("GIN_ONLINE_MODE", "offline").strip().lower()
                    )
                    eff_hyb_sw = bool(hybrid_swarm_fn()) if callable(hybrid_swarm_fn) else True
                    native_res = dispatch_native_swarm(
                        eff_line,
                        cwd=active_cwd or None,
                        state=state,
                        chat_fn=chat_fn,
                        tool_fn=_tool_fn,
                        router=router,
                        server_manager=server_manager,
                        max_subturns=eff_swarm_subturns,
                        online_mode=eff_online,
                        hybrid_swarm=eff_hyb_sw,
                    )
                if native_res is None:
                    eff_pa_online = (
                        str(online_mode_fn()).strip().lower()
                        if callable(online_mode_fn)
                        else None
                    )
                    eff_pa_vpn = (
                        str(require_vpn_fn()).strip().lower()
                        if callable(require_vpn_fn)
                        else None
                    )
                    native_res = dispatch_native_prior_art(
                        eff_line,
                        cwd=active_cwd or None,
                        online_mode=eff_pa_online,
                        require_vpn=eff_pa_vpn,
                    )
                if native_res is None:
                    native_res = dispatch_native_web(eff_line, cwd=active_cwd or None)
                if native_res is None:
                    eff_verb = cand_verb or (
                        tool_toks[0].split("(", 1)[0].strip().lower() if tool_toks else ""
                    )
                    if is_incog and eff_verb in ("remember", "recall", "forget", "note", "inv", "inventory"):
                        native_res = f"({eff_verb}: disabled in incognito mode)"
                    else:
                        native_res = dispatch_native_memory(eff_line)
                        if native_res is None:
                            native_res = dispatch_native_store(eff_line)
                if native_res is None:
                    eff_media_online = (
                        str(online_mode_fn()).strip().lower()
                        if callable(online_mode_fn)
                        else None
                    )
                    eff_media_url = getattr(server_manager, "base_url", None) if server_manager is not None else None
                    native_res = dispatch_native_media(
                        eff_line,
                        cwd=active_cwd or None,
                        base_url=eff_media_url,
                        online_mode=eff_media_online,
                    )
                if native_res is None:
                    eff_asset_online = (
                        str(online_mode_fn()).strip().lower()
                        if callable(online_mode_fn)
                        else None
                    )
                    native_res = dispatch_native_asset(
                        eff_line,
                        cwd=active_cwd or None,
                        server_manager=server_manager,
                        state=state,
                        on_progress=(lambda st: log_fn(f"  [asset] {st}...")) if log_fn is not None else None,
                        online_mode=eff_asset_online,
                    )
                    if native_res is not None:
                        auto_record_asset_vars(
                            getattr(state, "conv_vars", None),
                            cand_verb or (tool_toks[1].lower() if len(tool_toks) >= 2 else ""),
                            native_res,
                        )
                if native_res is None and mcp_manager is not None:
                    native_res = mcp_manager.dispatch_tool(eff_line)
                if native_res is not None:
                    verb = cand_verb or tool_toks[1].lower()
                    is_swarm_status = verb == "swarm" and cand_arg.lower() in ("swarm", "swarm status")
                    if verb not in ("read", "read_sym", "refs", "ls", "grep", "diag", "scout", "prior_art", "stone", "philosopher_stone") and not is_swarm_status:
                        only_inspections = False
                    native_res = _post_hook(verb, cand_arg, native_res)
                    _track_safe(verb, native_res, is_incog=is_incog)
                    results.append(native_res)
                    i += 1
                    continue

            if custom_tools is not None and (stripped == "[tool] ls" or stripped.startswith("[tool] ls ")):
                with _pushd(push_target):
                    res = custom_tools.dispatch(_normalize_ls_line(stripped))
                if res is not None:
                    results.append(str(res))
                i += 1
                continue

            if stripped.startswith("[tool] "):
                verb_chk = stripped[7:].strip().split(maxsplit=1)
                if not verb_chk or verb_chk[0].lower() not in ("read", "read_sym", "refs", "ls", "grep", "diag", "scout", "prior_art", "stone", "philosopher_stone"):
                    only_inspections = False
                res = None
                if custom_tools is not None:
                    with _pushd(push_target):
                        res = custom_tools.dispatch(stripped)
                if res is not None:
                    results.append(str(res))
                else:
                    verb_parts = stripped[7:].strip().split(maxsplit=1)
                    bad_verb = verb_parts[0] if verb_parts else ""
                    from engine.tool_registry import unknown_tool_hint

                    results.append(
                        f"error: unknown tool verb '{bad_verb}'; "
                        f"use {unknown_tool_hint()}"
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
            failed=has_tool_failure(joined, inspection_only=only_inspections),
            edited_paths=edited,
        )

    _tool_fn._trace_recorder = trace_recorder  # type: ignore[attr-defined]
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
