#!/usr/bin/env python3
"""Interactive v2 CLI entrypoint wiring state, policy, router, server, context, and executor."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import re
import select
import sys
from typing import Any

from core.policy import AUTONOMY_MODES, normalize_autonomy
from core.state import PLAN_PATH, AgentState, default_plan, load_plan, save_plan
from engine.adapters import (
    DEFAULT_ALLOW_PATH,
    ChatInterrupted,
    DurableStepExecutor,
    LlamaChatError,
    change_directory,
    get_llama_ctx,
    load_dotenv,
    make_chat_fn,
    make_tool_fn,
    strip_control_chars,
)
from engine.context import DEFAULT_STATE_PATH, compact_subturns
from engine.executor import (
    DEFAULT_OVERNIGHT_SUMMARY_PATH,
    RunResult,
    StepResult,
    has_tool_failure,
    has_unexecuted_tool_call,
)
from engine.router import ModelRouter, RouteDecision
from engine.server import LlamaServerManager, ServerError

CHAT_SYSTEM_PROMPT = (
    "You are gin, a sharp local technical assistant. Be direct, verify before claiming, "
    "and use exact bracket syntax ([tool] <verb> <arg>, [write] <path>...END, [edit] <path>...END) "
    "when tools are needed."
)

PLANNER_SYSTEM_PROMPT = (
    "You are gin in PLANNER mode. Break the goal into 3 to 7 concrete, ordered steps. "
    "Output ONLY a numbered list (1. ..., 2. ...), concise and actionable."
)


def parse_plan_steps(raw_text: str) -> list[str]:
    """Parse a numbered or bulleted planner response into clean step instructions."""
    steps: list[str] = []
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


def _build_chat_system_prompt(query: str = "", cwd: str = "") -> str:
    base = f"{CHAT_SYSTEM_PROMPT}\nCurrent working directory: {cwd}" if cwd else CHAT_SYSTEM_PROMPT
    try:
        from gintools.memory import build_system_prompt
        return build_system_prompt(base, query)
    except Exception:
        return base


def _reset_web_budget_safe() -> None:
    try:
        from gintools.web import reset_web_budget
        reset_web_budget()
    except Exception:
        pass


def _set_plan_executing_safe(active: bool) -> None:
    try:
        from gintools.tools import set_plan_executing
        set_plan_executing(active)
    except Exception:
        pass


def _close_gate_io_safe() -> None:
    try:
        from gintools.tools import close_gate_io
        close_gate_io()
    except Exception:
        pass


_STATUS_MARKERS: dict[str, str] = {
    "done": "[✓]",
    "in_progress": "[→]",
    "blocked": "[!]",
    "error": "[!]",
    "checkpointed": "[!]",
    "interrupted": "[!]",
    "capped": "[!]",
    "pending": "[·]",
    "idle": "[·]",
}


def status_marker(status: str) -> str:
    """Return a compact visual status marker for a step or run status."""
    return _STATUS_MARKERS.get((status or "").strip().lower(), "[·]")


def format_step_status_line(
    step_res: StepResult,
    total_steps: int,
    *,
    verbose: bool = False,
) -> str:
    """Render one compact status line for a completed/halted step."""
    marker = status_marker(step_res.status)
    line = (
        f"  {marker} step {step_res.step_id}/{total_steps} "
        f"| status={step_res.status} | subturns={step_res.subturns_used}"
    )
    if verbose and step_res.tier_used:
        line += f" | tier={step_res.tier_used}"
    if step_res.last_error:
        err = " ".join(step_res.last_error.split())[:100]
        line += f" | err={err}"
    return line


def _format_tool_preview(out: str, max_chars: int = 300, max_lines: int = 6) -> str:
    text = (out or "").strip()
    if not text:
        return "(no output)"
    lines = text.splitlines()
    clipped = False
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        clipped = True
    preview = "\n".join(lines)
    if len(preview) > max_chars:
        preview = preview[:max_chars].rstrip()
        clipped = True
    return f"{preview} ... [{len(text)} chars]" if clipped else preview


def parse_exec_args(arg: str) -> tuple[bool, int | None, str | None]:
    """Parse /exec arguments into (until_done, max_cycles_or_steps, error_msg)."""
    tokens = (arg or "").strip().split()
    if not tokens:
        return False, None, None

    until_done = False
    limit: int | None = None
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        low = tok.lower()
        if low in ("loop", "--until-done", "until-done"):
            until_done = True
            i += 1
            continue
        if low in ("--max-steps", "--max-cycles"):
            if i + 1 >= len(tokens):
                return False, None, f"missing value after {tok}"
            try:
                limit = max(1, int(tokens[i + 1]))
            except ValueError:
                return False, None, f"invalid integer '{tokens[i + 1]}'"
            i += 2
            continue
        if low.startswith(("--max-steps=", "--max-cycles=")):
            val = tok.split("=", 1)[1]
            try:
                limit = max(1, int(val))
            except ValueError:
                return False, None, f"invalid integer '{val}'"
            i += 1
            continue
        try:
            limit = max(1, int(tok))
            i += 1
            continue
        except ValueError:
            return False, None, "usage: /exec [loop|--until-done] [max_cycles] [--max-steps N]"

    if until_done and limit is None:
        limit = 50
    return until_done, limit, None


def _format_plan_summary(plan: dict[str, Any]) -> str:
    goal = plan.get("goal") or "(none)"
    status = plan.get("status") or "idle"
    steps = plan.get("steps") or []
    lines = [f"  {status_marker(status)} [plan] status={status} goal={goal} ({len(steps)} steps)"]
    for st in steps:
        sid = st.get("id", "?")
        st_status = st.get("status", "pending")
        attempts = st.get("attempts", 0)
        instr = st.get("instruction", "")
        err = st.get("last_error", "")
        extra = f" | err={err[:80]}" if err else ""
        lines.append(f"    {status_marker(st_status)} {sid}. (x{attempts}) {instr}{extra}")
    return "\n".join(lines)


def _drain_pasted_stdin_lines(stream: Any = None, timeout: float = 0.04) -> list[str]:
    """Read any immediately buffered continuation lines from stdin after a multi-line paste."""
    s = sys.stdin if stream is None else stream
    if s is None:
        return []
    try:
        fd = s.fileno()
    except (AttributeError, OSError, ValueError):
        return []

    extra: list[str] = []
    while True:
        try:
            ready, _, _ = select.select([fd], [], [], timeout)
        except (OSError, ValueError):
            break
        if not ready:
            break
        nxt = s.readline()
        if not nxt:
            break
        extra.append(nxt.rstrip("\r\n"))
        timeout = 0.005
    return extra


class ReplSession:
    """Owns interactive v2 REPL state, slash commands, and turn execution."""

    def __init__(
        self,
        *,
        state: AgentState | None = None,
        router: ModelRouter | None = None,
        server_manager: LlamaServerManager | None = None,
        chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]] | None = None,
        tool_fn: Callable[[str, AgentState], Any] | None = None,
        plan_path: str | os.PathLike[str] = PLAN_PATH,
        state_path: str | os.PathLike[str] = DEFAULT_STATE_PATH,
        allow_path: str | os.PathLike[str] = DEFAULT_ALLOW_PATH,
        overnight_summary_path: str | os.PathLike[str] = DEFAULT_OVERNIGHT_SUMMARY_PATH,
        show_thoughts: bool = False,
        verbose: bool = False,
        loop_backoff_seconds: float = 1.0,
        max_subturns: int = 6,
        max_chat_subturns: int = 8,
        out: Any = None,
        confirm_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.state = state or AgentState()
        self.state.autonomy = normalize_autonomy(self.state.autonomy)
        self.plan_path = Path(plan_path).expanduser()
        self.state_path = Path(state_path).expanduser()
        self.allow_path = Path(allow_path).expanduser()
        self.overnight_summary_path = Path(overnight_summary_path).expanduser()
        self.show_thoughts = show_thoughts
        self.verbose = verbose
        self._in_exec = False
        self.loop_backoff_seconds = max(0.0, float(loop_backoff_seconds))
        self.max_subturns = max_subturns
        self.max_chat_subturns = max_chat_subturns
        self.out = sys.stdout if out is None else out
        self.route_mode = "auto"
        self.prev_route_mode = "auto"

        ctx_limit = get_llama_ctx()
        self.router = router or ModelRouter(ctx_limit=ctx_limit)
        self.server_manager = server_manager or LlamaServerManager()
        self.chat_fn = chat_fn or make_chat_fn(
            self.state,
            self.server_manager,
            show_thoughts=lambda: self.show_thoughts,
            use_heartbeat=lambda: self.verbose,
            suppress_stream=lambda: self._in_exec and not self.verbose,
            stream_out=self.out,
        )
        self.tool_fn = tool_fn or make_tool_fn(
            allow_path=self.allow_path,
            confirm_fn=confirm_fn,
        )
        self.executor = DurableStepExecutor(
            chat_fn=self.chat_fn,
            tool_fn=self.tool_fn,
            router=self.router,
            server_manager=self.server_manager,
            plan_path=self.plan_path,
            state_path=self.state_path,
            max_subturns=self.max_subturns,
            ctx_limit=ctx_limit,
            on_tool=self._on_exec_tool,
        )
        if not self.state.msgs:
            self.state.msgs = [{"role": "system", "content": _build_chat_system_prompt("", self.state.cwd)}]

    def _println(self, text: str = "") -> None:
        self.out.write(f"{text}\n")
        self.out.flush()

    def _on_exec_tool(self, out: str, failed: bool) -> None:
        marker = "[!]" if failed else "[·]"
        preview = _format_tool_preview(out, max_chars=240, max_lines=4)
        self._println(f"  {marker} -> {preview}")

    def reset(self) -> None:
        """Handle /reset: reset session flags and clear conversation history."""
        self.state.reset_session_flags()
        self.state.last_gear = 0
        self.state.msgs = [{"role": "system", "content": _build_chat_system_prompt("", self.state.cwd)}]
        self.route_mode = "auto"
        self.prev_route_mode = "auto"
        self._println("  [reset] session flags and conversation history cleared (memory.md, state.md, plan.json kept)")

    def start_new_turn(self) -> None:
        """Clear per-turn tier failure state at the beginning of each new user turn."""
        self.state.failed_tiers.clear()

    def _handle_cwd_cmd(self, arg: str) -> None:
        cleaned = arg.strip()
        if not cleaned:
            self._println(f"  [cwd] {self.state.cwd}")
            return
        res = change_directory(cleaned, self.state)
        if res.startswith("error:"):
            self._println(f"  [cwd] {res}")
            return
        self._println(f"  [cwd] {self.state.cwd}")

    def _handle_autonomy_cmd(self, arg: str) -> None:
        cleaned = arg.strip().lower()
        if not cleaned:
            self._println(f"  [autonomy] current={self.state.autonomy} (options: {', '.join(AUTONOMY_MODES)})")
            return
        if cleaned not in AUTONOMY_MODES:
            self._println(f"  [autonomy] invalid '{arg}' -> use: {', '.join(AUTONOMY_MODES)}")
            return
        self.state.autonomy = normalize_autonomy(cleaned)
        self._println(f"  [autonomy] set to {self.state.autonomy}")

    def _handle_route_cmd(self, op: str, arg: str) -> None:
        if op == "/auto":
            self.route_mode = "auto"
            self.prev_route_mode = "auto"
            self.state.auto_floor = "q3"
            self.state.manual_ttl = 0
            self.state.latched_caveman = False
            self._println("  [model] auto routing enabled")
            return

        ttl = 0
        if arg.strip():
            try:
                ttl = max(0, int(arg.strip().split()[0]))
            except ValueError:
                self._println(f"  [model] invalid TTL '{arg}', using 0")

        tier_map = {"/q3": "q3", "/q4": "q4", "/caveman": "caveman"}
        new_mode = tier_map[op]
        if ttl > 0 and self.route_mode != new_mode:
            self.prev_route_mode = self.route_mode
        self.route_mode = new_mode
        self.state.manual_ttl = ttl
        self.state.tool_fail_streak = 0
        self.state.clean_tool_streak = 0
        self._println(f"  [model] locked to {new_mode} (ttl={ttl})")

    def run_plan_execution(
        self,
        *,
        max_steps: int | None = None,
        until_done: bool = False,
        max_cycles: int = 50,
    ) -> RunResult:
        plan = load_plan(self.plan_path)
        steps = plan.get("steps") or []
        if not steps:
            self._println("  [·] no plan steps found; use '/plan <goal>' first.")
            return RunResult(plan_status="idle", completed_steps=0, total_steps=0)

        if plan.get("status") == "blocked":
            plan["status"] = "active"
            for st in steps:
                if st.get("status") == "blocked":
                    st["status"] = "pending"
                    st["attempts"] = 0
            save_plan(plan, self.plan_path)

        goal = " ".join(str(plan.get("goal") or "(none)").split())[:90]
        if until_done:
            self._println(f"  [→] exec loop | goal={goal} | steps={len(steps)} | max_cycles={max_cycles}")
        else:
            step_label = f"max_steps={max_steps}" if max_steps is not None else f"steps={len(steps)}"
            self._println(f"  [→] exec | goal={goal} | {step_label}")
        if self.verbose:
            self._println(_format_plan_summary(plan))

        def _on_step(step_res: StepResult, _done: int, total: int, _plan: dict[str, Any]) -> None:
            self._println(format_step_status_line(step_res, total, verbose=self.verbose))

        _set_plan_executing_safe(True)
        self._in_exec = True
        try:
            if until_done:
                res = self.executor.run_until_done(
                    self.state,
                    plan,
                    max_cycles=max_cycles,
                    backoff_seconds=self.loop_backoff_seconds,
                    summary_path=self.overnight_summary_path,
                    on_step=_on_step,
                )
            else:
                res = self.executor.run_plan(
                    self.state,
                    plan,
                    max_steps=max_steps,
                    on_step=_on_step,
                )
        finally:
            self._in_exec = False
            _set_plan_executing_safe(False)

        reason_note = f" | {res.halted_reason}" if res.halted_reason else ""
        summary_note = f" | summary={self.overnight_summary_path}" if until_done else ""
        marker = status_marker(res.plan_status)
        self._println(
            f"  {marker} exec{' loop' if until_done else ''} | status={res.plan_status} "
            f"| {res.completed_steps}/{res.total_steps} steps{reason_note}{summary_note}"
        )
        return res

    def create_plan(self, goal: str, *, steps: list[str] | None = None) -> dict[str, Any]:
        clean_goal = goal.strip()
        parsed = [s for s in (steps or []) if s.strip()]
        if not parsed:
            decision = self.router.route(
                self.state,
                step_text=clean_goal,
                attempt=1,
                subturn=1,
                max_subturns=1,
                is_final_step=True,
                route_mode=self.route_mode,
                app_mode="planner",
            )
            planner_msgs = [
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": f"Goal: {clean_goal}"},
            ]
            try:
                reply, _ = self.chat_fn(planner_msgs, decision)
                parsed = parse_plan_steps(reply)
            except (ServerError, LlamaChatError) as exc:
                self._println(f"  [plan] planner model error ({exc}); creating single-step plan")
                parsed = []

        if not parsed:
            parsed = [clean_goal]
        plan = default_plan(goal=clean_goal, steps=parsed)
        save_plan(plan, self.plan_path)
        self._println(f"  [plan] saved {len(parsed)} steps -> {self.plan_path}")
        self._println(_format_plan_summary(plan))
        return plan

    def _run_chat_turn(self, user_text: str) -> None:
        _reset_web_budget_safe()
        sys_prompt = _build_chat_system_prompt(user_text, self.state.cwd)
        if not self.state.msgs or self.state.msgs[0].get("role") != "system":
            self.state.msgs.insert(0, {"role": "system", "content": sys_prompt})
        else:
            self.state.msgs[0]["content"] = sys_prompt
        self.state.msgs.append({"role": "user", "content": user_text})

        for subturn in range(1, self.max_chat_subturns + 1):
            try:
                decision = self.router.route(
                    self.state,
                    step_text=user_text,
                    attempt=1,
                    subturn=subturn,
                    max_subturns=self.max_chat_subturns,
                    is_final_step=False,
                    route_mode=self.route_mode,
                    app_mode="normal",
                )
            except RuntimeError as exc:
                self._println(f"  [router] {exc}")
                return

            if self.verbose:
                self._println(f"  [route -> {decision.tier} | {decision.reason}]")
            try:
                window_msgs = compact_subturns(self.state.msgs, keep_latest_results=1)
                reply, done_reason = self.chat_fn(window_msgs, decision)
            except ChatInterrupted:
                self._println("  [turn interrupted]")
                return
            except (ServerError, LlamaChatError) as exc:
                self.state.failed_tiers.add(decision.tier)
                self._println(f"  [!] server/chat error on {decision.tier}: {exc}")
                continue

            if self.route_mode != "auto" and self.state.manual_ttl > 0:
                self.state.manual_ttl -= 1
                if self.state.manual_ttl == 0:
                    self.route_mode = self.prev_route_mode
                    self.prev_route_mode = "auto"
                    if self.verbose:
                        self._println(f"  [model] manual lock expired -> {self.route_mode}")

            tool_res = self.tool_fn(reply, self.state)
            if tool_res is not None:
                out = tool_res.output if hasattr(tool_res, "output") else str(tool_res)
                failed = tool_res.failed if hasattr(tool_res, "failed") else has_tool_failure(out)
                if failed:
                    self.state.tool_fail_streak += 1
                    self.state.clean_tool_streak = 0
                    self.state.last_tool_error = (out or "").splitlines()[0][:200] if out else "tool error"
                    if self.state.tool_fail_streak >= 2:
                        self.state.latched_caveman = True
                else:
                    self.state.tool_fail_streak = 0
                    self.state.clean_tool_streak += 1
                    self.state.last_tool_error = ""

                self._println(f"  -> {_format_tool_preview(out)}")
                self.state.msgs.append({"role": "assistant", "content": reply})
                self.state.msgs.append({"role": "user", "content": f"tool result:\n{out}"})
                continue

            if has_unexecuted_tool_call(reply) and subturn < self.max_chat_subturns:
                self.state.tool_fail_streak += 1
                self.state.clean_tool_streak = 0
                self.state.last_tool_error = "unexecuted tool call"
                self.state.msgs.append({"role": "assistant", "content": reply})
                self.state.msgs.append(
                    {
                        "role": "user",
                        "content": (
                            "tool result:\nerror: tool call was not parsed or executed; "
                            "emit exact [tool] <verb> <arg> or [write]/[edit] ... END syntax."
                        ),
                    }
                )
                continue

            if reply:
                self.state.msgs.append({"role": "assistant", "content": reply})
            if done_reason == "length" and subturn < self.max_chat_subturns:
                self.state.msgs.append(
                    {"role": "user", "content": "[continue] Resume without repeating."}
                )
                continue
            return

        self._println("  [chat] subturn limit reached")

    def handle_line(self, raw_line: str) -> bool:
        """Process one user input line. Returns False when the REPL should exit."""
        raw_lines = strip_control_chars(raw_line).splitlines()
        user = "\n".join(raw_lines).strip()
        if not user:
            return True

        first_line = next((ln.strip() for ln in raw_lines if ln.strip()), "")
        low = first_line.lower()
        if low in ("/quit", "/exit", "q", "quit", "exit"):
            return False

        if low == "/reset":
            self.reset()
            return True

        if low in ("/help", "/h"):
            self._println(
                "  Commands: /autonomy <cautious|autonomous|unleashed>, /cwd [path], /plan [goal], "
                "/exec [loop|--until-done] [max_cycles], /step, /q3, /q4, /caveman, /auto, "
                "/health, /thoughts [on|off], /verbose [on|off], /reset, /quit"
            )
            return True

        if low == "/cwd" or low.startswith("/cwd "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            self._handle_cwd_cmd(arg)
            return True

        if low == "/health":
            ok = self.server_manager.check_health()
            self._println(
                f"  [health] online={ok} url={self.server_manager.base_url} "
                f"pid={self.state.active_server_pid} model={self.state.active_server_model or '-'}"
            )
            return True

        if low == "/thoughts" or low.startswith("/thoughts "):
            arg = low.split(maxsplit=1)[1].strip() if " " in low else ""
            if arg in ("on", "1", "true"):
                self.show_thoughts = True
            elif arg in ("off", "0", "false"):
                self.show_thoughts = False
            elif not arg:
                self.show_thoughts = not self.show_thoughts
            else:
                self._println("  [thoughts] usage: /thoughts [on|off]")
                return True
            self._println(f"  [thoughts] {'enabled' if self.show_thoughts else 'disabled'}")
            return True

        if low == "/verbose" or low.startswith("/verbose "):
            arg = low.split(maxsplit=1)[1].strip() if " " in low else ""
            if arg in ("on", "1", "true"):
                self.verbose = True
            elif arg in ("off", "0", "false"):
                self.verbose = False
            elif not arg:
                self.verbose = not self.verbose
            else:
                self._println("  [verbose] usage: /verbose [on|off]")
                return True
            self._println(f"  [verbose] {'enabled' if self.verbose else 'disabled'}")
            return True

        if low == "/autonomy" or low.startswith("/autonomy "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            self._handle_autonomy_cmd(arg)
            return True

        if low in ("/q3", "/q4", "/caveman", "/auto") or low.startswith(("/q3 ", "/q4 ", "/caveman ")):
            parts = user.split(maxsplit=1)
            self._handle_route_cmd(parts[0].lower(), parts[1] if len(parts) > 1 else "")
            return True

        # Start of a new active turn: clear transient per-turn failed tiers.
        self.start_new_turn()

        if low == "/plan":
            self._println(_format_plan_summary(load_plan(self.plan_path)))
            return True

        if low.startswith("/plan ") or low.startswith("plan:"):
            goal = re.sub(r"^(?:/plan\s+|plan:\s*)", "", first_line, flags=re.IGNORECASE).strip()
            pasted_steps = parse_plan_steps("\n".join(raw_lines[1:]))
            if not goal:
                self._println(_format_plan_summary(load_plan(self.plan_path)))
                return True
            self.create_plan(goal, steps=pasted_steps or None)
            return True

        if low == "/exec" or low.startswith("/exec "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            until_done, limit, err = parse_exec_args(arg)
            if err:
                self._println(f"  [!] {err}")
                return True
            if until_done:
                self.run_plan_execution(until_done=True, max_cycles=limit or 50)
            else:
                self.run_plan_execution(max_steps=limit)
            return True

        if low == "/step":
            self.run_plan_execution(max_steps=1)
            return True

        self._run_chat_turn(user)
        return True

    def shutdown(self) -> None:
        """Stop any tracked child llama-server process and close gate I/O cleanly."""
        try:
            self.server_manager.stop(self.state)
        finally:
            _close_gate_io_safe()


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    session = ReplSession()
    session._println(
        f"gintools v2 | cwd={session.state.cwd} | autonomy={session.state.autonomy} | "
        f"server={session.server_manager.base_url} | /help or /quit"
    )
    try:
        while True:
            try:
                line = input("gin> ")
            except EOFError:
                session._println("")
                break
            except KeyboardInterrupt:
                session._println("")
                break
            if line.strip().lower().startswith(("/plan ", "plan:")):
                pasted = _drain_pasted_stdin_lines()
                if pasted:
                    line = "\n".join([line, *pasted])
            try:
                if not session.handle_line(line):
                    break
            except KeyboardInterrupt:
                session._println("\n  [interrupted]")
                continue
    finally:
        session.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
