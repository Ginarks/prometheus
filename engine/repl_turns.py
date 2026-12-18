"""Extracted chat turn, planner generation, and blocker recovery loops for ReplSession."""

from __future__ import annotations

from typing import Any

from core.state import AgentState
from engine.adapters import ChatInterrupted, LlamaChatError
from engine.cli_helpers import (
    PLANNER_SYSTEM_PROMPT,
    REPLANNER_SYSTEM_PROMPT,
    build_chat_system_prompt,
    format_tool_preview,
    parse_plan_steps,
    reset_web_budget_safe,
)
from engine.context import build_workspace_snapshot, compact_subturns
from engine.executor import has_tool_failure, has_unexecuted_tool_call
from engine.server import ServerError


def generate_plan_steps(session: Any, clean_goal: str) -> list[str]:
    """Use the planner tier to break clean_goal into atomic, workspace-aware steps."""
    decision = session.router.route(
        session.state,
        step_text=clean_goal,
        attempt=1,
        subturn=1,
        max_subturns=1,
        is_final_step=True,
        route_mode=session.route_mode,
        app_mode="planner",
    )
    snap = build_workspace_snapshot(session.state.cwd)
    user_content = f"Working Directory: {session.state.cwd}\nWorkspace: {snap}\nGoal: {clean_goal}" if snap else f"Goal: {clean_goal}"
    planner_msgs = [
        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    try:
        reply, _ = session.chat_fn(planner_msgs, decision)
        return parse_plan_steps(reply)
    except ChatInterrupted:
        session._println("  [plan] planner interrupted; creating single-step plan")
        return []
    except (ServerError, LlamaChatError) as exc:
        session._println(f"  [plan] planner model error ({exc}); creating single-step plan")
        return []
    finally:
        if session.async_term is not None:
            session.async_term.flush_stream()


def replan_from_blocker(
    session: Any,
    plan: dict[str, Any],
    blocked_step: dict[str, Any],
    state: AgentState,
) -> list[str] | None:
    """Ask the planner model for 2-4 recovery steps when a step blocks."""
    prompt = (
        f"Goal: {plan.get('goal')}\n"
        f"Blocked Step #{blocked_step.get('id')}: {blocked_step.get('instruction')}\n"
        f"Error: {blocked_step.get('last_error')}\n"
        f"Recent Scratchpad:\n" + "\n".join(f"- {s}" for s in (plan.get("scratchpad") or [])[-5:])
    )
    decision = session.router.route(
        state,
        step_text=prompt,
        attempt=2,
        subturn=1,
        max_subturns=1,
        is_final_step=True,
        route_mode=session.route_mode,
        app_mode="planner",
    )
    msgs = [
        {"role": "system", "content": REPLANNER_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    reply, _ = session.chat_fn(msgs, decision)
    steps = parse_plan_steps(reply)
    return steps or None


def run_chat_turn_loop(session: Any, user_text: str) -> None:
    """Execute one interactive user turn with subturn routing, compaction, and tool dispatch."""
    reset_web_budget_safe()
    sys_prompt = build_chat_system_prompt(user_text, session.state.cwd)
    if not session.state.msgs or session.state.msgs[0].get("role") != "system":
        session.state.msgs.insert(0, {"role": "system", "content": sys_prompt})
    else:
        session.state.msgs[0]["content"] = sys_prompt
    session.state.msgs.append({"role": "user", "content": user_text})

    for subturn in range(1, session.max_chat_subturns + 1):
        if session.worker.cancel_event.is_set():
            session._println("  [turn cancelled]")
            return
        try:
            decision = session.router.route(
                session.state,
                step_text=user_text,
                attempt=1,
                subturn=subturn,
                max_subturns=session.max_chat_subturns,
                is_final_step=False,
                route_mode=session.route_mode,
                app_mode="normal",
            )
        except RuntimeError as exc:
            session._println(f"  [router] {exc}")
            return

        if session.verbose:
            session._println(f"  [route -> {decision.tier} | {decision.reason}]")
        try:
            window_msgs = compact_subturns(session.state.msgs, keep_latest_results=1)
            reply, done_reason = session.chat_fn(window_msgs, decision)
        except ChatInterrupted:
            if session.async_term is not None:
                session.async_term.flush_stream()
            session._println("  [turn interrupted]")
            return
        except (ServerError, LlamaChatError) as exc:
            if session.async_term is not None:
                session.async_term.flush_stream()
            session.state.failed_tiers.add(decision.tier)
            session._println(f"  [!] server/chat error on {decision.tier}: {exc}")
            continue
        if session.async_term is not None:
            session.async_term.flush_stream()

        if session.route_mode != "auto" and session.state.manual_ttl > 0:
            session.state.manual_ttl -= 1
            if session.state.manual_ttl == 0:
                session.route_mode = session.prev_route_mode
                session.prev_route_mode = "auto"
                if session.verbose:
                    session._println(f"  [model] manual lock expired -> {session.route_mode}")

        tool_res = session.tool_fn(reply, session.state)
        if tool_res is not None:
            out = tool_res.output if hasattr(tool_res, "output") else str(tool_res)
            failed = tool_res.failed if hasattr(tool_res, "failed") else has_tool_failure(out)
            if failed:
                session.state.tool_fail_streak += 1
                session.state.clean_tool_streak = 0
                session.state.last_tool_error = (out or "").splitlines()[0][:200] if out else "tool error"
                if session.state.tool_fail_streak >= 2:
                    session.state.latched_caveman = True
            else:
                session.state.tool_fail_streak = 0
                session.state.clean_tool_streak += 1
                session.state.last_tool_error = ""

            session._println(f"  -> {format_tool_preview(out)}")
            session.state.msgs.append({"role": "assistant", "content": reply})
            session.state.msgs.append({"role": "user", "content": f"tool result:\n{out}"})
            continue

        if has_unexecuted_tool_call(reply) and subturn < session.max_chat_subturns:
            session.state.tool_fail_streak += 1
            session.state.clean_tool_streak = 0
            session.state.last_tool_error = "unexecuted tool call"
            session.state.msgs.append({"role": "assistant", "content": reply})
            session.state.msgs.append(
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
            session.state.msgs.append({"role": "assistant", "content": reply})
        if done_reason == "length" and subturn < session.max_chat_subturns:
            session.state.msgs.append(
                {"role": "user", "content": "[continue] Resume without repeating."}
            )
            continue
        return

    session._println("  [chat] subturn limit reached")
