"""Stateless-per-step self-driving executor backed by AgentState, router, and server."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any

from core.policy import normalize_autonomy
from core.state import PLAN_PATH, AgentState, load_plan, save_plan
from engine.context import (
    DEFAULT_STATE_PATH,
    build_state_card,
    build_step_messages,
    extract_status_and_errors,
)
from engine.fs_ops import before_write_hook
from engine.snapshots import UndoStore
from engine.plan_ops import (
    DEFAULT_OVERNIGHT_SUMMARY_PATH,
    ChatFn,
    RunResult,
    StepResult,
    ToolExecution,
    ToolFn,
    VerifyFn,
    _append_scratchpad,
    _extract_edited_paths,
    _extract_lookup_notes,
    _finalize_step_done,
    _record_step_failure,
    _step_deliverables_present,
    default_verify_paths,
    discover_related_tests,
    evaluate_shell_policy,
    expand_step_children,
    extract_goal_workspace_dir,
    has_tool_failure,
    has_unexecuted_tool_call,
    is_diagnostic_only_step,
    next_actionable_step,
    run_targeted_tests,
    split_blocked_step,
    step_needs_decomposition,
    step_requires_tool_action,
    sync_state_md,
    write_overnight_summary,
)
from engine.router import TIERS, ModelRouter, RouteDecision, resolve_reasoning_effort, resolve_tier_name
from engine.server import LlamaServerManager, ServerError
from engine.step_diag import (
    DEFAULT_EXECUTOR_SYSTEM,
    TOOL_SYNTAX_HELP,
    _diagnose_unparsed_reply,
    _has_truncated_block,
    _is_read_only_reply,
    audit_edited_files_critic,
    build_failure_hints,
    extract_traceback_snippets,
    get_executor_system_prompt,
    output_shows_test_failure,
    run_static_lint_checks,
)

_STEP_NEEDS_CHAT_TOOLS_RE = re.compile(
    r"\b(?:web|fetch|lookup|pdf-fetch|note|remember|recall|forget|inv|inventory|see|speak|match|img|"
    r"snap|screenshot|anim_glb|assemble_glb|build_character|studio_char|gen_world|world_gen|terrain_gen|scene_compose|compose_scene|place_actors|terrain|biome|penta_char|live_view|inspect_3d|asset_search|cloth_mod|hybrid_outfit|modular_rig|attach_part|rig_anim|retarget_anim|cape_rig|char_qa|graft_glb|decimate_glb|sculpt_glb|gen_img|gen_3d|mesh|3d|humanoid|character|rigged|mpfb|graft|texture|sprite|preview|swarm|parallel|mcp|blender|wikipedia|mdn|pypi|arxiv|https?://)\b|\.(?:glb|gltf|stl|obj|png|jpg|jpeg|webp)\b",
    re.IGNORECASE,
)


_TEST_CMD_RE = re.compile(
    r"\b(?:unittest|pytest|cargo\s+test|go\s+test|vitest|jest|npm\s+test|node\s+--test)\b",
    re.IGNORECASE,
)
_VERIFY_CMD_RE = re.compile(
    r"\b(?:unittest|pytest|cargo\s+(?:test|check)|go\s+(?:test|vet)|vitest|jest|npm\s+test|node\s+--(?:test|check)|py_compile|tsc\b|ruff\s+check)\b|python3?\s+-\s*<<",
    re.IGNORECASE,
)
_SNAP_CMD_RE = re.compile(
    r"(?:\[tool\]\s*snap\b|\"name\"\s*:\s*\"snap\")",
    re.IGNORECASE,
)
_CODE_SOURCE_EXTS = frozenset({".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".rs", ".go"})


class StepExecutor:
    """Self-driving, stateless-per-step executor using injected chat and tool runners."""

    def __init__(
        self,
        chat_fn: ChatFn,
        tool_fn: ToolFn,
        *,
        router: ModelRouter | None = None,
        server_manager: LlamaServerManager | None = None,
        verify_fn: VerifyFn | None = None,
        auto_verify_py: bool = True,
        auto_test_affected: bool = False,
        enable_static_lint: bool = True,
        enable_diff_critic: bool = True,
        plan_path: str | os.PathLike[str] = PLAN_PATH,
        state_path: str | os.PathLike[str] = DEFAULT_STATE_PATH,
        update_state_md: bool = True,
        max_subturns: int = 14,
        max_step_attempts: int = 2,
        effort_scale: float = 1.0,
        app_mode: str = "executor",
        route_mode: str = "auto",
        ctx_limit: int = 32768,
        system_prompt: str | None = None,
        on_tool: Callable[[str, bool], None] | None = None,
        replan_fn: Callable[[dict[str, Any], dict[str, Any], AgentState], Sequence[str] | None] | None = None,
        decompose_fn: Callable[[dict[str, Any], dict[str, Any], AgentState], Sequence[str] | None] | None = None,
        max_replans: int = 6,
        max_depth: int = 2,
        max_total_steps: int = 32,
        cancel_event: threading.Event | None = None,
        undo_store: UndoStore | None = None,
        scout_fn: Callable[[dict[str, Any], dict[str, Any], AgentState], str | None] | None = None,
        auto_record_lessons: bool = False,
        enable_auto_swarm_rescue: bool = False,
        online_mode_fn: Callable[[], str] | None = None,
        hybrid_swarm_fn: Callable[[], bool] | None = None,
        swarm_status_fn: Callable[[int, int, float], None] | None = None,
        swarm_log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.chat_fn = chat_fn
        self.tool_fn = tool_fn
        self.router = router or ModelRouter(ctx_limit=ctx_limit)
        self.server_manager = server_manager
        self.verify_fn = verify_fn
        self.auto_verify_py = auto_verify_py
        self.auto_test_affected = bool(auto_test_affected)
        self.enable_static_lint = bool(enable_static_lint)
        self.enable_diff_critic = bool(enable_diff_critic)
        self.plan_path = Path(plan_path).expanduser()
        self.state_path = Path(state_path).expanduser()
        self.update_state_md = update_state_md
        self.max_subturns = max(1, int(max_subturns))
        self.max_step_attempts = max(1, int(max_step_attempts))
        self.app_mode = app_mode
        self.route_mode = route_mode
        self.ctx_limit = ctx_limit
        self.system_prompt = system_prompt if system_prompt is not None else get_executor_system_prompt()
        self.on_tool = on_tool
        self.replan_fn = replan_fn
        self.decompose_fn = decompose_fn
        self.max_replans = max(0, int(max_replans))
        self.max_depth = max(0, int(max_depth))
        self.max_total_steps = max(4, int(max_total_steps))
        self.cancel_event = cancel_event
        self.undo_store = undo_store
        self.scout_fn = scout_fn
        self.auto_record_lessons = bool(auto_record_lessons)
        self.enable_auto_swarm_rescue = bool(enable_auto_swarm_rescue)
        self.online_mode_fn = online_mode_fn
        self.hybrid_swarm_fn = hybrid_swarm_fn
        self.swarm_status_fn = swarm_status_fn
        self.swarm_log_fn = swarm_log_fn

    def _persist(self, plan: dict[str, Any], verified_paths: Sequence[str] = ()) -> None:
        save_plan(plan, self.plan_path)
        if self.update_state_md:
            sync_state_md(plan, self.state_path, verified_paths=verified_paths)

    def _resolve_and_ensure_tier(
        self,
        state: AgentState,
        step_text: str,
        attempt: int,
        subturn: int,
        is_final_step: bool,
    ) -> RouteDecision:
        """Route and ensure an active server tier, falling back cleanly on ServerError."""
        last_err: Exception | None = None
        for _ in range(len(TIERS)):
            decision = self.router.route(
                state=state,
                step_text=step_text,
                attempt=attempt,
                subturn=subturn,
                max_subturns=self.max_subturns,
                is_final_step=is_final_step,
                route_mode=self.route_mode,
                app_mode=self.app_mode,
                ctx_limit=self.ctx_limit,
            )

            if self.server_manager is None:
                return decision

            # On wrap-up, avoid restarting llama-server if an active tier is already healthy.
            active_tier = resolve_tier_name(state.active_server_model)
            if (
                decision.wrap_up
                and active_tier is not None
                and active_tier not in state.failed_tiers
                and self.server_manager.check_health()
            ):
                if active_tier != decision.tier:
                    return RouteDecision(
                        tier=active_tier,
                        model=self.router.tier_models.get(active_tier, decision.model),
                        wrap_up=True,
                        reason=f"wrap-up (keep active {active_tier})",
                    )
                return decision

            try:
                self.server_manager.ensure_tier(state, decision.tier)
                return decision
            except ServerError as exc:
                last_err = exc
                state.failed_tiers.add(decision.tier)
                continue

        if last_err is not None:
            raise last_err
        raise ServerError("All model tiers exhausted")

    def _run_verification(
        self,
        step: dict[str, Any],
        edited_paths: Sequence[str],
        state: AgentState,
        *,
        ran_tests: bool = False,
    ) -> tuple[bool, str]:
        if self.verify_fn is not None:
            raw = self.verify_fn(step, edited_paths, state)
            if raw is None:
                return True, ""
            if isinstance(raw, bool):
                return raw, "" if raw else "verification callback returned False"
            ok, msg = raw
            return bool(ok), str(msg or "")
        if self.auto_verify_py:
            verify_targets = list(
                dict.fromkeys([*edited_paths, *(str(p) for p in (step.get("artifacts") or []) if str(p).strip())])
            )
            step_text = str(step.get("instruction") or "")
            if verify_targets or ".py" in step_text:
                ok_py, msg_py = default_verify_paths(verify_targets, cwd=state.cwd, step_text=step_text)
                if not ok_py:
                    return False, msg_py
            if self.enable_static_lint:
                ok_static, msg_static = run_static_lint_checks(verify_targets, cwd=state.cwd)
                if not ok_static:
                    return False, msg_static
            if self.enable_diff_critic and not is_diagnostic_only_step(step):
                ok_critic, msg_critic = audit_edited_files_critic(edited_paths, step_text=step_text)
                if not ok_critic:
                    return False, msg_critic
        if self.auto_test_affected and not ran_tests and not is_diagnostic_only_step(step):
            code_targets = [p for p in edited_paths if Path(str(p)).suffix.lower() in _CODE_SOURCE_EXTS]
            if code_targets:
                rel_tests = discover_related_tests(code_targets, cwd=state.cwd, limit=6)
                if rel_tests:
                    tr = getattr(self.tool_fn, "_trace_recorder", None)
                    on_cmd = (
                        (lambda cmd_s, out_s: tr.observe("run", cmd_s, out_s, cwd=state.cwd))
                        if tr is not None and hasattr(tr, "observe")
                        else None
                    )
                    return run_targeted_tests(rel_tests, cwd=state.cwd, on_cmd_result=on_cmd)
        return True, ""

    def _check_web_visual_gate(
        self,
        step: dict[str, Any],
        plan: dict[str, Any],
        state: AgentState,
        *,
        is_final_step: bool,
        any_snap_done: bool,
    ) -> tuple[bool, str]:
        """Require a live [tool] snap check on final web/HTML steps when Chromium is installed."""
        if self.verify_fn is not None or is_diagnostic_only_step(step):
            return True, ""
        step_text = str(step.get("instruction") or "")
        if not is_final_step and "snap" not in step_text.lower():
            return True, ""
        base = Path(state.cwd) if state.cwd else Path.cwd()
        has_html = (base / "index.html").is_file() or (base / "static" / "index.html").is_file()
        if not has_html:
            return True, ""
        if not any(shutil.which(b) for b in ("chromium", "google-chrome", "chromium-browser")):
            return True, ""
        scratch = [str(s) for s in (plan.get("scratchpad") or [])]
        if any_snap_done or "web_snap_verified" in scratch:
            return True, ""
        return (
            False,
            "web deliverable has index.html without visual [tool] snap verification; "
            "serve over local HTTP, run `[tool] snap http://127.0.0.1:<port>/ | assets/live_snap.png` and "
            "`[tool] see assets/live_snap.png` to confirm non-blank rendering, then kill server PID",
        )

    def _normalize_tool_result(
        self,
        raw: str | ToolExecution | None,
        reply: str,
    ) -> ToolExecution | None:
        if raw is None:
            return None
        inspection = _is_read_only_reply(reply)
        if isinstance(raw, ToolExecution):
            if raw.output is None:
                return None
            edited = list(raw.edited_paths) or _extract_edited_paths(reply, raw.output)
            failed = raw.failed or has_tool_failure(raw.output, inspection_only=inspection)
            return ToolExecution(
                output=raw.output,
                failed=failed,
                edited_paths=edited,
                lookup_targets=list(raw.lookup_targets),
            )
        edited = _extract_edited_paths(reply, raw)
        return ToolExecution(
            output=raw,
            failed=has_tool_failure(raw, inspection_only=inspection),
            edited_paths=edited,
        )

    def _checkpoint_step_artifacts(
        self,
        plan: dict[str, Any],
        step: dict[str, Any],
        edited_paths: Sequence[str],
    ) -> None:
        if not edited_paths:
            return
        existing = [str(p) for p in (step.get("artifacts") or []) if str(p).strip()]
        for p in edited_paths:
            if p not in existing:
                existing.append(p)
        step["artifacts"] = existing[-12:]
        names = ", ".join(Path(p).name for p in existing[-6:])
        _append_scratchpad(
            plan,
            [f"Step {step.get('id', '?')} existing files already written (inspect before overwriting): {names}"],
        )

    def _checkpoint_on_server_error(
        self,
        plan: dict[str, Any],
        step: dict[str, Any],
        attempt: int,
        subturns_used: int,
        wrap_up_triggered: bool,
        edited_paths: list[str],
        tier_used: str,
        err_msg: str,
    ) -> StepResult:
        state_msg = " ".join((err_msg or "server unavailable").split())[:400]
        step["last_error"] = state_msg
        plan["status"] = "blocked" if step.get("status") == "blocked" else "active"
        self._checkpoint_step_artifacts(plan, step, edited_paths)
        _append_scratchpad(
            plan,
            [f"Step {step.get('id', '?')} checkpointed after server error: {state_msg[:160]}"],
        )
        self._persist(plan, verified_paths=edited_paths)
        return StepResult(
            step_id=int(step.get("id") or 0),
            status="checkpointed",
            attempts=attempt,
            subturns_used=subturns_used,
            last_error=state_msg,
            wrap_up_triggered=wrap_up_triggered,
            edited_paths=edited_paths,
            tier_used=tier_used,
        )

    def _fail_subturn_or_retry(
        self,
        *,
        state: AgentState,
        plan: dict[str, Any],
        step: dict[str, Any],
        reply: str,
        err_msg: str,
        subturn: int,
        attempt: int,
        subturn_history: list[dict[str, Any]],
        wrap_up_triggered: bool,
        edited_paths: list[str],
        tier_used: str,
    ) -> tuple[StepResult | None, str]:
        """Record a completion/verification failure and return a terminal StepResult if subturns exhausted."""
        step_id = int(step.get("id") or 0)
        tb_ctx = extract_traceback_snippets(err_msg, cwd=state.cwd)
        err_detail = f"{err_msg}\n{tb_ctx}" if tb_ctx else err_msg
        state.tool_fail_streak += 1
        state.clean_tool_streak = 0
        state.last_tool_error = err_msg[:300]
        if state.tool_fail_streak >= 2:
            state.latched_caveman = True
        _append_scratchpad(plan, [f"Step {step_id} {err_msg[:180]}"])
        subturn_history.append({"role": "assistant", "content": reply})
        subturn_history.append({"role": "user", "content": f"tool result:\nerror: {err_detail}"})
        latest_out = f"error: {err_detail}"
        if self.on_tool is not None:
            self.on_tool(latest_out, True)
        self._persist(plan)
        if subturn < self.max_subturns:
            return None, latest_out
        block = attempt >= self.max_step_attempts
        _record_step_failure(plan, step, err_msg, block_step=block)
        self._persist(plan)
        return (
            StepResult(
                step_id=step_id,
                status="blocked" if block else "checkpointed",
                attempts=attempt,
                subturns_used=subturn,
                last_error=err_msg,
                wrap_up_triggered=wrap_up_triggered,
                edited_paths=edited_paths,
                tier_used=tier_used,
            ),
            latest_out,
        )

    def run_step(
        self,
        state: AgentState,
        plan: dict[str, Any],
        step: dict[str, Any],
        *,
        is_final_step: bool = False,
    ) -> StepResult:
        """Execute one step across up to max_subturns with routing, verification, and checkpoints."""
        if self.undo_store is None:
            return self._run_step_impl(state, plan, step, is_final_step=is_final_step)
        step_id = int(step.get("id") or 0)
        label = f"step #{step_id}: {str(step.get('instruction') or '')[:50]}"
        with (
            self.undo_store.batch(label),
            before_write_hook(lambda tgt, op: self.undo_store.record_before_write(tgt, label=op)),
        ):
            return self._run_step_impl(state, plan, step, is_final_step=is_final_step)

    def _run_step_impl(
        self,
        state: AgentState,
        plan: dict[str, Any],
        step: dict[str, Any],
        *,
        is_final_step: bool = False,
    ) -> StepResult:
        state.autonomy = normalize_autonomy(state.autonomy)
        step_id = int(step.get("id") or 0)
        step_text = str(step.get("instruction") or "")
        attempt = int(step.get("attempts") or 0) + 1
        step["attempts"] = attempt
        step["status"] = "in_progress"
        plan["current_step"] = step_id
        plan["status"] = "active"
        self._persist(plan)

        subturn_history: list[dict[str, Any]] = []
        latest_tool_output = ""
        edited_paths: list[str] = []
        wrap_up_triggered = False
        tier_used = ""
        any_tool_executed = False
        any_tool_succeeded = False
        any_mutating_tool = False
        any_test_cmd_run = False
        any_verify_cmd_run = False
        any_snap_done = False
        last_affected_hint: tuple[str, ...] = ()
        pending_test_fix = False
        last_tool_failed = False
        last_failed_reply_norm = ""
        last_succeeded_reply_norm = ""
        repeated_clean_count = 0
        read_only_streak = 0
        no_edit_after_test_fail = 0
        unparsed_streak = 0
        step_expects_edit = bool(
            re.search(
                r"\b(?:write|create|implement|add|extend|edit|modify|update|refactor|fix|make|build|define|ensure|wire)\b",
                step_text,
                re.IGNORECASE,
            )
        ) and not is_diagnostic_only_step(step)

        if attempt == 1 and self.scout_fn is not None and not is_diagnostic_only_step(step):
            try:
                scout_brief = self.scout_fn(plan, step, state)
                if scout_brief and str(scout_brief).strip():
                    latest_tool_output = f"[xs scout brief]\n{str(scout_brief).strip()}"
            except Exception:
                pass

        for subturn in range(1, self.max_subturns + 1):
            if self.cancel_event is not None and self.cancel_event.is_set():
                step["last_error"] = "cancelled"
                _append_scratchpad(plan, [f"Step {step_id} cancelled"])
                self._persist(plan)
                return StepResult(
                    step_id=step_id,
                    status="checkpointed",
                    attempts=attempt,
                    subturns_used=subturn - 1,
                    last_error="cancelled",
                    wrap_up_triggered=wrap_up_triggered,
                    edited_paths=edited_paths,
                    tier_used=tier_used,
                )
            try:
                decision = self._resolve_and_ensure_tier(
                    state=state,
                    step_text=step_text,
                    attempt=attempt,
                    subturn=subturn,
                    is_final_step=is_final_step,
                )
            except (ServerError, RuntimeError) as exc:
                return self._checkpoint_on_server_error(
                    plan=plan,
                    step=step,
                    attempt=attempt,
                    subturns_used=subturn - 1,
                    wrap_up_triggered=wrap_up_triggered,
                    edited_paths=edited_paths,
                    tier_used=tier_used,
                    err_msg=str(exc),
                )

            tier_used = decision.tier
            has_enough_work = bool(edited_paths) if step_expects_edit else bool(any_tool_succeeded)
            # P3: Effort-scaling gate. Linear/single-file tasks stay on one executor.
            effective_max = int(self.max_subturns)
            active_wrap_up = bool(
                subturn >= effective_max
                and (has_enough_work or not step_requires_tool_action(step, plan))
            )
            if active_wrap_up or decision.wrap_up:
                wrap_up_triggered = wrap_up_triggered or active_wrap_up
            if decision.tier == "caveman" and subturn >= 3:
                state.latched_caveman = True

            is_incog = bool(getattr(state, "incognito", False))
            card = build_state_card(
                plan,
                step,
                state_path=self.state_path,
                latest_tool_output=latest_tool_output,
                decision=decision,
                wrap_up=active_wrap_up,
                cwd=state.cwd,
                target_tokens=1150,
                include_memory=(not is_incog),
                include_instructions=(not is_incog),
            )
            conv_vars = getattr(state, "conv_vars", None) or {}
            if conv_vars:
                from engine.conv_vars import format_conv_vars_card

                vars_blk = format_conv_vars_card(conv_vars)
                if vars_blk:
                    card = f"{card}\n\n{vars_blk}"
            messages = build_step_messages(
                self.system_prompt,
                card,
                subturn_history=subturn_history,
                keep_latest_results=3 if self.ctx_limit >= 24576 else (2 if self.ctx_limit >= 16384 else 1),
                ctx_limit=self.ctx_limit,
            )

            eff_reason = resolve_reasoning_effort(
                decision.tier,
                gear=getattr(state, "reasoning_effort", "auto"),
                wrap_up=active_wrap_up,
                app_mode=self.app_mode,
                attempt=attempt,
            ) if active_wrap_up != decision.wrap_up else getattr(decision, "reasoning_effort", None)
            call_decision = RouteDecision(
                tier=decision.tier,
                model=decision.model,
                wrap_up=active_wrap_up,
                reason=decision.reason,
                use_tools=not active_wrap_up,
                tool_profile="chat" if _STEP_NEEDS_CHAT_TOOLS_RE.search(step_text) else "executor",
                temperature=getattr(decision, "temperature", None),
                reasoning_effort=eff_reason,
            )

            try:
                raw_chat = self.chat_fn(messages, call_decision)
            except Exception as exc:
                err_txt = str(exc)
                low_err = err_txt.lower()
                st_code = getattr(exc, "status_code", None)
                if (
                    "[vpn-guard]" in low_err
                    or "no api key set" in low_err
                    or st_code in (401, 402, 403, 429)
                ):
                    return self._checkpoint_on_server_error(
                        plan=plan,
                        step=step,
                        attempt=attempt,
                        subturns_used=subturn - 1,
                        wrap_up_triggered=wrap_up_triggered,
                        edited_paths=edited_paths,
                        tier_used=tier_used,
                        err_msg=err_txt,
                    )
                err_msg = f"model error: {exc}"
                state.tool_fail_streak += 1
                state.clean_tool_streak = 0
                state.last_tool_error = err_msg[:300]
                if state.tool_fail_streak >= 2:
                    state.latched_caveman = True
                _append_scratchpad(plan, [f"Step {step_id} model error: {err_msg[:160]}"])
                if subturn >= self.max_subturns:
                    block = attempt >= self.max_step_attempts
                    _record_step_failure(plan, step, err_msg, block_step=block)
                    self._persist(plan)
                    return StepResult(
                        step_id=step_id,
                        status="blocked" if block else "checkpointed",
                        attempts=attempt,
                        subturns_used=subturn,
                        last_error=err_msg,
                        wrap_up_triggered=wrap_up_triggered,
                        edited_paths=edited_paths,
                        tier_used=tier_used,
                    )
                latest_tool_output = f"error: {err_msg}"
                if self.on_tool is not None:
                    self.on_tool(latest_tool_output, True)
                self._persist(plan)
                continue

            if isinstance(raw_chat, tuple):
                reply, done_reason = str(raw_chat[0] or ""), str(raw_chat[1] or "stop")
            else:
                reply, done_reason = str(raw_chat or ""), "stop"

            if done_reason in ("length", "repeat_loop") and _has_truncated_block(reply):
                err_msg = "tool block truncated at token limit before closing END/</tool_call>"
                last_tool_failed = True
                state.tool_fail_streak += 1
                state.clean_tool_streak = 0
                state.last_tool_error = err_msg
                _append_scratchpad(plan, [f"Step {step_id} {err_msg}"])
                trunc_hint = (
                    "error: your [write]/[edit] block was cut off at the token limit before closing END/</tool_call> "
                    "and was NOT saved; write a concise skeleton with [write] then extend it with [append]."
                )
                subturn_history.append({"role": "assistant", "content": reply[-300:]})
                subturn_history.append({"role": "user", "content": f"tool result:\n{trunc_hint}"})
                latest_tool_output = trunc_hint
                self._persist(plan)
                if subturn < self.max_subturns:
                    continue
                block = attempt >= self.max_step_attempts
                self._checkpoint_step_artifacts(plan, step, edited_paths)
                _record_step_failure(plan, step, err_msg, block_step=block)
                self._persist(plan, verified_paths=edited_paths)
                return StepResult(
                    step_id=step_id,
                    status="blocked" if block else "checkpointed",
                    attempts=attempt,
                    subturns_used=subturn,
                    last_error=err_msg,
                    wrap_up_triggered=wrap_up_triggered,
                    edited_paths=edited_paths,
                    tier_used=tier_used,
                )

            raw_tool = self.tool_fn(reply, state)
            tool_exec = self._normalize_tool_result(raw_tool, reply)

            if tool_exec is not None:
                unparsed_streak = 0
                any_tool_executed = True
                prev_edited_len = len(edited_paths)
                out = tool_exec.output or ""
                edited_code_this_turn = [
                    p for p in tool_exec.edited_paths if Path(str(p)).suffix.lower() in _CODE_SOURCE_EXTS
                ]
                if _TEST_CMD_RE.search(reply or ""):
                    failed_test = bool(tool_exec.failed) and output_shows_test_failure(out)
                    pending_test_fix = failed_test
                    if not failed_test:
                        any_test_cmd_run = True
                        any_verify_cmd_run = True
                elif _VERIFY_CMD_RE.search(reply or "") and not tool_exec.failed:
                    any_verify_cmd_run = True
                elif edited_code_this_turn:
                    any_test_cmd_run = False
                    any_verify_cmd_run = False
                if (
                    not tool_exec.failed
                    and (_SNAP_CMD_RE.search(reply or "") or "[snap] captured" in out)
                    and "warning: PNG is only" not in out
                ):
                    any_snap_done = True
                    _append_scratchpad(plan, ["web_snap_verified"])
                for p in tool_exec.edited_paths:
                    if p not in edited_paths:
                        edited_paths.append(p)
                    if Path(str(p)).suffix.lower() in {".html", ".js", ".mjs", ".css", ".glb", ".gltf"}:
                        any_snap_done = False
                        plan["scratchpad"] = [s for s in (plan.get("scratchpad") or []) if str(s) != "web_snap_verified"]
                edited_this_turn = len(edited_paths) > prev_edited_len or (
                    not _is_read_only_reply(reply) and not _TEST_CMD_RE.search(reply or "") and not tool_exec.failed
                )
                if pending_test_fix and not edited_this_turn:
                    no_edit_after_test_fail += 1
                else:
                    no_edit_after_test_fail = 0

                lookup_notes = _extract_lookup_notes(step_id, reply, out)
                for target in tool_exec.lookup_targets:
                    note = f"Step {step_id} lookup target: {target}"
                    if note not in lookup_notes:
                        lookup_notes.append(note)
                _append_scratchpad(plan, lookup_notes)

                if tool_exec.failed:
                    last_tool_failed = True
                    state.tool_fail_streak += 1
                    state.clean_tool_streak = 0
                    _, errs = extract_status_and_errors(out, max_error_lines=1)
                    state.last_tool_error = errs[0] if errs else out.splitlines()[0][:200]
                    if state.tool_fail_streak >= 2:
                        state.latched_caveman = True
                    norm_reply = " ".join(reply.split())
                    repeated_same = bool(norm_reply and norm_reply == last_failed_reply_norm)
                    if repeated_same:
                        state.latched_caveman = True
                    last_failed_reply_norm = norm_reply
                    extra_hints = build_failure_hints(out, repeated_same=repeated_same)
                    tb_ctx = extract_traceback_snippets(out, cwd=state.cwd)
                    if extra_hints:
                        _append_scratchpad(plan, extra_hints)
                        out = out + "\n" + "\n".join(extra_hints)
                    if tb_ctx:
                        out = out + "\n" + tb_ctx
                else:
                    last_tool_failed = False
                    last_failed_reply_norm = ""
                    any_tool_succeeded = True
                    state.tool_fail_streak = 0
                    state.clean_tool_streak += 1
                    state.last_tool_error = ""
                    norm_ok = " ".join(reply.split())
                    if norm_ok and norm_ok == last_succeeded_reply_norm:
                        repeated_clean_count += 1
                        out = (
                            out
                            + "\n[Notice: You already ran that exact action and it succeeded. "
                            "Do NOT repeat it — finish any missing item or reply with a plain-text completion summary now.]"
                        )
                    else:
                        last_succeeded_reply_norm = norm_ok
                        repeated_clean_count = 0
                    if edited_paths or not _is_read_only_reply(reply):
                        any_mutating_tool = True
                    if edited_code_this_turn and not _TEST_CMD_RE.search(reply or ""):
                        rel_tests = discover_related_tests(edited_code_this_turn, cwd=state.cwd, limit=5)
                        if rel_tests and tuple(rel_tests) != last_affected_hint:
                            last_affected_hint = tuple(rel_tests)
                            first_t = rel_tests[0]
                            if first_t.endswith(".go"):
                                pkg_dir = "." if Path(first_t).parent == Path(".") else f"./{Path(first_t).parent.as_posix()}"
                                verify_hint = f"run go test {pkg_dir}"
                            elif first_t.endswith(".rs"):
                                verify_hint = "run cargo test"
                            elif first_t.endswith((".js", ".mjs", ".cjs")):
                                verify_hint = f"run node --test {' '.join(rel_tests[:3])}"
                            elif first_t.endswith((".ts", ".tsx", ".jsx")):
                                verify_hint = f"run tests covering {first_t}"
                            else:
                                verify_hint = f"run python3 -m unittest {' '.join(rel_tests[:3])}"
                            out = out + f"\n[Affected tests covering edits: {', '.join(rel_tests)} — {verify_hint} to verify]"
                    if edited_paths and subturn < self.max_subturns:
                        names = ", ".join(Path(p).name for p in edited_paths[-5:])
                        out = out + f"\n[Progress: files touched this step -> {names}]"
                    if (
                        edited_paths
                        and any_verify_cmd_run
                        and not pending_test_fix
                        and subturn >= 3
                        and subturn < self.max_subturns
                    ):
                        out = (
                            out
                            + "\n[Checks passed after edits — stop calling read/ls/tools unless another file is missing, and summarize completion in plain text now.]"
                        )

                if (
                    no_edit_after_test_fail >= 2
                    and pending_test_fix
                    and not is_diagnostic_only_step(step)
                ):
                    out = (
                        out
                        + "\n[Hint: Tests FAILED and no file has been modified yet. "
                        "STOP reading or re-running unedited tests — emit [edit] <target_file> ... END now to fix the failing code/test.]"
                    )

                no_edit_fail_abort = (
                    5 if self.max_subturns <= 14 else max(5, min(10, self.max_subturns // 4))
                )
                if (
                    no_edit_after_test_fail >= no_edit_fail_abort
                    and pending_test_fix
                    and self.max_subturns >= 7
                    and not is_diagnostic_only_step(step)
                ):
                    err_msg = (
                        f"tests failing and no file edited across {no_edit_fail_abort} turns; "
                        "emit [edit] immediately on retry"
                    )
                    _append_scratchpad(plan, [f"Step {step_id} {err_msg}"])
                    block = attempt >= self.max_step_attempts
                    _record_step_failure(plan, step, err_msg, block_step=block)
                    self._persist(plan)
                    return StepResult(
                        step_id=step_id,
                        status="blocked" if block else "checkpointed",
                        attempts=attempt,
                        subturns_used=subturn,
                        last_error=err_msg,
                        wrap_up_triggered=wrap_up_triggered,
                        edited_paths=edited_paths,
                        tier_used=tier_used,
                    )

                if step_expects_edit and not edited_paths and _is_read_only_reply(reply):
                    read_only_streak += 1
                    if read_only_streak >= 3:
                        action_hint = (
                            "emit [edit]/[append] or [write] <target_file> ... END"
                            if step.get("artifacts")
                            else "emit [write] <target_file> ... END"
                        )
                        out = (
                            out
                            + "\n[Hint: You have read/inspected files 3+ times without writing any code yet. "
                            f"Stop reading — immediately {action_hint} now using the Module Symbols already in context.]"
                        )
                else:
                    read_only_streak = 0

                read_only_abort = (
                    6 if self.max_subturns <= 14 else max(6, min(12, self.max_subturns // 3))
                )
                if (
                    read_only_streak >= read_only_abort
                    and self.max_subturns >= 7
                    and step_expects_edit
                    and not edited_paths
                ):
                    err_msg = "stuck in read-only loop without editing target files; emit [write]/[edit]/[append] immediately on retry"
                    _append_scratchpad(plan, [f"Step {step_id} {err_msg}"])
                    block = attempt >= self.max_step_attempts
                    _record_step_failure(plan, step, err_msg, block_step=block)
                    self._persist(plan)
                    return StepResult(
                        step_id=step_id,
                        status="blocked" if block else "checkpointed",
                        attempts=attempt,
                        subturns_used=subturn,
                        last_error=err_msg,
                        wrap_up_triggered=wrap_up_triggered,
                        edited_paths=edited_paths,
                        tier_used=tier_used,
                    )

                if self.on_tool is not None:
                    self.on_tool(out, tool_exec.failed)

                subturn_history.append({"role": "assistant", "content": reply})
                subturn_history.append({"role": "user", "content": f"tool result:\n{out}"})
                latest_tool_output = out
                self._persist(plan)

                if (
                    not tool_exec.failed
                    and not pending_test_fix
                    and repeated_clean_count >= 2
                    and _step_deliverables_present(step_text, state.cwd)
                    and (not step_expects_edit or bool(edited_paths) or any_mutating_tool)
                ):
                    ok_v, _ = self._run_verification(step, edited_paths, state, ran_tests=any_test_cmd_run)
                    if ok_v:
                        done_names = ", ".join(Path(p).name for p in edited_paths) or "deliverables"
                        auto_summary = f"Verified step deliverables cleanly ({done_names})."
                        _finalize_step_done(plan, step, auto_summary, edited_paths)
                        self._persist(plan, verified_paths=edited_paths)
                        return StepResult(
                            step_id=step_id,
                            status="done",
                            attempts=attempt,
                            subturns_used=subturn,
                            summary=str(step.get("summary") or auto_summary),
                            wrap_up_triggered=wrap_up_triggered,
                            edited_paths=edited_paths,
                            tier_used=tier_used,
                        )

                # If budget hit right after a successful tool call, give one no-tool wrap-up turn.
                if (
                    subturn == self.max_subturns
                    and self.max_subturns >= 2
                    and any_tool_succeeded
                    and not last_tool_failed
                ):
                    wrap_decision = RouteDecision(
                        tier=decision.tier,
                        model=decision.model,
                        wrap_up=True,
                        reason="wrap-up synthesis after final tool",
                    )
                    wrap_card = build_state_card(
                        plan,
                        step,
                        state_path=self.state_path,
                        latest_tool_output=latest_tool_output,
                        decision=wrap_decision,
                        cwd=state.cwd,
                        target_tokens=800,
                        include_memory=not bool(getattr(state, "incognito", False)),
                        include_instructions=not bool(getattr(state, "incognito", False)),
                    )
                    wrap_msgs = build_step_messages(
                        self.system_prompt,
                        wrap_card,
                        subturn_history=subturn_history,
                        keep_latest_results=3 if self.ctx_limit >= 24576 else (2 if self.ctx_limit >= 16384 else 1),
                        ctx_limit=self.ctx_limit,
                    )
                    try:
                        raw_wrap = self.chat_fn(wrap_msgs, wrap_decision)
                        wrap_reply = str(raw_wrap[0] if isinstance(raw_wrap, tuple) else raw_wrap or "").strip()
                    except Exception:
                        wrap_reply = ""
                    can_fallback_finalize = _step_deliverables_present(step_text, state.cwd) and not pending_test_fix and (
                        bool(edited_paths)
                        or (
                            any_tool_succeeded
                            and not last_tool_failed
                            and (not step_expects_edit or any_mutating_tool)
                        )
                    )
                    if wrap_reply and not has_unexecuted_tool_call(wrap_reply) and not pending_test_fix:
                        ok_verify, verify_msg = self._run_verification(
                            step, edited_paths, state, ran_tests=any_test_cmd_run
                        )
                        if ok_verify:
                            ok_verify, verify_msg = self._check_web_visual_gate(
                                step,
                                plan,
                                state,
                                is_final_step=is_final_step,
                                any_snap_done=any_snap_done,
                            )
                        if ok_verify:
                            _finalize_step_done(plan, step, wrap_reply, edited_paths)
                            self._persist(plan, verified_paths=edited_paths)
                            return StepResult(
                                step_id=step_id,
                                status="done",
                                attempts=attempt,
                                subturns_used=subturn,
                                summary=str(step.get("summary") or ""),
                                wrap_up_triggered=True,
                                edited_paths=edited_paths,
                                tier_used=tier_used,
                            )
                        if verify_msg:
                            last_tool_failed = True
                            state.last_tool_error = verify_msg[:300]
                            _record_step_failure(plan, step, verify_msg, block_step=attempt >= self.max_step_attempts)
                            self._persist(plan)
                            return StepResult(
                                step_id=step_id,
                                status="blocked" if attempt >= self.max_step_attempts else "checkpointed",
                                attempts=attempt,
                                subturns_used=subturn,
                                last_error=verify_msg,
                                wrap_up_triggered=True,
                                edited_paths=edited_paths,
                                tier_used=tier_used,
                            )
                    elif can_fallback_finalize:
                        ok_verify, verify_msg = self._run_verification(
                            step, edited_paths, state, ran_tests=any_test_cmd_run
                        )
                        if ok_verify:
                            ok_verify, verify_msg = self._check_web_visual_gate(
                                step,
                                plan,
                                state,
                                is_final_step=is_final_step,
                                any_snap_done=any_snap_done,
                            )
                        if ok_verify:
                            done_names = ", ".join(Path(p).name for p in edited_paths)
                            auto_summary = f"Completed step deliverables ({done_names})."
                            _finalize_step_done(plan, step, auto_summary, edited_paths)
                            self._persist(plan, verified_paths=edited_paths)
                            return StepResult(
                                step_id=step_id,
                                status="done",
                                attempts=attempt,
                                subturns_used=subturn,
                                summary=str(step.get("summary") or auto_summary),
                                wrap_up_triggered=True,
                                edited_paths=edited_paths,
                                tier_used=tier_used,
                            )
                        if verify_msg:
                            state.last_tool_error = verify_msg[:300]
                            _record_step_failure(plan, step, verify_msg, block_step=attempt >= self.max_step_attempts)
                            self._persist(plan)
                            return StepResult(
                                step_id=step_id,
                                status="blocked" if attempt >= self.max_step_attempts else "checkpointed",
                                attempts=attempt,
                                subturns_used=subturn,
                                last_error=verify_msg,
                                wrap_up_triggered=True,
                                edited_paths=edited_paths,
                                tier_used=tier_used,
                            )
                continue

            # Model produced a non-tool text response.
            if not reply.strip():
                err_msg = "empty model reply"
                state.tool_fail_streak += 1
                state.clean_tool_streak = 0
                state.last_tool_error = err_msg
                if subturn < self.max_subturns:
                    hint = (
                        "error: empty reply (avoid long thoughts); emit ONE direct "
                        "[write]/[append]/[edit] or [tool] action now without preamble."
                    )
                    subturn_history.append(
                        {
                            "role": "assistant",
                            "content": "(empty)",
                        }
                    )
                    subturn_history.append({"role": "user", "content": f"tool result:\n{hint}"})
                    latest_tool_output = hint
                    if self.on_tool is not None:
                        self.on_tool(hint, True)
                    continue
                block = attempt >= self.max_step_attempts
                _record_step_failure(plan, step, err_msg, block_step=block)
                self._persist(plan)
                return StepResult(
                    step_id=step_id,
                    status="blocked" if block else "checkpointed",
                    attempts=attempt,
                    subturns_used=subturn,
                    last_error=err_msg,
                    wrap_up_triggered=wrap_up_triggered,
                    edited_paths=edited_paths,
                    tier_used=tier_used,
                )

            if done_reason in ("length", "repeat_loop") and subturn < self.max_subturns:
                subturn_history.append({"role": "assistant", "content": reply or "(truncated)"})
                latest_tool_output = f"warning: output cut off ({done_reason}); continue cleanly from:\n{reply[-350:]}"
                subturn_history.append({"role": "user", "content": f"tool result:\n{latest_tool_output}"})
                if self.on_tool is not None:
                    self.on_tool(latest_tool_output, True)
                continue

            if has_unexecuted_tool_call(reply):
                if (
                    subturn >= self.max_subturns
                    and any_tool_succeeded
                    and not last_tool_failed
                    and not pending_test_fix
                    and _step_deliverables_present(step_text, state.cwd)
                    and (not step_expects_edit or bool(edited_paths) or any_mutating_tool)
                ):
                    ok_verify, _ = self._run_verification(step, edited_paths, state, ran_tests=any_test_cmd_run)
                    if ok_verify:
                        done_names = ", ".join(Path(p).name for p in edited_paths) or "deliverables"
                        auto_summary = f"Completed step deliverables ({done_names})."
                        _finalize_step_done(plan, step, auto_summary, edited_paths)
                        self._persist(plan, verified_paths=edited_paths)
                        return StepResult(
                            step_id=step_id,
                            status="done",
                            attempts=attempt,
                            subturns_used=subturn,
                            summary=str(step.get("summary") or auto_summary),
                            wrap_up_triggered=wrap_up_triggered,
                            edited_paths=edited_paths,
                            tier_used=tier_used,
                        )
                unparsed_streak += 1
                diag_hint = _diagnose_unparsed_reply(reply)
                err_msg = "unparsed or unexecuted tool call in reply"
                state.tool_fail_streak += 1
                state.clean_tool_streak = 0
                state.last_tool_error = diag_hint[:280]
                if state.tool_fail_streak >= 2:
                    state.latched_caveman = True
                _append_scratchpad(plan, [f"Step {step_id} {diag_hint[:140]}"])
                subturn_history.append({"role": "assistant", "content": reply})
                subturn_history.append(
                    {
                        "role": "user",
                        "content": f"tool result:\nerror: {diag_hint}",
                    }
                )
                latest_tool_output = f"error: {diag_hint}"
                if self.on_tool is not None:
                    self.on_tool(latest_tool_output, True)
                self._persist(plan)
                if subturn < self.max_subturns and not (unparsed_streak >= 4 and self.max_subturns >= 6):
                    continue
                block = attempt >= self.max_step_attempts
                _record_step_failure(plan, step, err_msg, block_step=block)
                self._persist(plan)
                return StepResult(
                    step_id=step_id,
                    status="blocked" if block else "checkpointed",
                    attempts=attempt,
                    subturns_used=subturn,
                    last_error=err_msg,
                    wrap_up_triggered=wrap_up_triggered,
                    edited_paths=edited_paths,
                    tier_used=tier_used,
                )

            allow_diagnostic_exit = is_diagnostic_only_step(step) and any_tool_executed
            if (
                (pending_test_fix and not allow_diagnostic_exit)
                or (
                    step_requires_tool_action(step, plan)
                    and not allow_diagnostic_exit
                    and ((not any_tool_succeeded and self.verify_fn is None) or last_tool_failed)
                )
            ):
                if pending_test_fix:
                    err_msg = "last test run failed; fix the failure and re-run unittest cleanly before completing step"
                elif last_tool_failed:
                    err_msg = "last tool call failed; fix and verify before completing step"
                else:
                    err_msg = "code/file step requires tool execution and verification before completion"
                fail_res, latest_tool_output = self._fail_subturn_or_retry(
                    state=state,
                    plan=plan,
                    step=step,
                    reply=reply,
                    err_msg=err_msg,
                    subturn=subturn,
                    attempt=attempt,
                    subturn_history=subturn_history,
                    wrap_up_triggered=wrap_up_triggered,
                    edited_paths=edited_paths,
                    tier_used=tier_used,
                )
                if fail_res is not None:
                    return fail_res
                continue

            ok_verify, verify_msg = self._run_verification(
                step, edited_paths, state, ran_tests=any_test_cmd_run
            )
            if ok_verify:
                ok_verify, verify_msg = self._check_web_visual_gate(
                    step,
                    plan,
                    state,
                    is_final_step=is_final_step,
                    any_snap_done=any_snap_done,
                )
            if not ok_verify:
                err_msg = f"verification failed: {verify_msg or 'unknown error'}"
                fail_res, latest_tool_output = self._fail_subturn_or_retry(
                    state=state,
                    plan=plan,
                    step=step,
                    reply=reply,
                    err_msg=err_msg,
                    subturn=subturn,
                    attempt=attempt,
                    subturn_history=subturn_history,
                    wrap_up_triggered=wrap_up_triggered,
                    edited_paths=edited_paths,
                    tier_used=tier_used,
                )
                if fail_res is not None:
                    return fail_res
                continue

            prior_err = str(step.get("last_error") or "").strip()
            _finalize_step_done(plan, step, reply, edited_paths)
            if self.auto_record_lessons and prior_err and attempt > 1 and state.cwd and not getattr(state, "incognito", False):
                try:
                    from engine.hooks import record_project_lesson

                    record_project_lesson(
                        state.cwd,
                        f"Recovered '{prior_err[:90]}' on: {step_text[:80]}",
                    )
                except Exception:
                    pass
            self._persist(plan, verified_paths=edited_paths)
            return StepResult(
                step_id=step_id,
                status="done",
                attempts=attempt,
                subturns_used=subturn,
                summary=str(step.get("summary") or ""),
                wrap_up_triggered=wrap_up_triggered,
                edited_paths=edited_paths,
                tier_used=tier_used,
            )

        # Subturn budget reached without a verified completion summary.
        _last_err_src = str(step.get("last_error") or "").strip()
        if not _last_err_src and latest_tool_output.strip():
            _last_err_src = latest_tool_output.strip().splitlines()[-1]
        _last_err_short = " ".join(_last_err_src.split())[:80] if _last_err_src else "none"
        err_msg = (
            f"step exceeded subturn cap (used={self.max_subturns}/{self.max_subturns}, "
            f"edited={len(edited_paths)}, last_err={_last_err_short})"
        )
        block = attempt >= self.max_step_attempts
        self._checkpoint_step_artifacts(plan, step, edited_paths)
        _record_step_failure(plan, step, err_msg, block_step=block)
        self._persist(plan, verified_paths=edited_paths)
        return StepResult(
            step_id=step_id,
            status="blocked" if block else "checkpointed",
            attempts=attempt,
            subturns_used=self.max_subturns,
            last_error=err_msg,
            wrap_up_triggered=wrap_up_triggered,
            edited_paths=edited_paths,
            tier_used=tier_used,
        )

    def run_plan(
        self,
        state: AgentState,
        plan: dict[str, Any] | None = None,
        *,
        max_steps: int | None = None,
        on_step: Callable[[StepResult, int, int, dict[str, Any]], None] | None = None,
    ) -> RunResult:
        """Execute actionable steps in plan.json sequentially until done, blocked, or checkpointed."""
        active_plan = plan if plan is not None else load_plan(self.plan_path)
        detected_ws = extract_goal_workspace_dir(str(active_plan.get("goal") or ""), state.cwd)
        if detected_ws:
            state.cwd = detected_ws
        steps = active_plan.get("steps") or []
        if not steps:
            return RunResult(
                plan_status=str(active_plan.get("status") or "idle"),
                completed_steps=0,
                total_steps=0,
            )

        results: list[StepResult] = []
        steps_ran = 0
        halted_reason = ""

        while True:
            if self.cancel_event is not None and self.cancel_event.is_set():
                halted_reason = "cancelled"
                break
            if max_steps is not None and steps_ran >= max_steps:
                halted_reason = "step limit reached"
                break

            step = next_actionable_step(active_plan)
            if step is None:
                break

            remaining = [s for s in steps if s.get("status") in ("pending", "in_progress")]
            is_final_step = len(remaining) <= 1

            res = self.run_step(state, active_plan, step, is_final_step=is_final_step)
            results.append(res)
            steps_ran += 1
            if on_step is not None:
                on_step(res, sum(1 for s in steps if s.get("status") == "done"), len(steps), active_plan)

            if res.status != "done":
                halted_reason = res.last_error or res.status
                break

        done_count = sum(1 for s in steps if s.get("status") == "done")
        if halted_reason and results and results[-1].status == "checkpointed":
            plan_status = "checkpointed"
        else:
            plan_status = str(active_plan.get("status") or "idle")

        return RunResult(
            plan_status=plan_status,
            completed_steps=done_count,
            total_steps=len(steps),
            step_results=results,
            halted_reason=halted_reason,
        )

    def _try_auto_split_blocked(
        self,
        plan: dict[str, Any],
        step: dict[str, Any],
        state: AgentState,
    ) -> bool:
        """Attempt to split a blocked step into >=2 smaller steps via replan_fn."""
        if self.replan_fn is None or int(plan.get("replan_count") or 0) >= self.max_replans:
            return False
        if int(step.get("depth") or 0) >= self.max_depth:
            return False
        try:
            new_steps = self.replan_fn(plan, step, state) or []
        except Exception:
            new_steps = []
        cleaned = [" ".join(str(s).split()) for s in new_steps if s and str(s).strip()]
        if not cleaned:
            return False
        # Avoid pointless 1-step no-op replacement when the blocker was size/subturn cap.
        last_err = str(step.get("last_error") or "").lower()
        if len(cleaned) == 1 and ("subturn cap" in last_err or "unparsed" in last_err):
            return False
        split_blocked_step(plan, step, cleaned[:4])
        self._persist(plan)
        return True

    def _try_proactive_decompose(
        self,
        plan: dict[str, Any],
        step: dict[str, Any],
        state: AgentState,
    ) -> bool:
        """Proactively split an unstarted multi-part step recursively before running tools."""
        if self.decompose_fn is None:
            return False
        if int(step.get("attempts") or 0) > 0:
            return False
        if int(step.get("depth") or 0) >= self.max_depth:
            return False
        if len(plan.get("steps") or []) >= self.max_total_steps:
            return False
        if not step_needs_decomposition(step):
            return False
        try:
            substeps = self.decompose_fn(plan, step, state) or []
        except Exception:
            substeps = []
        cleaned = [" ".join(str(s).split()) for s in substeps if s and str(s).strip()]
        if len(cleaned) < 2:
            return False
        expand_step_children(plan, step, cleaned[:4], reason="decomposed")
        self._persist(plan)
        return True

    def run_until_done(
        self,
        state: AgentState,
        plan: dict[str, Any] | None = None,
        *,
        max_cycles: int = 50,
        max_same_step_failures: int = 3,
        backoff_seconds: float = 1.0,
        summary_path: str | os.PathLike[str] | None = DEFAULT_OVERNIGHT_SUMMARY_PATH,
        on_step: Callable[[StepResult, int, int, dict[str, Any]], None] | None = None,
    ) -> RunResult:
        """Continuously run steps until done/blocked, capped, circuit-broken, or interrupted."""
        active_plan = plan if plan is not None else load_plan(self.plan_path)
        detected_ws = extract_goal_workspace_dir(str(active_plan.get("goal") or ""), state.cwd)
        if detected_ws:
            state.cwd = detected_ws
        steps = active_plan.get("steps") or []
        cycle_cap = max(1, int(max_cycles))
        fail_cap = max(1, int(max_same_step_failures))
        pause_s = max(0.0, float(backoff_seconds))

        if not steps:
            empty_res = RunResult(
                plan_status=str(active_plan.get("status") or "idle"),
                completed_steps=0,
                total_steps=0,
            )
            if summary_path is not None:
                write_overnight_summary(active_plan, empty_res, summary_path, cycles=0)
            return empty_res

        results: list[StepResult] = []
        cycles_ran = 0
        halted_reason = ""
        last_failed_step_id: int | None = None
        same_step_failures = 0
        interrupted = False
        capped = False

        while True:
            if self.cancel_event is not None and self.cancel_event.is_set():
                interrupted = True
                halted_reason = "cancelled"
                break
            if not any(s.get("status") in ("pending", "in_progress") for s in steps):
                break

            if cycles_ran >= cycle_cap:
                capped = True
                halted_reason = f"max_cycles ({cycle_cap}) reached"
                break

            step = next_actionable_step(active_plan)
            if step is None:
                break

            if self._try_proactive_decompose(active_plan, step, state):
                steps = active_plan.get("steps") or []
                continue

            state.failed_tiers.clear()
            remaining = [s for s in steps if s.get("status") in ("pending", "in_progress")]
            is_final_step = len(remaining) <= 1
            step_id = int(step.get("id") or 0)

            try:
                res = self.run_step(state, active_plan, step, is_final_step=is_final_step)
            except KeyboardInterrupt:
                interrupted = True
                halted_reason = "interrupted by user (Ctrl+C)"
                step["last_error"] = halted_reason
                _append_scratchpad(active_plan, [f"Step {step_id} interrupted by user (Ctrl+C)"])
                self._persist(active_plan)
                break

            cycles_ran += 1
            results.append(res)
            done_now = sum(1 for s in steps if s.get("status") == "done")
            if on_step is not None:
                on_step(res, done_now, len(steps), active_plan)

            def _try_swarm_rescue() -> bool:
                eff_online = (
                    str(self.online_mode_fn() if self.online_mode_fn is not None else os.environ.get("GIN_ONLINE_MODE", "offline"))
                    .strip()
                    .lower()
                )
                # Avoid silent 3x API burn from parallel best-of-3 rescue in paid `online` mode;
                # manual `/swarm race` remains explicitly available.
                if eff_online == "online":
                    return False
                if not self.enable_auto_swarm_rescue or is_diagnostic_only_step(step):
                    return False
                try:
                    from engine.remote import should_use_remote_swarm_workers
                    from engine.swarm import can_isolate_swarm, race_best_of_n_step

                    if not can_isolate_swarm(state.cwd):
                        return False
                    eff_hyb_sw = (
                        bool(self.hybrid_swarm_fn())
                        if self.hybrid_swarm_fn is not None
                        else os.environ.get("GIN_HYBRID_SWARM", "1").strip().lower() in ("1", "true", "yes", "on")
                    )
                    rem_conc = should_use_remote_swarm_workers(eff_online, hybrid_swarm=eff_hyb_sw)
                    rescue_res, _summary = race_best_of_n_step(
                        state,
                        active_plan,
                        step,
                        chat_fn=self.chat_fn,
                        tool_fn=self.tool_fn,
                        router=self.router,
                        server_manager=self.server_manager,
                        verify_fn=self.verify_fn,
                        n_candidates=3,
                        max_subturns=self.max_subturns,
                        auto_test_affected=self.auto_test_affected,
                        enable_static_lint=self.enable_static_lint,
                        enable_diff_critic=self.enable_diff_critic,
                        remote_concurrent=rem_conc,
                        on_status=self.swarm_status_fn,
                        on_log=self.swarm_log_fn,
                    )
                    if rescue_res.status == "done":
                        results.append(rescue_res)
                        if on_step is not None:
                            done_after = sum(1 for s in steps if s.get("status") == "done")
                            on_step(rescue_res, done_after, len(steps), active_plan)
                        self._persist(active_plan, verified_paths=rescue_res.edited_paths)
                        return True
                except Exception:
                    pass
                return False

            if res.status == "done":
                last_failed_step_id = None
                same_step_failures = 0
            else:
                if last_failed_step_id == step_id:
                    same_step_failures += 1
                else:
                    last_failed_step_id = step_id
                    same_step_failures = 1

                if res.status == "blocked" or active_plan.get("status") == "blocked":
                    if _try_swarm_rescue():
                        active_plan["status"] = "active"
                        last_failed_step_id = None
                        same_step_failures = 0
                        continue
                    if self._try_auto_split_blocked(active_plan, step, state):
                        steps = active_plan.get("steps") or []
                        last_failed_step_id = None
                        same_step_failures = 0
                        continue
                    halted_reason = res.last_error or f"step {step_id} blocked"
                    break

                if same_step_failures >= fail_cap:
                    if _try_swarm_rescue():
                        last_failed_step_id = None
                        same_step_failures = 0
                        continue
                    if self._try_auto_split_blocked(active_plan, step, state):
                        steps = active_plan.get("steps") or []
                        last_failed_step_id = None
                        same_step_failures = 0
                        continue
                    halted_reason = (
                        f"circuit breaker: step {step_id} failed {same_step_failures} "
                        f"consecutive times ({res.last_error or res.status})"
                    )
                    _record_step_failure(active_plan, step, halted_reason, block_step=True)
                    self._persist(active_plan)
                    break

            # Stop immediately if no actionable steps remain before sleeping.
            if not any(s.get("status") in ("pending", "in_progress") for s in steps):
                break

            if pause_s > 0.0:
                try:
                    time.sleep(pause_s)
                except KeyboardInterrupt:
                    interrupted = True
                    halted_reason = "interrupted by user (Ctrl+C)"
                    _append_scratchpad(active_plan, [halted_reason])
                    self._persist(active_plan)
                    break

        done_count = sum(1 for s in steps if s.get("status") == "done")
        if interrupted:
            plan_status = "interrupted"
        elif capped:
            plan_status = "capped"
        elif done_count == len(steps) or active_plan.get("status") == "done":
            plan_status = "done"
        elif active_plan.get("status") == "blocked":
            plan_status = "blocked"
        elif results and results[-1].status == "checkpointed":
            plan_status = "checkpointed"
        else:
            plan_status = str(active_plan.get("status") or "idle")

        run_result = RunResult(
            plan_status=plan_status,
            completed_steps=done_count,
            total_steps=len(steps),
            step_results=results,
            halted_reason=halted_reason,
        )
        if summary_path is not None:
            write_overnight_summary(active_plan, run_result, summary_path, cycles=cycles_ran)
        return run_result
