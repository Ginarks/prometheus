#!/usr/bin/env python3
"""Interactive v2 CLI & headless runner wiring state, policy, router, server, heartbeat, and Rich UI."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import nullcontext
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
from typing import Any

from rich.panel import Panel
from rich.text import Text

from core.config import GinConfig, load_runtime_config
from core.policy import AUTONOMY_MODES, normalize_autonomy
from core.state import DATA_DIR, PLAN_PATH, AgentState, default_plan, load_plan, save_plan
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
from engine.cli_helpers import (
    CHAT_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    REPLANNER_SYSTEM_PROMPT,
    build_chat_system_prompt as _build_chat_system_prompt,
    close_gate_io_safe as _close_gate_io_safe,
    drain_pasted_stdin_lines as _drain_pasted_stdin_lines,
    format_plan_summary as _format_plan_summary,
    format_step_status_line,
    format_tool_preview as _format_tool_preview,
    launch_headless_daemon,
    parse_exec_args,
    parse_plan_steps,
    reset_web_budget_safe as _reset_web_budget_safe,
    set_plan_executing_safe as _set_plan_executing_safe,
    status_marker,
)
from engine.context import DEFAULT_STATE_PATH
from engine.events import DEFAULT_EVENTS_PATH, Event, EventBus
from engine.executor import DEFAULT_OVERNIGHT_SUMMARY_PATH, RunResult, StepResult, extract_goal_workspace_dir
from engine.heartbeat import (
    DEFAULT_CONTROL_PATH,
    DEFAULT_HEARTBEAT_LOG_PATH,
    DEFAULT_HEARTBEAT_MD_PATH,
    DEFAULT_HEARTBEAT_PATH,
    HeartbeatConfig,
    HeartbeatRunner,
    acquire_foreground_slot,
    load_heartbeat_status,
    send_control_command,
)
from engine.repl_turns import ChatStreamFilter, generate_plan_spec, replan_from_blocker, run_chat_turn_loop
from engine.router import ModelRouter, RouteDecision, resolve_tier_name
from engine.sandbox import is_bwrap_available
from engine.hardware import VALID_SPEC_MODES, detect_vram, normalize_spec_mode
from engine.server import VALID_PREFER_DEVICES, LlamaServerManager, ServerError, normalize_prefer_device
from engine.snapshots import DEFAULT_UNDO_PATH, UndoStore
from engine.worker import ApprovalQueue, TaskWorker
from engine.worktree import (
    WorktreeSession,
    apply_worktree_changes,
    create_worktree_sandbox,
    remove_worktree_sandbox,
    worktree_diff_summary,
    worktree_has_changes,
)
from ui.async_term import AsyncTerminal, default_slash_completer
from ui.tui import (
    RichUI,
    build_dashboard,
    build_help_panel,
    build_plan_table,
    build_status_text,
    format_plain_help,
    setup_readline,
)


class ReplSession:
    """Owns interactive v2 REPL state, slash commands, heartbeat, and Rich UI binding."""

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
        events_path: str | os.PathLike[str] | None = None,
        heartbeat_path: str | os.PathLike[str] | None = None,
        heartbeat_md_path: str | os.PathLike[str] | None = None,
        control_path: str | os.PathLike[str] | None = None,
        show_thoughts: bool = False,
        verbose: bool = False,
        loop_backoff_seconds: float | None = None,
        max_subturns: int | None = None,
        max_chat_subturns: int | None = None,
        config: GinConfig | None = None,
        out: Any = None,
        confirm_fn: Callable[[str], str] | None = None,
        ui: RichUI | None = None,
        async_term: AsyncTerminal | None = None,
        approval_queue: ApprovalQueue | None = None,
        worker: TaskWorker | None = None,
        headless: bool = False,
    ) -> None:
        self.config = config or load_runtime_config()
        self.state = state or AgentState(
            autonomy=self.config.default_autonomy,
            prefer_device=self.config.prefer_device,
            spec_mode=self.config.spec_mode,
        )
        self.state.autonomy = normalize_autonomy(self.state.autonomy)
        self.state.prefer_device = normalize_prefer_device(getattr(self.state, "prefer_device", self.config.prefer_device))
        self.state.spec_mode = normalize_spec_mode(getattr(self.state, "spec_mode", self.config.spec_mode))
        self.plan_path = Path(plan_path).expanduser()
        self.state_path = Path(state_path).expanduser()
        self.allow_path = Path(allow_path).expanduser()
        self.overnight_summary_path = Path(overnight_summary_path).expanduser()

        # Isolate runtime heartbeat/event files alongside custom plan_path during tests.
        is_default_plan = self.plan_path.resolve() == PLAN_PATH.resolve()
        runtime_dir = DATA_DIR if is_default_plan else self.plan_path.parent
        self.events_path = Path(events_path).expanduser() if events_path else (
            DEFAULT_EVENTS_PATH if is_default_plan else runtime_dir / "events.jsonl"
        )
        self.heartbeat_path = Path(heartbeat_path).expanduser() if heartbeat_path else (
            DEFAULT_HEARTBEAT_PATH if is_default_plan else runtime_dir / "heartbeat.json"
        )
        self.heartbeat_md_path = Path(heartbeat_md_path).expanduser() if heartbeat_md_path else (
            DEFAULT_HEARTBEAT_MD_PATH if is_default_plan else runtime_dir / "HEARTBEAT.md"
        )
        self.control_path = Path(control_path).expanduser() if control_path else (
            DEFAULT_CONTROL_PATH if is_default_plan else runtime_dir / "control.json"
        )
        self.undo_store = UndoStore(DEFAULT_UNDO_PATH if is_default_plan else runtime_dir / "undo_history.json")
        self.worktree_session: WorktreeSession | None = None

        self.show_thoughts = show_thoughts
        self.verbose = verbose
        self._in_exec = False
        self._in_chat = False
        self._headless = bool(headless)
        self._owns_heartbeat_daemon = False
        self.loop_backoff_seconds = max(
            0.0,
            float(self.config.exec_backoff_seconds if loop_backoff_seconds is None else loop_backoff_seconds),
        )
        self.max_subturns = max(1, int(self.config.max_subturns if max_subturns is None else max_subturns))
        self.max_chat_subturns = max(
            1,
            int(self.config.max_chat_subturns if max_chat_subturns is None else max_chat_subturns),
        )
        self.out = sys.stdout if out is None else out
        self.ui = ui or RichUI(out=self.out)
        self.async_term = async_term
        if self.async_term is not None and self.async_term.on_resize_fn is None:
            self.async_term.on_resize_fn = self._on_term_resize
        self.route_mode = "auto"
        self.prev_route_mode = "auto"

        self.event_bus = EventBus(self.events_path)
        self.approval_queue = approval_queue or ApprovalQueue(event_bus=self.event_bus)
        self.worker = worker or TaskWorker(
            event_bus=self.event_bus,
            approval_queue=self.approval_queue,
        )
        self._live_refresh_cb: Callable[[], None] | None = None
        self._dock_cache_ts = 0.0
        self._dock_cache_cols = 0
        self._dock_cache_str = ""
        self._stream_tps = 0.0
        self._stream_tokens = 0
        self._stream_active = False
        self._last_tps_dock_ts = 0.0
        self.event_bus.subscribe(self._on_event)

        ctx_limit = get_llama_ctx()
        self.router = router or ModelRouter(ctx_limit=ctx_limit)
        self.server_manager = server_manager or LlamaServerManager()
        self._stream_filter = (
            ChatStreamFilter(
                self.async_term.write_stream_delta,
                verbose_fn=lambda: self.verbose,
                flush_fn=self.async_term.flush_stream,
            )
            if self.async_term is not None
            else None
        )
        self.chat_fn = chat_fn or make_chat_fn(
            self.state,
            self.server_manager,
            show_thoughts=lambda: self.show_thoughts,
            use_heartbeat=lambda: self.verbose and self.async_term is None and not self._headless,
            suppress_stream=lambda: self._headless or (self._in_exec and not self.verbose),
            stream_out=self.out,
            on_token=self._stream_filter.feed if self._stream_filter is not None else None,
            on_tps=self._on_stream_tps,
            on_tool_mode=lambda mode: self.event_bus.emit(
                Event(kind="info", message=f"tool calling mode: {mode}", data={"tool_mode": mode})
            ),
            cancel_event=self.worker.cancel_event,
            timeout=self.config.chat_timeout_seconds,
        )

        def _wrapped_confirm(prompt: str) -> str:
            if confirm_fn is not None:
                if self.async_term is None:
                    with self.ui.suspend_live():
                        return confirm_fn(prompt)
                return confirm_fn(prompt)
            if self._headless:
                return "n"
            if self.async_term is not None:
                raw_cmd = prompt.strip()
                if raw_cmd.startswith("$ "):
                    raw_cmd = raw_cmd[2:].split("   (Y/n", 1)[0].strip()
                return self.approval_queue.request_approval(
                    raw_cmd,
                    prompt,
                    cancel_event=self.worker.cancel_event,
                )
            with self.ui.suspend_live():
                from engine.adapters import _default_confirm_gate
                return _default_confirm_gate(prompt)

        def _tool_log(msg: str) -> None:
            if self.async_term is not None:
                self.async_term.write_above_prompt(msg)
            elif not self._in_exec or not self.ui.is_interactive:
                self._println(msg)

        effective_confirm = (
            _wrapped_confirm
            if (confirm_fn is not None or self._headless or self.async_term is not None or self.ui.is_interactive)
            else None
        )
        self.tool_fn = tool_fn or make_tool_fn(
            allow_path=self.allow_path,
            confirm_fn=effective_confirm,
            log_fn=_tool_log,
        )
        self.executor = DurableStepExecutor(
            chat_fn=self.chat_fn,
            tool_fn=self.tool_fn,
            router=self.router,
            server_manager=self.server_manager,
            auto_test_affected=bool(getattr(self.state, "auto_test", False) or self.config.auto_test),
            plan_path=self.plan_path,
            state_path=self.state_path,
            max_subturns=self.max_subturns,
            max_replans=self.config.max_replans,
            max_depth=self.config.max_depth,
            max_total_steps=self.config.max_total_steps,
            ctx_limit=ctx_limit,
            on_tool=self._on_exec_tool,
            replan_fn=self._replan_from_blocker,
            decompose_fn=self._replan_from_blocker,
            cancel_event=self.worker.cancel_event,
            undo_store=self.undo_store,
        )
        self.heartbeat_config = HeartbeatConfig(
            heartbeat_path=self.heartbeat_path,
            heartbeat_md_path=self.heartbeat_md_path,
            control_path=self.control_path,
            plan_path=self.plan_path,
            summary_path=self.overnight_summary_path,
            events_path=self.events_path,
        )
        self.heartbeat = HeartbeatRunner(
            self.state,
            self.executor,
            server_manager=self.server_manager,
            event_bus=self.event_bus,
            replan_fn=self._replan_from_blocker,
            busy_fn=lambda: self._in_exec or self._in_chat or self.worker.is_busy,
            config=self.heartbeat_config,
            headless=self._headless,
        )

        if not self.state.msgs:
            self.state.msgs = [{"role": "system", "content": _build_chat_system_prompt("", self.state.cwd)}]

    def _flush_chat_stream(self) -> None:
        if self._stream_filter is not None:
            self._stream_filter.flush()
        elif self.async_term is not None:
            self.async_term.flush_stream()

    def build_prompt(self) -> str:
        """Dynamic prompt label reflecting pending approvals or active background tasks."""
        dock_colored = bool(self.async_term is not None and getattr(self.async_term, "_dock_active", False))
        pending = self.approval_queue.current_prompt()
        if pending is not None:
            raw = f"approve #{pending.request_id} [y/n/s/a]> "
            return f"\x1b[1;33m{raw}\x1b[0m" if dock_colored else raw
        if self.worker.is_busy:
            label = self.worker.current_label or "busy"
            raw = f"{self.config.prompt_label} [{label}]> "
            return f"\x1b[1;36m{raw}\x1b[0m" if dock_colored else raw
        raw_idle = f"{self.config.prompt_label}> "
        return f"\x1b[1;34m{raw_idle}\x1b[0m" if dock_colored else raw_idle

    def _on_stream_tps(self, tps: float, tokens: int, active: bool) -> None:
        self._stream_tps = max(0.0, float(tps))
        self._stream_tokens = max(0, int(tokens))
        self._stream_active = bool(active)
        self._dock_cache_ts = 0.0
        if self.async_term is not None:
            now = time.monotonic()
            if (not active) or (now - self._last_tps_dock_ts >= 0.25):
                self._last_tps_dock_ts = now
                self.async_term.refresh_dock()

    def _on_term_resize(self, cols: int, _rows: int) -> None:
        self._dock_cache_ts = 0.0
        try:
            self.ui.console.width = max(20, int(cols))
        except Exception:
            pass

    def build_dock_status(self, max_cols: int | None = None) -> str:
        """Width-adaptive, cached single-line status string for the bottom dock divider."""
        cols = max(20, int(max_cols)) if max_cols is not None else 110
        now = time.monotonic()
        if self._dock_cache_str and self._dock_cache_cols == cols and (now - self._dock_cache_ts) < 0.5:
            return self._dock_cache_str

        tier = resolve_tier_name(self.state.active_server_model) or "-"
        dot = "●" if self.state.active_server_pid else "·"
        tier_seg = f"{tier}{dot}"
        rate_seg = (
            f"{self._stream_tps:.1f}t/s{'*' if self._stream_active else ''}"
            if self._stream_tps > 0.0
            else ("...t/s*" if self._stream_active else "")
        )
        hb = load_heartbeat_status(self.heartbeat_path)
        hb_mode = str(hb.get("mode") or "off") if hb.get("running") else "off"
        plan = load_plan(self.plan_path)
        steps = plan.get("steps") or []
        done_n = sum(1 for s in steps if s.get("status") == "done")
        p_st = str(plan.get("status") or "idle")
        plan_seg = f"plan:{done_n}/{len(steps)} ({p_st})" if cols >= 80 else f"p:{done_n}/{len(steps)}"

        if cols < 68:
            parts = [tier_seg]
            if rate_seg:
                parts.append(rate_seg)
            parts.append(plan_seg)
        elif cols < 100:
            raw_cwd = self.state.cwd or "-"
            short_cwd = raw_cwd if len(raw_cwd) <= 16 else "..." + raw_cwd[-13:]
            parts = [f"cwd:{short_cwd}", self.state.autonomy[:3], tier_seg]
            if rate_seg:
                parts.append(rate_seg)
            parts.append(f"hb:{hb_mode}")
            parts.append(plan_seg)
        else:
            raw_cwd = self.state.cwd or "-"
            cwd_cap = min(38, max(20, cols // 4))
            short_cwd = raw_cwd if len(raw_cwd) <= cwd_cap else "..." + raw_cwd[-(cwd_cap - 3) :]
            parts = [f"cwd:{short_cwd}", self.state.autonomy, tier_seg]
            if rate_seg:
                parts.append(rate_seg)
            parts.append(f"hb:{hb_mode}")
            parts.append(plan_seg)

        summary = " │ ".join(parts)
        self._dock_cache_ts = now
        self._dock_cache_cols = cols
        self._dock_cache_str = summary
        return summary

    def _println(self, text: str = "") -> None:
        self._dock_cache_ts = 0.0
        if self.async_term is not None:
            self.async_term.write_above_prompt(text)
            return
        self.out.write(f"{text}\n")
        self.out.flush()

    def _print_renderable(self, item: Any) -> None:
        self._dock_cache_ts = 0.0
        if self.async_term is not None:
            self.async_term.write_above_prompt(item)
            return
        self.ui.console.print(item)

    def _on_event(self, ev: Event) -> None:
        cb = self._live_refresh_cb
        if cb is not None:
            try:
                cb()
            except Exception:
                pass
        if self.async_term is None:
            return
        if ev.kind == "tool":
            row = Text("  ")
            if ev.data.get("failed"):
                row.append("[!] -> ", style="bold red")
                row.append(ev.message, style="red")
            else:
                row.append("[·] -> ", style="dim cyan")
                row.append(ev.message, style="dim")
            self.async_term.write_above_prompt(row)
        elif ev.kind in ("step_done", "step_fail"):
            self._dock_cache_ts = 0.0
            row = Text("  ")
            style = "green" if ev.kind == "step_done" else "bold red"
            row.append(ev.message, style=style)
            self.async_term.write_above_prompt(row)
        elif ev.kind == "approval":
            row = Text("  ")
            row.append("[?] ", style="bold yellow")
            row.append(ev.message, style="yellow")
            self.async_term.write_above_prompt(row)
            self.async_term.redraw_prompt()
        elif ev.kind in ("error", "task_cancel", "task_error"):
            row = Text("  ")
            row.append("[!] ", style="bold red")
            row.append(ev.message, style="red")
            self.async_term.write_above_prompt(row)
            self.async_term.redraw_prompt()
        elif ev.kind in ("worker", "task_done"):
            self._dock_cache_ts = 0.0
            if self.verbose and ev.kind == "worker":
                row = Text("  ")
                row.append("[⚙] ", style="cyan")
                row.append(ev.message, style="dim")
                self.async_term.write_above_prompt(row)
            self.async_term.redraw_prompt()
        elif ev.kind == "exec_start" and self.verbose:
            row = Text("  ")
            row.append("[→] ", style="bold cyan")
            row.append(ev.message)
            self.async_term.write_above_prompt(row)
        elif ev.kind == "exec_done":
            self._dock_cache_ts = 0.0
            self.async_term.redraw_prompt()

    def _on_exec_tool(self, out: str, failed: bool) -> None:
        marker = "[!]" if failed else "[·]"
        preview = _format_tool_preview(out, max_chars=240, max_lines=4)
        self.event_bus.emit("tool", preview, failed=failed)
        if self.async_term is None and not self.ui.is_interactive:
            self._println(f"  {marker} -> {preview}")

    def _replan_from_blocker(
        self,
        plan: dict[str, Any],
        blocked_step: dict[str, Any],
        state: AgentState,
    ) -> list[str] | None:
        steps = replan_from_blocker(self, plan, blocked_step, state)
        if steps and len(steps) >= 2:
            action = "replan" if blocked_step.get("last_error") else "decompose"
            depth = int(blocked_step.get("depth") or 0)
            self._println(
                f"  [{action}] expanded step {blocked_step.get('id', '?')} "
                f"(depth {depth}->{depth + 1}) into {len(steps[:4])} sub-steps"
            )
        elif steps:
            if not blocked_step.get("last_error"):
                return None
            self._println(f"  [replan] updated step {blocked_step.get('id', '?')}")
        return steps

    def print_status_banner(self) -> None:
        plan = load_plan(self.plan_path)
        hb = load_heartbeat_status(self.heartbeat_path)
        if self.async_term is not None:
            if getattr(self.async_term, "_dock_active", False):
                self.async_term.write_above_prompt(
                    f"  {self.config.agent_name} {self.config.version_label} ready "
                    "(/help, /status, /plan, /quit — Ctrl+C cancels active task)"
                )
                return
            online = self.server_manager.check_health()
            self.async_term.write_above_prompt(
                build_status_text(self.state, plan, hb, server_online=online)
            )
            return
        online = self.server_manager.check_health() if self.ui.is_interactive else None
        if self.ui.is_interactive:
            self.ui.print_status_bar(
                self.state,
                plan,
                hb,
                server_online=online,
                tps=self._stream_tps,
                tps_active=self._stream_active,
            )
        else:
            steps = plan.get("steps") or []
            done_n = sum(1 for s in steps if s.get("status") == "done")
            self._println(
                f"{self.config.app_title} {self.config.version_label} | cwd={self.state.cwd} | autonomy={self.state.autonomy} "
                f"| hb={hb.get('mode', 'off')} | plan={done_n}/{len(steps)}"
            )

    def reset(self) -> None:
        """Handle /reset: reset session flags and clear conversation history."""
        self.state.reset_session_flags()
        self.state.last_gear = 0
        self.state.msgs = [{"role": "system", "content": _build_chat_system_prompt("", self.state.cwd)}]
        self.route_mode = "auto"
        self.prev_route_mode = "auto"
        self.event_bus.emit("info", "Session flags and conversation history cleared")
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

    def _handle_undo_cmd(self, arg: str) -> None:
        cleaned = (arg or "").strip()
        if cleaned.lower() in ("list", "ls", "history"):
            items = self.undo_store.list_batches(limit=8)
            if not items:
                self._println("  [undo] no saved file checkpoints yet")
                return
            for item in items:
                files_str = ", ".join(item["files"][:5]) + (" ..." if len(item["files"]) > 5 else "")
                self._println(f"  [undo #{item['index']}] {item['label']} ({files_str})")
            return

        count = 1
        if cleaned:
            if not cleaned.isdigit() or int(cleaned) < 1:
                self._println("  [undo] usage: /undo [list|<count>]")
                return
            count = int(cleaned)

        reverted, notes = self.undo_store.undo(count=count)
        if not reverted:
            self._println("  [undo] nothing to revert")
            return
        labels = ", ".join(str(b.get("label") or "edit") for b in reverted[:3])
        summary = ", ".join(notes[:8]) + (f" (+{len(notes) - 8} more)" if len(notes) > 8 else "")
        self._println(f"  [undo] reverted {len(reverted)} checkpoint(s) ({labels}): {summary or 'no files changed'}")

    def enable_worktree(self) -> WorktreeSession:
        """Create and switch cwd into an isolated detached git worktree."""
        if self.worktree_session is not None and self.worktree_session.active:
            return self.worktree_session
        wt = create_worktree_sandbox(self.state.cwd)
        self.worktree_session = wt
        self.state.cwd = str(wt.effective_cwd)
        self._println(f"  [worktree] isolated at {wt.effective_cwd} (from {wt.orig_cwd})")
        return wt

    def _handle_worktree_cmd(self, arg: str) -> None:
        cleaned = (arg or "").strip().lower()
        if cleaned in ("", "start", "on", "create"):
            try:
                wt = self.enable_worktree()
                if cleaned == "":
                    self._println(f"  [worktree] active={wt.active} root={wt.worktree_root}")
            except RuntimeError as exc:
                self._println(f"  [worktree] {exc}")
            return
        wt = self.worktree_session
        if wt is None or not wt.active:
            self._println("  [worktree] none active (use '/worktree start' inside a git repo)")
            return
        if cleaned in ("status", "diff"):
            self._println(worktree_diff_summary(wt))
            return
        if cleaned == "apply":
            res = apply_worktree_changes(wt)
            self._println(f"  [worktree] {res}")
            if not res.startswith("error:"):
                orig = str(wt.orig_cwd)
                remove_worktree_sandbox(wt)
                self.worktree_session = None
                self.state.cwd = orig
                self._println(f"  [cwd] restored to {self.state.cwd}")
            return
        if cleaned in ("drop", "stop", "discard", "off"):
            orig = str(wt.orig_cwd)
            remove_worktree_sandbox(wt)
            self.worktree_session = None
            self.state.cwd = orig
            self._println(f"  [worktree] dropped; cwd restored to {self.state.cwd}")
            return
        self._println("  [worktree] usage: /worktree [start|status|diff|apply|drop]")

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

    def _handle_sandbox_cmd(self, arg: str) -> None:
        cleaned = (arg or "").strip().lower()
        if not cleaned or cleaned == "status":
            self._println(f"  [sandbox] mode={self.state.sandbox} (bwrap_installed={is_bwrap_available()})")
            return
        if cleaned in ("on", "bwrap"):
            if not is_bwrap_available():
                self._println("  [sandbox] error: 'bwrap' (bubblewrap) is not installed on PATH")
                return
            self.state.sandbox = "bwrap"
            self._println("  [sandbox] set to bwrap (read-only root, writable cwd)")
            return
        if cleaned in ("off", "none"):
            self.state.sandbox = "off"
            self._println("  [sandbox] disabled")
            return
        self._println("  [sandbox] usage: /sandbox [bwrap|off|status]")

    def _handle_prefer_cmd(self, arg: str) -> None:
        cleaned = (arg or "").strip().lower()
        if not cleaned or cleaned == "status":
            vram = detect_vram()
            vram_txt = ""
            if vram is not None:
                gib = 1024 ** 3
                vram_txt = f" | free={vram.free_bytes / gib:.1f}G VRAM + {vram.gtt_free_bytes / gib:.1f}G GTT"
            note_txt = f" | last={self.server_manager.last_moe_note}" if self.server_manager.last_moe_note else ""
            self._println(
                f"  [prefer] current={self.state.prefer_device} (options: default, balanced, gpu, cpu, cpu-only)"
                f"{vram_txt}{note_txt}"
            )
            return
        if cleaned == "auto":
            cleaned = "balanced"
        elif cleaned in ("cpu_only", "cpuonly"):
            cleaned = "cpu-only"
        if cleaned not in VALID_PREFER_DEVICES:
            self._println("  [prefer] usage: /prefer [default|balanced|gpu|cpu|cpu-only|status]")
            return
        self.state.prefer_device = cleaned
        self._println(f"  [prefer] set to {cleaned} (applied on next tier load/switch)")

    def _handle_spec_cmd(self, arg: str) -> None:
        cleaned = (arg or "").strip().lower()
        if not cleaned or cleaned == "status":
            note = f" | last={self.server_manager.last_spec_note}" if self.server_manager.last_spec_note else ""
            self._println(
                f"  [spec] current={self.state.spec_mode} "
                f"(options: default, ngram, ngram-strict, ngram-cache, ngram-simple, off){note}"
            )
            return
        norm = normalize_spec_mode(cleaned)
        if cleaned.replace("_", "-") not in VALID_SPEC_MODES and cleaned not in (
            "on",
            "ngram-mod",
            "mod",
            "none",
            "disabled",
            "1",
            "0",
            "true",
            "false",
        ):
            self._println("  [spec] usage: /spec [default|ngram|ngram-strict|ngram-cache|ngram-simple|off|status]")
            return
        self.state.spec_mode = norm
        self._println(f"  [spec] set to {norm} (applied on next tier load/switch)")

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

    def _handle_heartbeat_cmd(self, arg: str) -> None:
        parts = arg.strip().lower().split()
        sub = parts[0] if parts else "status"
        daemon_st = load_heartbeat_status(self.heartbeat_path)
        daemon_running = bool(daemon_st.get("running") and daemon_st.get("headless"))

        if sub == "start":
            interval = None
            if len(parts) > 1:
                try:
                    interval = float(parts[1])
                    self.heartbeat.set_fixed_interval(interval)
                except ValueError:
                    pass
            if self.async_term is not None:
                started, _pid, msg = launch_headless_daemon(
                    autonomy=self.state.autonomy,
                    cwd=self.state.cwd,
                    interval_s=interval if interval is not None else self.heartbeat.config.fixed_interval_s,
                    heartbeat_path=self.heartbeat_path,
                )
                if started:
                    self._owns_heartbeat_daemon = True
                marker = "[✓]" if started else "[·]"
                self._println(f"  {marker} heartbeat (isolated): {msg}")
                return
            self.heartbeat.start_in_thread()
            self._println("  [♥] dynamic heartbeat started in background thread")
            return

        if sub == "stop":
            if daemon_running:
                send_control_command("stop", control_path=self.control_path)
                self._owns_heartbeat_daemon = False
                self._println(f"  [♥] sent stop signal to heartbeat daemon pid={daemon_st.get('pid')}")
            if self.heartbeat.is_running or not daemon_running:
                self.heartbeat.stop()
                if not daemon_running:
                    self._println("  [♥] dynamic heartbeat stopped")
            return

        if sub == "pause":
            if daemon_running:
                send_control_command("pause", control_path=self.control_path)
                self._println("  [♥] heartbeat daemon pause requested")
            else:
                self.heartbeat.pause()
                self._println("  [♥] heartbeat paused")
            return

        if sub == "resume":
            if daemon_running:
                send_control_command("resume", control_path=self.control_path)
                self._println("  [♥] heartbeat daemon resume requested")
            else:
                self.heartbeat.resume()
                self._println("  [♥] heartbeat resumed")
            return

        if sub == "wake":
            if daemon_running:
                send_control_command("wake", control_path=self.control_path)
                self._println("  [♥] heartbeat daemon wake requested")
            elif self.heartbeat.is_running:
                self.heartbeat.wake()
                self._println("  [♥] heartbeat woken")
            elif self.async_term is not None:
                self.worker.submit("hb-tick", lambda _ev: self.heartbeat.tick())
                self._println("  [♥] queued single heartbeat tick")
            else:
                snap = self.heartbeat.tick()
                self._println(f"  [♥] single tick -> mode={snap.mode} | plan={snap.completed_steps}/{snap.total_steps}")
            return

        if sub == "auto":
            self.heartbeat.set_fixed_interval(None)
            self._println("  [♥] dynamic adaptive interval restored")
            return

        if sub == "status":
            st = load_heartbeat_status(self.heartbeat_path)
            self._println(
                f"  [♥] running={st.get('running', False)} mode={st.get('mode', 'stopped')} "
                f"interval={st.get('interval_s', '-')}s ticks={st.get('ticks', 0)} "
                f"pid={st.get('pid', '-')} reason={st.get('reason', '-')}"
            )
            return

        try:
            sec = float(sub)
            self.heartbeat.set_fixed_interval(sec)
            self._println(f"  [♥] heartbeat interval set to {sec}s")
        except ValueError:
            self._println("  [♥] usage: /heartbeat [start|stop|pause|resume|wake|auto|status|<seconds>]")

    def _handle_bg_cmd(self, arg: str) -> None:
        parts = arg.strip().lower().split()
        sub = parts[0] if parts else "status"

        if sub == "start":
            interval = None
            if len(parts) > 1:
                try:
                    interval = float(parts[1])
                except ValueError:
                    pass
            started, pid, msg = launch_headless_daemon(
                autonomy=self.state.autonomy,
                cwd=self.state.cwd,
                interval_s=interval,
                heartbeat_path=self.heartbeat_path,
            )
            marker = "[✓]" if started else "[·]"
            self._println(f"  {marker} bg: {msg}")
            return

        if sub == "stop":
            st = load_heartbeat_status(self.heartbeat_path)
            if not st.get("running"):
                self._println("  [·] bg: no running heartbeat daemon")
                return
            send_control_command("stop", control_path=self.control_path)
            self._println(f"  [✓] bg: sent stop signal to pid={st.get('pid')}")
            return

        if sub == "attach":
            self.ui.watch_detached(
                state=self.state,
                plan_path=self.plan_path,
                heartbeat_path=self.heartbeat_path,
                events_path=self.events_path,
            )
            return

        st = load_heartbeat_status(self.heartbeat_path)
        self._println(
            f"  [·] bg: running={st.get('running', False)} headless={st.get('headless', False)} "
            f"pid={st.get('pid', '-')} mode={st.get('mode', 'stopped')} "
            f"plan={st.get('completed_steps', 0)}/{st.get('total_steps', 0)}"
        )

    def run_plan_execution(
        self,
        *,
        max_steps: int | None = None,
        until_done: bool = False,
        max_cycles: int = 50,
    ) -> RunResult:
        plan = load_plan(self.plan_path)
        self._align_cwd_to_goal(str(plan.get("goal") or ""))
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
        self.event_bus.emit(
            "exec_start",
            f"Started {'exec loop' if until_done else 'exec'}: {goal}",
            until_done=until_done,
        )
        if not self.ui.is_interactive or self.async_term is not None:
            if until_done:
                self._println(f"  [→] exec loop | goal={goal} | steps={len(steps)} | max_cycles={max_cycles}")
            else:
                step_label = f"max_steps={max_steps}" if max_steps is not None else f"steps={len(steps)}"
                self._println(f"  [→] exec | goal={goal} | {step_label}")
            if self.verbose:
                self._println(_format_plan_summary(plan))

        def _render_live():
            cur_plan = load_plan(self.plan_path)
            hb = load_heartbeat_status(self.heartbeat_path)
            return build_dashboard(
                self.state,
                cur_plan,
                hb,
                self.event_bus.recent(10),
                server_online=bool(self.state.active_server_pid) or None,
            )

        def _on_step(step_res: StepResult, done_n: int, total: int, _plan: dict[str, Any]) -> None:
            kind = "step_done" if step_res.status == "done" else "step_fail"
            self.event_bus.emit(
                kind,
                format_step_status_line(step_res, total, verbose=self.verbose).strip(),
                step_id=step_res.step_id,
                status=step_res.status,
                subturns=step_res.subturns_used,
            )
            if self.async_term is None and not self.ui.is_interactive:
                self._println(format_step_status_line(step_res, total, verbose=self.verbose))

        _set_plan_executing_safe(True)
        self._in_exec = True
        slot_ctx = (
            nullcontext()
            if self._headless
            else acquire_foreground_slot(self.heartbeat_config.resolved_slot_lock_path)
        )
        live_ctx = nullcontext(None) if self.async_term is not None else self.ui.live_exec_view(_render_live)
        try:
            with slot_ctx, live_ctx as refresh_cb:
                self._live_refresh_cb = refresh_cb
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
            self._live_refresh_cb = None
            self._in_exec = False
            _set_plan_executing_safe(False)
            if self.async_term is not None:
                self.async_term.flush_stream()

        reason_note = f" | {res.halted_reason}" if res.halted_reason else ""
        summary_note = f" | summary={self.overnight_summary_path}" if until_done else ""
        marker = status_marker(res.plan_status)
        summary_line = (
            f"  {marker} exec{' loop' if until_done else ''} | status={res.plan_status} "
            f"| {res.completed_steps}/{res.total_steps} steps{reason_note}{summary_note}"
        )
        self.event_bus.emit("exec_done", summary_line.strip(), plan_status=res.plan_status)
        self._println(summary_line)
        return res

    def _align_cwd_to_goal(self, goal: str) -> None:
        target_ws = extract_goal_workspace_dir(goal, self.state.cwd)
        if target_ws:
            self.state.cwd = target_ws
            self._println(f"  [cwd] auto-set to {target_ws}")

    def create_plan(self, goal: str, *, steps: list[str] | None = None, contract: str = "") -> dict[str, Any]:
        clean_goal = goal.strip()
        self._align_cwd_to_goal(clean_goal)
        parsed = [s for s in (steps or []) if s.strip()]
        plan_contract = contract.strip()
        if not parsed:
            parsed, gen_contract = generate_plan_spec(self, clean_goal)
            if not plan_contract:
                plan_contract = gen_contract

        if not parsed:
            parsed = [clean_goal]
        plan = default_plan(goal=clean_goal, steps=parsed)
        plan["cwd"] = self.state.cwd
        if plan_contract:
            plan["contract"] = plan_contract[:380]
        save_plan(plan, self.plan_path)
        self.event_bus.emit("info", f"Saved plan ({len(parsed)} steps): {clean_goal[:80]}")
        if self.async_term is not None:
            g_short = " ".join(str(plan.get("goal") or "(none)").split())[:90]
            self.async_term.write_above_prompt(
                Panel(
                    build_plan_table(plan),
                    title=f"Plan: {g_short} [{plan.get('status', 'idle')}]",
                    border_style="cyan",
                )
            )
        elif self.ui.is_interactive:
            self.ui.print_plan(plan)
        else:
            self._println(f"  [plan] saved {len(parsed)} steps -> {self.plan_path}")
            self._println(_format_plan_summary(plan))
        self.heartbeat.wake()
        return plan

    def _run_chat_turn(self, user_text: str) -> None:
        self._in_chat = True
        slot_ctx = (
            nullcontext()
            if self._headless
            else acquire_foreground_slot(self.heartbeat_config.resolved_slot_lock_path)
        )
        try:
            with slot_ctx:
                run_chat_turn_loop(self, user_text)
        finally:
            self._in_chat = False
            self._flush_chat_stream()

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
            if self.async_term is not None or self.ui.is_interactive:
                self._print_renderable(build_help_panel())
            else:
                self._println(format_plain_help())
            return True

        if low in ("/cancel", "/stop"):
            cancelled = self.worker.cancel_current()
            pending_n = self.approval_queue.cancel_all()
            if cancelled or pending_n:
                self._println("  [cancel] requested cancellation of active background task")
            else:
                self._println("  [cancel] no active background task")
            return True

        if low == "/status":
            plan = load_plan(self.plan_path)
            hb = load_heartbeat_status(self.heartbeat_path)
            if self.async_term is not None or self.ui.is_interactive:
                self._print_renderable(
                    build_dashboard(
                        self.state,
                        plan,
                        hb,
                        self.event_bus.recent(8),
                        server_online=self.server_manager.check_health(),
                        tps=self._stream_tps,
                        tps_active=self._stream_active,
                        max_width=getattr(self.ui.console, "width", None),
                    )
                )
            else:
                self.print_status_banner()
                self._println(_format_plan_summary(plan))
            return True

        if low == "/cwd" or low.startswith("/cwd "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            self._handle_cwd_cmd(arg)
            return True

        if low == "/undo" or low.startswith("/undo "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            self._handle_undo_cmd(arg)
            return True

        if low == "/worktree" or low.startswith("/worktree "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            self._handle_worktree_cmd(arg)
            return True

        if low == "/heartbeat" or low.startswith("/heartbeat "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            self._handle_heartbeat_cmd(arg)
            return True

        if low == "/bg" or low.startswith("/bg "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            self._handle_bg_cmd(arg)
            return True

        if low in ("/attach", "/watch"):
            self.ui.watch_detached(
                state=self.state,
                plan_path=self.plan_path,
                heartbeat_path=self.heartbeat_path,
                events_path=self.events_path,
            )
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

        if low == "/sandbox" or low.startswith("/sandbox "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            self._handle_sandbox_cmd(arg)
            return True

        if low == "/prefer" or low.startswith("/prefer "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            self._handle_prefer_cmd(arg)
            return True

        if low == "/spec" or low.startswith("/spec "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            self._handle_spec_cmd(arg)
            return True

        if low in ("/q3", "/q4", "/caveman", "/auto") or low.startswith(("/q3 ", "/q4 ", "/caveman ")):
            parts = user.split(maxsplit=1)
            self._handle_route_cmd(parts[0].lower(), parts[1] if len(parts) > 1 else "")
            return True

        # Start of a new active turn: clear transient per-turn failed tiers.
        self.start_new_turn()

        if low == "/plan":
            plan = load_plan(self.plan_path)
            if self.async_term is not None:
                g_short = " ".join(str(plan.get("goal") or "(none)").split())[:90]
                self.async_term.write_above_prompt(
                    Panel(
                        build_plan_table(plan),
                        title=f"Plan: {g_short} [{plan.get('status', 'idle')}]",
                        border_style="cyan",
                    )
                )
            elif self.ui.is_interactive:
                self.ui.print_plan(plan)
            else:
                self._println(_format_plan_summary(plan))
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
                self.run_plan_execution(until_done=True, max_cycles=limit or self.config.max_cycles)
            else:
                self.run_plan_execution(max_steps=limit)
            return True

        if low == "/step":
            self.run_plan_execution(max_steps=1)
            return True

        self._run_chat_turn(user)
        return True

    def dispatch_async(self, raw_line: str) -> bool:
        """Process one line without blocking the prompt: resolve approvals, run fast commands, or queue model jobs."""
        raw_clean = strip_control_chars(raw_line)
        ans_low = raw_clean.strip().lower()
        if self.approval_queue.has_pending() and ans_low in ("y", "yes", "n", "no", "s", "a"):
            norm = "y" if ans_low in ("y", "yes") else ("n" if ans_low in ("n", "no") else ans_low)
            if self.approval_queue.resolve(norm):
                self._println(f"  [approval] -> {norm}")
            if self.async_term is not None:
                self.async_term.redraw_prompt()
            return True

        raw_lines = raw_clean.splitlines()
        user = "\n".join(raw_lines).strip()
        if not user:
            return True

        first_line = next((ln.strip() for ln in raw_lines if ln.strip()), "")
        low = first_line.lower()

        if low in ("/quit", "/exit", "q", "quit", "exit"):
            return False

        if low in ("/attach", "/watch"):
            if self.async_term is not None:
                self.async_term.restore()
                try:
                    self.ui.watch_detached(
                        state=self.state,
                        plan_path=self.plan_path,
                        heartbeat_path=self.heartbeat_path,
                        events_path=self.events_path,
                    )
                finally:
                    self.async_term.enter()
                    self.async_term.redraw_prompt()
                return True
            return self.handle_line(raw_line)

        if low == "/reset" or low == "/undo" or low.startswith("/undo ") or low.startswith("/worktree"):
            if self.worker.is_busy:
                cmd_name = "undo" if low.startswith("/undo") else ("worktree" if low.startswith("/worktree") else "reset")
                self._println(f"  [{cmd_name}] busy executing a task — run /cancel first")
                return True
            return self.handle_line(raw_line)

        immediate_exact = ("/help", "/h", "/status", "/health", "/plan", "/cancel", "/stop", "/auto", "/prefer", "/spec")
        immediate_prefixes = (
            "/cwd ",
            "/autonomy ",
            "/sandbox ",
            "/prefer ",
            "/spec ",
            "/heartbeat ",
            "/bg ",
            "/thoughts ",
            "/verbose ",
            "/q3 ",
            "/q4 ",
            "/caveman ",
        )
        if (
            low in immediate_exact
            or low in ("/cwd", "/autonomy", "/sandbox", "/heartbeat", "/bg", "/thoughts", "/verbose", "/q3", "/q4", "/caveman")
            or low.startswith(immediate_prefixes)
        ):
            return self.handle_line(raw_line)

        if low.startswith("/plan ") or low.startswith("plan:"):
            goal = re.sub(r"^(?:/plan\s+|plan:\s*)", "", first_line, flags=re.IGNORECASE).strip()
            pasted_steps = parse_plan_steps("\n".join(raw_lines[1:]))
            if not goal:
                self._println(_format_plan_summary(load_plan(self.plan_path)))
                return True
            if pasted_steps:
                self.start_new_turn()
                self.create_plan(goal, steps=pasted_steps)
                return True

            def _plan_job(_ev: Any) -> None:
                self.start_new_turn()
                self.create_plan(goal)

            was_busy = self.worker.is_busy
            qid = self.worker.submit("plan", _plan_job)
            if was_busy:
                self._println(f"  [queued #{qid}] plan (runs after active task)")
            if self.async_term is not None:
                self.async_term.redraw_prompt()
            return True

        if low == "/exec" or low.startswith("/exec "):
            arg = user.split(maxsplit=1)[1] if " " in user else ""
            until_done, limit, err = parse_exec_args(arg)
            if err:
                self._println(f"  [!] {err}")
                return True
            label = "exec-loop" if until_done else "exec"

            def _exec_job(_ev: Any) -> None:
                self.start_new_turn()
                if until_done:
                    self.run_plan_execution(until_done=True, max_cycles=limit or 50)
                else:
                    self.run_plan_execution(max_steps=limit)

            was_busy = self.worker.is_busy
            qid = self.worker.submit(label, _exec_job)
            if was_busy:
                self._println(f"  [queued #{qid}] {label} (runs after active task)")
            if self.async_term is not None:
                self.async_term.redraw_prompt()
            return True

        if low == "/step":
            def _step_job(_ev: Any) -> None:
                self.start_new_turn()
                self.run_plan_execution(max_steps=1)

            was_busy = self.worker.is_busy
            qid = self.worker.submit("step", _step_job)
            if was_busy:
                self._println(f"  [queued #{qid}] step (runs after active task)")
            if self.async_term is not None:
                self.async_term.redraw_prompt()
            return True

        def _chat_job(_ev: Any) -> None:
            self.start_new_turn()
            self._run_chat_turn(user)

        was_busy = self.worker.is_busy
        qid = self.worker.submit("chat", _chat_job)
        if was_busy:
            self._println(f"  [queued #{qid}] chat (runs after active task)")
        if self.async_term is not None:
            self.async_term.redraw_prompt()
        return True

    def shutdown(self) -> None:
        """Stop background worker, owned heartbeat daemon, tracked llama-server, and close gate I/O."""
        try:
            self.worker.stop(timeout=3.0)
        finally:
            try:
                self.heartbeat.stop()
                if self._owns_heartbeat_daemon:
                    send_control_command("stop", control_path=self.control_path)
                    self._owns_heartbeat_daemon = False
            finally:
                try:
                    self.server_manager.stop(self.state)
                finally:
                    wt = self.worktree_session
                    if wt is not None and wt.active:
                        if worktree_has_changes(wt):
                            self._println(
                                f"  [worktree] preserved changes at {wt.worktree_root}\n"
                                f"{worktree_diff_summary(wt)}"
                            )
                        else:
                            remove_worktree_sandbox(wt)
                            self.worktree_session = None
                    _close_gate_io_safe()


def _resolve_launch_cwd(arg_cwd: str) -> str:
    """Use --cwd when given, process cwd when launched inside a repo/folder, else default_cwd."""
    cleaned = (arg_cwd or "").strip()
    if cleaned:
        return cleaned
    try:
        proc_cwd = Path.cwd().resolve()
        if proc_cwd != Path.home().resolve():
            return str(proc_cwd)
    except OSError:
        pass
    return ""


def _build_initial_state(args: argparse.Namespace) -> AgentState | None:
    use_bwrap = bool(args.bwrap) or os.environ.get("GIN_SANDBOX_BWRAP", "").strip().lower() in ("1", "true", "yes", "on")
    if use_bwrap and not is_bwrap_available():
        print("  [sandbox] error: --bwrap requested, but 'bwrap' (bubblewrap) is not installed on PATH")
        return None
    return AgentState(
        autonomy=normalize_autonomy(args.autonomy),
        cwd=_resolve_launch_cwd(args.cwd),
        sandbox="bwrap" if use_bwrap else "off",
        prefer_device=normalize_prefer_device(getattr(args, "prefer", "default")),
        spec_mode=normalize_spec_mode(getattr(args, "spec", "default")),
        auto_test=bool(getattr(args, "auto_test", False) or load_runtime_config().auto_test),
    )


def _run_headless_mode(args: argparse.Namespace) -> int:
    st = _build_initial_state(args)
    if st is None:
        return 1
    session = ReplSession(
        state=st,
        headless=True,
        confirm_fn=lambda _prompt: "n",
    )
    if args.interval is not None:
        session.heartbeat.set_fixed_interval(args.interval)

    def _sig_handler(_signum: int, _frame: Any) -> None:
        session.heartbeat._stop_event.set()
        session.heartbeat._wake_event.set()

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    try:
        session.heartbeat.run_forever()
    finally:
        session.shutdown()
    return 0


def _build_arg_parser(cfg: GinConfig | None = None) -> argparse.ArgumentParser:
    eff = cfg or load_runtime_config()
    parser = argparse.ArgumentParser(
        description=f"{eff.app_title} {eff.version_label} interactive CLI & heartbeat runner"
    )
    parser.add_argument("--headless", "--daemon", action="store_true", help="Run dynamic heartbeat loop headless")
    parser.add_argument("--attach", action="store_true", help="Attach Rich live viewer to running headless daemon")
    parser.add_argument("--status", action="store_true", help="Show current heartbeat & plan status and exit")
    parser.add_argument("--autonomy", choices=AUTONOMY_MODES, default=eff.default_autonomy, help="Initial autonomy mode")
    parser.add_argument("--cwd", default="", help="Initial working directory")
    parser.add_argument("--worktree", action="store_true", help="Run inside an isolated detached git worktree")
    parser.add_argument("--bwrap", action="store_true", help="Sandbox shell commands using bubblewrap (bwrap)")
    parser.add_argument(
        "--prefer",
        choices=("default", "auto", "balanced", "gpu", "cpu", "cpu-only"),
        default=eff.prefer_device,
        help="Dynamic MoE --n-cpu-moe sizing or CPU-only (-dev none -ngl 0)",
    )
    parser.add_argument(
        "--spec",
        choices=("default", "ngram", "ngram-strict", "ngram-cache", "ngram-simple", "off"),
        default=eff.spec_mode,
        help="Speculative n-gram decoding mode for llama-server",
    )
    parser.add_argument(
        "--auto-test",
        action="store_true",
        default=eff.auto_test,
        help="Automatically run affected unit tests after Python edits when a step skipped running tests",
    )
    parser.add_argument("--interval", type=float, default=None, help="Optional fixed heartbeat interval in seconds")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = _build_arg_parser().parse_args(argv)

    if args.headless:
        return _run_headless_mode(args)

    st = _build_initial_state(args)
    if st is None:
        return 1
    if args.status:
        session = ReplSession(state=st)
        session.handle_line("/status")
        return 0

    if args.attach:
        ui = RichUI()
        ui.watch_detached(state=st, plan_path=PLAN_PATH)
        return 0

    async_term = AsyncTerminal(completer_fn=default_slash_completer)
    if async_term.is_tty:
        session = ReplSession(state=st, async_term=async_term)
        if args.worktree:
            try:
                session.enable_worktree()
            except RuntimeError as exc:
                print(f"  [worktree] {exc}")
                return 1
        async_term.prompt_fn = session.build_prompt
        async_term.status_line_fn = session.build_dock_status
        async_term.on_resize_fn = session._on_term_resize
        if args.interval is not None:
            session.heartbeat.set_fixed_interval(args.interval)

        try:
            with async_term:
                session.print_status_banner()
                bg = load_heartbeat_status(session.heartbeat_path)
                if bg.get("running") and bg.get("headless"):
                    session._println(
                        f"  [♥] background daemon active (pid={bg.get('pid')}, mode={bg.get('mode')}) "
                        "— use '/attach' to watch or '/bg stop' to stop"
                    )
                async_term.redraw_prompt()
                while True:
                    try:
                        lines, eof_reached = async_term.poll_lines(timeout=0.1)
                    except KeyboardInterrupt:
                        if session.worker.is_busy or session.approval_queue.has_pending():
                            session.worker.cancel_current()
                            session.approval_queue.cancel_all()
                            async_term.write_above_prompt("  [cancel] Ctrl+C requested cancellation of active task")
                            async_term.redraw_prompt()
                            continue
                        if async_term.current_buffer:
                            async_term.clear_buffer()
                            continue
                        async_term.write_above_prompt("")
                        break

                    should_exit = False
                    for line in lines:
                        if not session.dispatch_async(line):
                            should_exit = True
                            break
                    if should_exit or eof_reached:
                        break
        finally:
            session.shutdown()
        return 0

    save_history = setup_readline()
    session = ReplSession(state=st)
    if args.worktree:
        try:
            session.enable_worktree()
        except RuntimeError as exc:
            print(f"  [worktree] {exc}")
            return 1
    if args.interval is not None:
        session.heartbeat.set_fixed_interval(args.interval)

    session.print_status_banner()
    bg = load_heartbeat_status(session.heartbeat_path)
    if bg.get("running") and bg.get("headless"):
        session._println(
            f"  [♥] background daemon active (pid={bg.get('pid')}, mode={bg.get('mode')}) "
            "— use '/attach' to watch or '/bg stop' to stop"
        )

    try:
        while True:
            try:
                line = input(f"{session.config.prompt_label}> ")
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
        save_history()
        session.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
