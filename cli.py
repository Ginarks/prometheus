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
import tempfile
import threading
import time
from typing import Any

from rich.panel import Panel
from rich.text import Text

from core.config import GinConfig, load_runtime_config
from core.policy import AUTONOMY_MODES, normalize_autonomy
from core.sessions import (
    DEFAULT_SESSIONS_DIR,
    compact_conversation_messages,
    make_session_id,
    save_chat_session,
)
from core.settings import (
    DEFAULT_SETTINGS_PATH,
    MAX_CHAT_SUBTURNS_CEILING,
    MAX_SUBTURNS_CEILING,
    default_settings,
    load_settings,
    normalize_keymap,
    normalize_online_mode,
    normalize_preview_mode,
    normalize_remote_lane,
    normalize_remote_memory,
    normalize_remote_provider,
    normalize_require_vpn,
    normalize_tts_voice,
    save_settings,
)
from core.state import BASE_DIR, DATA_DIR, PLAN_PATH, AgentState, default_plan, load_plan, resolve_session_paths, save_plan
from engine.prompts import normalize_teach_mode
from engine.remote import MAX_ONLINE_CTX_CEILING, MIN_ONLINE_CTX_FLOOR, ONLINE_SOFT_CTX_CAP
from engine.adapters import (
    DEFAULT_ALLOW_PATH,
    ChatInterrupted,
    DurableStepExecutor,
    LlamaChatError,
    get_llama_ctx,
    load_dotenv,
    make_chat_fn,
    make_tool_fn,
    strip_control_chars,
)
from engine import cli_commands as _cli_cmds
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
    parse_deadline_spec,
    parse_do_options,
    parse_exec_args,
    parse_exec_options,
    parse_plan_steps,
    reset_web_budget_safe as _reset_web_budget_safe,
    set_plan_executing_safe as _set_plan_executing_safe,
    status_marker,
)
from engine.cmd_registry import (
    ROUTE_COMMAND_NAMES,
    SHORT_ALIAS_MAP,
    expand_short_alias,
    is_immediate_command,
)
from engine.context import DEFAULT_STATE_PATH
from engine.scout import make_step_scout_fn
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
from engine.keybinds import KeymapBindings, translate_ex_command
from engine.mcp_client import McpManager
from engine.repl_turns import ChatStreamFilter, generate_plan_spec, replan_from_blocker, run_chat_turn_loop
from engine.router import (
    ModelRouter,
    RouteDecision,
    normalize_reasoning_effort,
    normalize_route_mode,
    resolve_tier_name,
)
from engine.sandbox import is_bwrap_available
from engine.hardware import normalize_spec_mode
from engine.server import LlamaServerManager, ServerError, normalize_prefer_device
from engine.snapshots import DEFAULT_UNDO_PATH, UndoStore
from engine.vault import (
    VAULT_FILENAME,
    cache_vault_passphrase,
    clear_cached_passphrase,
    load_cached_passphrase,
    normalize_vault_key_cache,
    seal_local_vault,
    sync_remote_vault,
    unlock_local_vault,
)
from engine.worker import ApprovalQueue, TaskWorker
from engine.worktree import WorktreeSession, remove_worktree_sandbox, worktree_diff_summary, worktree_has_changes
from ui.async_term import AsyncTerminal, default_slash_completer
from ui.img_preview import detect_image_protocol
from ui.tui import (
    RichUI,
    build_dashboard,
    build_help_panel,
    build_plan_table,
    build_status_text,
    build_welcome_panel,
    _detect_static_capabilities,
    format_elapsed,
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
        settings_path: str | os.PathLike[str] | None = None,
        sessions_dir: str | os.PathLike[str] | None = None,
        session_id: str | None = None,
        persist_settings: bool | None = None,
        preview_mode: str = "auto",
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
        incognito: bool | None = None,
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
        self._incognito_tmp: tempfile.TemporaryDirectory[str] | None = None
        is_incog = bool(incognito if incognito is not None else getattr(self.state, "incognito", False))
        self.incognito = is_incog
        self.state.incognito = is_incog
        self._base_paths = resolve_session_paths(
            plan_path=plan_path,
            state_path=state_path,
            allow_path=allow_path,
            overnight_summary_path=overnight_summary_path,
            events_path=events_path,
            heartbeat_path=heartbeat_path,
            heartbeat_md_path=heartbeat_md_path,
            control_path=control_path,
            settings_path=settings_path,
            sessions_dir=sessions_dir,
            default_events_path=DEFAULT_EVENTS_PATH,
            default_heartbeat_path=DEFAULT_HEARTBEAT_PATH,
            default_heartbeat_md_path=DEFAULT_HEARTBEAT_MD_PATH,
            default_control_path=DEFAULT_CONTROL_PATH,
            default_undo_path=DEFAULT_UNDO_PATH,
            default_settings_path=DEFAULT_SETTINGS_PATH,
            default_sessions_dir=DEFAULT_SESSIONS_DIR,
        )
        if is_incog:
            self._incognito_tmp = tempfile.TemporaryDirectory(prefix="prom_incognito_")
            incog_dir = Path(self._incognito_tmp.name)
            paths = resolve_session_paths(
                plan_path=incog_dir / "plan.json",
                state_path=incog_dir / "state.md",
                allow_path=incog_dir / "allow.txt",
                overnight_summary_path=incog_dir / "last_overnight_run.md",
                default_events_path=DEFAULT_EVENTS_PATH,
                default_heartbeat_path=DEFAULT_HEARTBEAT_PATH,
                default_heartbeat_md_path=DEFAULT_HEARTBEAT_MD_PATH,
                default_control_path=DEFAULT_CONTROL_PATH,
                default_undo_path=DEFAULT_UNDO_PATH,
                default_settings_path=DEFAULT_SETTINGS_PATH,
                default_sessions_dir=DEFAULT_SESSIONS_DIR,
            )
        else:
            paths = self._base_paths
        self.paths = paths
        self.plan_path = paths.plan_path
        self.state_path = paths.state_path
        self.allow_path = paths.allow_path
        self.overnight_summary_path = paths.overnight_summary_path
        self.events_path = paths.events_path
        self.heartbeat_path = paths.heartbeat_path
        self.heartbeat_md_path = paths.heartbeat_md_path
        self.control_path = paths.control_path
        self.undo_store = UndoStore(paths.undo_path)
        self.settings_path = paths.settings_path
        self.sessions_dir = paths.sessions_dir
        self.session_id = session_id or make_session_id()
        self._base_persist_settings = bool(persist_settings) if persist_settings is not None else (settings_path is not None)
        self._persist_settings = False if is_incog else self._base_persist_settings
        self.settings_auto_save = True
        self.preview_mode = normalize_preview_mode(preview_mode)
        self.keymap = "standard"
        self.keybinds = KeymapBindings()
        self.auto_preview = True
        self.preview_max_cols = 68
        self.preview_max_rows = 24
        self.diff_critic = bool(self.config.diff_critic)
        self.static_lint = bool(self.config.static_lint)
        self.extra_tools = bool(self.config.extra_tools)
        self.ctx_compact_pct = 65
        self.chat_timeout = float(self.config.chat_timeout_seconds)
        self.teach_mode = normalize_teach_mode(os.environ.get("GIN_TEACH_MODE", "off"))
        self.online_ctx_cap = ONLINE_SOFT_CTX_CAP
        self.voice_vad = True
        self.voice_silence_sec = 5.0
        self.voice_max_sec = 0
        self.tts_voice = "auto"
        self.online_mode = normalize_online_mode(os.environ.get("GIN_ONLINE_MODE", "offline"))
        self.require_vpn = normalize_require_vpn(os.environ.get("GIN_REQUIRE_VPN", "mullvad"))
        self.remote_provider = normalize_remote_provider(os.environ.get("GIN_REMOTE_PROVIDER", "nanogpt"))
        self.remote_lane = normalize_remote_lane(os.environ.get("GIN_REMOTE_LANE", "coding"))
        self.remote_memory = normalize_remote_memory(os.environ.get("GIN_REMOTE_MEMORY", "tee"))
        self.remote_model = os.environ.get("GIN_REMOTE_MODEL", "").strip()
        self.hybrid_swarm = os.environ.get("GIN_HYBRID_SWARM", "1").strip().lower() not in ("0", "false", "no", "off")
        self.remote_swarm_model = os.environ.get("GIN_REMOTE_MODEL_SWARM", "").strip()
        self.vpn_autorotate = os.environ.get("GIN_VPN_AUTOROTATE", "").strip().lower() in ("1", "true", "yes", "on")
        try:
            self.vpn_rotate_minutes = max(0, min(240, int(os.environ.get("GIN_VPN_ROTATE_MINUTES", "0") or 0)))
        except ValueError:
            self.vpn_rotate_minutes = 0
        self.vault_enabled = False
        self.vault_key_cache = normalize_vault_key_cache(os.environ.get("GIN_VAULT_KEY_CACHE", "boot"))
        self.vault_remote = os.environ.get("GIN_VAULT_REMOTE", "").strip()
        self.vault_auto_sync = False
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
        self.quick_actions: list[Any] = []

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
        self._swarm_active = 0
        self._swarm_total = 0
        self._swarm_mean_tps = 0.0
        self._remote_balance_usd: float | None = None
        self._remote_start_balance_usd: float | None = None
        self._remote_balance_ts = 0.0
        self._remote_balance_inflight = False
        self._last_route_is_remote = False
        self._last_route_model = ""
        self.event_bus.subscribe(self._on_event)

        ctx_limit = get_llama_ctx()
        self.router = router or ModelRouter(ctx_limit=ctx_limit)
        self._custom_server_manager = server_manager is not None
        self._custom_chat_fn = chat_fn is not None
        self.server_manager = server_manager or LlamaServerManager()
        self.mcp_manager = McpManager()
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
            on_route=self._on_chat_route,
            cancel_event=self.worker.cancel_event,
            timeout=lambda: self.chat_timeout,
            mcp_manager=self.mcp_manager,
            include_extra_tools=lambda: self.extra_tools,
            online_mode=lambda: self.online_mode,
            require_vpn=lambda: self.require_vpn,
            remote_provider=lambda: self.remote_provider,
            remote_lane=lambda: self.remote_lane,
            remote_memory=lambda: self.remote_memory,
            remote_model=lambda: self.remote_model,
            hybrid_swarm=lambda: self.hybrid_swarm,
            remote_swarm_model=lambda: self.remote_swarm_model,
            vpn_autorotate=lambda: self.vpn_autorotate,
            vpn_rotate_minutes=lambda: self.vpn_rotate_minutes,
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
            _cli_cmds.emit_inline_preview_for_tool_output(self, msg)

        effective_confirm = (
            _wrapped_confirm
            if (confirm_fn is not None or self._headless or self.async_term is not None or self.ui.is_interactive)
            else None
        )
        self.confirm_fn = effective_confirm
        self.tool_fn = tool_fn or make_tool_fn(
            allow_path=self.allow_path,
            confirm_fn=effective_confirm,
            log_fn=_tool_log,
            server_manager=self.server_manager,
            mcp_manager=self.mcp_manager,
            chat_fn=self.chat_fn,
            router=self.router,
            session_id_fn=lambda: self.session_id,
            max_subturns_fn=lambda: self.max_subturns,
            online_mode_fn=lambda: self.online_mode,
            hybrid_swarm_fn=lambda: self.hybrid_swarm,
            require_vpn_fn=lambda: self.require_vpn,
        )
        self.executor = DurableStepExecutor(
            chat_fn=self.chat_fn,
            tool_fn=self.tool_fn,
            router=self.router,
            server_manager=self.server_manager,
            auto_test_affected=bool(getattr(self.state, "auto_test", False) or self.config.auto_test),
            enable_static_lint=bool(self.config.static_lint),
            enable_diff_critic=bool(self.config.diff_critic),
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
            scout_fn=(
                make_step_scout_fn(
                    chat_fn=self.chat_fn,
                    router=self.router,
                    online_mode_fn=lambda: self.online_mode,
                )
                if (chat_fn is None and self.server_manager is not None)
                else None
            ),
            auto_record_lessons=bool(chat_fn is None and self.server_manager is not None),
            enable_auto_swarm_rescue=bool(chat_fn is None and self.server_manager is not None),
            online_mode_fn=lambda: self.online_mode,
            hybrid_swarm_fn=lambda: self.hybrid_swarm,
            swarm_status_fn=self._on_swarm_status,
            swarm_log_fn=self._println,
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
            self.state.msgs = [
                {
                    "role": "system",
                    "content": _build_chat_system_prompt(
                        "",
                        self.state.cwd,
                        incognito=self.incognito,
                        teach_mode=self.teach_mode,
                    ),
                }
            ]

    def _on_swarm_status(self, active_n: int, total_n: int, mean_tps: float) -> None:
        """Update live swarm progress counters and refresh the prompt dock."""
        self._swarm_active = int(active_n)
        self._swarm_total = int(total_n)
        self._swarm_mean_tps = float(mean_tps)
        self._dock_cache_ts = 0.0
        if self.async_term is not None:
            self.async_term.refresh_dock()

    def _flush_chat_stream(self) -> None:
        if self._stream_filter is not None:
            self._stream_filter.flush()
        elif self.async_term is not None:
            self.async_term.flush_stream()

    def _is_sandbox_on(self) -> bool:
        return str(getattr(self.state, "sandbox", "off") or "off").strip().lower() not in ("", "off", "0", "false", "none")

    def _format_active_job(self) -> tuple[str, int]:
        label, stage, elapsed_s, queued = self.worker.status_snapshot()
        if not label:
            return "", queued
        el = format_elapsed(elapsed_s)
        tag = f"{label}:{stage}" if stage else label
        if self._swarm_total > 0 and label in ("swarm", "exec"):
            return f"{tag} {self._swarm_active}/{self._swarm_total} {el}", queued
        return f"{tag} {el}", queued

    def build_prompt(self) -> str:
        """Dynamic prompt label reflecting pending approvals or active background tasks."""
        dock_colored = bool(self.async_term is not None and getattr(self.async_term, "_dock_active", False))
        pending = self.approval_queue.current_prompt()
        if pending is not None:
            raw = f"approve #{pending.request_id} [y/n/s/a]> "
            return f"\x1b[1;33m{raw}\x1b[0m" if dock_colored else raw
        if self.worker.is_busy:
            label, stage, _el, _q = self.worker.status_snapshot()
            tag = f"{label}:{stage}" if stage else (label or "busy")
            raw = f"{self.config.prompt_label} [{tag}]> "
            return f"\x1b[1;36m{raw}\x1b[0m" if dock_colored else raw
        vim_mode = ""
        if self.async_term is not None and getattr(self.async_term, "edit_mode", "") == "vim":
            vst = str(getattr(self.async_term, "vim_state", "insert"))
            if vst == "normal":
                vim_mode = "N"
            elif vst == "command":
                vim_mode = "CMD"
            elif vst == "search":
                vim_mode = "FIND?" if getattr(self.async_term, "_search_dir", 1) < 0 else "FIND"
            elif vst in ("visual", "visual_line"):
                vim_mode = "V"
        incog_badge = "incog" if getattr(self, "incognito", False) else ""
        if vim_mode:
            mode_tag = f"{incog_badge}:{vim_mode}" if incog_badge else vim_mode
            raw_m = f"{self.config.prompt_label} [{mode_tag}]> "
            color = (
                "1;35"
                if (incog_badge or vim_mode == "V")
                else ("1;33" if (vim_mode == "CMD" or vim_mode.startswith("FIND")) else "1;32")
            )
            return f"\x1b[{color}m{raw_m}\x1b[0m" if dock_colored else raw_m
        if incog_badge:
            raw_inc = f"{self.config.prompt_label} [{incog_badge}]> "
            return f"\x1b[1;35m{raw_inc}\x1b[0m" if dock_colored else raw_inc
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
        safe_cols = max(20, int(cols))
        try:
            self.ui.console.width = safe_cols
        except Exception:
            pass
        if self.async_term is not None:
            try:
                self.async_term.console.width = safe_cols
            except Exception:
                pass

    def _refresh_remote_balance_async(self, *, force: bool = False) -> None:
        if not force and self.online_mode == "offline":
            return
        now = time.monotonic()
        if self._remote_balance_inflight or (not force and (now - self._remote_balance_ts) < 60.0):
            return
        from engine.remote import fetch_nanogpt_balance, parse_balance_usd, resolve_remote_api_key

        if not resolve_remote_api_key():
            return
        self._remote_balance_inflight = True

        def _bg() -> None:
            try:
                bal = fetch_nanogpt_balance(require_vpn=getattr(self, "require_vpn", "mullvad"))
                parsed = parse_balance_usd(bal)
                if parsed is not None:
                    if self._remote_start_balance_usd is None:
                        self._remote_start_balance_usd = parsed
                    self._remote_balance_usd = parsed
                    self._remote_balance_ts = time.monotonic()
                    self._dock_cache_ts = 0.0
                    if self.async_term is not None:
                        self.async_term.refresh_dock()
            except Exception:
                pass
            finally:
                self._remote_balance_inflight = False

        threading.Thread(target=_bg, daemon=True).start()

    def _on_chat_route(
        self,
        is_remote: bool,
        model_id: str,
        tier: str,
        reasoning_effort: str | None = None,
    ) -> None:
        prev_r = self._last_route_is_remote
        self._last_route_is_remote = bool(is_remote)
        self._last_route_model = str(model_id or tier or "")
        self._dock_cache_ts = 0.0
        backend = (
            ("tee" if str(model_id or "").strip().lower().startswith("tee/") else "remote")
            if is_remote
            else "local"
        )
        eff_reason = str(reasoning_effort or getattr(self.state, "reasoning_effort", "auto") or "off")
        self.event_bus.emit(
            "route",
            f"{backend}:{tier} -> {self._last_route_model} (reasoning={eff_reason})",
            backend=backend,
            model=str(model_id or ""),
            tier=str(tier or ""),
            reasoning_effort=eff_reason,
        )
        if is_remote:
            self._refresh_remote_balance_async(force=False)
        if is_remote != prev_r and self.async_term is not None:
            self.async_term.refresh_dock()

    def _active_model_badge(self, *, compact: bool = False) -> str:
        from ui.tui import _format_model_badge

        srv = getattr(self, "server_manager", None)
        t_models = getattr(srv, "tier_models", None) or getattr(getattr(self, "router", None), "tier_models", None)
        live_id = ""
        if srv is not None and isinstance(getattr(srv, "live_model_info", None), dict):
            live_id = str(srv.live_model_info.get("id") or "")
        return _format_model_badge(
            self.state,
            live_model=live_id,
            tier_models=t_models,
            route_mode=getattr(self, "route_mode", "auto"),
            compact=compact,
            max_len=20,
        )

    def build_header_status(self, max_cols: int | None = None) -> str:
        """Compact live single-line pinned top bar (never scrolls off screen)."""
        cols = max(20, int(max_cols)) if max_cols is not None else 110
        tier = self._active_model_badge()
        prefer = getattr(self.state, "prefer_device", "default")
        lane = getattr(self, "remote_lane", "coding")
        vpn = getattr(self, "require_vpn", "mullvad")
        srv_up = bool(self.state.active_server_pid or self.state.active_server_model)

        if self.online_mode == "online":
            dot = "●"
            short_m = (self._last_route_model if self._last_route_is_remote and self._last_route_model else lane)
            if len(short_m) > 22:
                short_m = short_m[:19] + "..."
            route_seg = f"net:{short_m}[{vpn}]"
        elif self.online_mode == "hybrid":
            dot = "●" if (srv_up or self._last_route_is_remote) else "○"
            tag = "net" if self._last_route_is_remote else tier
            route_seg = f"{tag}:hyb[{prefer}+{lane}]"
        else:
            dot = "●" if srv_up else "○"
            route_seg = f"{tier}[{prefer}]" if (prefer and prefer != "default") else tier

        parts = [f"{self.config.agent_name} {self.config.version_label} {dot}", route_seg]
        if getattr(self, "incognito", False):
            parts.append("incognito")
        if self._remote_balance_usd is not None:
            parts.append(f"${self._remote_balance_usd:.2f}")

        if self._swarm_total > 0:
            tps_bit = f" {self._swarm_mean_tps:.1f}t/s/ag" if self._swarm_mean_tps > 0.0 else ""
            parts.append(f"swarm {self._swarm_active}/{self._swarm_total}{tps_bit}")
        elif self._stream_tps > 0.0 or self._stream_active:
            parts.append(f"{self._stream_tps:.1f}t/s{'*' if self._stream_active else ''}" if self._stream_tps > 0.0 else "...t/s*")

        plan = load_plan(self.plan_path)
        steps = plan.get("steps") or []
        done_n = sum(1 for s in steps if s.get("status") == "done")
        if steps or cols >= 80:
            parts.append(f"plan:{done_n}/{len(steps)}")
        if cols >= 95:
            r_gear = getattr(self.state, "reasoning_effort", "auto")
            parts.append(f"reason:{r_gear}")
            parts.append(f"{self.state.autonomy} {'vim' if self.keymap == 'vim' else 'std'}")
        return " │ ".join(parts)

    def build_dock_status(self, max_cols: int | None = None) -> str:
        """Width-adaptive, cached single-line status string for the bottom dock divider."""
        cols = max(20, int(max_cols)) if max_cols is not None else 110
        now = time.monotonic()
        if self._dock_cache_str and self._dock_cache_cols == cols and (now - self._dock_cache_ts) < 0.5:
            return self._dock_cache_str

        tier = self._active_model_badge(compact=cols < 80)
        prefer = getattr(self, "prefer_device", None) or getattr(self.state, "prefer_device", "default")
        lane = getattr(self, "remote_lane", "coding")
        srv_up = bool(self.state.active_server_pid or self.state.active_server_model)
        if self.online_mode == "online":
            tier_seg = f"net●[{lane}]" if cols >= 92 else "net●"
        elif self.online_mode == "hybrid":
            dot = "●" if srv_up else "·"
            src = "net" if self._last_route_is_remote else f"{tier}{dot}"
            tier_seg = f"{src}:hyb[{prefer}+net]" if (cols >= 92 and prefer and prefer != "default") else f"{src}:hyb"
        else:
            dot = "●" if srv_up else "·"
            tier_seg = f"{tier}{dot}[{prefer}]" if (cols >= 92 and prefer and prefer != "default") else f"{tier}{dot}"

        if self._remote_balance_usd is not None and (self.online_mode != "offline" or cols >= 100):
            tier_seg = f"{tier_seg} ${self._remote_balance_usd:.2f}"
        if self._swarm_total > 0 and self._swarm_mean_tps > 0.0:
            rate_seg = f"{self._swarm_mean_tps:.1f}t/s/ag"
        else:
            rate_seg = (
                f"{self._stream_tps:.1f}t/s{'*' if self._stream_active else ''}"
                if self._stream_tps > 0.0
                else ("...t/s*" if self._stream_active else "")
            )
        active_task, queued_jobs = self._format_active_job()
        active_seg = f"[*] {active_task}" + (f" +{queued_jobs}q" if queued_jobs > 0 else "") if active_task else ""
        sandbox_on = self._is_sandbox_on()
        auto_test_on = bool(getattr(self.state, "auto_test", False))
        incog_on = bool(getattr(self, "incognito", False))
        guard_seg = "+".join(
            n for n, on in (("incog", incog_on), ("bwrap", sandbox_on), ("test", auto_test_on)) if on
        )
        n_vars = len(getattr(self.state, "conv_vars", None) or {})
        vars_seg = f"vars:{n_vars}" if n_vars > 0 else ""

        hb = load_heartbeat_status(self.heartbeat_path)
        hb_mode = str(hb.get("mode") or "off") if hb.get("running") else "off"
        plan = load_plan(self.plan_path)
        steps = plan.get("steps") or []
        done_n = sum(1 for s in steps if s.get("status") == "done")
        p_st = str(plan.get("status") or "idle")
        plan_seg = f"plan:{done_n}/{len(steps)} ({p_st})" if cols >= 80 else f"p:{done_n}/{len(steps)}"

        if cols < 68:
            parts = [tier_seg]
            if incog_on:
                parts.append("incog")
            if active_seg:
                parts.append(active_seg)
            elif rate_seg:
                parts.append(rate_seg)
            parts.append(plan_seg)
        elif cols < 100:
            raw_cwd = self.state.cwd or "-"
            short_cwd = raw_cwd if len(raw_cwd) <= 16 else "..." + raw_cwd[-13:]
            parts = [f"cwd:{short_cwd}", self.state.autonomy[:3], tier_seg]
            if incog_on:
                parts.append("incog")
            if active_seg:
                parts.append(active_seg)
            if rate_seg:
                parts.append(rate_seg)
            parts.append(f"hb:{hb_mode}")
            parts.append(plan_seg)
        else:
            raw_cwd = self.state.cwd or "-"
            cwd_cap = min(34, max(18, cols // 4))
            short_cwd = raw_cwd if len(raw_cwd) <= cwd_cap else "..." + raw_cwd[-(cwd_cap - 3) :]
            parts = [f"cwd:{short_cwd}", self.state.autonomy, tier_seg]
            if active_seg:
                parts.append(active_seg)
            if rate_seg:
                parts.append(rate_seg)
            if guard_seg:
                parts.append(guard_seg)
            if vars_seg:
                parts.append(vars_seg)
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
        if not failed:
            _cli_cmds.emit_inline_preview_for_tool_output(self, out)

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

    def _sync_live_server_context(self) -> tuple[bool, dict[str, Any]]:
        live_info: dict[str, Any] = {}
        probe_fn = getattr(self.server_manager, "probe_live_model", None)
        if probe_fn is not None and not self._custom_server_manager:
            live_info = probe_fn(self.state) or {}
        live_ctx = int(live_info.get("n_ctx") or getattr(self.server_manager, "live_n_ctx", 0) or 0)
        if live_ctx > 0:
            if hasattr(self.router, "ctx_limit"):
                self.router.ctx_limit = live_ctx
            if hasattr(self.executor, "ctx_limit"):
                self.executor.ctx_limit = live_ctx
        online = bool(live_info) or self.server_manager.check_health()
        return online, live_info

    def print_status_banner(self) -> None:
        plan = load_plan(self.plan_path)
        hb = load_heartbeat_status(self.heartbeat_path)
        if self.async_term is not None:
            online, live_info = self._sync_live_server_context()
            proto = detect_image_protocol(self.preview_mode)
            mcp_n = len(getattr(self.mcp_manager, "servers", {}) or {})
            if getattr(self.async_term, "_dock_active", False):
                cols = getattr(self.async_term, "_cols", None)
                self.async_term.write_above_prompt(
                    build_welcome_panel(
                        self.state,
                        self.config,
                        server_online=online,
                        live_model=str(live_info.get("id") or self.state.active_server_model or ""),
                        live_ctx=int(live_info.get("n_ctx") or 0),
                        preview_proto=proto,
                        sandbox_on=self._is_sandbox_on(),
                        auto_test=bool(getattr(self.state, "auto_test", False)),
                        keymap=self.keymap,
                        mcp_count=mcp_n,
                        max_width=cols,
                    )
                )
                return
            active_task, queued_jobs = self._format_active_job()
            self.async_term.write_above_prompt(
                build_status_text(
                    self.state,
                    plan,
                    hb,
                    server_online=online,
                    active_task=active_task,
                    queued_jobs=queued_jobs,
                    sandbox_on=self._is_sandbox_on(),
                    auto_test=bool(getattr(self.state, "auto_test", False)),
                )
            )
            return
        if self.ui.is_interactive:
            online, live_info = self._sync_live_server_context()
        else:
            online, live_info = None, {}
        if self.ui.is_interactive:
            proto = detect_image_protocol(self.preview_mode)
            mcp_n = len(getattr(self.mcp_manager, "servers", {}) or {})
            self._print_renderable(
                build_welcome_panel(
                    self.state,
                    self.config,
                    server_online=online,
                    live_model=str(live_info.get("id") or self.state.active_server_model or ""),
                    live_ctx=int(live_info.get("n_ctx") or 0),
                    preview_proto=proto,
                    sandbox_on=self._is_sandbox_on(),
                    auto_test=bool(getattr(self.state, "auto_test", False)),
                    keymap=self.keymap,
                    mcp_count=mcp_n,
                    max_width=getattr(self.ui.console, "width", None),
                )
            )
        else:
            steps = plan.get("steps") or []
            done_n = sum(1 for s in steps if s.get("status") == "done")
            incog_tag = " | incognito=on" if getattr(self, "incognito", False) else ""
            self._println(
                f"{self.config.app_title} {self.config.version_label} | model={self._active_model_badge()} "
                f"| cwd={self.state.cwd} | autonomy={self.state.autonomy}{incog_tag} "
                f"| hb={hb.get('mode', 'off')} | plan={done_n}/{len(steps)}"
            )

    def current_settings_dict(self) -> dict[str, Any]:
        """Collect all granular runtime settings suitable for permanent persistence."""
        return {
            "autonomy": self.state.autonomy,
            "prefer_device": getattr(self.state, "prefer_device", "default"),
            "spec_mode": getattr(self.state, "spec_mode", "default"),
            "reasoning_effort": getattr(self.state, "reasoning_effort", "auto"),
            "auto_test": bool(getattr(self.executor, "auto_test_affected", self.state.auto_test)),
            "diff_critic": bool(getattr(self.executor, "enable_diff_critic", self.diff_critic)),
            "static_lint": bool(getattr(self.executor, "enable_static_lint", self.static_lint)),
            "extra_tools": bool(self.extra_tools),
            "max_subturns": int(getattr(self.executor, "max_subturns", self.max_subturns)),
            "max_chat_subturns": int(self.max_chat_subturns),
            "ctx_compact_pct": int(self.ctx_compact_pct),
            "chat_timeout": float(self.chat_timeout),
            "show_thoughts": bool(self.show_thoughts),
            "teach_mode": self.teach_mode,
            "verbose": bool(self.verbose),
            "route_mode": self.route_mode,
            "keymap": self.keymap,
            "keybinds": self.keybinds.to_dict(),
            "preview_mode": self.preview_mode,
            "auto_preview": bool(self.auto_preview),
            "preview_max_cols": int(self.preview_max_cols),
            "preview_max_rows": int(self.preview_max_rows),
            "voice_vad": bool(self.voice_vad),
            "voice_silence_sec": float(self.voice_silence_sec),
            "voice_max_sec": int(self.voice_max_sec),
            "tts_voice": self.tts_voice,
            "online_mode": self.online_mode,
            "require_vpn": self.require_vpn,
            "remote_provider": self.remote_provider,
            "remote_lane": self.remote_lane,
            "remote_memory": self.remote_memory,
            "remote_model": self.remote_model,
            "hybrid_swarm": bool(self.hybrid_swarm),
            "remote_swarm_model": self.remote_swarm_model,
            "online_ctx_cap": int(self.online_ctx_cap),
            "vpn_autorotate": bool(self.vpn_autorotate),
            "vpn_rotate_minutes": int(self.vpn_rotate_minutes),
            "vault_enabled": bool(self.vault_enabled),
            "vault_key_cache": self.vault_key_cache,
            "vault_remote": self.vault_remote,
            "vault_auto_sync": bool(self.vault_auto_sync),
            "default_cwd": self.state.cwd,
            "auto_save": bool(self.settings_auto_save),
        }

    def apply_settings_dict(self, data: dict[str, Any]) -> None:
        """Apply validated granular settings dictionary live onto the active session."""
        self.state.autonomy = normalize_autonomy(str(data.get("autonomy") or self.state.autonomy))
        self.state.prefer_device = normalize_prefer_device(str(data.get("prefer_device") or "default"))
        self.state.spec_mode = normalize_spec_mode(str(data.get("spec_mode") or "default"))
        self.state.reasoning_effort = normalize_reasoning_effort(str(data.get("reasoning_effort") or "auto"))
        auto_t = bool(data.get("auto_test", False))
        self.state.auto_test = auto_t
        self.diff_critic = bool(data.get("diff_critic", True))
        self.static_lint = bool(data.get("static_lint", True))
        self.extra_tools = bool(data.get("extra_tools", self.extra_tools))
        self.max_subturns = max(1, min(MAX_SUBTURNS_CEILING, int(data.get("max_subturns", self.max_subturns))))
        self.max_chat_subturns = max(1, min(MAX_CHAT_SUBTURNS_CEILING, int(data.get("max_chat_subturns", self.max_chat_subturns))))
        self.ctx_compact_pct = max(35, min(90, int(data.get("ctx_compact_pct", self.ctx_compact_pct))))
        self.chat_timeout = max(5.0, min(600.0, float(data.get("chat_timeout", self.chat_timeout))))
        if hasattr(self.executor, "auto_test_affected"):
            self.executor.auto_test_affected = auto_t
        if hasattr(self.executor, "enable_diff_critic"):
            self.executor.enable_diff_critic = self.diff_critic
        if hasattr(self.executor, "enable_static_lint"):
            self.executor.enable_static_lint = self.static_lint
        if hasattr(self.executor, "max_subturns"):
            self.executor.max_subturns = self.max_subturns
        self.show_thoughts = bool(data.get("show_thoughts", False))
        if "teach_mode" in data:
            self.teach_mode = normalize_teach_mode(str(data.get("teach_mode") or "off"))
        self.verbose = bool(data.get("verbose", False))
        self.route_mode = normalize_route_mode(str(data.get("route_mode") or "auto"))
        self.keymap = normalize_keymap(str(data.get("keymap") or "standard"))
        self.keybinds = KeymapBindings(data.get("keybinds") or {})
        if self.async_term is not None:
            self.async_term.set_keymap(self.keymap)
            self.async_term.set_keybinds(self.keybinds)
        self.preview_mode = normalize_preview_mode(str(data.get("preview_mode") or "auto"))
        self.auto_preview = bool(data.get("auto_preview", True))
        self.preview_max_cols = max(8, min(200, int(data.get("preview_max_cols", self.preview_max_cols))))
        self.preview_max_rows = max(4, min(80, int(data.get("preview_max_rows", self.preview_max_rows))))
        self.voice_vad = bool(data.get("voice_vad", True))
        self.voice_silence_sec = max(0.4, min(15.0, float(data.get("voice_silence_sec", self.voice_silence_sec))))
        self.voice_max_sec = max(0, min(86400, int(data.get("voice_max_sec", self.voice_max_sec))))
        self.tts_voice = normalize_tts_voice(str(data.get("tts_voice") or "auto"))
        if self.tts_voice != "auto":
            os.environ["GIN_VOICE_MODE"] = self.tts_voice
        self.online_mode = normalize_online_mode(str(data.get("online_mode") or self.online_mode))
        self.require_vpn = normalize_require_vpn(str(data.get("require_vpn") or self.require_vpn))
        self.remote_provider = normalize_remote_provider(str(data.get("remote_provider") or self.remote_provider))
        self.remote_lane = normalize_remote_lane(str(data.get("remote_lane") or self.remote_lane))
        self.remote_memory = normalize_remote_memory(str(data.get("remote_memory") or self.remote_memory))
        if "remote_model" in data:
            self.remote_model = str(data.get("remote_model") or "").strip()
        if "hybrid_swarm" in data:
            self.hybrid_swarm = bool(data.get("hybrid_swarm"))
        if "remote_swarm_model" in data:
            self.remote_swarm_model = str(data.get("remote_swarm_model") or "").strip()
        if "online_ctx_cap" in data:
            try:
                self.online_ctx_cap = max(
                    MIN_ONLINE_CTX_FLOOR,
                    min(MAX_ONLINE_CTX_CEILING, int(data.get("online_ctx_cap") or ONLINE_SOFT_CTX_CAP)),
                )
            except (TypeError, ValueError):
                pass
        if "vpn_autorotate" in data:
            self.vpn_autorotate = bool(data.get("vpn_autorotate"))
        if "vpn_rotate_minutes" in data:
            try:
                self.vpn_rotate_minutes = max(0, min(240, int(data.get("vpn_rotate_minutes") or 0)))
            except (TypeError, ValueError):
                pass
        if "vault_enabled" in data and not getattr(self, "incognito", False):
            self.vault_enabled = bool(data.get("vault_enabled"))
        if "vault_key_cache" in data:
            self.vault_key_cache = normalize_vault_key_cache(str(data.get("vault_key_cache") or self.vault_key_cache))
        if "vault_remote" in data:
            self.vault_remote = str(data.get("vault_remote") or "").strip()
        if "vault_auto_sync" in data and not getattr(self, "incognito", False):
            self.vault_auto_sync = bool(data.get("vault_auto_sync"))
        self.settings_auto_save = bool(data.get("auto_save", True))

    def save_runtime_settings(self, *, force: bool = False) -> dict[str, Any] | None:
        """Persist runtime settings to `settings_path` if auto-save is active or `force=True`."""
        if getattr(self, "incognito", False) or getattr(self.state, "incognito", False):
            return None
        if not force and not (self._persist_settings and self.settings_auto_save):
            return None
        return save_settings(self.settings_path, self.current_settings_dict())

    def save_session_state(self, *, force: bool = False) -> Path | None:
        """Persist non-empty chat session history under `sessions_dir`."""
        if getattr(self, "incognito", False) or getattr(self.state, "incognito", False):
            return None
        if not force and not self._persist_settings:
            return None
        return save_chat_session(
            self.session_id,
            self.state.msgs,
            cwd=self.state.cwd,
            route_mode=self.route_mode,
            conv_vars=self.state.conv_vars,
            sessions_dir=self.sessions_dir,
        )

    def compact_history(self, *, use_llm: bool = True, keep_recent_msgs: int = 8) -> int:
        """Compact older conversation turns into a recap, returning dropped message count."""
        from engine.router import TIER_XS, get_tier_models

        summarize_fn = None
        if use_llm and hasattr(self, "server_manager") and self.server_manager.check_health():
            def _llm_sum(older: list[dict[str, Any]]) -> str:
                models = get_tier_models()
                dec = RouteDecision(TIER_XS, models.get(TIER_XS, ""), True, "session-compact", use_tools=False)
                transcript = "\n".join(
                    f"{m.get('role')}: {str(m.get('content') or '')[:350]}"
                    for m in older[-24:]
                )[:4500]
                prompt = (
                    "Summarize these earlier conversation turns concisely in bullet points "
                    "(goals, modified files, decisions, remaining blockers):\n\n" + transcript
                )
                reply, _ = self.chat_fn([{"role": "user", "content": prompt}], dec)
                return reply.strip()
            summarize_fn = _llm_sum

        rebuilt, dropped = compact_conversation_messages(
            self.state.msgs,
            keep_recent_msgs=max(4, int(keep_recent_msgs or 8)),
            summarize_fn=summarize_fn,
        )
        if dropped > 0:
            self.state.msgs = rebuilt
        return dropped

    def _apply_session_paths(self, paths: Any) -> None:
        self.paths = paths
        self.plan_path = paths.plan_path
        self.state_path = paths.state_path
        self.allow_path = paths.allow_path
        self.overnight_summary_path = paths.overnight_summary_path
        self.events_path = paths.events_path
        self.heartbeat_path = paths.heartbeat_path
        self.heartbeat_md_path = paths.heartbeat_md_path
        self.control_path = paths.control_path
        self.undo_store = UndoStore(paths.undo_path)
        self.settings_path = paths.settings_path
        self.sessions_dir = paths.sessions_dir
        if getattr(self, "event_bus", None) is not None:
            self.event_bus.log_path = paths.events_path
        if getattr(self, "executor", None) is not None:
            self.executor.plan_path = paths.plan_path
            self.executor.state_path = paths.state_path
            self.executor.undo_store = self.undo_store
        self.heartbeat_config = HeartbeatConfig(
            heartbeat_path=paths.heartbeat_path,
            heartbeat_md_path=paths.heartbeat_md_path,
            control_path=paths.control_path,
            plan_path=paths.plan_path,
            summary_path=paths.overnight_summary_path,
            events_path=paths.events_path,
        )
        if getattr(self, "heartbeat", None) is not None:
            self.heartbeat.config = self.heartbeat_config

    def set_incognito(self, enabled: bool) -> bool:
        """Toggle amnesic incognito mode cleanly, isolating paths and wiping prior turns."""
        target = bool(enabled)
        if target == bool(getattr(self, "incognito", False)):
            return False
        if target:
            self.save_session_state()
            if self._incognito_tmp is None:
                self._incognito_tmp = tempfile.TemporaryDirectory(prefix="prom_incognito_")
            incog_dir = Path(self._incognito_tmp.name)
            incog_paths = resolve_session_paths(
                plan_path=incog_dir / "plan.json",
                state_path=incog_dir / "state.md",
                allow_path=incog_dir / "allow.txt",
                overnight_summary_path=incog_dir / "last_overnight_run.md",
                default_events_path=DEFAULT_EVENTS_PATH,
                default_heartbeat_path=DEFAULT_HEARTBEAT_PATH,
                default_heartbeat_md_path=DEFAULT_HEARTBEAT_MD_PATH,
                default_control_path=DEFAULT_CONTROL_PATH,
                default_undo_path=DEFAULT_UNDO_PATH,
                default_settings_path=DEFAULT_SETTINGS_PATH,
                default_sessions_dir=DEFAULT_SESSIONS_DIR,
            )
            self.incognito = True
            self.state.incognito = True
            self._persist_settings = False
            self.vault_enabled = False
            self.vault_auto_sync = False
            self._apply_session_paths(incog_paths)
        else:
            self.incognito = False
            self.state.incognito = False
            self._persist_settings = self._base_persist_settings
            self._apply_session_paths(self._base_paths)
            tmp_dir = getattr(self, "_incognito_tmp", None)
            if tmp_dir is not None:
                try:
                    tmp_dir.cleanup()
                except Exception:
                    pass
                self._incognito_tmp = None

        self.session_id = make_session_id()
        self.state.reset_session_flags()
        self.state.last_gear = 0
        self.state.pinned_files.clear()
        self.state.conv_vars.clear()
        self.quick_actions.clear()
        self.state.msgs = [
            {
                "role": "system",
                "content": _build_chat_system_prompt(
                    "",
                    self.state.cwd,
                    incognito=self.incognito,
                    teach_mode=self.teach_mode,
                ),
            }
        ]
        if self.async_term is not None:
            self.async_term.set_persist_history(not self.incognito)
            self._dock_cache_ts = 0.0
            self.async_term.refresh_dock()
        return True

    def reset(self) -> None:
        """Handle /reset: start a new session ID, reset session flags, and clear history."""
        self.save_session_state()
        self.session_id = make_session_id()
        self.state.reset_session_flags()
        self.state.last_gear = 0
        self.state.pinned_files.clear()
        self.state.conv_vars.clear()
        self.quick_actions.clear()
        self.state.msgs = [
            {
                "role": "system",
                "content": _build_chat_system_prompt(
                    "",
                    self.state.cwd,
                    incognito=self.incognito,
                    teach_mode=self.teach_mode,
                ),
            }
        ]
        self.route_mode = "auto"
        self.prev_route_mode = "auto"
        self.quick_actions: list[Any] = []
        self.event_bus.emit("info", "Session flags and conversation history cleared")
        if self.incognito:
            self._println("  [reset] incognito conversation and flags cleared (ephemeral)")
        else:
            self._println("  [reset] session flags and conversation history cleared (memory.md, state.md, plan.json kept)")

    def start_new_turn(self) -> None:
        """Clear per-turn tier failure state at the beginning of each new user turn."""
        self.state.failed_tiers.clear()

    def _handle_cwd_cmd(self, arg: str) -> None:
        _cli_cmds.handle_cwd_cmd(self, arg)

    def _handle_undo_cmd(self, arg: str) -> None:
        _cli_cmds.handle_undo_cmd(self, arg)

    def enable_worktree(self) -> WorktreeSession:
        return _cli_cmds.enable_worktree(self)

    def _handle_worktree_cmd(self, arg: str) -> None:
        _cli_cmds.handle_worktree_cmd(self, arg)

    def _handle_autonomy_cmd(self, arg: str) -> None:
        _cli_cmds.handle_autonomy_cmd(self, arg)

    def _handle_sandbox_cmd(self, arg: str) -> None:
        _cli_cmds.handle_sandbox_cmd(self, arg)

    def _handle_prefer_cmd(self, arg: str) -> None:
        _cli_cmds.handle_prefer_cmd(self, arg)

    def _handle_spec_cmd(self, arg: str) -> None:
        _cli_cmds.handle_spec_cmd(self, arg)

    def _handle_auto_test_cmd(self, arg: str) -> None:
        _cli_cmds.handle_auto_test_cmd(self, arg)

    def _handle_route_cmd(self, op: str, arg: str) -> None:
        _cli_cmds.handle_route_cmd(self, op, arg)

    def _handle_heartbeat_cmd(self, arg: str) -> None:
        _cli_cmds.handle_heartbeat_cmd(self, arg)

    def _handle_bg_cmd(self, arg: str) -> None:
        _cli_cmds.handle_bg_cmd(self, arg)

    def run_plan_execution(
        self,
        *,
        max_steps: int | None = None,
        until_done: bool = False,
        max_cycles: int = 50,
        deadline_ts: float | None = None,
    ) -> RunResult:
        plan = load_plan(self.plan_path)
        self._align_cwd_to_goal(str(plan.get("goal") or ""))
        steps = plan.get("steps") or []
        if not steps:
            self._println("  [·] no plan steps found; use `/do <goal>`, `/go <goal>`, or `/plan <goal>` first.")
            return RunResult(plan_status="idle", completed_steps=0, total_steps=0)

        if plan.get("status") == "blocked":
            plan["status"] = "active"
            for st in steps:
                if st.get("status") == "blocked":
                    st["status"] = "pending"
                    st["attempts"] = 0
            save_plan(plan, self.plan_path)
        elif (
            until_done
            and deadline_ts is None
            and not any(s.get("status") in ("pending", "in_progress") for s in steps)
        ):
            self._println(
                f"  [·] plan already done ({len(steps)}/{len(steps)} steps); "
                "pass a new `/do <goal>`, `--for 15m` to polish, or `/plan` to inspect"
            )
            return RunResult(plan_status=str(plan.get("status") or "done"), completed_steps=len(steps), total_steps=len(steps))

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
        if deadline_ts is not None and until_done and res.plan_status == "done" and time.time() < deadline_ts:
            from engine.repl_turns import run_polish_loop

            polish_slot = (
                nullcontext()
                if self._headless
                else acquire_foreground_slot(self.heartbeat_config.resolved_slot_lock_path)
            )
            with polish_slot:
                run_polish_loop(self, deadline_ts=deadline_ts, on_step=_on_step)
        if self.teach_mode != "off" and res.plan_status == "done":
            from engine.teach import emit_post_do_teach_debrief

            emit_post_do_teach_debrief(self, plan, res)
        return res

    def _align_cwd_to_goal(self, goal: str) -> None:
        target_ws = extract_goal_workspace_dir(goal, self.state.cwd)
        if target_ws:
            self.state.cwd = target_ws
            self._println(f"  [cwd] auto-set to {target_ws}")

    def create_plan(
        self,
        goal: str,
        *,
        steps: list[str] | None = None,
        contract: str = "",
        announce_next: bool = True,
    ) -> dict[str, Any]:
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
        if announce_next:
            from engine.ux_actions import actions_for_plan, set_session_actions

            set_session_actions(self, actions_for_plan())
            self._println("  [next] /exec (/1) · /exec loop (/2) · /swarm (/3) · /cancel (/4)")
        self.heartbeat.wake()
        return plan

    def _run_do_cmd(self, raw_arg: str, raw_lines: Sequence[str], first_line: str) -> None:
        """Unified `/do` and `/go` entry point supporting goals, pasted steps, `--for`, `--swarm`, `--seq`, and `--worktree`."""
        line_arg = re.sub(r"^/(?:do|go)\s*", "", first_line, flags=re.IGNORECASE).strip()
        eff_arg = line_arg if line_arg else raw_arg.strip()
        goal, opts, err = parse_do_options(eff_arg)
        if err:
            self._println(f"  [!] {err}")
            return

        if opts["worktree"] and getattr(self, "_worktree_session", None) is None:
            try:
                self.enable_worktree()
            except Exception as exc:
                self._println(f"  [worktree] note: {exc} (continuing in active workspace)")

        pasted_steps = parse_plan_steps("\n".join(raw_lines[1:])) if len(raw_lines) > 1 else []
        if goal or pasted_steps:
            self.create_plan(goal or eff_arg, steps=pasted_steps or None)

        deadline_ts = opts["deadline_ts"]
        max_cycles = opts["max_cycles"] or self.config.max_cycles

        if opts["swarm"]:
            _cli_cmds.handle_swarm_cmd(self, str(opts["swarm_mode"] or ""))
            if deadline_ts is not None and time.time() < float(deadline_ts):
                self.run_plan_execution(
                    until_done=True,
                    max_cycles=max_cycles,
                    deadline_ts=deadline_ts,
                )
            return

        if not opts["seq"]:
            ran_auto, summary = _cli_cmds.run_session_swarm_waves(self, only_if_multi_wave=True)
            if ran_auto and summary is not None:
                done_plan = load_plan(self.plan_path)
                done_steps = done_plan.get("steps") or []
                pending_left = any(s.get("status") in ("pending", "in_progress") for s in done_steps)
                need_polish = deadline_ts is not None and time.time() < float(deadline_ts)
                if not pending_left and not need_polish:
                    from engine.plan_ops import write_overnight_summary

                    res = RunResult(
                        plan_status=str(done_plan.get("status") or "done"),
                        completed_steps=sum(1 for s in done_steps if s.get("status") == "done"),
                        total_steps=len(done_steps),
                        halted_reason="auto-swarm waves completed",
                    )
                    write_overnight_summary(
                        done_plan,
                        res,
                        self.overnight_summary_path,
                        cycles=max(1, int(summary.waves_executed)),
                    )
                    self.event_bus.emit(
                        "exec_done",
                        f"exec loop | status={res.plan_status} | {res.completed_steps}/{res.total_steps} steps | swarm waves={summary.waves_executed}",
                        plan_status=res.plan_status,
                    )
                    return

        self.run_plan_execution(
            until_done=True,
            max_cycles=max_cycles,
            deadline_ts=deadline_ts,
        )
        from engine.ux_actions import actions_for_do, emit_session_actions

        emit_session_actions(self, actions_for_do())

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

    _ROUTE_CMDS = ROUTE_COMMAND_NAMES
    _SHORT_ALIASES = SHORT_ALIAS_MAP
    _POST_CMD_ACTION_MAP: dict[str, tuple[str, bool]] = {
        "/commit": ("commit", True),
        "/undo": ("undo", False),
        "/worktree": ("worktree", False),
        "/model": ("model", False),
        "/auto": ("model", False),
        "/fast": ("model", False),
        "/caveman": ("model", False),
        "/best": ("model", False),
        "/deep": ("model", False),
        "/q3": ("model", False),
        "/q4": ("model", False),
        "/online": ("online", False),
        "/reasoning": ("reasoning", False),
        "/think": ("reasoning", False),
        "/power": ("power", False),
        "/watt": ("power", False),
        "/watts": ("power", False),
        "/incognito": ("incognito", False),
        "/amnesic": ("incognito", False),
        "/private": ("incognito", False),
        "/context": ("context", True),
        "/cost": ("context", True),
        "/consolidate": ("consolidate", True),
        "/var": ("var", False),
        "/vars": ("var", False),
        "/pin": ("pin", False),
        "/add": ("pin", False),
        "/drop": ("pin", False),
        "/unpin": ("pin", False),
        "/codemap": ("codemap", False),
        "/vault": ("vault", False),
        "/teach": ("teach", False),
        "/session": ("session", False),
        "/history": ("history", True),
        "/doctor": ("doctor", True),
        "/keybind": ("keybind", False),
        "/map": ("keybind", False),
        "/bind": ("keybind", False),
        "/keys": ("keybind", False),
        "/vim": ("keybind", False),
        "/keymap": ("keybind", False),
        "/exec": ("exec", True),
        "/swarm": ("exec", True),
    }

    def _bind_post_command_actions(self, head: str, arg: str = "") -> None:
        spec = self._POST_CMD_ACTION_MAP.get((head or "").strip().lower())
        if spec is None:
            return
        kind, announce = spec
        from engine.ux_actions import bind_contextual_actions

        bind_contextual_actions(
            self,
            kind,
            announce=announce,
            dry_run=("--dry-run" in (arg or "").lower()),
        )

    def _expand_short_alias(self, first_line: str) -> str:
        return expand_short_alias(first_line)

    def _toggle_bool_flag(self, attr: str, label: str, arg: str) -> None:
        cleaned = (arg or "").strip().lower()
        if cleaned in ("on", "1", "true"):
            setattr(self, attr, True)
        elif cleaned in ("off", "0", "false"):
            setattr(self, attr, False)
        elif not cleaned:
            setattr(self, attr, not bool(getattr(self, attr)))
        else:
            self._println(f"  [{label}] usage: /{label} [on|off]")
            return
        self.save_runtime_settings()
        self._println(f"  [{label}] {'enabled' if getattr(self, attr) else 'disabled'}")

    def _immediate_cmd_table(self) -> dict[str, Callable[[str], None]]:
        return {
            "/cwd": self._handle_cwd_cmd,
            "/undo": self._handle_undo_cmd,
            "/worktree": self._handle_worktree_cmd,
            "/heartbeat": self._handle_heartbeat_cmd,
            "/bg": self._handle_bg_cmd,
            "/doctor": lambda _a: _cli_cmds.handle_doctor_cmd(self),
            "/consolidate": lambda a: _cli_cmds.handle_consolidate_cmd(self, a),
            "/setup": lambda a: _cli_cmds.handle_setup_cmd(self, a),
            "/open": lambda a: _cli_cmds.handle_open_cmd(self, a),
            "/view": lambda a: _cli_cmds.handle_view_cmd(self, a),
            "/preview": lambda a: _cli_cmds.handle_preview_cmd(self, a),
            "/settings": lambda a: _cli_cmds.handle_settings_cmd(self, a),
            "/online": lambda a: _cli_cmds.handle_online_cmd(self, a),
            "/vault": lambda a: _cli_cmds.handle_vault_cmd(self, a),
            "/history": lambda a: _cli_cmds.handle_history_cmd(self, a),
            "/resume": lambda a: _cli_cmds.handle_resume_cmd(self, a),
            "/compact": lambda a: _cli_cmds.handle_compact_cmd(self, a),
            "/context": lambda a: _cli_cmds.handle_context_cmd(self, a),
            "/cost": lambda a: _cli_cmds.handle_context_cmd(self, a),
            "/pin": lambda a: _cli_cmds.handle_pin_cmd(self, a, action="pin"),
            "/add": lambda a: _cli_cmds.handle_pin_cmd(self, a, action="pin"),
            "/unpin": lambda a: _cli_cmds.handle_pin_cmd(self, a, action="drop"),
            "/drop": lambda a: _cli_cmds.handle_pin_cmd(self, a, action="drop"),
            "/var": lambda a: _cli_cmds.handle_var_cmd(self, a),
            "/vars": lambda a: _cli_cmds.handle_var_cmd(self, a),
            "/toolbox": lambda a: _cli_cmds.handle_toolbox_cmd(self, a),
            "/toolboxes": lambda a: _cli_cmds.handle_toolbox_cmd(self, a),
            "/prior-art": lambda a: _cli_cmds.handle_prior_art_cmd(self, a),
            "/stone": lambda a: _cli_cmds.handle_prior_art_cmd(self, a),
            "/palette": lambda a: _cli_cmds.handle_palette_cmd(self, a),
            "/k": lambda a: _cli_cmds.handle_palette_cmd(self, a),
            "/?": lambda a: _cli_cmds.handle_palette_cmd(self, a),
            "/actions": lambda a: _cli_cmds.handle_actions_cmd(self, a),
            "/next": lambda a: _cli_cmds.handle_actions_cmd(self, a),
            "/codemap": lambda a: _cli_cmds.handle_codemap_cmd(self, a),
            "/diff": lambda a: _cli_cmds.handle_diff_cmd(self, a),
            "/commit": lambda a: _cli_cmds.handle_commit_cmd(self, a),
            "/mcp": lambda a: _cli_cmds.handle_mcp_cmd(self, a),
            "/vim": lambda a: _cli_cmds.handle_keymap_cmd(self, a, toggle_vim=True),
            "/keymap": lambda a: _cli_cmds.handle_keymap_cmd(self, a, toggle_vim=False),
            "/keybind": lambda a: _cli_cmds.handle_keybind_cmd(self, a),
            "/map": lambda a: _cli_cmds.handle_keybind_cmd(self, a),
            "/bind": lambda a: _cli_cmds.handle_keybind_cmd(self, a),
            "/keys": lambda a: _cli_cmds.handle_keybind_cmd(self, a),
            "/thoughts": lambda a: self._toggle_bool_flag("show_thoughts", "thoughts", a),
            "/verbose": lambda a: self._toggle_bool_flag("verbose", "verbose", a),
            "/autonomy": self._handle_autonomy_cmd,
            "/sandbox": self._handle_sandbox_cmd,
            "/prefer": self._handle_prefer_cmd,
            "/spec": self._handle_spec_cmd,
            "/power": lambda a: _cli_cmds.handle_power_cmd(self, a),
            "/watt": lambda a: _cli_cmds.handle_power_cmd(self, a),
            "/watts": lambda a: _cli_cmds.handle_power_cmd(self, a),
            "/reasoning": lambda a: _cli_cmds.handle_reasoning_cmd(self, a),
            "/think": lambda a: _cli_cmds.handle_reasoning_cmd(self, a),
            "/tutor": lambda a: _cli_cmds.handle_tutor_cmd(self, a),
            "/session": lambda a: _cli_cmds.handle_session_cmd(self, a),
            "/incognito": lambda a: _cli_cmds.handle_incognito_cmd(self, a),
            "/amnesic": lambda a: _cli_cmds.handle_incognito_cmd(self, a),
            "/private": lambda a: _cli_cmds.handle_incognito_cmd(self, a),
            "/help": lambda a: _cli_cmds.handle_help_cmd(self, a),
            "/h": lambda a: _cli_cmds.handle_help_cmd(self, a),
            "/auto-test": self._handle_auto_test_cmd,
        }

    def _is_immediate_async_cmd(self, low: str) -> bool:
        return is_immediate_command(low, self._immediate_cmd_table())

    def handle_line(self, raw_line: str) -> bool:
        """Process one user input line. Returns False when the REPL should exit."""
        raw_lines = strip_control_chars(raw_line).splitlines()
        user = "\n".join(raw_lines).strip()
        if not user:
            return True

        raw_first = next((ln.strip() for ln in raw_lines if ln.strip()), "")
        expanded_first = translate_ex_command(raw_first) if raw_first.startswith(":") else raw_first
        if raw_first.startswith(":") and not expanded_first:
            return True
        first_line = self._expand_short_alias(expanded_first)
        if first_line != raw_first and len(raw_lines) > 1:
            user = first_line + "\n" + "\n".join(raw_lines[1:])
        elif first_line != raw_first:
            user = first_line
        low = first_line.lower()
        head = low.split(maxsplit=1)[0]
        arg = user.split(maxsplit=1)[1] if " " in user else ""

        if low in ("/q", "/quit", "/exit", "q", "quit", "exit"):
            self.maybe_prompt_consolidation_on_quit()
            return False

        if re.fullmatch(r"/[1-9]", low):
            from engine.ux_actions import resolve_quick_action

            act = resolve_quick_action(self, low)
            if act is None:
                self._println(f"  [actions] no quick action in slot {low} (type `/palette` or `/actions`)")
                return True
            if ("<" in act.command and ">" in act.command) or act.command.endswith((" ", "=")):
                if self.async_term is not None:
                    self.async_term.set_prompt_buffer(act.command, enter_insert=True)
                    self._println(f"  [prefill {low} -> {act.label}] edit & press Enter: {act.command}")
                    return True
                self._println(f"  [template {low} -> {act.label}] {act.command}")
                return True
            self._println(f"  [next {low} -> {act.label}] {act.command}")
            return self.handle_line(act.command)

        if low in ("/reset", "/new"):
            self.reset()
            return True

        if low == "/clear":
            if self.async_term is not None and self.async_term._active:
                self.async_term.clear_feed()
            elif self.ui.is_interactive:
                self.ui.console.clear()
            else:
                self._println("")
            return True

        if head in ("/help", "/h"):
            _cli_cmds.handle_help_cmd(self, arg)
            return True

        if low in ("/cancel", "/stop"):
            cancelled = self.worker.cancel_current()
            pending_n = self.approval_queue.cancel_all()
            msg = "  [cancel] requested cancellation of active background task" if (cancelled or pending_n) else "  [cancel] no active background task"
            self._println(msg)
            return True

        if low == "/status":
            plan = load_plan(self.plan_path)
            hb = load_heartbeat_status(self.heartbeat_path)
            active_task, queued_jobs = self._format_active_job()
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
                        active_task=active_task,
                        queued_jobs=queued_jobs,
                        sandbox_on=self._is_sandbox_on(),
                        auto_test=bool(getattr(self.state, "auto_test", False)),
                        max_width=getattr(self.ui.console, "width", None),
                    )
                )
            else:
                self.print_status_banner()
                self._println(_format_plan_summary(plan))
            cv_map = getattr(self.state, "conv_vars", None) or {}
            if cv_map:
                pairs = ", ".join(f"${k}" for k in sorted(cv_map)[:8])
                self._println(f"  [vars] {len(cv_map)} active: {pairs}  (`/var` to inspect)")
            from engine.ux_actions import build_contextual_actions, format_action_bar, set_session_actions

            if not self.quick_actions:
                set_session_actions(self, build_contextual_actions(self, "status"))
            bar = format_action_bar(self.quick_actions)
            if bar:
                self._println(bar)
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

        if head in ("/img", "/3d", "/see"):
            _cli_cmds.handle_asset_cmd(self, head.lstrip("/"), arg)
            return True

        if head == "/voice":
            transcript = _cli_cmds.handle_voice_cmd(self, arg)
            if transcript:
                return self.handle_line(transcript)
            return True

        handler = self._immediate_cmd_table().get(head)
        if handler is not None:
            handler(arg)
            self._bind_post_command_actions(head, arg)
            return True

        if head in self._ROUTE_CMDS:
            self._handle_route_cmd(head, arg)
            self._bind_post_command_actions(head, arg)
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

        if head in ("/do", "/go"):
            self._run_do_cmd(arg, raw_lines, first_line)
            return True

        if head == "/exec":
            until_done, limit, deadline_ts, err = parse_exec_options(arg)
            if err:
                self._println(f"  [!] {err}")
                return True
            if until_done:
                self.run_plan_execution(
                    until_done=True,
                    max_cycles=limit or self.config.max_cycles,
                    deadline_ts=deadline_ts,
                )
            else:
                self.run_plan_execution(max_steps=limit)
            self._bind_post_command_actions("/exec", arg)
            return True

        if head == "/swarm":
            _cli_cmds.handle_swarm_cmd(self, arg)
            self._bind_post_command_actions("/swarm", arg)
            return True

        if low == "/step":
            self.run_plan_execution(max_steps=1)
            self._bind_post_command_actions("/exec", arg)
            return True

        if head == "/teach":
            _cli_cmds.handle_teach_cmd(self, arg)
            self._bind_post_command_actions("/teach", arg)
            return True

        if head.startswith("/") and len(head) > 1 and "/" not in head[1:]:
            import difflib
            from engine.cmd_registry import SLASH_CMD_SPECS

            known_cmds = sorted(
                {n for s in SLASH_CMD_SPECS for n in (s.name, *s.aliases)}
                | {"/step", "/do", "/review", "/reset", "/exit"}
            )
            if head not in known_cmds:
                guess = difflib.get_close_matches(head, known_cmds, n=1, cutoff=0.5)
                hint = f" — did you mean {guess[0]}?" if guess else ""
                self._println(f"  [cmd] unknown command '{head}'{hint} (type /help)")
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

        raw_first = next((ln.strip() for ln in raw_lines if ln.strip()), "")
        expanded_first = translate_ex_command(raw_first) if raw_first.startswith(":") else raw_first
        if raw_first.startswith(":") and not expanded_first:
            return True
        first_line = self._expand_short_alias(expanded_first)
        low = first_line.lower()

        if low in ("/q", "/quit", "/exit", "q", "quit", "exit"):
            self.maybe_prompt_consolidation_on_quit()
            return False

        if re.fullmatch(r"/[1-9]", low):
            from engine.ux_actions import resolve_quick_action

            act = resolve_quick_action(self, low)
            if act is None:
                self._println(f"  [actions] no quick action in slot {low} (type `/palette` or `/actions`)")
                return True
            if ("<" in act.command and ">" in act.command) or act.command.endswith((" ", "=")):
                if self.async_term is not None:
                    self.async_term.set_prompt_buffer(act.command, enter_insert=True)
                    self._println(f"  [prefill {low} -> {act.label}] edit & press Enter: {act.command}")
                    return True
                self._println(f"  [template {low} -> {act.label}] {act.command}")
                return True
            self._println(f"  [next {low} -> {act.label}] {act.command}")
            return self.dispatch_async(act.command)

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

        if self._is_immediate_async_cmd(low):
            return self.handle_line(raw_line)

        if low in ("/img", "/3d", "/see", "/commit", "/compact", "/voice") or low.startswith(
            ("/img ", "/3d ", "/see ", "/commit ", "/compact ", "/voice ")
        ):
            def _asset_job(_ev: Any) -> None:
                self.handle_line(raw_line)

            label = low.split()[0].lstrip("/")
            was_busy = self.worker.is_busy
            qid = self.worker.submit(label, _asset_job)
            if was_busy:
                self._println(f"  [queued #{qid}] {label} (runs after active task)")
            if self.async_term is not None:
                self.async_term.redraw_prompt()
            return True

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

        if low in ("/do", "/go") or low.startswith(("/do ", "/go ")):
            arg = user.split(maxsplit=1)[1] if " " in user else ""

            def _do_job(_ev: Any) -> None:
                self.start_new_turn()
                self._run_do_cmd(arg, raw_lines, first_line)

            was_busy = self.worker.is_busy
            qid = self.worker.submit("do", _do_job)
            if was_busy:
                self._println(f"  [queued #{qid}] do (runs after active task)")
            if self.async_term is not None:
                self.async_term.redraw_prompt()
            return True

        if low == "/exec" or low.startswith("/exec "):
            arg = first_line.split(maxsplit=1)[1] if " " in first_line else ""
            until_done, limit, deadline_ts, err = parse_exec_options(arg)
            if err:
                self._println(f"  [!] {err}")
                return True
            label = "exec-loop" if until_done else "exec"

            def _exec_job(_ev: Any) -> None:
                self.start_new_turn()
                if until_done:
                    self.run_plan_execution(until_done=True, max_cycles=limit or self.config.max_cycles, deadline_ts=deadline_ts)
                else:
                    self.run_plan_execution(max_steps=limit)

            was_busy = self.worker.is_busy
            qid = self.worker.submit(label, _exec_job)
            if was_busy:
                self._println(f"  [queued #{qid}] {label} (runs after active task)")
            if self.async_term is not None:
                self.async_term.redraw_prompt()
            return True

        if low == "/swarm" or low.startswith("/swarm "):
            arg = first_line.split(maxsplit=1)[1] if " " in first_line else ""
            sub_tok = arg.strip().lower().split()[0] if arg.strip() else ""
            if sub_tok in ("status", "help", "?", "hybrid", "model"):
                _cli_cmds.handle_swarm_cmd(self, arg)
                if self.async_term is not None:
                    self.async_term.redraw_prompt()
                return True

            def _swarm_job(_ev: Any) -> None:
                self.start_new_turn()
                _cli_cmds.handle_swarm_cmd(self, arg)

            was_busy = self.worker.is_busy
            qid = self.worker.submit("swarm", _swarm_job)
            if was_busy:
                self._println(f"  [queued #{qid}] swarm (runs after active task)")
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

    def maybe_prompt_consolidation_on_quit(self) -> bool:
        """Offer offline consolidation on interactive /quit when local :8080 is online and work is pending."""
        if self._headless or getattr(self, "incognito", False) or getattr(self.state, "incognito", False):
            return False
        in_stream = getattr(self.async_term, "in_stream", None) or sys.stdin
        out_stream = getattr(self.async_term, "out_stream", None) or self.out
        try:
            in_tty = bool(in_stream is not None and in_stream.isatty())
            out_tty = bool(out_stream is not None and out_stream.isatty())
        except Exception:
            return False
        if not (in_tty and out_tty):
            return False

        srv = getattr(self, "server_manager", None)
        if srv is None:
            return False
        from engine.consolidate import (
            ConsolidationError,
            _is_local_http_url,
            count_pending_consolidation,
            run_consolidation,
        )

        srv_url = str(getattr(srv, "base_url", "") or "").strip()
        if srv_url and not _is_local_http_url(srv_url):
            return False
        try:
            if not srv.check_health():
                return False
        except Exception:
            return False

        target_repo = str(getattr(self.state, "cwd", "") or "").strip() or os.getcwd()
        try:
            pending_t, pending_m = count_pending_consolidation(repo_path=target_repo)
        except Exception:
            return False
        if pending_t == 0 and pending_m == 0:
            return False

        if self.async_term is not None and getattr(self.async_term, "_active", False):
            self.async_term.restore()

        prompt = (
            f"[consolidate] {pending_t} verified trajectories, "
            f"{pending_m} duplicate memory candidates pending. Run now? [y/N] "
        )
        try:
            self.out.write(prompt)
            self.out.flush()
            ans = input().strip().lower()
        except (EOFError, KeyboardInterrupt):
            self._println("")
            return False

        if ans not in ("y", "yes"):
            return False

        try:
            report = run_consolidation(
                repo_path=target_repo,
                base_url=srv_url or None,
                dry_run=False,
            )
        except ConsolidationError as exc:
            self._println(f"  [consolidate] ERROR: {exc}")
            return False
        for ln in report.format_summary().splitlines():
            self._println(f"  {ln}" if not ln.startswith("  ") else ln)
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
                    if getattr(self, "mcp_manager", None) is not None:
                        self.mcp_manager.close_all()
                    try:
                        from engine.lsp_ops import shutdown_all_lsp_clients

                        shutdown_all_lsp_clients()
                    except Exception:
                        pass
                    try:
                        rec_p = getattr(self, "_termux_rec_file", None)
                        if rec_p:
                            from engine.media_ops import cancel_termux_recording

                            cancel_termux_recording(rec_p)
                            self._termux_rec_file = None
                    except Exception:
                        pass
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
                    if getattr(self, "vault_enabled", False) and not getattr(self, "incognito", False):
                        try:
                            data_dir = Path(getattr(self, "plan_path", DATA_DIR / "plan.json")).parent
                            cache_mode = normalize_vault_key_cache(getattr(self, "vault_key_cache", "boot"))
                            is_still_sealed = (data_dir / VAULT_FILENAME).is_file() and not (data_dir / "memory.db").is_file()
                            pw = load_cached_passphrase(data_dir=data_dir, mode=cache_mode)
                            if pw and not is_still_sealed:
                                if getattr(self, "vault_auto_sync", False) and getattr(self, "vault_remote", ""):
                                    sync_remote_vault(
                                        self.vault_remote,
                                        pw,
                                        data_dir=data_dir,
                                        require_vpn=getattr(self, "require_vpn", "mullvad"),
                                    )
                                else:
                                    seal_local_vault(pw, data_dir=data_dir, wipe_plaintext=(cache_mode == "off"))
                            if cache_mode == "off":
                                clear_cached_passphrase(data_dir=data_dir)
                        except Exception:
                            pass
                    tmp_dir = getattr(self, "_incognito_tmp", None)
                    if tmp_dir is not None:
                        try:
                            tmp_dir.cleanup()
                        except Exception:
                            pass
                        self._incognito_tmp = None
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
        reasoning_effort=normalize_reasoning_effort(getattr(args, "reasoning", None) or load_runtime_config().reasoning_effort),
        auto_test=bool(getattr(args, "auto_test", False) or load_runtime_config().auto_test),
        incognito=bool(getattr(args, "incognito", False)),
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
    parser.add_argument(
        "--live",
        action="store_true",
        help="Launch the Prometheus interface auto-connected to local Dory + Rust ROCm llama-server (use --rust for minimal Rust REPL)",
    )
    parser.add_argument(
        "--rust",
        action="store_true",
        help="With --live or `prometheus live`, run the standalone minimal Rust `prom live` REPL instead of the full UI",
    )
    parser.add_argument("--headless", "--daemon", action="store_true", help="Run dynamic heartbeat loop headless")
    parser.add_argument("--attach", action="store_true", help="Attach Rich live viewer to running headless daemon")
    parser.add_argument("--status", action="store_true", help="Show current heartbeat & plan status and exit")
    parser.add_argument("--incognito", "--ephemeral", "--amnesic", dest="incognito", action="store_true", help="Amnesic private mode: blank context with zero disk, memory, history, or vault writes")
    parser.add_argument("--doctor", action="store_true", help="Run preflight GPU/GGUF/server/toolchain diagnostics and exit")
    parser.add_argument("--power", nargs="?", const="status", default="", metavar="MODE", help="Inspect or switch Linux GPU/CPU power profile (status|eco|overnight|auto|persist)")
    parser.add_argument("--tutor", nargs="?", const="1", default="", metavar="TOPIC", help="Run 6-lesson zero-LLM walkthrough (/tutor [1-6|topic]) and exit")
    parser.add_argument("--consolidate", action="store_true", help="Distill verified_trajectories into lessons.md and merge duplicate memories locally")
    parser.add_argument("--dry-run", action="store_true", help="Preview --consolidate changes without modifying memory.db or lessons.md")
    parser.add_argument("--repo", default="", help="Optional repository path filter/target for --consolidate")
    parser.add_argument("--limit", type=int, default=15, help="Max unconsolidated trajectories to process in --consolidate")
    parser.add_argument("--setup", action="store_true", help="Auto-detect local AI stack into .env and run preflight check")
    parser.add_argument("--setup-models", nargs="?", const="coding", default="", metavar="NEED", help="Auto-select & download best local GGUF for this hardware (coding|uncensored|general)")
    parser.add_argument("--setup-online", action="store_true", help="Interactive wizard for VPN-guarded NanoGPT/remote routing & Whisper")
    parser.add_argument("--setup-whisper", action="store_true", help="Download multilingual Whisper ggml-base.bin model and wire .env")
    parser.add_argument("--setup-vault", action="store_true", help="Guided setup for zero-knowledge E2EE vault & Git/remote sync")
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
    parser.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        default="",
        help="Resume saved conversation session ('latest' or session ID/title)",
    )
    parser.add_argument("--interval", type=float, default=None, help="Optional fixed heartbeat interval in seconds")
    parser.add_argument("-p", "--prompt", default="", help="Execute a single prompt or /command cleanly and exit")
    parser.add_argument("-x", "--exec-plan", action="store_true", help="With -p/--prompt, plan and run /exec --until-done")
    parser.add_argument("--for", dest="for_dur", default="", help="Keep polishing completed plan until duration expires (e.g. 30m, 2h)")
    parser.add_argument("--deadline", default="", help="Keep polishing completed plan until wall-clock time (e.g. 23:30)")
    subparsers = parser.add_subparsers(dest="command")
    inv_parser = subparsers.add_parser("assets-inventory", help="Summarize assets by type and size")
    inv_parser.add_argument("--assets", default="assets", help="Directory to scan (default: ./assets)")
    inv_parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    live_parser = subparsers.add_parser(
        "live",
        help="Launch the full Prometheus UI powered by local Dory + Rust ROCm llama-server",
    )
    live_parser.add_argument("--lane", default="dory-uncensored", help="Dory lane (dory|dory-uncensored)")
    live_parser.add_argument("--tier", default="caveman", help="Dory recurrence tier (xs|caveman|xl)")
    live_parser.add_argument("--port", type=int, default=8080, help="Local llama-server port")
    live_parser.add_argument("--slots", type=int, default=8, help="Parallel KV slots (-np)")
    live_parser.add_argument("--rust", action="store_true", help="Launch minimal Rust `prom live` REPL instead of the full UI")
    live_parser.add_argument("-p", "--prompt", dest="live_prompt", default="", help="Optional single prompt to execute and exit")

    return parser


def _maybe_first_run_setup() -> None:
    """Offer zero-effort one-key auto-setup when launching interactively with no .env or reachable LLM."""
    if os.environ.get("GIN_SKIP_FIRST_RUN", "").strip():
        return
    from core.config import get_env_first
    from core.state import BASE_DIR
    from scripts.init_env import _probe_http, run_auto_setup

    env_path = BASE_DIR / ".env"
    has_cmd = bool(get_env_first("GIN_LLM_CMD", "GIN_LLAMA_CMD", "GIN_LLM_CMD_XL", "GIN_LLAMA_CMD_XL"))
    srv_url = get_env_first("GIN_LLM_URL", "GIN_LLAMA_SERVER_URL", default="http://127.0.0.1:8080")
    if env_path.is_file() or has_cmd or _probe_http(srv_url, timeout=0.35):
        return
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return

    print("Welcome! No .env or active local LLM detected yet.")
    try:
        ans = input("Auto-detect your local models/servers/2D/3D tools into .env now? [Y/n]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return
    if ans in ("n", "no"):
        return
    applied, notes = run_auto_setup(env_path, BASE_DIR / ".env.example")
    for note in notes:
        print(f"  - {note}")
    if applied:
        load_dotenv([env_path])
        print(f"Configured {len(applied)} setting(s). Run /doctor anytime to inspect.")
    still_cmd = bool(get_env_first("GIN_LLM_CMD", "GIN_LLAMA_CMD", "GIN_LLM_CMD_XL", "GIN_LLAMA_CMD_XL"))
    if not still_cmd and not _probe_http(srv_url, timeout=0.35):
        from engine.hardware import select_auto_model_profile
        from engine.remote import is_termux
        from scripts.model_setup import run_auto_model_setup

        prof = select_auto_model_profile(need="coding")
        on_phone = is_termux()
        print(f"\nNo local LLM detected yet. Matched for your hardware: {prof.repo_id} (~{prof.approx_gib:.1f} GiB)")
        print(f"  Reason: {prof.reason}")
        prompt_q = (
            "Phone/Termux detected — configure VPN/online mode now or download ~1 GiB local model? [O/y/n]: "
            if on_phone
            else "Auto-download & configure now? [Y/n/online]: "
        )
        try:
            choice = input(prompt_q).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return
        if choice in ("o", "online") or (on_phone and choice == ""):
            from scripts.privacy_wizard import main as pw_main

            pw_main([])
            load_dotenv([env_path])
        elif choice in ("y", "yes") or (not on_phone and choice == ""):
            ok_m, msg_m = run_auto_model_setup(need="coding", env_path=env_path)
            print(f"  [{'✓' if ok_m else '!'}] {msg_m}")
            if ok_m:
                load_dotenv([env_path])
        else:
            print("Tip: Run `gin --setup-models` or `gin --setup-online` anytime.")


def _apply_saved_settings_to_args(args: argparse.Namespace, raw_argv: list[str], saved: dict[str, Any]) -> None:
    """Apply persisted user settings to CLI args when the corresponding flag was not passed."""
    def _has_flag(name: str) -> bool:
        return any(tok == name or tok.startswith(name + "=") for tok in raw_argv)

    if not _has_flag("--autonomy") and saved.get("autonomy"):
        args.autonomy = normalize_autonomy(str(saved["autonomy"]))
    if not _has_flag("--prefer") and saved.get("prefer_device"):
        args.prefer = normalize_prefer_device(str(saved["prefer_device"]))
    if not _has_flag("--spec") and saved.get("spec_mode"):
        args.spec = normalize_spec_mode(str(saved["spec_mode"]))
    if not _has_flag("--auto-test") and "auto_test" in saved:
        args.auto_test = bool(saved["auto_test"])
    if not _has_flag("--cwd") and not args.cwd and saved.get("default_cwd"):
        try:
            if Path.cwd().resolve() == Path.home().resolve() and Path(str(saved["default_cwd"])).is_dir():
                args.cwd = str(saved["default_cwd"])
        except OSError:
            pass


def _build_main_session(
    st: AgentState,
    saved: dict[str, Any],
    *,
    async_term: AsyncTerminal | None = None,
    incognito: bool = False,
) -> ReplSession:
    """Construct interactive `ReplSession` with permanent settings persistence enabled."""
    is_incog = bool(incognito or getattr(st, "incognito", False))
    session = ReplSession(
        state=st,
        async_term=async_term,
        settings_path=DEFAULT_SETTINGS_PATH,
        persist_settings=not is_incog,
        show_thoughts=bool(saved.get("show_thoughts", False)),
        verbose=bool(saved.get("verbose", False)),
        preview_mode=str(saved.get("preview_mode", "auto")),
        incognito=is_incog,
    )
    # Apply granular settings while respecting explicit CLI flags already baked into `st`.
    merged = dict(saved)
    merged["autonomy"] = st.autonomy
    merged["prefer_device"] = st.prefer_device
    merged["spec_mode"] = st.spec_mode
    merged["auto_test"] = st.auto_test
    session.apply_settings_dict(merged)
    resume_arg = str(saved.get("_cli_resume", "") or "").strip()
    if resume_arg and not is_incog:
        _cli_cmds.handle_resume_cmd(session, resume_arg)
    return session


def _maybe_unlock_vault_on_startup(saved_cfg: dict[str, Any], *, allow_prompt: bool = True) -> None:
    """Unlock sealed E2EE vault using per-boot keyring cache or interactive passphrase prompt."""
    import getpass

    vault_enabled = bool(saved_cfg.get("vault_enabled", False))
    vault_p = DATA_DIR / VAULT_FILENAME
    mem_db = DATA_DIR / "memory.db"
    is_sealed = vault_p.is_file() and not mem_db.is_file()
    if not (vault_enabled and vault_p.is_file()) and not is_sealed:
        return
    cache_mode = normalize_vault_key_cache(str(saved_cfg.get("vault_key_cache") or "boot"))
    pw = os.environ.get("GIN_VAULT_PASSPHRASE", "").strip() or load_cached_passphrase(data_dir=DATA_DIR, mode=cache_mode)
    if not pw and allow_prompt and sys.stdin.isatty() and sys.stdout.isatty():
        for attempt in range(3):
            try:
                pw = getpass.getpass("[vault] Enter passphrase to unlock encrypted workspace: ").strip()
            except (EOFError, KeyboardInterrupt):
                pw = ""
                break
            if not pw:
                return
            try:
                stats = unlock_local_vault(pw, data_dir=DATA_DIR, merge_existing=True)
                cache_vault_passphrase(pw, data_dir=DATA_DIR, mode=cache_mode)
                print(
                    f"  [vault] ✓ unlocked (+{stats['memories_added']} memories, +{stats['notes_added']} notes, "
                    f"+{stats['sessions_added']} sessions)"
                )
                break
            except Exception as exc:
                print(f"  [vault] unlock failed ({attempt + 1}/3): {exc}")
                pw = ""
        return
    if pw:
        try:
            unlock_local_vault(pw, data_dir=DATA_DIR, merge_existing=True)
            cache_vault_passphrase(pw, data_dir=DATA_DIR, mode=cache_mode)
            if saved_cfg.get("vault_auto_sync") and saved_cfg.get("vault_remote"):
                sync_remote_vault(
                    str(saved_cfg["vault_remote"]),
                    pw,
                    data_dir=DATA_DIR,
                    require_vpn=str(saved_cfg.get("require_vpn") or "mullvad"),
                )
        except Exception as exc:
            clear_cached_passphrase(data_dir=DATA_DIR)
            print(f"  [vault] startup unlock note: {exc}")


def _bootstrap_live_dory_session(args: argparse.Namespace) -> int | None:
    """Start or adopt optimized Dory llama-server via `prom serve` for `prometheus --live` / `prometheus live`."""
    import atexit
    import json
    import shutil
    import subprocess
    import urllib.request

    prom_bin = (
        shutil.which("prom")
        or ("/home/ginarks/.local/bin/prom" if Path("/home/ginarks/.local/bin/prom").exists() else "")
        or (
            "/home/ginarks/prometheus-rs/target/release/prom"
            if Path("/home/ginarks/prometheus-rs/target/release/prom").exists()
            else ""
        )
    )
    if not prom_bin:
        print("[prometheus live] ERROR: `prom` binary not found in PATH or ~/prometheus-rs/target/release/prom", file=sys.stderr)
        return 1

    lane = str(getattr(args, "lane", "") or "dory-uncensored").strip()
    tier = str(getattr(args, "tier", "") or "caveman").strip()
    port = int(getattr(args, "port", 8080) or 8080)
    slots = int(getattr(args, "slots", 8) or 8)
    prompt_val = str(getattr(args, "live_prompt", "") or getattr(args, "prompt", "") or "").strip()
    if prompt_val and not (getattr(args, "prompt", "") or "").strip():
        args.prompt = prompt_val

    if getattr(args, "rust", False):
        cwd_target = str(getattr(args, "cwd", "") or "").strip()
        if cwd_target:
            os.chdir(cwd_target)
        cmd = [prom_bin, "live", "--lane", lane, "--tier", tier, "--slots", str(slots), "--port", str(port)]
        if prompt_val:
            cmd.extend(["--prompt", prompt_val])
        os.execv(prom_bin, cmd)

    base_url = f"http://127.0.0.1:{port}"
    def _is_ready() -> bool:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=0.35) as resp:
                return 200 <= int(resp.status) < 300
        except Exception:
            return False

    if not _is_ready():
        plan_proc = subprocess.run(
            [prom_bin, "serve", "--lane", lane, "--tier", tier, "--slots", str(slots), "--port", str(port), "--dry-run"],
            capture_output=True,
            text=True,
        )
        if plan_proc.returncode != 0:
            print(f"[prometheus live] prom serve plan failed: {plan_proc.stderr}", file=sys.stderr)
            return 1
        plan = json.loads(plan_proc.stdout)
        srv_env = dict(os.environ)
        for k, v in plan.get("env") or []:
            srv_env[str(k)] = str(v)
        log_f = open("/tmp/prom_llama_server.log", "wb")
        print(f"[live] auto-starting Dory ({lane}/{tier}, {slots} slots) on {base_url} ...", flush=True)
        srv_proc = subprocess.Popen(
            [plan["bin"], *plan["args"]],
            env=srv_env,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )
        def _cleanup_srv() -> None:
            try:
                log_f.close()
            except Exception:
                pass
            if srv_proc.poll() is None:
                srv_proc.terminate()
                try:
                    srv_proc.wait(timeout=3.0)
                except Exception:
                    srv_proc.kill()
        atexit.register(_cleanup_srv)

        deadline = time.monotonic() + 45.0
        t0 = time.monotonic()
        while time.monotonic() < deadline:
            if srv_proc.poll() is not None:
                tail = Path("/tmp/prom_llama_server.log").read_text(errors="replace")[-1200:]
                print(f"[prometheus live] llama-server exited early:\n{tail}", file=sys.stderr)
                return 1
            if _is_ready():
                print(f"[live] Dory ready in {time.monotonic() - t0:.2f}s — opening Prometheus UI", flush=True)
                break
            time.sleep(0.2)
        else:
            print("[prometheus live] timed out waiting for llama-server /health (see /tmp/prom_llama_server.log)", file=sys.stderr)
            return 1
    else:
        print(f"[live] connected to Dory llama-server at {base_url} — opening Prometheus UI", flush=True)

    # Direct existing Prometheus UI cleanly to our adopted local Dory server (in-memory only).
    for k in (
        "GIN_LLM_CMD", "GIN_LLAMA_CMD",
        "GIN_LLM_CMD_XS", "GIN_LLAMA_CMD_XS",
        "GIN_LLM_CMD_CAVEMAN", "GIN_LLAMA_CMD_CAVEMAN",
        "GIN_LLM_CMD_XL", "GIN_LLAMA_CMD_XL",
    ):
        os.environ.pop(k, None)
    os.environ["GIN_LLM_URL"] = base_url
    os.environ["GIN_LLAMA_SERVER_URL"] = base_url
    os.environ["GIN_SKIP_FIRST_RUN"] = "1"
    os.environ["GIN_LLM_PARALLEL"] = str(slots)
    return None


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = _build_arg_parser().parse_args(argv)
    if getattr(args, "live", False) or getattr(args, "command", None) == "live":
        rc = _bootstrap_live_dory_session(args)
        if rc is not None:
            return rc

    if getattr(args, "command", None) == "assets-inventory":
        from gintools import asset_inventory

        sub = argparse.Namespace(assets=args.assets, json=bool(args.json))
        return asset_inventory.main([*(["--assets", sub.assets] if sub.assets else []), *(["--json"] if sub.json else [])])


    saved_cfg = load_settings(DEFAULT_SETTINGS_PATH)
    _apply_saved_settings_to_args(args, raw_argv, saved_cfg)
    if getattr(args, "resume", ""):
        saved_cfg = dict(saved_cfg)
        saved_cfg["_cli_resume"] = args.resume

    if args.setup:
        from core.state import BASE_DIR
        from scripts.doctor import collect_doctor_checks, format_doctor_report
        from scripts.init_env import run_auto_setup

        applied, notes = run_auto_setup(BASE_DIR / ".env", BASE_DIR / ".env.example")
        for note in notes:
            print(f"  - {note}")
        if applied:
            load_dotenv([BASE_DIR / ".env"], override=True)
            print(f"Updated {len(applied)} setting(s) in {BASE_DIR / '.env'}.")
        ok, items = collect_doctor_checks(check_server=True)
        print(format_doctor_report(ok, items))
        return 0 if ok else 1

    if getattr(args, "setup_models", ""):
        from scripts.model_setup import main as ms_main

        return ms_main(["--need", str(args.setup_models or "coding")])

    if getattr(args, "setup_online", False):
        from scripts.privacy_wizard import main as pw_main

        return pw_main([])

    if getattr(args, "setup_whisper", False):
        from scripts.privacy_wizard import main as pw_main

        return pw_main(["--whisper"])

    if getattr(args, "setup_vault", False):
        from scripts.vault_wizard import main as vw_main

        return vw_main([])

    if args.doctor:
        from scripts.doctor import collect_doctor_checks, format_doctor_report

        ok, items = collect_doctor_checks(check_server=True)
        print(format_doctor_report(ok, items))
        return 0 if ok else 1

    if getattr(args, "tutor", ""):
        from engine.tutor import run_tutor

        return run_tutor(str(args.tutor or ""))

    if getattr(args, "power", ""):
        from engine.power import (
            apply_power_profile,
            build_systemd_service_snippet,
            format_power_detail,
            normalize_power_mode,
            read_power_snapshot,
        )

        p_arg = str(args.power or "status").strip().lower()
        if p_arg == "status":
            print("\n".join(format_power_detail(read_power_snapshot())))
            return 0
        if p_arg == "persist":
            _unit, cmd = build_systemd_service_snippet("eco")
            print("Run once to persist `eco` across reboots:")
            print(cmd)
            return 0
        try:
            mode = normalize_power_mode(p_arg)
        except ValueError as exc:
            print(f"[power] {exc}")
            return 2
        ok_p, msg_p = apply_power_profile(mode)
        print(f"[power] {'✓ ' if ok_p else '! '}{msg_p}")
        if ok_p:
            print("\n".join(format_power_detail(read_power_snapshot())[:2]))
        return 0 if ok_p else 1

    is_incog = bool(getattr(args, "incognito", False))

    if getattr(args, "consolidate", False):
        if is_incog:
            print("[consolidate] ERROR: disabled in incognito mode")
            return 2
        from engine.consolidate import ConsolidationError, run_consolidation

        target_repo = (getattr(args, "repo", "") or getattr(args, "cwd", "") or "").strip() or os.getcwd()
        try:
            report = run_consolidation(
                repo_path=target_repo,
                repo_filter=str(getattr(args, "repo", "") or "").strip(),
                limit=max(1, int(getattr(args, "limit", 15) or 15)),
                dry_run=bool(getattr(args, "dry_run", False)),
            )
            print(report.format_summary())
            return 0
        except ConsolidationError as exc:
            print(f"[consolidate] ERROR: {exc}")
            return 1

    if not is_incog:
        if not args.headless and not args.attach and not args.status and not (args.prompt or "").strip():
            _maybe_first_run_setup()
            _maybe_unlock_vault_on_startup(saved_cfg, allow_prompt=True)
        else:
            _maybe_unlock_vault_on_startup(saved_cfg, allow_prompt=False)

    if args.headless:
        return _run_headless_mode(args)

    st = _build_initial_state(args)
    if st is None:
        return 1
    if args.status:
        session = ReplSession(state=st, incognito=is_incog)
        try:
            session.handle_line("/status")
        finally:
            session.shutdown()
        return 0

    if args.attach:
        ui = RichUI()
        ui.watch_detached(state=st, plan_path=PLAN_PATH)
        return 0

    if (args.prompt or "").strip():
        session = _build_main_session(st, saved_cfg, incognito=is_incog)
        if args.worktree:
            try:
                session.enable_worktree()
            except RuntimeError as exc:
                print(f"  [worktree] {exc}")
                return 1
        session.print_status_banner()
        try:
            prompt_text = str(args.prompt).strip()
            if args.exec_plan and not prompt_text.lower().startswith(("/plan ", "plan:")):
                prompt_text = f"/plan {prompt_text}"
            session.handle_line(prompt_text)
            if args.exec_plan:
                exec_cmd = "/exec --until-done"
                if (args.for_dur or "").strip():
                    exec_cmd += f" --for {args.for_dur.strip()}"
                elif (args.deadline or "").strip():
                    exec_cmd += f" --deadline {args.deadline.strip()}"
                session.handle_line(exec_cmd)
        finally:
            session.shutdown()
        return 0

    async_term = AsyncTerminal(
        keymap=str(saved_cfg.get("keymap", "standard")),
        persist_history=not is_incog,
    )
    if async_term.is_tty:
        session = _build_main_session(st, saved_cfg, async_term=async_term, incognito=is_incog)
        if args.worktree:
            try:
                session.enable_worktree()
            except RuntimeError as exc:
                print(f"  [worktree] {exc}")
                return 1
        async_term.cwd_fn = lambda: session.state.cwd
        async_term.header_line_fn = session.build_header_status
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
                _last_busy_dock_ts = 0.0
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

                    if session.worker.is_busy:
                        now_m = time.monotonic()
                        if (now_m - _last_busy_dock_ts) >= 1.0:
                            _last_busy_dock_ts = now_m
                            session._dock_cache_ts = 0.0
                            async_term.refresh_dock()
                    else:
                        _last_busy_dock_ts = 0.0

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

    save_history = setup_readline(cwd_fn=lambda: st.cwd, persist_history=not is_incog)
    session = _build_main_session(st, saved_cfg, incognito=is_incog)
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
                line = input(session.build_prompt())
            except EOFError:
                session._println("")
                break
            except KeyboardInterrupt:
                session._println("")
                break
            if line.strip().lower().startswith(("/plan ", "plan:", "/do ", "/go ")):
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
