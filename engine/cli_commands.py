"""Interactive slash-command handlers extracted from cli.py for clean modularity."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from core.policy import AUTONOMY_MODES, normalize_autonomy
from engine.adapters import change_directory
from engine.hardware import VALID_SPEC_MODES, detect_available_ram_bytes, detect_vram, normalize_spec_mode, recommend_parallel_slots
from engine.heartbeat import load_heartbeat_status, send_control_command
from engine.sandbox import is_bwrap_available
from engine.server import VALID_PREFER_DEVICES
from engine.cli_helpers import launch_headless_daemon
from engine.worktree import (
    WorktreeSession,
    apply_worktree_changes,
    create_worktree_sandbox,
    remove_worktree_sandbox,
    worktree_diff_summary,
)

if TYPE_CHECKING:
    from cli import ReplSession


def _cli_fn(name: str, fallback: Any) -> Any:
    """Resolve helpers through loaded `cli` module so test mock.patch('cli.<sym>') hooks apply cleanly."""
    cli_mod = sys.modules.get("cli")
    return getattr(cli_mod, name, fallback) if cli_mod is not None else fallback


def handle_cwd_cmd(session: ReplSession, arg: str) -> None:
    cleaned = arg.strip()
    if cleaned.startswith("@"):
        cleaned = cleaned[1:].strip()
    if not cleaned:
        session._println(f"  [cwd] {session.state.cwd}")
        return
    res = change_directory(cleaned, session.state)
    if res.startswith("error:"):
        session._println(f"  [cwd] {res}")
        return
    session.save_runtime_settings()
    session._println(f"  [cwd] {session.state.cwd}")


def handle_undo_cmd(session: ReplSession, arg: str) -> None:
    cleaned = (arg or "").strip()
    if cleaned.lower() in ("list", "ls", "history"):
        items = session.undo_store.list_batches(limit=8)
        if not items:
            session._println("  [undo] no saved file checkpoints yet")
            return
        for item in items:
            files_str = ", ".join(item["files"][:5]) + (" ..." if len(item["files"]) > 5 else "")
            session._println(f"  [undo #{item['index']}] {item['label']} ({files_str})")
        return

    count = 1
    if cleaned:
        if not cleaned.isdigit() or int(cleaned) < 1:
            session._println("  [undo] usage: /undo [list|<count>]")
            return
        count = int(cleaned)

    reverted, notes = session.undo_store.undo(count=count)
    if not reverted:
        session._println("  [undo] nothing to revert")
        return
    labels = ", ".join(str(b.get("label") or "edit") for b in reverted[:3])
    summary = ", ".join(notes[:8]) + (f" (+{len(notes) - 8} more)" if len(notes) > 8 else "")
    session._println(f"  [undo] reverted {len(reverted)} checkpoint(s) ({labels}): {summary or 'no files changed'}")


def enable_worktree(session: ReplSession) -> WorktreeSession:
    """Create and switch cwd into an isolated detached git worktree."""
    if session.worktree_session is not None and session.worktree_session.active:
        return session.worktree_session
    wt = create_worktree_sandbox(session.state.cwd)
    session.worktree_session = wt
    session.state.cwd = str(wt.effective_cwd)
    session._println(f"  [worktree] isolated at {wt.effective_cwd} (from {wt.orig_cwd})")
    return wt


def handle_worktree_cmd(session: ReplSession, arg: str) -> None:
    cleaned = (arg or "").strip().lower()
    if cleaned in ("", "start", "on", "create"):
        try:
            wt = enable_worktree(session)
            if cleaned == "":
                session._println(f"  [worktree] active={wt.active} root={wt.worktree_root}")
        except RuntimeError as exc:
            session._println(f"  [worktree] {exc}")
        return
    wt = session.worktree_session
    if wt is None or not wt.active:
        session._println("  [worktree] none active (use '/worktree start' inside a git repo)")
        return
    if cleaned in ("status", "diff"):
        session._println(worktree_diff_summary(wt))
        return
    if cleaned == "apply":
        res = apply_worktree_changes(wt)
        session._println(f"  [worktree] {res}")
        if not res.startswith("error:"):
            orig = str(wt.orig_cwd)
            remove_worktree_sandbox(wt)
            session.worktree_session = None
            session.state.cwd = orig
            session._println(f"  [cwd] restored to {session.state.cwd}")
        return
    if cleaned in ("drop", "stop", "discard", "off"):
        orig = str(wt.orig_cwd)
        remove_worktree_sandbox(wt)
        session.worktree_session = None
        session.state.cwd = orig
        session._println(f"  [worktree] dropped; cwd restored to {session.state.cwd}")
        return
    session._println("  [worktree] usage: /worktree [start|status|diff|apply|drop]")


def handle_autonomy_cmd(session: ReplSession, arg: str) -> None:
    cleaned = arg.strip().lower()
    if not cleaned:
        session._println(f"  [autonomy] current={session.state.autonomy} (options: {', '.join(AUTONOMY_MODES)})")
        return
    if cleaned not in AUTONOMY_MODES:
        session._println(f"  [autonomy] invalid '{arg}' -> use: {', '.join(AUTONOMY_MODES)}")
        return
    session.state.autonomy = normalize_autonomy(cleaned)
    session.save_runtime_settings()
    session._println(f"  [autonomy] set to {session.state.autonomy}")


def handle_sandbox_cmd(session: ReplSession, arg: str) -> None:
    cleaned = (arg or "").strip().lower()
    if not cleaned or cleaned == "status":
        session._println(f"  [sandbox] mode={session.state.sandbox} (bwrap_installed={is_bwrap_available()})")
        return
    if cleaned in ("on", "bwrap"):
        if not is_bwrap_available():
            session._println("  [sandbox] error: 'bwrap' (bubblewrap) is not installed on PATH")
            return
        session.state.sandbox = "bwrap"
        session._println("  [sandbox] set to bwrap (read-only root, writable cwd)")
        return
    if cleaned in ("off", "none"):
        session.state.sandbox = "off"
        session._println("  [sandbox] disabled")
        return
    session._println("  [sandbox] usage: /sandbox [bwrap|off|status]")


def _has_managed_llm_cmd(session: ReplSession) -> bool:
    from core.config import get_env_first

    mgr = getattr(session, "server_manager", None)
    if mgr is not None and any(getattr(mgr, "tier_cmds", {}).values()):
        return True
    return bool(
        get_env_first(
            "GIN_LLM_CMD",
            "GIN_LLAMA_CMD",
            "GIN_LLM_CMD_XS",
            "GIN_LLAMA_CMD_XS",
            "GIN_LLM_CMD_CAVEMAN",
            "GIN_LLAMA_CMD_CAVEMAN",
            "GIN_LLM_CMD_XL",
            "GIN_LLAMA_CMD_XL",
        )
    )


def handle_prefer_cmd(session: ReplSession, arg: str) -> None:
    cleaned = (arg or "").strip().lower()
    if not cleaned or cleaned == "status":
        vram = detect_vram()
        vram_txt = ""
        if vram is not None:
            gib = 1024 ** 3
            vram_txt = f" | free={vram.free_bytes / gib:.1f}G VRAM + {vram.gtt_free_bytes / gib:.1f}G GTT"
        note_txt = f" | last={session.server_manager.last_moe_note}" if session.server_manager.last_moe_note else ""
        session._println(
            f"  [prefer] current={session.state.prefer_device} (options: default, balanced, gpu, cpu, cpu-only)"
            f"{vram_txt}{note_txt}"
        )
        return
    if cleaned == "auto":
        cleaned = "balanced"
    elif cleaned in ("cpu_only", "cpuonly"):
        cleaned = "cpu-only"
    if cleaned not in VALID_PREFER_DEVICES:
        session._println("  [prefer] usage: /prefer [default|balanced|gpu|cpu|cpu-only|status]")
        return
    session.state.prefer_device = cleaned
    session.save_runtime_settings()
    ext_note = ""
    if cleaned != "default" and not _has_managed_llm_cmd(session):
        ext_note = " — note: external server active; only applies when GIN_LLM_CMD is set"
    session._println(f"  [prefer] set to {cleaned} (applied on next tier load/switch{ext_note})")


def handle_spec_cmd(session: ReplSession, arg: str) -> None:
    cleaned = (arg or "").strip().lower()
    if not cleaned or cleaned == "status":
        note = f" | last={session.server_manager.last_spec_note}" if session.server_manager.last_spec_note else ""
        session._println(
            f"  [spec] current={session.state.spec_mode} "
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
        session._println("  [spec] usage: /spec [default|ngram|ngram-strict|ngram-cache|ngram-simple|off|status]")
        return
    session.state.spec_mode = norm
    session.save_runtime_settings()
    ext_note = ""
    if norm != "default" and not _has_managed_llm_cmd(session):
        ext_note = " — note: external server active; only applies when GIN_LLM_CMD is set"
    session._println(f"  [spec] set to {norm} (applied on next tier load/switch{ext_note})")


def handle_reasoning_cmd(session: ReplSession, arg: str) -> None:
    from engine.router import VALID_REASONING_EFFORTS, normalize_reasoning_effort

    cleaned = (arg or "").strip().lower()
    if not cleaned or cleaned == "status":
        cur = getattr(session.state, "reasoning_effort", "auto")
        session._println(
            f"  [reasoning] current={cur} (options: {', '.join(VALID_REASONING_EFFORTS)}; "
            "auto uses low on chat/xs/wrap_up and high on caveman/xl//do)"
        )
        return
    if cleaned.replace("_", "-") not in (*VALID_REASONING_EFFORTS, "default", "xhigh", "maximum", "medium", "med", "none", "disabled", "0", "false"):
        session._println("  [reasoning] usage: /reasoning [auto|low|high|max|off|status]")
        return
    norm = normalize_reasoning_effort(cleaned)
    session.state.reasoning_effort = norm
    session.save_runtime_settings()
    if getattr(session, "async_term", None) is not None:
        session._dock_cache_ts = 0.0
        session.async_term.refresh_dock()
    session._println(f"  [reasoning] set to {norm} (auto: low=chat/xs/wrap_up, high=caveman/xl//do)")


def handle_auto_test_cmd(session: ReplSession, arg: str) -> None:
    cleaned = (arg or "").strip().lower()
    if cleaned in ("on", "1", "true", "yes"):
        enabled = True
    elif cleaned in ("off", "0", "false", "no"):
        enabled = False
    elif cleaned == "status":
        cur = bool(getattr(session.executor, "auto_test_affected", session.state.auto_test))
        session._println(f"  [auto-test] {'enabled' if cur else 'disabled'}")
        return
    elif not cleaned:
        enabled = not bool(getattr(session.executor, "auto_test_affected", session.state.auto_test))
    else:
        session._println("  [auto-test] usage: /auto-test [on|off|status]")
        return
    session.state.auto_test = enabled
    if hasattr(session.executor, "auto_test_affected"):
        session.executor.auto_test_affected = enabled
    session.save_runtime_settings()
    session._println(f"  [auto-test] {'enabled' if enabled else 'disabled'}")


def _parse_route_ttl(arg: str, session: ReplSession) -> int:
    if not arg.strip():
        return 0
    try:
        return max(0, int(arg.strip().split()[0]))
    except ValueError:
        session._println(f"  [model] invalid TTL '{arg}', using 0")
        return 0


def _refresh_session_tier_models(session: ReplSession) -> None:
    """Reload `.env` overrides into router and server_manager after linking or setup."""
    from core.state import BASE_DIR
    from engine.chat_client import load_dotenv

    env_p = BASE_DIR / ".env"
    if env_p.is_file():
        load_dotenv([env_p], override=True)
    rtr = getattr(session, "router", None)
    if rtr is not None and hasattr(rtr, "refresh_tier_models"):
        rtr.refresh_tier_models()
    srv = getattr(session, "server_manager", None)
    if srv is not None and hasattr(srv, "refresh_tier_models"):
        srv.refresh_tier_models()


def _probe_ollama_models(base_url: str = "http://127.0.0.1:11434", timeout: float = 0.6) -> list[str]:
    """Return local Ollama model names if an Ollama server is reachable, else []."""
    import json
    import urllib.error
    import urllib.request

    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", headers={"User-Agent": "gintools/2.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        models = data.get("models") or []
        return [str(m.get("name") or "") for m in models if isinstance(m, dict) and m.get("name")]
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError, ValueError):
        return []


def handle_route_cmd(session: ReplSession, op: str, arg: str) -> None:
    from engine.router import get_tier_models, resolve_tier_name

    tier_labels = {"xs": "fast (xs)", "caveman": "caveman", "xl": "best (xl)"}
    raw_op = op.lower().strip()
    rest = arg.strip()

    if raw_op == "/model":
        from pathlib import Path

        parts = rest.split()
        if parts and parts[0].lower() in ("setup", "auto-setup", "download"):
            from scripts.model_setup import run_auto_model_setup

            need_arg = parts[1].lower() if len(parts) >= 2 else getattr(session, "remote_lane", "coding")
            if need_arg not in ("coding", "uncensored", "general"):
                need_arg = "uncensored" if "uncensor" in need_arg else "coding"
            session._println(f"  [model] auto-setting up best local GGUF for hardware (need={need_arg})...")
            ok_m, msg_m = run_auto_model_setup(need=need_arg, log_fn=session._println)
            if ok_m:
                _refresh_session_tier_models(session)
            session._println(f"  [model] {'OK' if ok_m else 'FAILED'}: {msg_m}")
            return
        if parts and parts[0].lower() in ("scan", "discover", "local"):
            from engine.hardware import scan_local_llm_ggufs

            local_ggufs = scan_local_llm_ggufs()
            if local_ggufs:
                session._println(f"  [model] discovered {len(local_ggufs)} local GGUF model(s):")
                for idx, item in enumerate(local_ggufs, start=1):
                    shard_txt = f" ({item.shards} shards)" if item.shards > 1 else ""
                    session._println(
                        f"    [{idx}] {item.alias:<28} {item.total_gib:5.1f} GiB [{item.source_kind}]{shard_txt} -> {item.path}"
                    )
                session._println("  [model] link any model: `/model link <#|name> [all|fast|caveman|best]`")
            else:
                session._println("  [model] no local GGUFs found under ~/.cache/huggingface/hub, ~/models, or ~/Downloads")
            ollama_tags = _probe_ollama_models()
            if ollama_tags:
                session._println(f"  [model] Ollama (:11434): {', '.join(ollama_tags)}")
            return
        if parts and parts[0].lower() in ("link", "use"):
            from engine.hardware import find_local_gguf
            from scripts.model_setup import link_local_model_to_env

            if len(parts) < 2:
                session._println("  [model] usage: /model link <index|name|path> [all|fast|caveman|best]")
                return
            tier_kw = parts[-1].lower() if len(parts) >= 3 else "all"
            if len(parts) >= 3 and tier_kw in ("all", "fast", "xs", "q3", "caveman", "mid", "q8", "best", "xl", "q4"):
                query = " ".join(parts[1:-1])
            else:
                tier_kw = "all"
                query = " ".join(parts[1:])
            matched = find_local_gguf(query)
            if matched is None:
                session._println(f"  [model] no local GGUF matched {query!r} (run `/model scan` to list)")
                return
            if tier_kw == "all":
                target_tiers: tuple[str, ...] = ("xs", "caveman", "xl")
            else:
                norm_t = resolve_tier_name(tier_kw, tier_models={})
                if norm_t not in ("xs", "caveman", "xl"):
                    session._println(f"  [model] unknown target tier {tier_kw!r}; use all|fast|caveman|best")
                    return
                target_tiers = (norm_t,)
            ctx_lim = int(getattr(getattr(session, "router", None), "ctx_limit", 32768) or 32768)
            link_local_model_to_env(matched.path, tiers=target_tiers, ctx_size=ctx_lim)
            _refresh_session_tier_models(session)
            srv = getattr(session, "server_manager", None)
            if srv is not None and getattr(srv, "_proc", None) is not None:
                srv.stop(session.state)
            tier_txt = "all tiers" if len(target_tiers) == 3 else target_tiers[0]
            session._println(
                f"  [model] linked {matched.path.name} ({matched.total_gib:.1f} GiB, alias={matched.alias}) -> {tier_txt}"
            )
            return
        if parts and parts[0].lower() in ("suggest", "recommend", "fit"):
            from engine.hardware import recommend_models_for_hardware

            need_arg = parts[1].lower() if len(parts) >= 2 else getattr(session, "remote_lane", "coding")
            for ln in recommend_models_for_hardware(need=need_arg):
                session._println(f"  {ln}")
            return
        if not parts or parts[0].lower() in ("status", "show", "list"):
            from engine.hardware import scan_local_llm_ggufs

            cur = resolve_tier_name(session.route_mode) or session.route_mode
            active_tier = resolve_tier_name(session.state.active_server_model) or "-"
            models = get_tier_models()
            srv = getattr(session, "server_manager", None)
            srv_mode = "managed" if _has_managed_llm_cmd(session) else f"external ({getattr(srv, 'base_url', 'http://127.0.0.1:8080')})"
            live_id = str(getattr(session.state, "active_server_model", "") or "")
            live_bit = f" | live={live_id}" if live_id else ""
            session._println(f"  [model] route={cur} | active_tier={active_tier}{live_bit} | backend={srv_mode}")
            for alias, tier_key in (("fast", "xs"), ("caveman", "caveman"), ("best", "xl")):
                m_path = models.get(tier_key, "")
                status = "ready" if (m_path and Path(m_path).is_file()) else "not installed"
                session._println(f"    /{alias:<7} ({tier_key:<7}) [{status:<13}] -> {m_path or '(unconfigured)'}")
            local_ggufs = scan_local_llm_ggufs()
            if local_ggufs:
                session._println(f"  [model] local GGUFs ({len(local_ggufs)}): run `/model scan` to inspect or `/model link <#|name> [all|fast|caveman|best]`")
            return
        sel = parts[0].lower()
        rest = " ".join(parts[1:])
        raw_op = "/auto" if sel == "auto" else f"/{sel}"

    if raw_op == "/auto":
        session.route_mode = "auto"
        session.prev_route_mode = "auto"
        session.state.auto_floor = "xs"
        session.state.manual_ttl = 0
        session.state.latched_caveman = False
        session.save_runtime_settings()
        session._println("  [model] auto routing enabled")
        return

    tier_map = {
        "/fast": "xs",
        "/xs": "xs",
        "/q3": "xs",
        "/caveman": "caveman",
        "/mid": "caveman",
        "/best": "xl",
        "/deep": "xl",
        "/xl": "xl",
        "/q4": "xl",
    }
    new_mode = tier_map.get(raw_op) or resolve_tier_name(raw_op.lstrip("/"), tier_models={})
    if not new_mode:
        from engine.remote import list_known_remote_models

        cand_slug = raw_op.lstrip("/")
        if "/" in cand_slug or cand_slug in list_known_remote_models():
            session.remote_model = cand_slug
            if getattr(session, "online_mode", "offline") == "offline":
                session.online_mode = "hybrid"
            session.save_runtime_settings()
            if hasattr(session, "_refresh_remote_balance_async"):
                session._refresh_remote_balance_async(force=True)
            session._println(f"  [model] remote_model={cand_slug} (online_mode={session.online_mode})")
            return
        session._println(f"  [model] unknown tier '{op}'; use /model [auto|fast|caveman|best|<remote_slug>] [ttl]")
        return

    ttl = _parse_route_ttl(rest, session)
    if ttl > 0 and session.route_mode != new_mode:
        session.prev_route_mode = session.route_mode
    session.route_mode = new_mode
    session.state.manual_ttl = ttl
    session.state.tool_fail_streak = 0
    session.state.clean_tool_streak = 0
    session.save_runtime_settings()
    session._println(f"  [model] locked to {tier_labels.get(new_mode, new_mode)} (ttl={ttl})")


def handle_heartbeat_cmd(session: ReplSession, arg: str) -> None:
    parts = arg.strip().lower().split()
    sub = parts[0] if parts else "status"
    daemon_st = load_heartbeat_status(session.heartbeat_path)
    daemon_running = bool(daemon_st.get("running") and daemon_st.get("headless"))

    if sub == "start":
        interval = None
        if len(parts) > 1:
            try:
                interval = float(parts[1])
                session.heartbeat.set_fixed_interval(interval)
            except ValueError:
                pass
        if session.async_term is not None:
            launch_fn = _cli_fn("launch_headless_daemon", launch_headless_daemon)
            started, _pid, msg = launch_fn(
                autonomy=session.state.autonomy,
                cwd=session.state.cwd,
                interval_s=interval if interval is not None else session.heartbeat.config.fixed_interval_s,
                heartbeat_path=session.heartbeat_path,
            )
            if started:
                session._owns_heartbeat_daemon = True
            marker = "[✓]" if started else "[·]"
            session._println(f"  {marker} heartbeat (isolated): {msg}")
            return
        session.heartbeat.start_in_thread()
        session._println("  [♥] dynamic heartbeat started in background thread")
        return

    if sub == "stop":
        if daemon_running:
            _cli_fn("send_control_command", send_control_command)("stop", control_path=session.control_path)
            session._owns_heartbeat_daemon = False
            session._println(f"  [♥] sent stop signal to heartbeat daemon pid={daemon_st.get('pid')}")
        if session.heartbeat.is_running or not daemon_running:
            session.heartbeat.stop()
            if not daemon_running:
                session._println("  [♥] dynamic heartbeat stopped")
        return

    if sub == "pause":
        if daemon_running:
            _cli_fn("send_control_command", send_control_command)("pause", control_path=session.control_path)
            session._println("  [♥] heartbeat daemon pause requested")
        else:
            session.heartbeat.pause()
            session._println("  [♥] heartbeat paused")
        return

    if sub == "resume":
        if daemon_running:
            _cli_fn("send_control_command", send_control_command)("resume", control_path=session.control_path)
            session._println("  [♥] heartbeat daemon resume requested")
        else:
            session.heartbeat.resume()
            session._println("  [♥] heartbeat resumed")
        return

    if sub == "wake":
        if daemon_running:
            _cli_fn("send_control_command", send_control_command)("wake", control_path=session.control_path)
            session._println("  [♥] heartbeat daemon wake requested")
        elif session.heartbeat.is_running:
            session.heartbeat.wake()
            session._println("  [♥] heartbeat woken")
        elif session.async_term is not None:
            session.worker.submit("hb-tick", lambda _ev: session.heartbeat.tick())
            session._println("  [♥] queued single heartbeat tick")
        else:
            snap = session.heartbeat.tick()
            session._println(f"  [♥] single tick -> mode={snap.mode} | plan={snap.completed_steps}/{snap.total_steps}")
        return

    if sub == "auto":
        session.heartbeat.set_fixed_interval(None)
        session._println("  [♥] dynamic adaptive interval restored")
        return

    if sub == "status":
        st = load_heartbeat_status(session.heartbeat_path)
        session._println(
            f"  [♥] running={st.get('running', False)} mode={st.get('mode', 'stopped')} "
            f"interval={st.get('interval_s', '-')}s ticks={st.get('ticks', 0)} "
            f"pid={st.get('pid', '-')} reason={st.get('reason', '-')}"
        )
        return

    try:
        sec = float(sub)
        session.heartbeat.set_fixed_interval(sec)
        session._println(f"  [♥] heartbeat interval set to {sec}s")
    except ValueError:
        session._println("  [♥] usage: /heartbeat [start|stop|pause|resume|wake|auto|status|<seconds>]")


def handle_bg_cmd(session: ReplSession, arg: str) -> None:
    parts = arg.strip().lower().split()
    sub = parts[0] if parts else "status"

    if sub == "start":
        interval = None
        if len(parts) > 1:
            try:
                interval = float(parts[1])
            except ValueError:
                pass
        started, _pid, msg = _cli_fn("launch_headless_daemon", launch_headless_daemon)(
            autonomy=session.state.autonomy,
            cwd=session.state.cwd,
            interval_s=interval,
            heartbeat_path=session.heartbeat_path,
        )
        marker = "[✓]" if started else "[·]"
        session._println(f"  {marker} bg: {msg}")
        return

    if sub == "stop":
        st = _cli_fn("load_heartbeat_status", load_heartbeat_status)(session.heartbeat_path)
        if not st.get("running"):
            session._println("  [·] bg: no running heartbeat daemon")
            return
        _cli_fn("send_control_command", send_control_command)("stop", control_path=session.control_path)
        session._println(f"  [✓] bg: sent stop signal to pid={st.get('pid')}")
        return

    if sub == "attach":
        session.ui.watch_detached(
            state=session.state,
            plan_path=session.plan_path,
            heartbeat_path=session.heartbeat_path,
            events_path=session.events_path,
        )
        return

    if sub in ("pause", "resume", "wake", "auto"):
        handle_heartbeat_cmd(session, arg)
        return

    try:
        float(sub)
        handle_heartbeat_cmd(session, arg)
        return
    except ValueError:
        pass

    if sub != "status":
        session._println("  [·] usage: /bg [start|stop|pause|resume|wake|auto|attach|status|<sec>]")
        return

    st = load_heartbeat_status(session.heartbeat_path)
    session._println(
        f"  [·] bg: running={st.get('running', False)} headless={st.get('headless', False)} "
        f"pid={st.get('pid', '-')} mode={st.get('mode', 'stopped')} "
        f"plan={st.get('completed_steps', 0)}/{st.get('total_steps', 0)}"
    )


def handle_doctor_cmd(session: ReplSession) -> None:
    from scripts.doctor import collect_doctor_checks, format_doctor_report

    ok, items = collect_doctor_checks(cfg=session.config, check_server=True)
    session._println(format_doctor_report(ok, items))


def handle_help_cmd(session: ReplSession, arg: str = "") -> None:
    """Handle `/help`, `/help <command>`, `/help --search <term>`, or keyword fallback."""
    from engine.cmd_registry import get_cmd_detail, resolve_cmd_spec, search_cmd_specs
    from ui.tui import (
        build_cmd_help_panel,
        build_help_panel,
        build_help_search_panel,
        format_cmd_help,
        format_help_search,
        format_plain_help,
    )

    cleaned = (arg or "").strip()
    interactive = bool(getattr(session, "async_term", None) is not None or session.ui.is_interactive)
    w = getattr(getattr(session.ui, "console", None), "width", None)
    if not cleaned or cleaned.lower() == "overview":
        if interactive:
            session._print_renderable(build_help_panel(max_width=w))
        else:
            session._println(format_plain_help())
        return

    toks = cleaned.split(maxsplit=1)
    if toks[0].lower() in ("--search", "-s", "search"):
        term = toks[1].strip() if len(toks) > 1 else ""
        if not term:
            session._println("  [help] usage: /help --search <term>")
            return
        specs = search_cmd_specs(term)
        if interactive and specs:
            session._print_renderable(build_help_search_panel(term, specs, max_width=w))
        else:
            session._println(format_help_search(term, specs))
        return

    spec = resolve_cmd_spec(toks[0])
    if spec is not None and len(toks) == 1:
        detail = get_cmd_detail(spec, session=session)
        if interactive:
            session._print_renderable(build_cmd_help_panel(detail, max_width=w))
        else:
            session._println(format_cmd_help(detail))
        return

    matches = search_cmd_specs(cleaned)
    if matches:
        if interactive:
            session._print_renderable(build_help_search_panel(cleaned, matches, max_width=w))
        else:
            session._println(format_help_search(cleaned, matches))
    else:
        session._println(f"  [help] no command or topic matching '{cleaned}' — try /help --search <term>")


def handle_tutor_cmd(session: ReplSession, arg: str = "") -> None:
    """Run `/tutor [1-8|topic|map|drill|next|interactive|reset]` zero-LLM Interactive Dojo."""
    import sys
    from engine.tutor import (
        build_skill_map_panel,
        build_tutor_panel,
        evaluate_drill,
        load_tutor_progress,
        next_unmastered_lesson,
        resolve_tutor_lesson,
        run_tutor,
        save_tutor_progress,
        tutor_quick_actions,
    )
    from engine.ux_actions import QuickAction, emit_session_actions

    raw = (arg or "").strip()
    low = raw.lower()
    incog = bool(getattr(session, "incognito", False))
    in_stream = getattr(getattr(session, "async_term", None), "in_stream", None) or sys.stdin
    out_stream = getattr(getattr(session, "async_term", None), "out_stream", None) or session.out
    try:
        is_tty = bool(in_stream is not None and in_stream.isatty() and out_stream is not None and out_stream.isatty())
    except Exception:
        is_tty = False
    rich_ok = bool(session.async_term is not None or getattr(session.ui, "is_interactive", False))

    # Explicit interactive TTY mode (`/tutor interactive` or `/tutor loop`)
    if low in ("interactive", "loop", "dojo") or low.startswith(("interactive ", "loop ")):
        sub_topic = raw.split(None, 1)[1].strip() if " " in raw else ""
        if session.async_term is not None and getattr(session.async_term, "_active", False) and is_tty:
            session.async_term.restore()
            try:
                run_tutor(sub_topic, out=session.out, is_tty=True, session=session)
            finally:
                session.async_term.enter()
                session.async_term.redraw_prompt()
            return
        run_tutor(sub_topic, out=session.out, is_tty=is_tty, session=session)
        return

    # Rich in-REPL Dojo mode (no screen hijack, live Rich panels + /1..4 chips!)
    if rich_ok:
        prog = load_tutor_progress(incognito=incog)
        if low in ("map", "list", "ls", "progress", "tracks"):
            session._print_renderable(build_skill_map_panel(prog, session=session))
            nxt_l = next_unmastered_lesson(prog)
            emit_session_actions(
                session,
                [
                    QuickAction(f"lesson {nxt_l.num}", f"/tutor {nxt_l.num}"),
                    QuickAction("dojo loop", "/tutor interactive"),
                    QuickAction("reset progress", "/tutor reset"),
                    QuickAction("palette", "/palette"),
                ],
            )
            return
        if low == "reset":
            save_tutor_progress({"completed_drills": [], "visited": [], "last_lesson": 1}, incognito=incog)
            session._println("  [tutor] mastery progress reset (0/8 drills mastered)")
            emit_session_actions(session, [QuickAction("lesson 1", "/tutor 1"), QuickAction("skill map", "/tutor map")])
            return
        if low == "drill" or low.startswith("drill "):
            rest = raw[5:].strip()
            parts = rest.split(None, 1)
            target_tok = parts[0] if parts else str(prog.get("last_lesson") or 1)
            attempt = parts[1].strip() if len(parts) > 1 else ""
            lesson, err = resolve_tutor_lesson(target_tok)
            if lesson is None:
                session._println(f"  [tutor] {err}")
                return
            if not attempt:
                session._println(f"  [drill {lesson.num}/8] {lesson.drill.prompt}")
                session._println(f"    hint: {lesson.drill.hint}")
                session._println(f"    ex:   /tutor drill {lesson.num} {lesson.drill.example}")
                emit_session_actions(session, tutor_quick_actions(lesson))
                return
            ok, fb = evaluate_drill(lesson, attempt)
            if ok:
                done_set = set(prog.get("completed_drills") or [])
                done_set.add(lesson.num)
                prog["completed_drills"] = sorted(done_set)
                prog["last_lesson"] = lesson.num
                save_tutor_progress(prog, incognito=incog)
                session._println(f"  [✓ drill {lesson.num}/8 mastered] {fb}")
            else:
                session._println(f"  [✗ drill {lesson.num}/8] {fb}")
            emit_session_actions(session, tutor_quick_actions(lesson))
            return

        if not raw or low == "next":
            lesson = next_unmastered_lesson(prog)
            err = ""
        else:
            lesson, err = resolve_tutor_lesson(raw)
        if lesson is None:
            session._println(f"  [tutor] {err}")
            return
        vis = set(prog.get("visited") or [])
        vis.add(lesson.num)
        prog["visited"] = sorted(vis)
        prog["last_lesson"] = lesson.num
        save_tutor_progress(prog, incognito=incog)
        session._print_renderable(build_tutor_panel(lesson, progress=prog, session=session, interactive=False))
        emit_session_actions(session, tutor_quick_actions(lesson))
        return

    # Plain non-TTY path (pipes, scripts, headless tests)
    run_tutor(raw, out=session.out, is_tty=False, session=session)
    if low not in ("map", "list", "ls", "progress", "tracks", "reset") and not low.startswith("drill"):
        lesson, _err = resolve_tutor_lesson(raw) if raw and low != "next" else (next_unmastered_lesson(load_tutor_progress(incognito=incog)), "")
        if lesson is not None:
            emit_session_actions(session, tutor_quick_actions(lesson))


def handle_consolidate_cmd(session: ReplSession, arg: str = "") -> None:
    import shlex
    from engine.consolidate import ConsolidationError, DEFAULT_CONSOLIDATION_LIMIT, run_consolidation

    if getattr(session, "incognito", False) or getattr(session.state, "incognito", False):
        session._println("  [consolidate] disabled in incognito mode (amnesic: no reads/writes to memory.db or lessons.md)")
        return

    try:
        toks = shlex.split(arg or "")
    except ValueError as exc:
        session._println(f"  [consolidate] parse error: {exc}")
        return
    dry_run = False
    repo_arg = ""
    limit = DEFAULT_CONSOLIDATION_LIMIT
    i = 0
    while i < len(toks):
        tok = toks[i]
        low = tok.lower()
        if low in ("--dry-run", "dry-run", "--preview", "preview"):
            dry_run = True
        elif low == "--repo" and i + 1 < len(toks):
            repo_arg = toks[i + 1]
            i += 1
        elif low.startswith("--repo="):
            repo_arg = tok.split("=", 1)[1]
        elif low == "--limit" and i + 1 < len(toks):
            try:
                limit = max(1, int(toks[i + 1]))
            except ValueError:
                session._println("  [consolidate] invalid --limit value")
                return
            i += 1
        elif low.startswith("--limit="):
            try:
                limit = max(1, int(tok.split("=", 1)[1]))
            except ValueError:
                session._println("  [consolidate] invalid --limit value")
                return
        else:
            session._println("  [consolidate] usage: /consolidate [--dry-run] [--repo <path>] [--limit <N>]")
            return
        i += 1

    target_repo = repo_arg or getattr(session.state, "cwd", "") or ""
    srv_url = getattr(getattr(session, "server_manager", None), "base_url", None)
    try:
        report = run_consolidation(
            repo_path=target_repo,
            repo_filter=repo_arg,
            base_url=srv_url,
            limit=limit,
            dry_run=dry_run,
        )
    except ConsolidationError as exc:
        session._println(f"  [consolidate] ERROR: {exc}")
        return
    for ln in report.format_summary().splitlines():
        session._println(f"  {ln}" if not ln.startswith("  ") else ln)


def handle_setup_cmd(session: ReplSession, arg: str = "") -> None:
    import os
    from pathlib import Path
    from core.config import load_runtime_config
    from core.state import BASE_DIR
    from engine.chat_client import load_dotenv
    from scripts.init_env import run_auto_setup

    refresh = "refresh" in (arg or "").lower() or "--refresh" in (arg or "").lower()
    env_path = BASE_DIR / ".env"
    example_path = BASE_DIR / ".env.example"
    applied, notes = run_auto_setup(env_path, example_path, refresh=refresh)
    for note in notes:
        session._println(f"  [setup] {note}")
    if applied:
        for k, v in applied.items():
            os.environ[k] = v
        load_dotenv([env_path], override=True)
        session.config = load_runtime_config()
        session._println(f"  [✓] saved {len(applied)} setting(s) to {env_path}")
    else:
        session._println(f"  [·] no missing settings to fill in {Path(env_path)}")


from engine.cmd_git_session import (
    handle_commit_cmd,
    handle_compact_cmd,
    handle_context_cmd,
    handle_diff_cmd,
    handle_history_cmd,
    handle_mcp_cmd,
    handle_pin_cmd,
    handle_resume_cmd,
    handle_var_cmd,
)
from engine.cmd_media import (
    emit_inline_preview,
    emit_inline_preview_for_tool_output,
    handle_asset_cmd,
    handle_open_cmd,
    handle_preview_cmd,
    handle_view_cmd,
    handle_voice_cmd,
)


def handle_settings_cmd(session: ReplSession, arg: str = "") -> None:
    from core.settings import (
        SETTINGS_GROUPS,
        default_settings,
        resolve_setting_key,
        sanitize_settings,
        save_settings,
        update_settings,
    )
    from ui.img_preview import detect_image_protocol
    from ui.tui import build_settings_panel

    raw = (arg or "").strip()
    parts = raw.split(None, 2)
    sub = parts[0].lower() if parts else "all"

    if sub == "save":
        saved = session.save_runtime_settings(force=True)
        session._println(f"  [✓] saved permanent settings -> {session.settings_path}")
        if saved and session.verbose:
            session._println(f"  [settings] {saved}")
        return

    if sub == "reset":
        defaults = default_settings()
        save_settings(session.settings_path, {})
        session.apply_settings_dict(defaults)
        session._println(f"  [reset] restored default permanent settings -> {session.settings_path}")
        return

    if sub == "auto":
        val = parts[1].lower() if len(parts) > 1 else ""
        if val in ("on", "1", "true", "yes"):
            session.settings_auto_save = True
        elif val in ("off", "0", "false", "no"):
            session.settings_auto_save = False
        elif not val:
            session.settings_auto_save = not session.settings_auto_save
        else:
            session._println("  [settings] usage: /settings auto [on|off]")
            return
        update_settings(session.settings_path, {"auto_save": session.settings_auto_save})
        session._println(f"  [settings] auto-save {'enabled' if session.settings_auto_save else 'disabled'}")
        return

    if sub == "set" and len(parts) >= 2:
        raw_key = parts[1].strip()
        raw_val = parts[2].strip() if len(parts) >= 3 else ""
    elif sub not in ("show", "all", *SETTINGS_GROUPS):
        raw_key = parts[0].strip()
        raw_val = " ".join(parts[1:]).strip() if len(parts) > 1 else ""
    else:
        raw_key = ""
        raw_val = ""

    if raw_key:
        canon = resolve_setting_key(raw_key)
        if canon is None:
            session._println(
                f"  [settings] unknown key '{raw_key}'; try /settings ui|model|exec|voice "
                f"({', '.join(sorted(default_settings()))})"
            )
            return
        cur = session.current_settings_dict()
        if isinstance(cur.get(canon), bool) and (not raw_val or raw_val.lower() == "toggle"):
            raw_val = "off" if cur[canon] else "on"
        elif canon == "keymap" and (not raw_val or raw_val.lower() == "toggle"):
            raw_val = "standard" if cur.get("keymap") == "vim" else "vim"
        elif not raw_val:
            session._println(f"  [settings] {canon}={cur.get(canon)}")
            return
        cur[canon] = raw_val
        clean = sanitize_settings(cur)
        session.apply_settings_dict(clean)
        update_settings(session.settings_path, {canon: clean[canon]})
        session._println(f"  [✓] {canon}={clean[canon]} (saved)")
        return

    grp = sub if sub in SETTINGS_GROUPS else "all"
    panel = build_settings_panel(
        session.current_settings_dict(),
        session.settings_path,
        effective_proto=detect_image_protocol(session.preview_mode),
        group=grp,
        max_width=getattr(session.ui.console, "width", None),
    )
    session._print_renderable(panel)


def handle_keymap_cmd(session: ReplSession, arg: str = "", *, toggle_vim: bool = False) -> None:
    from core.settings import normalize_keymap

    cleaned = (arg or "").strip().lower()
    if cleaned == "status":
        session._println(f"  [keymap] current={session.keymap} (options: standard, vim)")
        return
    if toggle_vim:
        if not cleaned or cleaned == "toggle":
            target = "standard" if session.keymap == "vim" else "vim"
        elif cleaned in ("on", "1", "true", "yes", "vim", "vi"):
            target = "vim"
        elif cleaned in ("off", "0", "false", "no", "standard"):
            target = "standard"
        else:
            session._println("  [vim] usage: /vim [on|off|status]")
            return
    else:
        if not cleaned:
            target = "standard" if session.keymap == "vim" else "vim"
        else:
            target = normalize_keymap(cleaned)

    session.keymap = target
    if session.async_term is not None:
        session.async_term.set_keymap(target)
    session.save_runtime_settings()
    if target == "vim":
        session._println(
            "  [keymap] Vim mode: Esc=[N] browse | :=[CMD] | /=find (? back, n/N next) | i=[I] type | v/V=[V] select -> Enter @quote | <leader>=Space/, | /keybind"
        )
    else:
        session._println("  [keymap] standard mode enabled (Ctrl+A/E/B/F/K/Y/W/U/L + Alt+B/F · /keybind)")


def handle_keybind_cmd(session: ReplSession, arg: str = "") -> None:
    """Inspect, customize, or reset keybindings (`normal`, `visual`, `insert`, `leader`)."""
    import shlex
    from engine.keybinds import KEYBIND_MODES, VALID_BUILTIN_ACTIONS, normalize_keybind_mode

    try:
        toks = shlex.split(arg or "")
    except ValueError as exc:
        session._println(f"  [keybind] parse error: {exc}")
        return

    kb = getattr(session, "keybinds", None)
    if kb is None:
        from engine.keybinds import KeymapBindings

        kb = KeymapBindings()
        session.keybinds = kb

    if not toks or toks[0].lower() in ("list", "ls", "show"):
        mode_flt = toks[1] if len(toks) >= 2 else ""
        try:
            rows = kb.display_rows(mode_flt)
        except ValueError as exc:
            session._println(f"  [keybind] {exc}")
            return
        session._println("  [keybind] Active bindings (* = customized):")
        for m, k, tgt, custom in rows:
            mark = "*" if custom else " "
            session._println(f"  {mark} [{m:<6}] {k:<10} -> {tgt}")
        session._println(
            "  Tip: /keybind set <mode> <key> <action|/cmd> | /keybind leader <key> | /keybind reset [mode [key]] | /keybind actions"
        )
        return

    sub = toks[0].lower()
    if sub == "actions":
        session._println("  [keybind] Built-in actions: " + ", ".join(sorted(VALID_BUILTIN_ACTIONS)))
        return

    if sub in ("set", "map", "bind"):
        rest = toks[1:]
        if len(rest) == 2:
            mode_arg, key_arg, tgt_arg = "normal", rest[0], rest[1]
        elif len(rest) >= 3:
            mode_arg, key_arg, tgt_arg = rest[0], rest[1], " ".join(rest[2:])
        else:
            session._println("  [keybind] usage: /keybind set [<mode>] <key> <action|/command>")
            return
        try:
            disp_k, clean_t = kb.set_binding(mode_arg, key_arg, tgt_arg)
            m_norm = normalize_keybind_mode(mode_arg)
        except ValueError as exc:
            session._println(f"  [keybind] {exc}")
            return
        if session.async_term is not None:
            session.async_term.set_keybinds(kb)
        session.save_runtime_settings()
        session._println(f"  [keybind] bound [{m_norm}] {disp_k} -> {clean_t}")
        return

    if sub == "leader" and len(toks) == 2:
        try:
            disp_k, _ = kb.set_binding("normal", toks[1], "leader_prefix")
        except ValueError as exc:
            session._println(f"  [keybind] {exc}")
            return
        if session.async_term is not None:
            session.async_term.set_keybinds(kb)
        session.save_runtime_settings()
        session._println(f"  [keybind] leader prefix bound to {disp_k}")
        return

    if sub in ("reset", "unmap", "unbind"):
        mode_arg = toks[1] if len(toks) >= 2 else None
        key_arg = toks[2] if len(toks) >= 3 else None
        if mode_arg is not None and mode_arg not in KEYBIND_MODES and key_arg is None and mode_arg not in ("normal", "visual", "insert", "leader", "n", "v", "i", "l"):
            # Allow shorthand `/keybind reset <key>` in normal mode
            key_arg = mode_arg
            mode_arg = "normal"
        try:
            removed = kb.reset_binding(mode_arg, key_arg)
        except ValueError as exc:
            session._println(f"  [keybind] {exc}")
            return
        if session.async_term is not None:
            session.async_term.set_keybinds(kb)
        session.save_runtime_settings()
        session._println(f"  [keybind] reset {removed} custom binding(s)")
        return

    session._println("  [keybind] usage: /keybind [list [mode]|actions|set [<mode>] <key> <action|/cmd>|leader <key>|reset [mode [key]]]")


def _get_swarm_status_cb(session: ReplSession):
    cb = getattr(session, "_on_swarm_status", None)
    if callable(cb):
        return cb

    def _fallback(active_n: int, total_n: int, mean_tps: float) -> None:
        session._swarm_active = int(active_n)
        session._swarm_total = int(total_n)
        session._swarm_mean_tps = float(mean_tps)
        session._dock_cache_ts = 0.0
        if getattr(session, "async_term", None) is not None:
            session.async_term.refresh_dock()

    return _fallback


def run_session_swarm_waves(
    session: ReplSession,
    *,
    max_par_override: int | None = None,
    only_if_multi_wave: bool = False,
) -> tuple[bool, Any]:
    """Run plan waves via local worktrees or hybrid/online remote soldiers.

    When `only_if_multi_wave=True`, triggers only when remote swarm workers are active,
    the workspace can be isolated, and at least one pending wave has >= 2 parallel steps.
    """
    from core.state import load_plan, save_plan
    from engine.hardware import recommend_parallel_slots
    from engine.plan_ops import sync_state_md
    from engine.remote import recommend_remote_swarm_workers, should_use_remote_swarm_workers
    from engine.swarm import can_isolate_swarm, plan_step_waves, run_swarm_waves

    plan = load_plan(session.plan_path)
    steps = plan.get("steps") or []
    if not steps or not any(s.get("status") in ("pending", "in_progress") for s in steps):
        if not only_if_multi_wave and steps:
            session._println("  [swarm] no pending steps in plan.json; create a new /plan or /swarm <goal>")
        return False, None

    eff_online = str(getattr(session, "online_mode", "offline") or "offline")
    eff_hyb_swarm = bool(getattr(session, "hybrid_swarm", True))
    remote_conc = should_use_remote_swarm_workers(eff_online, hybrid_swarm=eff_hyb_swarm)
    est_waves = plan_step_waves(steps, max_parallel=(8 if remote_conc else recommend_parallel_slots()))

    if only_if_multi_wave:
        if not remote_conc or not can_isolate_swarm(session.state.cwd):
            return False, None
        if not any(len(w) >= 2 for w in est_waves):
            return False, None
        session._println(
            f"  [swarm auto] hybrid/remote workers active ({len(est_waves)} wave(s)) "
            f"-> parallelizing independent steps (--seq to force sequential)"
        )

    eff_srv = (
        None
        if (getattr(session, "_custom_chat_fn", False) and not getattr(session, "_custom_server_manager", False))
        else session.server_manager
    )
    if remote_conc:
        pending_n = sum(1 for s in steps if s.get("status") != "done")
        max_w = max((len(w) for w in est_waves), default=max(1, pending_n))
        max_par, r_note = recommend_remote_swarm_workers(
            getattr(session, "_remote_balance_usd", None),
            pending_steps=pending_n,
            max_wave_width=max_w,
        )
        if not only_if_multi_wave:
            session._println(f"  [swarm] dynamic remote sizing: {r_note}")
    else:
        max_par = recommend_parallel_slots()
    if max_par_override is not None:
        max_par = min(8 if remote_conc else 6, max(1, int(max_par_override)))

    on_swarm_status = _get_swarm_status_cb(session)
    session._in_exec = True
    try:
        summary = run_swarm_waves(
            session.state,
            plan,
            chat_fn=session.chat_fn,
            tool_fn=session.tool_fn,
            router=session.router,
            server_manager=eff_srv,
            max_parallel=max_par,
            max_subturns=session.max_subturns,
            auto_test_affected=bool(getattr(session.state, "auto_test", False) or session.config.auto_test),
            enable_static_lint=bool(session.config.static_lint),
            enable_diff_critic=bool(session.config.diff_critic),
            remote_concurrent=remote_conc,
            online_mode_fn=lambda: session.online_mode,
            hybrid_swarm_fn=lambda: session.hybrid_swarm,
            on_status=on_swarm_status,
            on_log=session._println,
        )
        save_plan(plan, session.plan_path)
        sync_state_md(plan, session.state_path)
        tps_seg = f" | mean={summary.mean_agent_tps:.1f} t/s/agent" if summary.mean_agent_tps > 0.0 else ""
        session._println(
            f"  [swarm waves] completed={summary.completed_steps}/{summary.total_steps} | "
            f"waves={summary.waves_executed} | candidates={summary.candidates_run}{tps_seg}"
        )
        return True, summary
    finally:
        on_swarm_status(0, 0, 0.0)
        session._in_exec = False


def handle_swarm_cmd(session: ReplSession, arg: str = "") -> None:
    """Dispatch `/swarm [status|waves [N]|race [N]|hybrid [on|off]|model [slug|auto]|<goal>]` cleanly."""
    from core.state import load_plan, save_plan
    from engine.plan_ops import next_actionable_step, sync_state_md
    from engine.remote import resolve_remote_model_id, should_use_remote_swarm_workers
    from engine.swarm import is_git_workspace, plan_step_waves, race_best_of_n_step, run_swarm_waves

    raw = (arg or "").strip()
    parts = raw.split() if raw else []
    sub = parts[0].lower() if parts else ""

    if sub in ("help", "?"):
        session._println(
            "  [swarm] /swarm status | /swarm waves [N] | /swarm race [N] | /swarm hybrid [on|off] | /swarm model [slug|auto] | /swarm <goal>"
        )
        return

    if sub == "hybrid":
        opt = parts[1].lower() if len(parts) >= 2 else "status"
        if opt in ("on", "1", "true", "yes"):
            session.hybrid_swarm = True
            session.save_runtime_settings()
        elif opt in ("off", "0", "false", "no"):
            session.hybrid_swarm = False
            session.save_runtime_settings()
        elif opt != "status":
            session._println("  [swarm] usage: /swarm hybrid [on|off|status]")
            return
        eff_m = resolve_remote_model_id(
            "xs",
            lane=getattr(session, "remote_lane", "coding"),
            is_swarm=True,
            swarm_model_override=getattr(session, "remote_swarm_model", ""),
        )
        session._println(
            f"  [swarm] hybrid_swarm={'on' if getattr(session, 'hybrid_swarm', True) else 'off'} "
            f"(remote soldiers={eff_m} when online_mode=hybrid)"
        )
        return

    if sub == "model":
        if len(parts) < 2 or parts[1].lower() == "status":
            cur_sw = getattr(session, "remote_swarm_model", "")
            eff_m = resolve_remote_model_id(
                "xs",
                lane=getattr(session, "remote_lane", "coding"),
                is_swarm=True,
                swarm_model_override=cur_sw,
            )
            src = "override" if cur_sw else f"lane:{getattr(session, 'remote_lane', 'coding')}:xs"
            session._println(f"  [swarm] remote_swarm_model={eff_m} ({src})")
            return
        val = " ".join(parts[1:]).strip()
        if val.lower() in ("auto", "default", "clear", "reset", "off", "none"):
            session.remote_swarm_model = ""
            session.save_runtime_settings()
            eff_m = resolve_remote_model_id(
                "xs",
                lane=getattr(session, "remote_lane", "coding"),
                is_swarm=True,
            )
            session._println(f"  [swarm] remote_swarm_model reset to lane default ({eff_m})")
            return
        session.remote_swarm_model = val
        session.save_runtime_settings()
        session._println(f"  [swarm] remote_swarm_model={val} (used by remote/hybrid swarm soldiers)")
        return

    rec_slots = recommend_parallel_slots()
    eff_srv = (
        None
        if (getattr(session, "_custom_chat_fn", False) and not getattr(session, "_custom_server_manager", False))
        else session.server_manager
    )
    eff_online = str(getattr(session, "online_mode", "offline") or "offline")
    eff_hyb_swarm = bool(getattr(session, "hybrid_swarm", True))
    remote_conc = should_use_remote_swarm_workers(eff_online, hybrid_swarm=eff_hyb_swarm)

    if sub == "status":
        from engine.remote import recommend_remote_swarm_workers

        ram_gib = detect_available_ram_bytes() / (1024.0 ** 3)
        vram = detect_vram()
        vram_txt = f"{vram.free_bytes / (1024.0 ** 3):.1f}/{vram.total_bytes / (1024.0 ** 3):.1f} GiB" if vram else "none"
        srv_slots = getattr(session.server_manager, "parallel_slots", 1) if session.server_manager else 1
        plan = load_plan(session.plan_path)
        pending_n = sum(1 for s in (plan.get("steps") or []) if s.get("status") != "done")
        waves = plan_step_waves(plan.get("steps") or [], max_parallel=(8 if remote_conc else rec_slots))
        max_w = max((len(w) for w in waves), default=1)
        if remote_conc:
            rem_w, rem_note = recommend_remote_swarm_workers(
                getattr(session, "_remote_balance_usd", None),
                pending_steps=pending_n,
                max_wave_width=max_w,
            )
            eff_sw_m = resolve_remote_model_id(
                "xs",
                lane=getattr(session, "remote_lane", "coding"),
                is_swarm=True,
                swarm_model_override=getattr(session, "remote_swarm_model", ""),
            )
            mode_detail = (
                "mode=online"
                if eff_online == "online"
                else f"mode=hybrid (soldiers->{eff_sw_m} | judge=local)"
            )
            session._println(
                f"  [swarm] {mode_detail} | git={is_git_workspace(session.state.cwd)} | "
                f"remote_workers={rem_w} ({rem_note}) | pending_waves={len(waves)}"
            )
        else:
            session._println(
                f"  [swarm] git={is_git_workspace(session.state.cwd)} | free_ram={ram_gib:.1f} GiB | "
                f"vram={vram_txt} | slots={srv_slots} (recommended={rec_slots}) | pending_waves={len(waves)}"
            )
        for idx, w in enumerate(waves[:4], 1):
            ids = ", ".join(f"#{s.get('id')}" for s in w)
            session._println(f"    wave {idx}: {len(w)} step(s) [{ids}]")
        return

    on_swarm_status = _get_swarm_status_cb(session)

    plan = load_plan(session.plan_path)
    if sub == "race":
        n_cand = 3
        if len(parts) >= 2:
            if not parts[1].isdigit() or int(parts[1]) < 1:
                session._println("  [swarm] usage: /swarm race [N]")
                return
            n_cand = min(6, int(parts[1]))
        target = next_actionable_step(plan)
        if target is None:
            session._println("  [swarm] no pending step in plan.json to race; create a /plan first")
            return
        session._in_exec = True
        try:
            res, summary = race_best_of_n_step(
                session.state,
                plan,
                target,
                chat_fn=session.chat_fn,
                tool_fn=session.tool_fn,
                router=session.router,
                server_manager=eff_srv,
                n_candidates=n_cand,
                max_subturns=session.max_subturns,
                auto_test_affected=bool(getattr(session.state, "auto_test", False) or session.config.auto_test),
                enable_static_lint=bool(session.config.static_lint),
                enable_diff_critic=bool(session.config.diff_critic),
                remote_concurrent=remote_conc,
                on_status=on_swarm_status,
                on_log=session._println,
            )
            save_plan(plan, session.plan_path)
            sync_state_md(plan, session.state_path)
            note = "; ".join(summary.notes)
            tps_seg = f" | mean={summary.mean_agent_tps:.1f} t/s/agent" if summary.mean_agent_tps > 0.0 else ""
            session._println(f"  [swarm race] status={res.status} | candidates={summary.candidates_run}{tps_seg} | {note}")
        finally:
            on_swarm_status(0, 0, 0.0)
            session._in_exec = False
        return

    max_par_override: int | None = None
    if sub == "waves" or not raw:
        if sub == "waves" and len(parts) >= 2:
            if not parts[1].isdigit() or int(parts[1]) < 1:
                session._println("  [swarm] usage: /swarm waves [N]")
                return
            max_par_override = int(parts[1])
        if not (plan.get("steps") or []):
            session._println("  [swarm] plan.json has no steps; use /swarm <goal> or /plan <goal>")
            return
    else:
        session.create_plan(raw)

    run_session_swarm_waves(session, max_par_override=max_par_override)


def handle_online_cmd(session: ReplSession, arg: str = "") -> None:
    """Configure or inspect opt-in remote/hybrid routing, VPN guard, and live NanoGPT catalog."""
    from engine.remote import (
        VALID_ONLINE_MODES,
        VALID_REMOTE_LANES,
        VALID_REMOTE_MEMORY,
        VALID_REQUIRE_VPN,
        fetch_nanogpt_balance,
        fetch_remote_models,
        normalize_online_mode,
        normalize_remote_lane,
        normalize_remote_memory,
        normalize_require_vpn,
        resolve_remote_api_key,
        resolve_remote_base_url,
        resolve_remote_model_id,
        verify_vpn_guard,
    )

    raw = (arg or "").strip()
    parts = raw.split()
    sub = parts[0].lower() if parts else "status"

    if sub in ("auto", "remote"):
        sub = "hybrid" if sub == "auto" else "online"

    if sub == "tee":
        session.remote_lane = normalize_remote_lane("tee")
        session.remote_memory = normalize_remote_memory("tee")
        if session.online_mode == "offline":
            session.online_mode = normalize_online_mode("hybrid")
        session.save_runtime_settings()
        ok_vpn, vpn_msg = verify_vpn_guard(getattr(session, "require_vpn", "mullvad"))
        xl_id = resolve_remote_model_id("xl", lane=session.remote_lane, model_override=getattr(session, "remote_model", ""))
        session._println(
            f"  [online] mode={session.online_mode} | lane=tee | memory=tee | vpn={session.require_vpn} ({vpn_msg}) | xl={xl_id}"
        )
        return

    if sub in ("offline", "hybrid", "online"):
        session.online_mode = normalize_online_mode(sub)
        session.save_runtime_settings()
        ok_vpn, vpn_msg = verify_vpn_guard(getattr(session, "require_vpn", "mullvad"))
        key_ok = bool(resolve_remote_api_key())
        if session.online_mode != "offline" and hasattr(session, "_refresh_remote_balance_async"):
            session._refresh_remote_balance_async(force=True)
        bal_usd = getattr(session, "_remote_balance_usd", None)
        bal_bit = f" | budget=${bal_usd:.2f}" if bal_usd is not None else ""
        session._println(
            f"  [online] mode={session.online_mode} | vpn={session.require_vpn} ({vpn_msg}) | "
            f"lane={session.remote_lane} | api_key={'set' if key_ok else 'missing'}{bal_bit}"
        )
        return

    if sub == "vpn":
        if len(parts) < 2 or parts[1].lower() not in VALID_REQUIRE_VPN:
            session._println("  [online] usage: /online vpn <mullvad|tor|off>")
            return
        session.require_vpn = normalize_require_vpn(parts[1])
        session.save_runtime_settings()
        ok_vpn, vpn_msg = verify_vpn_guard(session.require_vpn)
        session._println(f"  [online] require_vpn={session.require_vpn} ({'OK' if ok_vpn else 'BLOCKED'}: {vpn_msg})")
        return

    if sub == "lane":
        if len(parts) < 2 or parts[1].lower() not in VALID_REMOTE_LANES:
            session._println("  [online] usage: /online lane <coding|uncensored|tee>")
            return
        session.remote_lane = normalize_remote_lane(parts[1])
        session.save_runtime_settings()
        xl_id = resolve_remote_model_id("xl", lane=session.remote_lane, model_override=getattr(session, "remote_model", ""))
        session._println(f"  [online] remote_lane={session.remote_lane} -> xl={xl_id}")
        return

    if sub in ("memory", "mem"):
        if len(parts) < 2 or parts[1].lower() not in VALID_REMOTE_MEMORY:
            session._println("  [online] usage: /online memory <tee|strip|allow>")
            return
        session.remote_memory = normalize_remote_memory(parts[1])
        session.save_runtime_settings()
        session._println(f"  [online] remote_memory={session.remote_memory}")
        return

    if sub == "model":
        slug = " ".join(parts[1:]).strip()
        session.remote_model = "" if slug.lower() in ("default", "reset", "auto", "none") else slug
        session.save_runtime_settings()
        session._println(f"  [online] remote_model={session.remote_model or '(lane default)'}")
        return

    if sub == "models":
        lane_filter = parts[1].lower() if len(parts) >= 2 else getattr(session, "remote_lane", "all")
        try:
            items = fetch_remote_models(
                base_url=resolve_remote_base_url(getattr(session, "remote_provider", "nanogpt")),
                require_vpn=getattr(session, "require_vpn", "mullvad"),
                lane=lane_filter,
                limit=25,
            )
        except (RuntimeError, OSError, TimeoutError, ValueError) as exc:
            session._println(f"  [online] error: {exc}")
            return
        if not items:
            session._println(f"  [online] no models returned for lane={lane_filter}")
            return
        session._println(f"  [online] remote catalog ({lane_filter}, {len(items)} shown, sorted by price):")
        for item in items:
            caps = item.get("capabilities") or {}
            flags = ",".join(
                t
                for t, on in (
                    ("TEE", item["is_tee"]),
                    ("uncensored", item["is_uncensored"]),
                    ("tools", item["supports_tools"]),
                    ("vision", bool(caps.get("vision"))),
                    ("reasoning", bool(caps.get("reasoning"))),
                )
                if on
            )
            ctx_k = f"{item['context_length'] // 1000}k" if item["context_length"] else "?"
            pp, cp = item.get("prompt_price"), item.get("completion_price")
            price_txt = f" | ${pp}/${cp}/1M" if pp is not None and cp is not None else ""
            session._println(f"    {item['id']} | ctx={ctx_k}{price_txt} | [{flags}]")
        return

    if sub == "balance":
        from engine.remote import fetch_nanogpt_subscription_usage, parse_balance_usd

        try:
            bal = fetch_nanogpt_balance(require_vpn=getattr(session, "require_vpn", "mullvad"))
            parsed = parse_balance_usd(bal)
            if parsed is not None:
                session._remote_balance_usd = parsed
                session._remote_balance_ts = __import__("time").monotonic()
                session._dock_cache_ts = 0.0
            session._println(f"  [online] balance: {bal}")
            sub_info = fetch_nanogpt_subscription_usage(require_vpn=getattr(session, "require_vpn", "mullvad"))
            if sub_info:
                rec_mode = ((sub_info.get("routing") or {}).get("recommendedMode") if isinstance(sub_info.get("routing"), dict) else None) or sub_info.get("state")
                active_sub = sub_info.get("active")
                session._println(f"  [online] subscription: active={active_sub} | routing={rec_mode or 'paygo'}")
        except Exception as exc:
            session._println(f"  [online] balance check failed: {exc}")
        return

    if sub == "key":
        import os
        from core.state import BASE_DIR
        from scripts.init_env import upsert_env_text

        raw_key = " ".join(parts[1:]).strip()
        if not raw_key:
            session._println(f"  [online] api_key={'set' if resolve_remote_api_key() else 'missing'} (usage: /online key <sk-...>)")
            return
        env_p = BASE_DIR / ".env"
        env_p.parent.mkdir(parents=True, exist_ok=True)
        cur_raw = env_p.read_text(encoding="utf-8", errors="replace") if env_p.is_file() else ""
        env_p.write_text(upsert_env_text(cur_raw, {"GIN_REMOTE_API_KEY": raw_key}), encoding="utf-8")
        try:
            os.chmod(env_p, 0o600)
        except OSError:
            pass
        os.environ["GIN_REMOTE_API_KEY"] = raw_key
        if hasattr(session, "_refresh_remote_balance_async"):
            session._refresh_remote_balance_async(force=True)
        session._println(f"  [online] saved API key -> {env_p} (chmod 0600); try `/online hybrid` or `/online online`")
        return

    if sub == "setup":
        session._println(
            "  [online] run `gin --setup-online` from any terminal (or `/online key <sk-...>` right here), "
            "then `/online hybrid` or `/online online` — see docs/PRIVACY_AND_ONLINE_GUIDE.md"
        )
        return

    if sub in ("rotate", "rot", "relay"):
        from engine.remote import rotate_mullvad_relay

        args_r = [p.lower() for p in parts[1:]]
        if args_r and args_r[0] == "auto":
            val = args_r[1] if len(args_r) >= 2 else ""
            if val in ("off", "0", "false", "no"):
                session.vpn_autorotate = False
                session.vpn_rotate_minutes = 0
                session.save_runtime_settings()
                session._println("  [online] vpn_autorotate=off")
                return
            if val.isdigit():
                session.vpn_autorotate = True
                session.vpn_rotate_minutes = max(0, min(240, int(val)))
                session.save_runtime_settings()
                session._println(
                    f"  [online] vpn_autorotate=on (rotate on stall + every {session.vpn_rotate_minutes}m idle)"
                    if session.vpn_rotate_minutes
                    else "  [online] vpn_autorotate=on (auto-rotate on Mullvad stall)"
                )
                return
            if val in ("", "on", "1", "true", "yes"):
                session.vpn_autorotate = not bool(getattr(session, "vpn_autorotate", False)) if not val else True
                session.save_runtime_settings()
                session._println(
                    f"  [online] vpn_autorotate={'on' if session.vpn_autorotate else 'off'} "
                    f"(interval={getattr(session, 'vpn_rotate_minutes', 0)}m; usage: `/online rotate auto [mins|off]`)"
                )
                return
            session._println("  [online] usage: /online rotate [ch se nl|any|auto [on|off|mins]]")
            return

        if args_r:
            import os
            from core.state import BASE_DIR
            from scripts.init_env import upsert_env_text

            pool_str = " ".join(args_r)
            os.environ["GIN_VPN_ROTATE_COUNTRIES"] = pool_str
            env_p = BASE_DIR / ".env"
            cur_raw = env_p.read_text(encoding="utf-8", errors="replace") if env_p.is_file() else ""
            env_p.write_text(upsert_env_text(cur_raw, {"GIN_VPN_ROTATE_COUNTRIES": pool_str}), encoding="utf-8")

        ok_r, msg_r = rotate_mullvad_relay(args_r or None)
        if ok_r and hasattr(session, "_refresh_remote_balance_async"):
            session._dock_cache_ts = 0.0
        session._println(f"  [online] {'✓ ' if ok_r else '✗ '}{msg_r}")
        return

    ok_vpn, vpn_msg = verify_vpn_guard(getattr(session, "require_vpn", "mullvad"))
    key_ok = bool(resolve_remote_api_key())
    xl_id = resolve_remote_model_id("xl", lane=getattr(session, "remote_lane", "coding"), model_override=getattr(session, "remote_model", ""))
    session._println(
        f"  [online] mode={getattr(session, 'online_mode', 'offline')} (valid: {', '.join(VALID_ONLINE_MODES)}) | "
        f"vpn={getattr(session, 'require_vpn', 'mullvad')} ({'OK' if ok_vpn else 'BLOCKED'}: {vpn_msg}) | "
        f"provider={getattr(session, 'remote_provider', 'nanogpt')} | lane={getattr(session, 'remote_lane', 'coding')} | "
        f"memory={getattr(session, 'remote_memory', 'tee')} | xl={xl_id} | api_key={'set' if key_ok else 'missing'}"
    )


def _prompt_vault_secret(session: ReplSession, prompt_text: str) -> str:
    import getpass
    import os

    from_env = os.environ.get("GIN_VAULT_PASSPHRASE", "").strip()
    if from_env:
        return from_env
    term = getattr(session, "async_term", None)
    was_active = bool(term is not None and getattr(term, "_active", False))
    try:
        if was_active and term is not None:
            term.restore()
        return getpass.getpass(prompt_text).strip()
    except (EOFError, KeyboardInterrupt):
        return ""
    finally:
        if was_active and term is not None:
            term.enter()
            term.redraw_prompt()


def handle_vault_cmd(session: ReplSession, arg: str = "") -> None:
    """Manage local + remote E2EE passphrase vault, kernel keyring cache, and additive sync."""
    from pathlib import Path
    from core.state import DATA_DIR
    from engine.vault import (
        VAULT_FILENAME,
        VALID_VAULT_KEY_CACHE,
        cache_vault_passphrase,
        clear_cached_passphrase,
        load_cached_passphrase,
        normalize_vault_key_cache,
        seal_local_vault,
        sync_remote_vault,
        unlock_local_vault,
    )

    data_dir = Path(getattr(session, "plan_path", DATA_DIR / "plan.json")).parent
    vault_p = data_dir / VAULT_FILENAME
    raw = (arg or "").strip()
    parts = raw.split(None, 1)
    sub = parts[0].lower() if parts else "status"
    rest = parts[1].strip() if len(parts) > 1 else ""
    cache_mode = normalize_vault_key_cache(getattr(session, "vault_key_cache", "boot"))

    if sub in ("setup", "wizard", "init", "enable", "on", "seal", "unlock", "sync", "remote", "target", "cache", "keycache"):
        if getattr(session, "incognito", False) or getattr(session.state, "incognito", False):
            session._println("  [vault] disabled in incognito mode (amnesic: no vault unlock/seal/sync)")
            return

    if sub in ("setup", "wizard"):
        from core.settings import load_settings
        from scripts.vault_wizard import main as vw_main

        term = getattr(session, "async_term", None)
        was_active = bool(term is not None and getattr(term, "_active", False))
        try:
            if was_active and term is not None:
                term.restore()
            rc = vw_main(["--data-dir", str(data_dir), "--settings-path", str(session.settings_path)])
        finally:
            if was_active and term is not None:
                term.enter()
                term.redraw_prompt()
        if rc == 0:
            session.apply_settings_dict(load_settings(session.settings_path))
        return

    if sub in ("remote", "target"):
        if not rest:
            session._println(f"  [vault] vault_remote={getattr(session, 'vault_remote', '') or '(unset)'}")
            return
        session.vault_remote = "" if rest.lower() in ("none", "off", "clear", "unset") else rest
        session.save_runtime_settings()
        session._println(f"  [vault] vault_remote={session.vault_remote or '(unset)'}")
        return

    if sub in ("cache", "keycache"):
        if rest.lower() not in VALID_VAULT_KEY_CACHE:
            session._println(f"  [vault] usage: /vault cache <{'|'.join(VALID_VAULT_KEY_CACHE)}>")
            return
        session.vault_key_cache = normalize_vault_key_cache(rest)
        if session.vault_key_cache == "off":
            clear_cached_passphrase(data_dir=data_dir)
        session.save_runtime_settings()
        session._println(f"  [vault] key_cache={session.vault_key_cache}")
        return

    if sub in ("init", "enable", "on", "seal"):
        if rest and not getattr(session, "vault_remote", ""):
            session.vault_remote = rest
        pw = load_cached_passphrase(data_dir=data_dir, mode=cache_mode)
        if not pw:
            pw1 = _prompt_vault_secret(session, "  New/existing vault passphrase: ")
            if not pw1:
                session._println("  [vault] cancelled (empty passphrase)")
                return
            if not vault_p.is_file():
                pw2 = _prompt_vault_secret(session, "  Confirm passphrase: ")
                if pw1 != pw2:
                    session._println("  [vault] passphrases did not match")
                    return
            pw = pw1
        out_p = seal_local_vault(pw, data_dir=data_dir, wipe_plaintext=False)
        session.vault_enabled = True
        cache_lbl = cache_vault_passphrase(pw, data_dir=data_dir, mode=cache_mode)
        session.save_runtime_settings()
        session._println(
            f"  [vault] ✓ sealed {out_p} ({out_p.stat().st_size}B) | key_cache={cache_lbl}"
        )
        return

    if sub == "unlock":
        pw = load_cached_passphrase(data_dir=data_dir, mode=cache_mode)
        if not pw:
            pw = _prompt_vault_secret(session, "  Vault passphrase: ")
        if not pw:
            session._println("  [vault] cancelled")
            return
        try:
            stats = unlock_local_vault(pw, data_dir=data_dir, merge_existing=True)
        except Exception as exc:
            clear_cached_passphrase(data_dir=data_dir)
            session._println(f"  [vault] unlock failed: {exc}")
            return
        cache_lbl = cache_vault_passphrase(pw, data_dir=data_dir, mode=cache_mode)
        session._println(
            f"  [vault] ✓ unlocked (+{stats['memories_added']} memories, +{stats['notes_added']} notes, "
            f"+{stats['sessions_added']} sessions, {stats['conflicts_preserved']} conflicts kept) | cache={cache_lbl}"
        )
        return

    if sub in ("lock", "wipe"):
        pw = load_cached_passphrase(data_dir=data_dir, mode="session" if cache_mode == "off" else cache_mode)
        if not pw:
            pw = _prompt_vault_secret(session, "  Passphrase to seal & wipe plaintext before locking: ")
        if not pw:
            session._println("  [vault] lock cancelled (passphrase required to seal safely)")
            return
        out_p = seal_local_vault(pw, data_dir=data_dir, wipe_plaintext=True)
        clear_cached_passphrase(data_dir=data_dir)
        session.vault_enabled = True
        session.save_runtime_settings()
        session._println(
            f"  [vault] locked & wiped plaintext files; ciphertext sealed at {out_p} ({out_p.stat().st_size}B)"
        )
        return

    if sub == "sync":
        if rest:
            session.vault_remote = rest
            session.save_runtime_settings()
        remote_spec = getattr(session, "vault_remote", "") or ""
        pw = load_cached_passphrase(data_dir=data_dir, mode=cache_mode)
        if not pw:
            pw = _prompt_vault_secret(session, "  Vault passphrase for E2EE sync: ")
        if not pw:
            session._println("  [vault] cancelled")
            return
        ok_s, msg_s = sync_remote_vault(
            remote_spec,
            pw,
            data_dir=data_dir,
            require_vpn=getattr(session, "require_vpn", "mullvad"),
        )
        if ok_s:
            session.vault_enabled = True
            cache_vault_passphrase(pw, data_dir=data_dir, mode=cache_mode)
            session.save_runtime_settings()
        session._println(f"  [vault] {'✓ ' if ok_s else '✗ '}{msg_s}")
        return

    cached_ok = bool(load_cached_passphrase(data_dir=data_dir, mode=cache_mode))
    v_size = f"{vault_p.stat().st_size}B" if vault_p.is_file() else "none"
    session._println(
        f"  [vault] enabled={bool(getattr(session, 'vault_enabled', False))} | key_cache={cache_mode} | "
        f"key_in_cache={'yes' if cached_ok else 'no'} | vault.enc={v_size} | "
        f"remote={getattr(session, 'vault_remote', '') or '(unset)'} | "
        f"auto_sync={bool(getattr(session, 'vault_auto_sync', False))}"
    )


def handle_power_cmd(session: ReplSession, arg: str = "") -> None:
    """Inspect or apply Linux GPU/CPU power sweet-spot profiles via `/power`."""
    from engine.power import (
        apply_power_profile,
        build_systemd_service_snippet,
        format_power_detail,
        normalize_power_mode,
        read_power_snapshot,
    )

    parts = (arg or "").strip().split()
    sub = parts[0].lower() if parts else "status"
    if sub in ("help", "?"):
        session._println("  [power] usage: /power [status|eco|overnight|auto|persist [eco|overnight]]")
        return
    if sub == "status":
        for ln in format_power_detail(read_power_snapshot()):
            session._println(ln)
        return
    if sub == "persist":
        target_mode = parts[1].lower() if len(parts) >= 2 else "eco"
        try:
            _unit, cmd = build_systemd_service_snippet(target_mode)
        except ValueError as exc:
            session._println(f"  [power] {exc}")
            return
        session._println("  [power] Run once in your shell to persist across reboots (zero daily sudo prompts):")
        for ln in cmd.splitlines():
            session._println(ln)
        return
    try:
        mode = normalize_power_mode(sub)
    except ValueError as exc:
        session._println(f"  [power] {exc}")
        return

    is_tty = False
    if not getattr(session, "_headless", False):
        in_stream = getattr(getattr(session, "async_term", None), "in_stream", None) or __import__("sys").stdin
        out_stream = getattr(getattr(session, "async_term", None), "out_stream", None) or session.out
        try:
            is_tty = bool(in_stream is not None and in_stream.isatty() and out_stream is not None and out_stream.isatty())
        except Exception:
            is_tty = False

    ok, msg = apply_power_profile(mode, async_term=getattr(session, "async_term", None), interactive=is_tty)
    session._println(f"  [power] {'✓ ' if ok else '! '}{msg}")
    if ok:
        for ln in format_power_detail(read_power_snapshot())[:2]:
            session._println(ln)


def handle_incognito_cmd(session: ReplSession, arg: str = "") -> None:
    """Toggle or inspect amnesic incognito mode (`/incognito [on|off|status]`)."""
    cleaned = (arg or "").strip().lower()
    if cleaned in ("help", "?"):
        session._println("  [incognito] usage: /incognito [on|off|status] (aliases: /amnesic, /private)")
        return
    if cleaned == "status":
        active = bool(getattr(session, "incognito", False))
        session._println(
            f"  [incognito] current={'on' if active else 'off'} "
            "(amnesic: skips memories/instructions/traces/history/settings/vault persistence)"
        )
        return
    if not cleaned or cleaned == "toggle":
        target = not bool(getattr(session, "incognito", False))
    elif cleaned in ("on", "1", "true", "yes", "enable"):
        target = True
    elif cleaned in ("off", "0", "false", "no", "disable"):
        target = False
    else:
        session._println("  [incognito] usage: /incognito [on|off|status]")
        return

    changed = session.set_incognito(target)
    if target:
        state_word = "enabled" if changed else "already on"
        session._println(
            f"  [incognito] {state_word} — amnesic session active (no stored memories, lessons, traces, history, or vault writes)"
        )
    else:
        state_word = "disabled" if changed else "already off"
        session._println(f"  [incognito] {state_word} — restored normal persistent session context")


def handle_teach_cmd(session: ReplSession, arg: str = "") -> None:
    """Delegate `/teach` cleanly to `engine.teach.handle_teach_cmd`."""
    from engine.teach import handle_teach_cmd as _handle_teach

    _handle_teach(session, arg)


def handle_session_cmd(session: ReplSession, arg: str = "") -> None:
    """Delegate `/session` cleanly to `engine.cmd_teach_session.handle_session_cmd`."""
    from engine.cmd_teach_session import handle_session_cmd as _handle_session

    _handle_session(session, arg)


def handle_codemap_cmd(session: ReplSession, arg: str = "") -> None:
    """Delegate `/codemap` cleanly to `engine.cmd_git_session.handle_codemap_cmd`."""
    from engine.cmd_git_session import handle_codemap_cmd as _handle_codemap

    _handle_codemap(session, arg)


def handle_palette_cmd(session: ReplSession, arg: str = "") -> None:
    """Delegate `/palette` (`/k`) cleanly to `engine.cmd_git_session.handle_palette_cmd`."""
    from engine.cmd_git_session import handle_palette_cmd as _handle_palette

    _handle_palette(session, arg)


def handle_actions_cmd(session: ReplSession, arg: str = "") -> None:
    """Delegate `/actions` (`/next`) cleanly to `engine.cmd_git_session.handle_actions_cmd`."""
    from engine.cmd_git_session import handle_actions_cmd as _handle_actions

    _handle_actions(session, arg)


def handle_toolbox_cmd(session: ReplSession, arg: str = "") -> None:
    """Delegate `/toolbox` (`/toolboxes`) cleanly to `engine.cmd_git_session.handle_toolbox_cmd`."""
    from engine.cmd_git_session import handle_toolbox_cmd as _handle_toolbox

    _handle_toolbox(session, arg)


def handle_prior_art_cmd(session: ReplSession, arg: str = "") -> None:
    """Delegate `/prior-art` (`/stone`) cleanly to `engine.cmd_git_session.handle_prior_art_cmd`."""
    from engine.cmd_git_session import handle_prior_art_cmd as _handle_prior_art

    _handle_prior_art(session, arg)
