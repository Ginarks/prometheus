"""Interactive slash-command handlers extracted from cli.py for clean modularity."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from core.policy import AUTONOMY_MODES, normalize_autonomy
from engine.adapters import change_directory
from engine.hardware import VALID_SPEC_MODES, detect_vram, normalize_spec_mode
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


def handle_route_cmd(session: ReplSession, op: str, arg: str) -> None:
    from engine.router import get_tier_models, resolve_tier_name

    tier_labels = {"xs": "fast (xs)", "caveman": "caveman", "xl": "best (xl)"}
    raw_op = op.lower().strip()
    rest = arg.strip()

    if raw_op == "/model":
        from pathlib import Path

        parts = rest.split()
        if not parts or parts[0].lower() in ("status", "show", "list"):
            cur = resolve_tier_name(session.route_mode) or session.route_mode
            active_tier = resolve_tier_name(session.state.active_server_model) or "-"
            models = get_tier_models()
            srv = getattr(session, "server_manager", None)
            srv_mode = "managed" if _has_managed_llm_cmd(session) else f"external ({getattr(srv, 'base_url', 'http://127.0.0.1:8080')})"
            session._println(f"  [model] route={cur} | active_tier={active_tier} | backend={srv_mode}")
            for alias, tier_key in (("fast", "xs"), ("caveman", "caveman"), ("best", "xl")):
                m_path = models.get(tier_key, "")
                status = "ready" if (m_path and Path(m_path).is_file()) else "not installed"
                session._println(f"    /{alias:<7} ({tier_key:<7}) [{status:<13}] -> {m_path or '(unconfigured)'}")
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
        session._println(f"  [model] unknown tier '{op}'; use /model [auto|fast|caveman|best] [ttl]")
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
        load_dotenv([env_path])
        session.config = load_runtime_config()
        session._println(f"  [✓] saved {len(applied)} setting(s) to {env_path}")
    else:
        session._println(f"  [·] no missing settings to fill in {Path(env_path)}")


def handle_open_cmd(session: ReplSession, arg: str = "") -> None:
    import os
    from pathlib import Path
    import shutil
    import subprocess
    from core.state import BASE_DIR
    from engine.fs_ops import resolve_cwd_path

    raw = (arg or "").strip()
    target: Path | None = None
    if raw:
        target = resolve_cwd_path(raw, session.state.cwd)
    else:
        candidates: list[Path] = []
        for base in (Path(session.state.cwd or "."), BASE_DIR):
            assets_dir = base / "assets"
            if assets_dir.is_dir():
                for ext in ("*.preview.png", "*.png", "*.jpg", "*.webp", "*.glb"):
                    candidates.extend(assets_dir.glob(ext))
        if candidates:
            target = max(candidates, key=lambda p: p.stat().st_mtime)

    if target is None or not target.exists():
        session._println("  [open] no file found (pass a path or generate an asset with /img or /3d first)")
        return

    try:
        if sys.platform.startswith("win"):
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys.platform == "darwin" and shutil.which("open"):
            subprocess.Popen(["open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            session._println(f"  [open] file ready at: {target}")
            return
    except OSError as exc:
        session._println(f"  [open] error opening {target}: {exc}")
        return
    session._println(f"  [open] opened {target}")


def emit_inline_preview(session: ReplSession, target: str | Any, *, force: bool = False) -> bool:
    """Render an inline terminal preview (yazi-style Kitty/iTerm2/Sixel/half-block) when appropriate."""
    from pathlib import Path
    from ui.img_preview import render_image_preview

    mode = getattr(session, "preview_mode", "auto")
    auto_prev = bool(getattr(session, "auto_preview", True))
    if (mode == "off" or not auto_prev) and not force:
        return False
    is_tty = bool(session.async_term is not None or session.ui.is_interactive)
    if not is_tty and not force:
        return False

    p = Path(target)
    if not p.is_file():
        return False
    max_cols = int(getattr(session, "preview_max_cols", 52))
    max_rows = int(getattr(session, "preview_max_rows", 18))
    payload, proto, _is_raw = render_image_preview(
        p,
        mode="blocks" if (mode == "off" and force) else mode,
        max_cols=max_cols,
        max_rows=max_rows,
    )
    if not payload:
        return False

    if session.async_term is not None:
        session.async_term.write_above_prompt(f"  [preview:{proto}] {p.name}")
        session.async_term.write_raw_above_prompt(payload)
    elif is_tty:
        session.out.write(f"  [preview:{proto}] {p.name}\n{payload}")
        session.out.flush()
    else:
        session._println(f"  [preview:{proto}] {p.name}")
        session._println(payload.rstrip("\n"))
    return True


def emit_inline_preview_for_tool_output(session: ReplSession, output: str) -> bool:
    """Detect previewable image paths emitted by preview / gen_img / gen_3d and render inline."""
    import re

    text = output or ""
    if not text:
        return False
    seen: list[str] = []
    for pat in (
        r"\[preview\]\s+shown\s+([^\s(]+)",
        r"preview=([^\s)]+)",
        r"\[img\]\s+generated\s+([^\s(]+)",
    ):
        for m in re.finditer(pat, text):
            cand = m.group(1)
            if cand not in seen:
                seen.append(cand)
    shown = False
    for cand in seen:
        if emit_inline_preview(session, cand):
            shown = True
    return shown


def handle_preview_cmd(session: ReplSession, arg: str = "") -> None:
    from core.settings import VALID_PREVIEW_MODES, normalize_preview_mode
    from core.state import BASE_DIR
    from ui.img_preview import detect_image_protocol, resolve_preview_target

    cleaned = (arg or "").strip()
    low = cleaned.lower()
    if low in VALID_PREVIEW_MODES or low in ("halfblock", "half-block", "ansi", "symbols"):
        norm = normalize_preview_mode(low)
        session.preview_mode = norm
        session.save_runtime_settings()
        eff = detect_image_protocol(norm)
        session._println(f"  [preview] mode={norm} (effective={eff})")
        return

    target = resolve_preview_target(cleaned, cwd=session.state.cwd, base_dir=BASE_DIR)
    if target is None:
        session._println("  [preview] no image found (pass a path or run /img or /3d first)")
        return
    if not emit_inline_preview(session, target, force=True):
        session._println(f"  [preview] unable to render inline preview for {target}")


def handle_settings_cmd(session: ReplSession, arg: str = "") -> None:
    from core.settings import (
        SETTINGS_GROUPS,
        default_settings,
        resolve_setting_key,
        sanitize_settings,
        save_settings,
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
        save_settings(session.settings_path, defaults)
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
        save_settings(session.settings_path, session.current_settings_dict())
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
        save_settings(session.settings_path, clean)
        session._println(f"  [✓] {canon}={clean[canon]} (saved)")
        return

    grp = sub if sub in SETTINGS_GROUPS else "all"
    panel = build_settings_panel(
        session.current_settings_dict(),
        session.settings_path,
        effective_proto=detect_image_protocol(session.preview_mode),
        group=grp,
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
            "  [keymap] vim mode enabled (Esc -> [N] Normal | i/a/I/A/x/dd/dw/C/p/u | : slash | ,s ,d ,p ,o ,v ,u ,c ,m ,g)"
        )
    else:
        session._println("  [keymap] standard mode enabled (Ctrl+A/E/B/F/K/Y/W/U/L + Alt+B/F)")


def handle_history_cmd(session: ReplSession, arg: str = "") -> None:
    from rich import box
    from rich.table import Table
    from core.sessions import list_chat_sessions

    sessions = list_chat_sessions(session.sessions_dir, limit=15)
    if not sessions:
        session._println("  [history] no saved conversations yet")
        return
    if session.async_term is not None or session.ui.is_interactive:
        tbl = Table(title="Saved Conversations (/resume <id>)", box=box.ROUNDED, border_style="cyan", expand=True)
        tbl.add_column("id", style="bold cyan", no_wrap=True)
        tbl.add_column("msgs", justify="right", width=5)
        tbl.add_column("updated", style="dim", width=20)
        tbl.add_column("title", style="white")
        for row in sessions:
            mark = "*" if row["id"] == session.session_id else ""
            tbl.add_row(f"{mark}{row['id']}", str(row["msg_count"]), row["updated_at"][:19], row["title"])
        session._print_renderable(tbl)
    else:
        for row in sessions:
            mark = "*" if row["id"] == session.session_id else " "
            session._println(f"  {mark} {row['id']} ({row['msg_count']} msgs) | {row['title']}")


def handle_resume_cmd(session: ReplSession, arg: str = "") -> None:
    from pathlib import Path
    from core.sessions import load_chat_session

    target = (arg or "latest").strip()
    loaded = load_chat_session(target, sessions_dir=session.sessions_dir)
    if loaded is None:
        session._println(f"  [resume] no matching saved session for '{target}'")
        return
    msgs = loaded.get("msgs") or []
    if not isinstance(msgs, list):
        session._println("  [resume] corrupted session payload")
        return
    session.session_id = str(loaded.get("id") or session.session_id)
    session.state.msgs = [dict(m) for m in msgs if isinstance(m, dict)]
    saved_cwd = str(loaded.get("cwd") or "").strip()
    if saved_cwd and Path(saved_cwd).is_dir():
        session.state.cwd = saved_cwd
    session._println(
        f"  [resume] loaded session {session.session_id} ({len(session.state.msgs)} msgs): {loaded.get('title', '')}"
    )


def handle_compact_cmd(session: ReplSession, arg: str = "") -> None:
    dropped = session.compact_history(use_llm=True)
    if dropped <= 0:
        session._println(f"  [compact] conversation is already compact ({len(session.state.msgs)} msgs)")
        return
    session.save_session_state()
    session._println(f"  [✓] compacted {dropped} older message(s); active window={len(session.state.msgs)} msgs")


def handle_diff_cmd(session: ReplSession, arg: str = "") -> None:
    from pathlib import Path
    import subprocess
    from rich.panel import Panel
    from rich.syntax import Syntax

    cwd = session.state.cwd or "."
    if not Path(cwd).exists():
        session._println(f"  [diff] directory not found: {cwd}")
        return
    target = (arg or "").strip()
    try:
        st_proc = subprocess.run(["git", "-C", cwd, "status", "--short"], capture_output=True, text=True, timeout=8)
        if st_proc.returncode != 0:
            session._println(f"  [diff] {(st_proc.stderr or 'not a git repository').strip()}")
            return
        cmd = ["git", "-C", cwd, "diff"]
        if target:
            cmd.extend(["--", target])
        df_proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        session._println(f"  [diff] error: {exc}")
        return

    status_txt = st_proc.stdout.strip()
    diff_txt = df_proc.stdout.strip()
    if not status_txt and not diff_txt:
        session._println("  [diff] working tree clean")
        return
    if status_txt:
        session._println("  [git status]\n" + "\n".join(f"    {ln}" for ln in status_txt.splitlines()[:25]))
    if diff_txt:
        lines = diff_txt.splitlines()
        shown = "\n".join(lines[:180])
        if len(lines) > 180:
            shown += f"\n... (+{len(lines) - 180} more diff line(s))"
        if session.async_term is not None or session.ui.is_interactive:
            session._print_renderable(Panel(Syntax(shown, "diff", theme="ansi_dark", line_numbers=False), title="Git Diff", border_style="cyan"))
        else:
            session._println(shown)


def handle_commit_cmd(session: ReplSession, arg: str = "") -> None:
    import subprocess
    from engine.router import TIER_XS, RouteDecision, get_tier_models

    cwd = session.state.cwd or "."
    try:
        st_proc = subprocess.run(["git", "-C", cwd, "status", "--short"], capture_output=True, text=True, timeout=8)
    except (OSError, subprocess.TimeoutExpired) as exc:
        session._println(f"  [commit] error: {exc}")
        return
    if st_proc.returncode != 0:
        session._println(f"  [commit] {(st_proc.stderr or 'not a git repository').strip()}")
        return
    changed = [ln for ln in st_proc.stdout.splitlines() if ln.strip()]
    if not changed:
        session._println("  [commit] nothing to commit (working tree clean)")
        return

    msg = (arg or "").strip()
    if not msg:
        df_proc = subprocess.run(["git", "-C", cwd, "diff", "HEAD"], capture_output=True, text=True, timeout=10)
        snippet = "\n".join(df_proc.stdout.splitlines()[:120])[:3500]
        if snippet and session.server_manager.check_health():
            try:
                models = get_tier_models()
                dec = RouteDecision(TIER_XS, models.get(TIER_XS, ""), True, "commit-msg", use_tools=False)
                prompt = (
                    "Write ONE short conventional git commit subject line (<=72 chars, e.g. 'feat: ...' or 'fix: ...') "
                    "for these changes. Output ONLY the single commit line, no quotes or markdown.\n\n"
                    f"Files:\n{st_proc.stdout[:1200]}\n\nDiff:\n{snippet}"
                )
                draft, _ = session.chat_fn([{"role": "user", "content": prompt}], dec)
                first = next((ln.strip().strip("`\"'") for ln in draft.splitlines() if ln.strip()), "")
                if first and len(first) <= 80:
                    msg = first
            except Exception:
                msg = ""
        if not msg:
            first_file = changed[0][3:].strip() if len(changed[0]) > 3 else "files"
            msg = f"chore: update {first_file}" + (f" (+{len(changed) - 1} more)" if len(changed) > 1 else "")

    confirm_fn = getattr(session, "confirm_fn", None)
    if confirm_fn is not None and session.state.autonomy != "unleashed":
        ans = str(confirm_fn(f"  [commit] stage {len(changed)} file(s) & commit '{msg}'? [y/N]: ") or "").strip().lower()
        if ans not in ("y", "yes", "a"):
            session._println("  [commit] cancelled")
            return

    add_proc = subprocess.run(["git", "-C", cwd, "add", "-A"], capture_output=True, text=True, timeout=10)
    if add_proc.returncode != 0:
        session._println(f"  [commit] git add failed: {add_proc.stderr.strip()}")
        return
    cm_proc = subprocess.run(["git", "-C", cwd, "commit", "-m", msg], capture_output=True, text=True, timeout=15)
    if cm_proc.returncode != 0:
        session._println(f"  [commit] failed: {(cm_proc.stderr or cm_proc.stdout).strip()}")
        return
    out_line = next((ln for ln in cm_proc.stdout.splitlines() if ln.strip()), msg)
    session._println(f"  [✓] committed: {out_line}")


def handle_mcp_cmd(session: ReplSession, arg: str = "") -> None:
    from engine.mcp_client import load_mcp_server_configs

    mgr = getattr(session, "mcp_manager", None)
    if mgr is None:
        session._println("  [mcp] MCP manager unavailable")
        return
    sub = (arg or "status").strip().lower()
    if sub == "reload":
        mgr.close_all()
        mgr.configs = load_mcp_server_configs()
    if not mgr.configs:
        session._println("  [mcp] no MCP servers configured (add [mcp.<name>] command=... in config.toml)")
        return
    if sub in ("tools", "reload"):
        discovered = mgr.discover_tools(refresh=(sub == "reload"))
        session._println(f"  [mcp] {len(mgr.configs)} server(s), {len(discovered)} tool(s):")
        for verb, (srv, raw_name, meta) in discovered.items():
            desc = str(meta.get("description") or "").splitlines()[0][:60]
            session._println(f"    [tool] {verb:<24} ({srv}/{raw_name}) {desc}")
        return
    session._println(f"  [mcp] configured servers ({len(mgr.configs)}): {', '.join(sorted(mgr.configs))}")
    session._println("  [mcp] run '/mcp tools' to inspect tools or '/mcp reload' after editing config.toml")


def handle_voice_cmd(session: ReplSession, arg: str = "") -> str | None:
    """Record local speech (auto-stopping on silence) and return transcribed text."""
    from engine.media_ops import native_listen

    secs = max(3, min(60, int(getattr(session, "voice_max_sec", 25))))
    if (arg or "").strip():
        try:
            secs = max(1, min(60, int(arg.strip().split()[0])))
        except ValueError:
            session._println(f"  [voice] usage: /voice [max_seconds={secs}]")
            return None
    sil = float(getattr(session, "voice_silence_sec", 1.2))
    use_vad = bool(getattr(session, "voice_vad", True))
    mode_txt = f"auto-stops on {sil:.1f}s silence; max {secs}s" if use_vad else f"fixed {secs}s"
    session._println(f"  [voice] listening ({mode_txt})...")
    listen_kw: dict[str, Any] = {}
    if abs(sil - 1.2) > 1e-6:
        listen_kw["silence_seconds"] = sil
    if not use_vad:
        listen_kw["use_vad"] = False
    ok, text = native_listen(seconds=secs, cwd=session.state.cwd, **listen_kw)
    if not ok:
        session._println(f"  [voice] {text}")
        return None
    session._println(f"  [voice] heard: {text}")
    return text


def handle_asset_cmd(session: ReplSession, kind: str, arg: str) -> None:
    import re
    from pathlib import Path
    from engine.asset_ops import native_gen_3d, native_gen_img
    from engine.fs_ops import resolve_cwd_path
    from engine.media_ops import native_see

    cleaned = (arg or "").strip()
    if kind == "img":
        if not cleaned:
            session._println("  [img] usage: /img <prompt> [| out.png] [| WxH]")
            return
        res = native_gen_img(
            cleaned,
            cwd=session.state.cwd,
            server_manager=session.server_manager,
            state=session.state,
        )
        session._println(f"  {res}")
        m = re.search(r"\[img\] generated ([^\s(]+)", res)
        if m:
            emit_inline_preview(session, m.group(1))
    elif kind == "3d":
        if not cleaned:
            session._println("  [3d] usage: /3d <prompt> [| out.glb] [| img:ref.png]  (or blender:<prompt>)")
            return
        res = native_gen_3d(
            cleaned,
            cwd=session.state.cwd,
            server_manager=session.server_manager,
            state=session.state,
        )
        session._println(f"  {res}")
        m = re.search(r"preview=([^\s)]+)", res)
        if m:
            emit_inline_preview(session, m.group(1))
    elif kind == "see":
        if not cleaned:
            session._println("  [see] usage: /see <image_path> [| question]")
            return
        raw_path = cleaned.split("|", 1)[0].strip() if "|" in cleaned else cleaned.split(maxsplit=1)[0]
        img_target = resolve_cwd_path(raw_path, session.state.cwd)
        if Path(img_target).is_file():
            emit_inline_preview(session, img_target)
        res = native_see(cleaned, cwd=session.state.cwd, base_url=session.server_manager.base_url)
        session._println(f"  {res}")
