"""Rich terminal UI, live plan/heartbeat dashboard, and readline completion."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import select
import shutil
import sys
try:
    import termios  # type: ignore[import-not-found]
    import tty  # type: ignore[import-not-found]
except ImportError:
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]
import time
from typing import Any

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from core.config import GinConfig, load_runtime_config
from core.state import DATA_DIR, AgentState, load_plan
from engine.cmd_registry import (
    HELP_ROWS as _HELP_ROWS,
    SLASH_COMMANDS,
    SUBCOMMAND_OPTIONS as _SUBCOMMAND_OPTIONS,
    build_help_sections,
    complete_slash_line,
)
from engine.events import DEFAULT_EVENTS_PATH, Event, read_recent_events, tail_events
from engine.heartbeat import DEFAULT_HEARTBEAT_PATH, load_heartbeat_status
from engine.router import resolve_tier_name

DEFAULT_HISTORY_PATH = DATA_DIR / ".cli_history"

_STATUS_STYLE: dict[str, tuple[str, str]] = {
    "done": ("[✓]", "green"),
    "in_progress": ("[→]", "cyan"),
    "expanded": ("[↳]", "cyan"),
    "blocked": ("[!] ", "bold red"),
    "error": ("[!] ", "bold red"),
    "checkpointed": ("[!] ", "yellow"),
    "interrupted": ("[!] ", "yellow"),
    "capped": ("[!] ", "yellow"),
    "pending": ("[·]", "dim"),
    "idle": ("[·]", "dim"),
}

_EVENT_STYLE: dict[str, tuple[str, str]] = {
    "step_done": ("✓", "green"),
    "step_start": ("→", "cyan"),
    "step_fail": ("!", "bold red"),
    "replan": ("↻", "magenta"),
    "server": ("⚡", "yellow"),
    "heartbeat": ("♥", "bright_magenta"),
    "exec_start": ("→", "bold cyan"),
    "exec_done": ("★", "bold green"),
    "approval": ("?", "bold yellow"),
    "worker": ("⚙", "cyan"),
    "info": ("i", "dim white"),
    "tool": ("·", "dim cyan"),
    "error": ("!", "bold red"),
}


def build_help_panel(*, max_width: int | None = None) -> Panel:
    """Build a scannable, 1-screen grouped Rich Panel without losing `[bracket]` syntax."""
    cfg = load_runtime_config()
    narrow = max_width is not None and max_width < 68
    table = Table(expand=True, box=None, padding=(0, 1), show_header=False)
    table.add_column(
        "command",
        style="bold white",
        min_width=12 if narrow else 18,
        max_width=18 if narrow else 26,
        overflow="ellipsis",
    )
    table.add_column("desc", style="white", ratio=1)
    for group, rows in build_help_sections():
        table.add_row(Text(f"─ {group} ─", style="bold cyan"), Text(""))
        for cmd, desc in rows:
            # Wrap both columns in Text so literal [brackets] like [goal] or [loop] never get parsed as Rich tags.
            table.add_row(Text(f"  {cmd}", style="bold white"), Text(desc, style="white"))
    return Panel(
        table,
        title=f"[bold cyan]{cfg.app_title} {cfg.version_label} Commands[/bold cyan]",
        subtitle="[dim]/s /d /c /p /o /v /r /m /e /w · Alt+P palette · /1../4 next · Alt+V voice[/dim]",
        box=box.ROUNDED,
        border_style="cyan",
        padding=(0, 1),
    )


def build_settings_panel(
    settings_data: dict[str, Any],
    settings_path: Path,
    *,
    effective_proto: str = "blocks",
    group: str = "all",
    max_width: int | None = None,
) -> Panel:
    """Render grouped granular permanent settings table with save location."""
    from core.settings import SETTINGS_GROUPS

    narrow = max_width is not None and max_width < 68
    table = Table(expand=True, box=None, padding=(0, 1), show_header=False)
    table.add_column("key", style="bold cyan", min_width=10, max_width=18, ratio=2, overflow="ellipsis")
    table.add_column("value", style="bold white", min_width=6, max_width=16, ratio=1, overflow="ellipsis")
    if not narrow:
        table.add_column("hint", style="dim", ratio=3, overflow="ellipsis")

    hints = {
        "keymap": "standard | vim (/vim on|off)",
        "preview_mode": f"auto|kitty|blocks|off (active: {effective_proto})",
        "auto_preview": "auto-show image after /img or /3d",
        "preview_max_cols": "8..200 cells width",
        "preview_max_rows": "4..80 cells height",
        "show_thoughts": "/thoughts on|off",
        "verbose": "/verbose on|off",
        "default_cwd": "/cwd <path>",
        "auto_save": "auto-save settings & chats on change",
        "route_mode": "/model auto|fast|caveman|best",
        "prefer_device": "/prefer default|gpu|balanced|cpu|cpu-only",
        "spec_mode": "/spec default|ngram|ngram-cache|off",
        "reasoning_effort": "/reasoning auto|low|high|max|off",
        "chat_timeout": "HTTP stream timeout seconds (5..600)",
        "ctx_compact_pct": "auto-compact context at % full (35..90)",
        "extra_tools": "expose niche lookup/match/img/inv/speak schemas",
        "autonomy": "cautious | autonomous | unleashed",
        "auto_test": "run related tests after edits",
        "diff_critic": "block accidental TODO / NotImplementedError stubs",
        "static_lint": "HTML/JS + ruff/tsc/LSP checks before done",
        "max_subturns": "max actions per /exec step (1..30)",
        "max_chat_subturns": "max chained tools per chat turn (1..30)",
        "voice_vad": "auto-stop recording on trailing silence",
        "voice_silence_sec": "trailing silence seconds before stop (0.4..5.0)",
        "voice_max_sec": "max voice capture seconds (3..60)",
        "tts_voice": "auto | male | female | off",
        "online_mode": "offline (default) | hybrid (xl/swarm remote) | online",
        "require_vpn": "mullvad | tor | off (fail-closed guard)",
        "remote_provider": "nanogpt | custom",
        "remote_lane": "coding | uncensored | tee",
        "remote_memory": "tee (default: keep for TEE/* only) | strip | allow",
        "remote_model": "override model slug (blank = lane default)",
        "vpn_autorotate": "auto-rotate Mullvad relay on stall/schedule (/online rotate auto)",
        "vpn_rotate_minutes": "periodic Mullvad rotation interval mins (0 = stall-only)",
        "vault_enabled": "E2EE local + remote memory/notes/session vault",
        "vault_key_cache": "boot (kernel @u keyring, wiped on reboot) | session | off",
        "vault_remote": "git:<url> | dir:<path> | sftp:<user@host:/dir> | https://...",
        "vault_auto_sync": "pull-merge on unlock and push encrypted blob on /quit",
    }

    sel_groups = [group] if group in SETTINGS_GROUPS else list(SETTINGS_GROUPS)
    for gname in sel_groups:
        if narrow:
            table.add_row(f"[bold magenta][{gname}][/bold magenta]", "")
        else:
            table.add_row(f"[bold magenta][{gname}][/bold magenta]", "", f"[dim]/settings {gname}[/dim]")
        for key in SETTINGS_GROUPS[gname]:
            val = settings_data.get(key)
            disp = str(val) if val not in ("", None) else "(auto)"
            if narrow:
                table.add_row(f"  {key}", disp)
            else:
                table.add_row(f"  {key}", disp, hints.get(key, ""))
    return Panel(
        table,
        title=f"[bold cyan]Permanent Settings ({group})[/bold cyan]",
        subtitle=f"[dim]{settings_path} | tip: /settings <key> <val> | /settings reset[/dim]",
        box=box.ROUNDED,
        border_style="cyan",
        padding=(0, 1),
    )


def format_elapsed(seconds: float) -> str:
    """Format elapsed seconds compactly as '12s' or '2m08s'."""
    total = max(0, int(seconds))
    if total < 60:
        return f"{total}s"
    mins, rem = divmod(total, 60)
    if mins < 60:
        return f"{mins}m{rem:02d}s"
    hours, rem_m = divmod(mins, 60)
    return f"{hours}h{rem_m:02d}m"


def _detect_static_capabilities() -> tuple[str, str, str]:
    """Return compact static status strings for `(cap_2d, cap_3d, cap_voice)`."""
    has_2d = bool((os.environ.get("GIN_IMG_CMD") or os.environ.get("GIN_SD_CMD") or os.environ.get("GIN_COMFY_URL") or "").strip())
    has_ai_3d = bool((os.environ.get("GIN_3D_CMD") or "").strip())
    has_blender = bool(shutil.which("blender"))
    cap_3d = "hunyuan3d" if has_ai_3d else ("blender" if has_blender else "off")
    has_voice = bool(
        (os.environ.get("GIN_VOICE_CMD") or os.environ.get("GIN_WHISPER_CMD") or os.environ.get("GIN_WHISPER_MODEL") or "").strip()
        or shutil.which("whisper-cli")
    )
    return ("ready" if has_2d else "off"), cap_3d, ("ready" if has_voice else "off")


def _format_model_badge(
    state: AgentState,
    live_model: str = "",
    *,
    tier_models: dict[str, str] | None = None,
    route_mode: str = "auto",
    compact: bool = False,
    max_len: int = 24,
) -> str:
    """Return a concise readable model name/alias for headers, docks, and welcome banners."""
    from engine.hardware import alias_for_gguf
    from engine.router import get_tier_models, resolve_tier_name

    models = tier_models or get_tier_models()
    raw = str(live_model or getattr(state, "active_server_model", "") or "").strip()
    if compact and raw:
        tier = resolve_tier_name(raw, tier_models=models)
        if tier:
            return tier
    if not raw:
        want_tier = resolve_tier_name(route_mode, tier_models={}) or "caveman"
        if compact:
            return want_tier
        raw = str(models.get(want_tier) or models.get("caveman") or models.get("xs") or "").strip()
    if not raw:
        return "-"
    if "/" in raw or "\\" in raw or raw.lower().endswith(".gguf"):
        label = alias_for_gguf(raw)
    else:
        label = raw
    return label[:max_len]


def build_welcome_panel(
    state: AgentState,
    cfg: GinConfig,
    *,
    server_online: bool | None = None,
    live_model: str = "",
    live_ctx: int = 0,
    preview_proto: str = "blocks",
    sandbox_on: bool = False,
    auto_test: bool = False,
    keymap: str = "standard",
    mcp_count: int = 0,
    incognito: bool | None = None,
    max_width: int | None = None,
) -> Panel:
    """Build a crisp startup banner card with static capability and runtime indicators."""
    is_incog = bool(incognito if incognito is not None else getattr(state, "incognito", False))
    hdr = Text()
    hdr.append(f" {cfg.agent_name} ", style="bold white on magenta" if is_incog else "bold white on blue")
    hdr.append(f" {cfg.app_title} {cfg.version_label} ", style="bold cyan")
    if is_incog:
        hdr.append(" [incognito·amnesic] ", style="bold magenta")
    badge_m = _format_model_badge(state, live_model=live_model, max_len=28)
    if server_online is True:
        eff_m = str(live_model or getattr(state, "active_server_model", "") or "").strip()
        short_m = (
            os.path.basename(eff_m) if ("/" in eff_m or eff_m.endswith(".gguf")) else eff_m
        ) or (badge_m if badge_m != "-" else "")
        if short_m:
            ctx_bit = f" · {live_ctx // 1024}k ctx" if live_ctx >= 1024 else ""
            hdr.append(f"● LLM ready ({short_m[:28]}{ctx_bit})", style="bold green")
        else:
            hdr.append("● LLM ready", style="bold green")
    elif server_online is False:
        if badge_m and badge_m != "-":
            hdr.append(f"○ LLM offline ({badge_m} · autostart/URL ready)", style="yellow")
        else:
            hdr.append("○ LLM offline (autostart/URL ready)", style="yellow")
    hdr.append("  │  preview: ", style="dim")
    hdr.append(preview_proto, style="cyan")
    hdr.append("  │  keys: ", style="dim")
    hdr.append("vim" if keymap == "vim" else "std", style="magenta" if keymap == "vim" else "white")

    meta = Text()
    cwd_disp = state.cwd or "-"
    meta.append("cwd ", style="dim")
    meta.append(cwd_disp, style="bold")
    meta.append("  │  mode ", style="dim")
    meta.append(state.autonomy, style=_autonomy_color(state.autonomy))
    meta.append("  │  compute ", style="dim")
    meta.append(getattr(state, "prefer_device", "default"), style="white")
    meta.append("  │  spec ", style="dim")
    meta.append(getattr(state, "spec_mode", "default"), style="white")
    meta.append("  │  reason ", style="dim")
    meta.append(getattr(state, "reasoning_effort", "auto"), style="cyan")

    cap_2d, cap_3d, cap_voice = _detect_static_capabilities()
    badges = Text()
    badges.append("2D ", style="dim")
    badges.append(cap_2d, style="green" if cap_2d != "off" else "dim")
    badges.append(" │ 3D ", style="dim")
    badges.append(cap_3d, style="cyan" if cap_3d != "off" else "dim")
    badges.append(" │ voice ", style="dim")
    badges.append(cap_voice, style="green" if cap_voice != "off" else "dim")
    badges.append(" │ ", style="dim")
    badges.append("bwrap" if sandbox_on else "sandbox:off", style="green" if sandbox_on else "dim")
    badges.append(" │ ", style="dim")
    badges.append("test:on" if auto_test else "test:off", style="cyan" if auto_test else "dim")
    if mcp_count > 0:
        badges.append(f" │ mcp:{mcp_count}", style="green")

    tips = Text("Try: Alt+P palette (/k) · /do <goal> · /3d ... | human · /see · /var · /help", style="dim")
    w_cap = max(50, int(max_width)) if max_width else None
    return Panel(
        Group(hdr, meta, badges, tips),
        box=box.ROUNDED,
        border_style="magenta" if is_incog else "bright_blue",
        padding=(0, 1),
        expand=True,
        width=w_cap,
    )


def format_plain_help() -> str:
    """Compact grouped plain-text command reference sourced from `cmd_registry`."""
    cfg = load_runtime_config()
    lines = [f"  {cfg.app_title} {cfg.version_label} Commands:"]
    for group, rows in build_help_sections():
        lines.append(f"  ─ {group} ─")
        for cmd, desc in rows:
            lines.append(f"    {cmd:<28} {desc}")
    lines.append("  Tip: /help <command> · /help --search <term> · /tutor")
    return "\n".join(lines)


def format_cmd_help(detail: dict[str, Any]) -> str:
    """Format detailed single-command help (usage, aliases, valid values, examples, active value)."""
    lines = [f"  {detail['name']}  [{detail['group']}]"]
    if detail.get("summary"):
        lines.append(f"    Summary : {detail['summary']}")
    lines.append(f"    Usage   : {detail['usage']}")
    if detail.get("aliases"):
        lines.append(f"    Aliases : {', '.join(detail['aliases'])}")
    if detail.get("valid_values"):
        lines.append(f"    Values  : {', '.join(detail['valid_values'])}")
    if detail.get("active_value"):
        lines.append(f"    Active  : {detail['active_value']}")
    if detail.get("examples"):
        lines.append(f"    Examples: {'  |  '.join(detail['examples'])}")
    return "\n".join(lines)


def build_cmd_help_panel(detail: dict[str, Any], *, max_width: int | None = None) -> Panel:
    """Render detailed single-command help as a Rich Panel without tag-parsing `[brackets]`."""
    table = Table(expand=True, box=None, padding=(0, 1), show_header=False)
    table.add_column("field", style="bold cyan", width=11)
    table.add_column("value", style="white", ratio=1)
    if detail.get("summary"):
        table.add_row(Text("Summary", style="bold cyan"), Text(str(detail["summary"])))
    table.add_row(Text("Usage", style="bold cyan"), Text(str(detail["usage"]), style="bold white"))
    if detail.get("aliases"):
        table.add_row(Text("Aliases", style="bold cyan"), Text(", ".join(detail["aliases"])))
    if detail.get("valid_values"):
        table.add_row(Text("Values", style="bold cyan"), Text(", ".join(detail["valid_values"])))
    if detail.get("active_value"):
        table.add_row(Text("Active", style="bold green"), Text(str(detail["active_value"]), style="bold green"))
    if detail.get("examples"):
        table.add_row(Text("Examples", style="bold cyan"), Text("  |  ".join(detail["examples"])))
    w_cap = max(50, int(max_width)) if max_width else None
    return Panel(
        table,
        title=Text(f"{detail['name']} ({detail['group']})", style="bold cyan"),
        subtitle="[dim]Source: engine/cmd_registry.py · /help for all commands[/dim]",
        box=box.ROUNDED,
        border_style="cyan",
        padding=(0, 1),
        width=w_cap,
    )


def format_help_search(term: str, specs: list[Any]) -> str:
    """Format `/help --search <term>` results for plain or interactive fallback."""
    if not specs:
        return f"  [help] no commands matched '{term}'"
    lines = [f"  [help] matches for '{term}' ({len(specs)}):"]
    for sp in specs:
        desc = getattr(sp, "summary", "") or getattr(sp, "help_desc", "") or ""
        als = f" (aliases: {', '.join(sp.aliases)})" if getattr(sp, "aliases", ()) else ""
        lines.append(f"    {sp.name:<16} [{sp.group}] {desc}{als}")
    return "\n".join(lines)


def build_help_search_panel(term: str, specs: list[Any], *, max_width: int | None = None) -> Panel:
    """Render `/help --search <term>` results as a Rich Panel."""
    table = Table(expand=True, box=None, padding=(0, 1), show_header=False)
    table.add_column("cmd", style="bold white", width=16)
    table.add_column("group", style="dim cyan", width=22)
    table.add_column("summary", style="white", ratio=1)
    for sp in specs:
        desc = getattr(sp, "summary", "") or getattr(sp, "help_desc", "") or ""
        table.add_row(Text(sp.name, style="bold white"), Text(sp.group, style="dim cyan"), Text(desc))
    w_cap = max(50, int(max_width)) if max_width else None
    return Panel(
        table,
        title=Text(f"Help search: {term} ({len(specs)})", style="bold cyan"),
        subtitle="[dim]Run /help <command> for full usage & live active state[/dim]",
        box=box.ROUNDED,
        border_style="cyan",
        padding=(0, 1),
        width=w_cap,
    )


def setup_readline(
    history_path: str | os.PathLike[str] = DEFAULT_HISTORY_PATH,
    *,
    cwd_fn: Callable[[], str] | None = None,
    persist_history: bool = True,
) -> Callable[[], None]:
    """Configure readline command history and slash/path completion; return save callback."""
    try:
        import readline
    except ImportError:
        return lambda: None

    hist_file = Path(history_path).expanduser()
    if persist_history:
        hist_file.parent.mkdir(parents=True, exist_ok=True)
        if hist_file.is_file():
            try:
                readline.read_history_file(str(hist_file))
            except OSError:
                pass
    try:
        readline.set_history_length(500)
    except Exception:
        pass

    def _completer(text: str, state: int) -> str | None:
        buf = readline.get_line_buffer()
        try:
            end_idx = int(readline.get_endidx())
            if end_idx >= 0:
                buf = buf[:end_idx]
        except Exception:
            pass
        cur_cwd = cwd_fn() if cwd_fn is not None else None
        matches = complete_slash_line(buf, cwd=cur_cwd)
        if text and matches:
            filtered = [m for m in matches if m.lower().startswith(text.lower())]
            if filtered:
                matches = filtered
        return matches[state] if state < len(matches) else None

    try:
        readline.set_completer(_completer)
        readline.set_completer_delims(" \t\n")
        if "libedit" in (getattr(readline, "__doc__", "") or "").lower():
            readline.parse_and_bind("bind ^I rl_complete")
        else:
            readline.parse_and_bind("tab: complete")
    except Exception:
        pass

    def _save() -> None:
        if not persist_history:
            return
        try:
            readline.write_history_file(str(hist_file))
        except OSError:
            pass

    return _save


def _autonomy_color(autonomy: str) -> str:
    if autonomy == "unleashed":
        return "bold red"
    if autonomy == "autonomous":
        return "cyan"
    return "yellow"


def build_status_text(
    state: AgentState,
    plan: dict[str, Any],
    hb_status: dict[str, Any],
    *,
    server_online: bool | None = None,
    tps: float = 0.0,
    tps_active: bool = False,
    active_task: str = "",
    queued_jobs: int = 0,
    sandbox_on: bool = False,
    auto_test: bool = False,
    max_width: int | None = None,
) -> Text:
    """Build a width-adaptive single-line Rich status bar."""
    w = max(40, int(max_width)) if max_width is not None else 110
    compact = w < 78
    t = Text()
    if not compact:
        cfg = load_runtime_config()
        t.append(f" {cfg.agent_name} {cfg.version_label} ", style="bold white on blue")
        t.append("  ")

    cwd = state.cwd or "-"
    cwd_cap = 14 if compact else (22 if w < 105 else 34)
    if len(cwd) > cwd_cap:
        cwd = "..." + cwd[-(cwd_cap - 3) :]
    t.append("cwd:", style="dim")
    t.append(cwd, style="bold")
    t.append(" │ ", style="dim")

    mode_str = state.autonomy[:3] if compact else state.autonomy
    if not compact:
        t.append("mode:", style="dim")
    t.append(mode_str, style=_autonomy_color(state.autonomy))
    t.append(" │ ", style="dim")

    tier = _format_model_badge(state, compact=compact)
    if not compact:
        t.append("model:", style="dim")
    t.append(tier, style="bold white")
    prefer_val = getattr(state, "prefer_device", "default")
    if not compact and w >= 92 and prefer_val and prefer_val != "default":
        t.append(f"[{prefer_val}]", style="dim cyan")
    if server_online is True:
        t.append(" ●", style="green")
    elif server_online is False:
        t.append(" ○", style="red")
    t.append(" │ ", style="dim")

    if tps > 0.0 or tps_active:
        rate_str = f"{tps:.1f}t/s{'*' if tps_active else ''}" if tps > 0.0 else "...t/s*"
        t.append(rate_str, style="bold cyan" if tps_active else "dim")
        t.append(" │ ", style="dim")

    if active_task:
        t.append(f"[*] {active_task}", style="bold yellow")
        if queued_jobs > 0:
            t.append(f" +{queued_jobs}q", style="dim yellow")
        t.append(" │ ", style="dim")

    if not compact and (sandbox_on or auto_test):
        flags = "+".join(name for name, on in (("bwrap", sandbox_on), ("test", auto_test)) if on)
        t.append(flags, style="green" if sandbox_on else "cyan")
        t.append(" │ ", style="dim")

    hb_running = bool(hb_status.get("running"))
    hb_mode = str(hb_status.get("mode") or "stopped")
    t.append("hb:", style="dim")
    if hb_running:
        iv = hb_status.get("interval_s")
        iv_txt = f" {int(float(iv))}s" if iv is not None else ""
        tag = "bg:" if hb_status.get("headless") else ""
        hb_style = "green" if hb_mode == "active" else ("yellow" if hb_mode == "cooldown" else "cyan")
        t.append(f"{tag}{hb_mode}{iv_txt}", style=hb_style)
    else:
        t.append("off", style="dim")
    t.append(" │ ", style="dim")

    steps = plan.get("steps") or []
    done_n = sum(1 for s in steps if s.get("status") == "done")
    t.append("plan:", style="dim")
    t.append(f"{done_n}/{len(steps)} ({plan.get('status') or 'idle'})", style="bold")
    return t


def build_plan_table(
    plan: dict[str, Any],
    *,
    max_width: int | None = None,
    max_rows: int | None = None,
    offset: int | None = None,
) -> Table:
    """Render plan.json steps as a width-adaptive, optionally windowed Rich Table."""
    w = max(40, int(max_width)) if max_width is not None else 110
    show_detail = w >= 72
    table = Table(expand=True, box=None, padding=(0, 1), show_header=False)
    table.add_column("st", width=4, no_wrap=True)
    table.add_column("id", width=4, no_wrap=True, style="dim")
    table.add_column("instruction", ratio=3)
    if show_detail:
        table.add_column("detail", ratio=2, style="dim", no_wrap=True, overflow="ellipsis")

    steps = plan.get("steps") or []
    if not steps:
        row_cells: list[Any] = ["[·]", "-", "(no active plan — use /plan <goal>)"]
        if show_detail:
            row_cells.append("")
        table.add_row(*row_cells)
        return table

    total = len(steps)
    start_idx = 0
    end_idx = total
    if max_rows is not None and total > max(1, int(max_rows)):
        win = max(1, int(max_rows))
        if offset is None:
            active_i = next(
                (i for i, s in enumerate(steps) if s.get("status") == "in_progress"),
                next((i for i, s in enumerate(steps) if s.get("status") == "pending"), total - 1),
            )
            start_idx = max(0, min(total - win, active_i - win // 2))
        else:
            start_idx = max(0, min(total - win, int(offset)))
        end_idx = min(total, start_idx + win)

    if start_idx > 0:
        above_cells: list[Any] = [Text("…", style="dim"), "-", Text(f"({start_idx} earlier step(s) above)", style="dim")]
        if show_detail:
            above_cells.append("")
        table.add_row(*above_cells)

    for st in steps[start_idx:end_idx]:
        status = str(st.get("status") or "pending")
        marker, style = _STATUS_STYLE.get(status, ("[·]", "dim"))
        sid = f"#{st.get('id', '?')}"
        attempts = int(st.get("attempts") or 0)
        depth = max(0, int(st.get("depth") or 0))
        indent = "  " * min(depth, 3)
        instr = indent + " ".join(str(st.get("instruction") or "").split())
        if show_detail:
            err = " ".join(str(st.get("last_error") or "").split())
            summ = " ".join(str(st.get("summary") or "").split())
            if err:
                detail = f"x{attempts} | {err[:52]}"
            elif summ:
                detail = f"x{attempts} | {summ[:52]}"
            else:
                detail = f"x{attempts}" if attempts else ""
            table.add_row(Text(marker.strip(), style=style), sid, instr, detail)
        else:
            table.add_row(Text(marker.strip(), style=style), sid, instr)

    if end_idx < total:
        below_cells: list[Any] = [Text("…", style="dim"), "-", Text(f"({total - end_idx} more step(s) below)", style="dim")]
        if show_detail:
            below_cells.append("")
        table.add_row(*below_cells)
    return table


def build_events_panel(
    events: Sequence[Event],
    max_items: int = 8,
    *,
    max_width: int | None = None,
    offset: int | None = None,
) -> Panel:
    """Render recent or scrolled structured events in a compact Rich Panel."""
    msg_cap = max(24, int(max_width) - 18) if max_width is not None else 140
    all_evs = list(events)
    win = max(1, int(max_items))
    total = len(all_evs)
    if offset is None or total <= win:
        start_idx = max(0, total - win)
    else:
        start_idx = max(0, min(total - win, int(offset)))
    end_idx = min(total, start_idx + win)
    lines: list[Text] = []
    for ev in all_evs[start_idx:end_idx]:
        sym, style = _EVENT_STYLE.get(ev.kind, ("·", "white"))
        ts_short = ev.ts[11:19] if len(ev.ts) >= 19 else ev.ts
        row = Text()
        row.append(f"{ts_short} ", style="dim")
        row.append(f"[{sym}] ", style=style)
        row.append(ev.message[:msg_cap])
        lines.append(row)
    body = Group(*lines) if lines else Text("No activity yet.", style="dim")
    title_lbl = "[bold blue]Activity[/bold blue]"
    if total > win:
        title_lbl = f"[bold blue]Activity ({start_idx + 1}-{end_idx}/{total})[/bold blue]"
    return Panel(body, title=title_lbl, box=box.ROUNDED, border_style="blue", padding=(0, 1))


def build_dashboard(
    state: AgentState,
    plan: dict[str, Any],
    hb_status: dict[str, Any],
    events: Sequence[Event],
    *,
    server_online: bool | None = None,
    tps: float = 0.0,
    tps_active: bool = False,
    active_task: str = "",
    queued_jobs: int = 0,
    sandbox_on: bool = False,
    auto_test: bool = False,
    max_width: int | None = None,
    plan_max_rows: int | None = None,
    plan_offset: int | None = None,
    events_max_items: int = 8,
    events_offset: int | None = None,
    footer_hint: str | None = None,
) -> Group:
    """Combine status bar, scrollable plan checklist, and activity history into one adaptive Rich renderable."""
    w = max_width
    status_bar = build_status_text(
        state,
        plan,
        hb_status,
        server_online=server_online,
        tps=tps,
        tps_active=tps_active,
        active_task=active_task,
        queued_jobs=queued_jobs,
        sandbox_on=sandbox_on,
        auto_test=auto_test,
        max_width=w,
    )
    steps = plan.get("steps") or []
    eff_plan_rows = plan_max_rows
    if eff_plan_rows is None and len(steps) > 12:
        term_lines = shutil.get_terminal_size(fallback=(100, 28)).lines
        eff_plan_rows = max(6, term_lines - max(14, events_max_items + 10))
    goal_cap = 55 if (w is not None and w < 80) else 90
    goal = " ".join(str(plan.get("goal") or "(none)").split())[:goal_cap]
    plan_panel = Panel(
        build_plan_table(plan, max_width=w, max_rows=eff_plan_rows, offset=plan_offset),
        title=f"[bold cyan]Plan: {goal}[/bold cyan]",
        box=box.ROUNDED,
        border_style="cyan",
        padding=(0, 1),
    )
    events_panel = build_events_panel(events, max_items=events_max_items, max_width=w, offset=events_offset)
    parts: list[Any] = [Panel(status_bar, padding=(0, 0), box=box.ROUNDED, border_style="bright_black"), plan_panel, events_panel]
    if footer_hint:
        parts.append(Text(footer_hint, style="dim"))
    return Group(*parts)


@dataclass
class _WatchViewState:
    """Scroll focus and viewport offsets for interactive `/attach` dashboard navigation."""

    focus: str = "plan"  # "plan" | "activity"
    plan_offset: int | None = None
    events_offset: int | None = None
    follow: bool = True
    quit_requested: bool = False


def apply_watch_key(
    view: _WatchViewState,
    key: str,
    *,
    plan_total: int,
    events_total: int,
    plan_win: int,
    events_win: int,
) -> None:
    """Update `_WatchViewState` cleanly for Vim/arrow/page navigation keys in `/attach`."""
    if not key:
        return
    if key in ("q", "Q", "\x03"):
        view.quit_requested = True
        return
    if key == "\t":
        view.focus = "activity" if view.focus == "plan" else "plan"
        return
    if key in ("f", "F"):
        view.follow = True
        view.plan_offset = None
        view.events_offset = None
        return

    is_plan = view.focus == "plan"
    total = max(0, plan_total if is_plan else events_total)
    win = max(1, plan_win if is_plan else events_win)
    max_off = max(0, total - win)
    cur = (view.plan_offset if is_plan else view.events_offset)
    if cur is None:
        cur = max_off

    if key in ("k", "up"):
        nxt: int | None = max(0, cur - 1)
        view.follow = False
    elif key in ("j", "down"):
        nxt = min(max_off, cur + 1)
        view.follow = False
    elif key in ("u", "pgup"):
        nxt = max(0, cur - max(1, win // 2))
        view.follow = False
    elif key in ("d", "pgdn"):
        nxt = min(max_off, cur + max(1, win // 2))
        view.follow = False
    elif key == "g":
        nxt = 0
        view.follow = False
    elif key == "G":
        nxt = None
        view.follow = True
    else:
        return

    if is_plan:
        view.plan_offset = nxt
    else:
        view.events_offset = nxt


class RichUI:
    """Rich console + optional Live dashboard decoupled from engine execution."""

    def __init__(self, out: Any = None, *, force_rich_live: bool | None = None) -> None:
        self.out = sys.stdout if out is None else out
        is_tty = bool(getattr(self.out, "isatty", lambda: False)())
        self.console = Console(
            file=self.out,
            force_terminal=force_rich_live if force_rich_live is not None else is_tty,
            no_color=not is_tty and not force_rich_live,
            width=110 if not is_tty else None,
        )
        self._live: Live | None = None

    @property
    def is_interactive(self) -> bool:
        return self.console.is_terminal

    def print_line(self, text: str = "", style: str | None = None) -> None:
        if self._live is not None:
            return
        self.console.print(text, style=style, highlight=False)

    def print_status_bar(
        self,
        state: AgentState,
        plan: dict[str, Any],
        hb_status: dict[str, Any],
        *,
        server_online: bool | None = None,
        tps: float = 0.0,
        tps_active: bool = False,
    ) -> None:
        self.console.print(
            build_status_text(
                state,
                plan,
                hb_status,
                server_online=server_online,
                tps=tps,
                tps_active=tps_active,
                max_width=getattr(self.console, "width", None),
            )
        )

    def print_plan(self, plan: dict[str, Any]) -> None:
        w = getattr(self.console, "width", None)
        goal_cap = 55 if (w is not None and w < 80) else 90
        goal = " ".join(str(plan.get("goal") or "(none)").split())[:goal_cap]
        self.console.print(
            Panel(build_plan_table(plan, max_width=w), title=f"Plan: {goal} [{plan.get('status', 'idle')}]", border_style="cyan")
        )

    def print_event(self, ev: Event) -> None:
        if self._live is not None:
            return
        sym, style = _EVENT_STYLE.get(ev.kind, ("·", "white"))
        row = Text("  ")
        row.append(f"[{sym}] ", style=style)
        row.append(ev.message)
        self.console.print(row)

    @contextmanager
    def suspend_live(self):
        """Temporarily pause Live rendering around interactive stdin prompts (e.g. shell Y/n)."""
        live = self._live
        if live is not None:
            live.stop()
        try:
            yield
        finally:
            if live is not None:
                live.start()

    @contextmanager
    def live_exec_view(self, render_fn: Callable[[], Group]):
        """Run a flicker-free Rich Live dashboard during /exec when stdout is a TTY."""
        if not self.is_interactive:
            yield lambda: None
            return
        with Live(
            render_fn(),
            console=self.console,
            refresh_per_second=4,
            transient=False,
        ) as live:
            self._live = live
            try:
                yield lambda: live.update(render_fn())
            finally:
                self._live = None
                self.console.show_cursor(True)

    def watch_detached(
        self,
        *,
        state: AgentState,
        plan_path: str | os.PathLike[str],
        heartbeat_path: str | os.PathLike[str] = DEFAULT_HEARTBEAT_PATH,
        events_path: str | os.PathLike[str] = DEFAULT_EVENTS_PATH,
        poll_seconds: float = 1.0,
        max_polls: int | None = None,
    ) -> None:
        """Attach and render live scrollable progress of a detached daemon until `q` or Ctrl+C."""
        events = read_recent_events(events_path, limit=200)
        offset = Path(events_path).stat().st_size if Path(events_path).is_file() else 0
        view = _WatchViewState()

        def _win_sizes() -> tuple[int, int, int]:
            sz = shutil.get_terminal_size(fallback=(100, 28))
            cols = max(40, sz.columns)
            rows = max(12, sz.lines)
            avail = max(6, rows - 10)
            p_win = max(4, (avail * 55) // 100)
            e_win = max(4, avail - p_win)
            return cols, p_win, e_win

        def _render() -> Group:
            plan = load_plan(plan_path)
            hb = load_heartbeat_status(heartbeat_path)
            online = hb.get("server_online")
            cols, p_win, e_win = _win_sizes()
            mode_lbl = "live" if view.follow else "scrolled"
            hint = f"  [focus:{view.focus} | {mode_lbl}] ↑/↓ or j/k scroll · u/d page · Tab pane · f live · q detach"
            return build_dashboard(
                state,
                plan,
                hb,
                events,
                server_online=bool(online) if online is not None else None,
                max_width=cols,
                plan_max_rows=p_win,
                plan_offset=view.plan_offset,
                events_max_items=e_win,
                events_offset=view.events_offset,
                footer_hint=hint,
            )

        polls = 0
        if not self.is_interactive:
            plan = load_plan(plan_path)
            hb = load_heartbeat_status(heartbeat_path)
            self.console.print(build_dashboard(state, plan, hb, events))
            return

        use_keys = bool(termios is not None and tty is not None and sys.stdin.isatty())
        in_fd = sys.stdin.fileno() if use_keys else None
        orig_termios = None
        if in_fd is not None and termios is not None and tty is not None:
            try:
                orig_termios = termios.tcgetattr(in_fd)
                tty.setcbreak(in_fd)
            except Exception:
                orig_termios = None
                in_fd = None

        self.console.print("  [dim]Attached to background gin (q or Ctrl+C detaches viewer without stopping daemon)[/dim]")
        try:
            with Live(_render(), console=self.console, refresh_per_second=4) as live:
                while (max_polls is None or polls < max_polls) and not view.quit_requested:
                    polls += 1
                    new_evs, offset = tail_events(events_path, offset=offset)
                    if new_evs:
                        events.extend(new_evs)
                        events[:] = events[-200:]
                    live.update(_render())
                    hb = load_heartbeat_status(heartbeat_path)
                    if not hb.get("running"):
                        break
                    deadline_wait = time.monotonic() + max(0.05, float(poll_seconds))
                    while time.monotonic() < deadline_wait and not view.quit_requested:
                        if in_fd is None:
                            time.sleep(min(0.1, max(0.01, deadline_wait - time.monotonic())))
                            continue
                        r, _, _ = select.select([in_fd], [], [], min(0.08, max(0.01, deadline_wait - time.monotonic())))
                        if not r:
                            continue
                        try:
                            raw = os.read(in_fd, 64).decode("utf-8", errors="ignore")
                        except OSError:
                            break
                        if not raw:
                            break
                        plan_now = load_plan(plan_path)
                        _, p_win, e_win = _win_sizes()
                        idx_k = 0
                        while idx_k < len(raw) and not view.quit_requested:
                            key_tok = raw[idx_k]
                            if key_tok == "\x1b" and idx_k + 2 < len(raw) and raw[idx_k + 1] == "[":
                                esc_tail = raw[idx_k + 2 :]
                                if esc_tail.startswith("A"):
                                    key_tok = "up"
                                    idx_k += 3
                                elif esc_tail.startswith("B"):
                                    key_tok = "down"
                                    idx_k += 3
                                elif esc_tail.startswith("5~"):
                                    key_tok = "pgup"
                                    idx_k += 4
                                elif esc_tail.startswith("6~"):
                                    key_tok = "pgdn"
                                    idx_k += 4
                                else:
                                    idx_k += 3
                            else:
                                idx_k += 1
                            apply_watch_key(
                                view,
                                key_tok,
                                plan_total=len(plan_now.get("steps") or []),
                                events_total=len(events),
                                plan_win=p_win,
                                events_win=e_win,
                            )
                        live.update(_render())
        except KeyboardInterrupt:
            self.console.print("\n  [dim]Detached viewer (background daemon continues if running).[/dim]")
        finally:
            if in_fd is not None and orig_termios is not None and termios is not None:
                try:
                    termios.tcsetattr(in_fd, termios.TCSADRAIN, orig_termios)
                except Exception:
                    pass
            self.console.show_cursor(True)
            self.console.print("\n  [dim]Detached viewer (background daemon continues if running).[/dim]")
