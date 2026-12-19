"""Rich terminal UI, live plan/heartbeat dashboard, and readline completion."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
import os
from pathlib import Path
import sys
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
from engine.events import DEFAULT_EVENTS_PATH, Event, read_recent_events, tail_events
from engine.heartbeat import DEFAULT_HEARTBEAT_PATH, load_heartbeat_status
from engine.router import resolve_tier_name

DEFAULT_HISTORY_PATH = DATA_DIR / ".cli_history"

SLASH_COMMANDS: tuple[str, ...] = (
    "/autonomy",
    "/sandbox",
    "/prefer",
    "/spec",
    "/auto-test",
    "/plan",
    "/exec",
    "/step",
    "/cancel",
    "/stop",
    "/img",
    "/3d",
    "/see",
    "/preview",
    "/open",
    "/voice",
    "/vim",
    "/keymap",
    "/doctor",
    "/setup",
    "/settings",
    "/mcp",
    "/heartbeat",
    "/bg",
    "/attach",
    "/watch",
    "/cwd",
    "/undo",
    "/worktree",
    "/diff",
    "/commit",
    "/history",
    "/resume",
    "/compact",
    "/model",
    "/fast",
    "/caveman",
    "/best",
    "/auto",
    "/health",
    "/thoughts",
    "/verbose",
    "/status",
    "/reset",
    "/help",
    "/quit",
)

_SUBCOMMAND_OPTIONS: dict[str, tuple[str, ...]] = {
    "/autonomy": ("cautious", "autonomous", "unleashed"),
    "/sandbox": ("bwrap", "off", "status"),
    "/prefer": ("default", "balanced", "gpu", "cpu", "cpu-only", "status"),
    "/spec": ("default", "ngram", "ngram-strict", "ngram-cache", "ngram-simple", "off", "status"),
    "/auto-test": ("on", "off", "status"),
    "/exec": ("loop", "--until-done"),
    "/preview": ("auto", "kitty", "iterm2", "sixel", "blocks", "off"),
    "/settings": (
        "all",
        "ui",
        "model",
        "exec",
        "voice",
        "save",
        "reset",
        "keymap",
        "auto_preview",
        "preview_max_cols",
        "preview_max_rows",
        "diff_critic",
        "static_lint",
        "max_subturns",
        "max_chat_subturns",
        "ctx_compact_pct",
        "chat_timeout",
        "voice_vad",
        "voice_silence_sec",
        "voice_max_sec",
        "tts_voice",
    ),
    "/vim": ("on", "off", "status"),
    "/keymap": ("standard", "vim", "status"),
    "/model": ("auto", "fast", "caveman", "best"),
    "/setup": ("refresh",),
    "/heartbeat": ("start", "stop", "pause", "resume", "wake", "status", "auto"),
    "/bg": ("start", "stop", "status", "attach"),
    "/thoughts": ("on", "off"),
    "/verbose": ("on", "off"),
    "/undo": ("list",),
    "/worktree": ("start", "status", "diff", "apply", "drop"),
    "/resume": ("latest",),
    "/mcp": ("status", "tools", "reload"),
}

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


_HELP_ROWS: tuple[tuple[str, str, str], ...] = (
    ("Plan & Exec", "/plan [goal]", "Show plan, save pasted list, or break goal into steps"),
    ("Plan & Exec", "/exec [loop] [N]", "Run active steps (loop until done; default max 50 cycles)"),
    ("Plan & Exec", "/step  |  /cancel", "Run 1 step  |  cancel active background task"),
    ("Plan & Exec", "/status", "Dashboard: status bar, plan checklist, and recent activity"),
    ("Policy & Dir", "/autonomy <mode>", "Switch between cautious, autonomous, and unleashed"),
    ("Policy & Dir", "/sandbox [bwrap|off]", "Toggle bubblewrap (bwrap) read-only filesystem sandbox"),
    ("Policy & Dir", "/auto-test [on|off]", "Auto-run matching unittest/pytest targets after Python edits"),
    ("Policy & Dir", "/undo [list|N]", "Revert files touched by the last step/turn (or list snapshots)"),
    ("Policy & Dir", "/worktree [cmd]", "Isolate edits in a detached git worktree (start|diff|apply|drop)"),
    ("Policy & Dir", "/cwd [path]", "Show or change working directory"),
    ("Policy & Dir", "/diff  |  /commit [msg]", "Show colored git diff  |  draft & commit changes cleanly"),
    ("Creative", "/img <prompt> [| out.png]", "Generate 2D image via sd-cli or ComfyUI (yields LLM VRAM)"),
    ("Creative", "/3d <prompt> [| out.glb]", "Text/Image -> textured 3D mesh (Hunyuan3D or blender:<prompt>)"),
    ("Creative", "/see <img_path> [| q]", "Inspect an image or 3D preview via multimodal vision"),
    ("Creative", "/preview [path|mode]", "Inline terminal preview (kitty/iterm2/sixel/blocks) or set mode"),
    ("Creative", "/open [path]", "Open latest (or specified) generated image/preview in viewer"),
    ("Creative", "/voice [seconds]", "Dictate prompt locally via whisper.cpp STT (default 5s)"),
    ("Routing", "/model | /fast | /best | /auto", "Switch model tier (/fast=xs, /caveman, /best=xl, or /auto)"),
    ("Routing", "/prefer [gpu|balanced|cpu|cpu-only]", "Auto-size --n-cpu-moe, force 100% CPU, or use .env default"),
    ("Routing", "/spec [ngram|ngram-cache|off]", "Toggle lossless prompt-lookup speculative decoding"),
    ("Routing", "/health | /doctor | /setup", "Server health | preflight report | auto-detect local stack"),
    ("Background", "/heartbeat [cmd]", "start | stop | pause | resume | wake | auto | status | <sec>"),
    ("Background", "/bg [cmd]  |  /attach", "Manage persistent daemon (start|stop|status|attach)"),
    ("Session", "/settings [group|key val]", "View/set all 24 granular knobs (ui|model|exec|voice|save|reset)"),
    ("Session", "/vim [on|off] | /keymap", "Toggle modal Vim editing & ,s/,d/,p/,v/,c shortcuts"),
    ("Session", "/s /d /p /o /v /c /m /e", "Lazy 1-letter shortcuts: status/diff/preview/open/voice/commit/model/exec"),
    ("Session", "/mcp [status|tools|reload]", "Inspect or reload stdio MCP tool servers from config.toml"),
    ("Session", "/history | /resume | /compact", "Browse/resume saved chats or compact older context"),
    ("Session", "/thoughts | /verbose [on|off]", "Toggle model thinking stream and routing debug lines"),
    ("Session", "/reset  |  /quit", "Reset session flags/history  |  exit cleanly"),
)


def build_help_panel() -> Panel:
    """Build a scannable grouped Rich Panel listing CLI commands."""
    cfg = load_runtime_config()
    table = Table(expand=True, box=None, padding=(0, 1), show_header=False)
    table.add_column("group", style="dim cyan", width=13, no_wrap=True)
    table.add_column("command", style="bold white", width=30, no_wrap=True)
    table.add_column("desc", style="white")
    for group, cmd, desc in _HELP_ROWS:
        table.add_row(group, cmd, desc)
    return Panel(table, title=f"[bold cyan]{cfg.app_title} {cfg.version_label} Commands[/bold cyan]", box=box.ROUNDED, border_style="cyan", padding=(0, 1))


def build_settings_panel(
    settings_data: dict[str, Any],
    settings_path: Path,
    *,
    effective_proto: str = "blocks",
    group: str = "all",
) -> Panel:
    """Render grouped granular permanent settings table with save location."""
    from core.settings import SETTINGS_GROUPS

    table = Table(expand=True, box=None, padding=(0, 1), show_header=False)
    table.add_column("key", style="bold cyan", width=18, no_wrap=True)
    table.add_column("value", style="bold white", width=16)
    table.add_column("hint", style="dim")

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
        "chat_timeout": "HTTP stream timeout seconds (5..600)",
        "ctx_compact_pct": "auto-compact context at % full (35..90)",
        "autonomy": "cautious | autonomous | unleashed",
        "auto_test": "run related tests after edits",
        "diff_critic": "block accidental TODO / NotImplementedError stubs",
        "static_lint": "run ruff/tsc/cargo fast checks before done",
        "max_subturns": "max actions per /exec step (1..30)",
        "max_chat_subturns": "max chained tools per chat turn (1..30)",
        "voice_vad": "auto-stop recording on trailing silence",
        "voice_silence_sec": "trailing silence seconds before stop (0.4..5.0)",
        "voice_max_sec": "max voice capture seconds (3..60)",
        "tts_voice": "auto | male | female | off",
    }

    sel_groups = [group] if group in SETTINGS_GROUPS else list(SETTINGS_GROUPS)
    for gname in sel_groups:
        table.add_row(f"[bold magenta][{gname}][/bold magenta]", "", f"[dim]/settings {gname}[/dim]")
        for key in SETTINGS_GROUPS[gname]:
            val = settings_data.get(key)
            disp = str(val) if val not in ("", None) else "(auto)"
            table.add_row(f"  {key}", disp, hints.get(key, ""))
    return Panel(
        table,
        title=f"[bold cyan]Permanent Settings ({group})[/bold cyan]",
        subtitle=f"[dim]{settings_path} | tip: /settings <key> <val> | /settings reset[/dim]",
        box=box.ROUNDED,
        border_style="cyan",
        padding=(0, 1),
    )


def build_welcome_panel(
    state: AgentState,
    cfg: GinConfig,
    *,
    server_online: bool | None = None,
    preview_proto: str = "blocks",
    max_width: int | None = None,
) -> Panel:
    """Build a crisp startup banner card for interactive TTY sessions."""
    hdr = Text()
    hdr.append(f" {cfg.agent_name} ", style="bold white on blue")
    hdr.append(f" {cfg.app_title} {cfg.version_label} ", style="bold cyan")
    if server_online is True:
        hdr.append("● LLM ready", style="bold green")
    elif server_online is False:
        hdr.append("○ LLM offline (autostart/URL ready)", style="yellow")
    hdr.append(f"  │  preview: ", style="dim")
    hdr.append(preview_proto, style="cyan")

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

    tips = Text("Try: /plan <goal>  •  /3d <prompt>  •  /img <prompt>  •  /preview  •  /settings  •  /help", style="dim")
    w_cap = max(50, int(max_width) - 2) if max_width else None
    return Panel(
        Group(hdr, meta, tips),
        box=box.ROUNDED,
        border_style="bright_blue",
        padding=(0, 1),
        width=w_cap,
    )


def format_plain_help() -> str:
    """Compact plain-text command reference for non-interactive runs."""
    cfg = load_runtime_config()
    lines = [f"  {cfg.app_title} {cfg.version_label} Commands:"]
    for _group, cmd, desc in _HELP_ROWS:
        lines.append(f"    {cmd:<30} {desc}")
    return "\n".join(lines)


def setup_readline(history_path: str | os.PathLike[str] = DEFAULT_HISTORY_PATH) -> Callable[[], None]:
    """Configure readline command history and slash-command completion; return save callback."""
    try:
        import readline
    except ImportError:
        return lambda: None

    hist_file = Path(history_path).expanduser()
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
        stripped = buf.lstrip()
        if " " in stripped:
            head = stripped.split(maxsplit=1)[0].lower()
            opts = _SUBCOMMAND_OPTIONS.get(head, ())
            matches = [o for o in opts if o.startswith(text)]
        else:
            matches = [cmd for cmd in SLASH_COMMANDS if cmd.startswith(text)]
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

    tier = resolve_tier_name(state.active_server_model) or "-"
    if not compact:
        t.append("tier:", style="dim")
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


def build_plan_table(plan: dict[str, Any], *, max_width: int | None = None) -> Table:
    """Render plan.json steps as a width-adaptive, depth-indented Rich Table."""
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

    for st in steps:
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
    return table


def build_events_panel(events: Sequence[Event], max_items: int = 8) -> Panel:
    """Render recent structured events in a compact Rich Panel."""
    lines: list[Text] = []
    for ev in list(events)[-max_items:]:
        sym, style = _EVENT_STYLE.get(ev.kind, ("·", "white"))
        ts_short = ev.ts[11:19] if len(ev.ts) >= 19 else ev.ts
        row = Text()
        row.append(f"{ts_short} ", style="dim")
        row.append(f"[{sym}] ", style=style)
        row.append(ev.message[:140])
        lines.append(row)
    body = Group(*lines) if lines else Text("No activity yet.", style="dim")
    return Panel(body, title="[bold blue]Activity[/bold blue]", box=box.ROUNDED, border_style="blue", padding=(0, 1))


def build_dashboard(
    state: AgentState,
    plan: dict[str, Any],
    hb_status: dict[str, Any],
    events: Sequence[Event],
    *,
    server_online: bool | None = None,
    tps: float = 0.0,
    tps_active: bool = False,
    max_width: int | None = None,
) -> Group:
    """Combine status bar, plan checklist, and recent activity into one width-adaptive Rich renderable."""
    w = max_width
    status_bar = build_status_text(
        state,
        plan,
        hb_status,
        server_online=server_online,
        tps=tps,
        tps_active=tps_active,
        max_width=w,
    )
    goal_cap = 55 if (w is not None and w < 80) else 90
    goal = " ".join(str(plan.get("goal") or "(none)").split())[:goal_cap]
    plan_panel = Panel(
        build_plan_table(plan, max_width=w),
        title=f"[bold cyan]Plan: {goal}[/bold cyan]",
        box=box.ROUNDED,
        border_style="cyan",
        padding=(0, 1),
    )
    events_panel = build_events_panel(events, max_items=8)
    return Group(Panel(status_bar, padding=(0, 0), box=box.ROUNDED, border_style="bright_black"), plan_panel, events_panel)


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
        """Attach and render live progress of a detached headless heartbeat daemon until Ctrl+C."""
        events = read_recent_events(events_path, limit=12)
        offset = Path(events_path).stat().st_size if Path(events_path).is_file() else 0

        def _render() -> Group:
            plan = load_plan(plan_path)
            hb = load_heartbeat_status(heartbeat_path)
            online = hb.get("server_online")
            return build_dashboard(
                state,
                plan,
                hb,
                events,
                server_online=bool(online) if online is not None else None,
            )

        polls = 0
        if not self.is_interactive:
            plan = load_plan(plan_path)
            hb = load_heartbeat_status(heartbeat_path)
            self.console.print(build_dashboard(state, plan, hb, events))
            return

        self.console.print("  [dim]Attached to background gin (Ctrl+C detaches viewer without stopping daemon)[/dim]")
        try:
            with Live(_render(), console=self.console, refresh_per_second=2) as live:
                while max_polls is None or polls < max_polls:
                    polls += 1
                    new_evs, offset = tail_events(events_path, offset=offset)
                    if new_evs:
                        events.extend(new_evs)
                        events[:] = events[-20:]
                    live.update(_render())
                    hb = load_heartbeat_status(heartbeat_path)
                    if not hb.get("running"):
                        break
                    time.sleep(poll_seconds)
        except KeyboardInterrupt:
            self.console.print("\n  [dim]Detached viewer (background daemon continues if running).[/dim]")
