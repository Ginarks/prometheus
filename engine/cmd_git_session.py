"""Slash command handlers for git diff/commit, session history/resume/compact, and MCP servers."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cli import ReplSession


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
    from core.sessions import load_chat_session

    target = (arg or "latest").strip()
    if target.lower() in ("?", "list", "ls", "help"):
        handle_history_cmd(session, "")
        return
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
