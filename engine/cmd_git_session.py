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
    loaded_vars = loaded.get("conv_vars")
    session.state.conv_vars = (
        {str(k): str(v) for k, v in loaded_vars.items()}
        if isinstance(loaded_vars, dict)
        else {}
    )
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
    from engine.ux_actions import actions_for_diff, emit_session_actions

    emit_session_actions(session, actions_for_diff())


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


def collect_context_breakdown(session: ReplSession) -> dict[str, object]:
    """Compute token budget buckets, pinned files, KV cache state, and session spend telemetry."""
    import json
    from engine.chat_client import get_llama_ctx
    from engine.repl_turns import build_pinned_files_context
    from engine.router import estimate_tokens
    from engine.tool_registry import build_openai_tool_schemas

    msgs = list(getattr(session.state, "msgs", None) or [])
    sys_msg = msgs[0] if msgs and msgs[0].get("role") == "system" else None
    sys_content = str(sys_msg.get("content") or "") if sys_msg else ""

    base_sys_txt = sys_content
    mem_state_txt = ""
    if "# memory.md" in sys_content:
        head, _, tail = sys_content.partition("# memory.md")
        base_sys_txt = head.strip()
        mem_state_txt = ("# memory.md" + tail).strip()

    sys_toks = (len(base_sys_txt) + 24) // 3 if base_sys_txt else 0
    mem_toks = (len(mem_state_txt) + 24) // 3 if mem_state_txt else 0

    history_msgs = msgs[1:] if sys_msg is not None else msgs
    history_toks = estimate_tokens(history_msgs)

    pinned_refs = list(getattr(session.state, "pinned_files", None) or [])
    cwd = getattr(session.state, "cwd", "") or ""
    pinned_blk = build_pinned_files_context(pinned_refs, cwd=cwd) if pinned_refs else ""
    pinned_toks = (len(pinned_blk) + 24) // 3 if pinned_blk else 0

    extra_tools = getattr(session, "extra_tools", None)
    schemas = build_openai_tool_schemas(include_extras=bool(extra_tools)) if extra_tools is not None else build_openai_tool_schemas()
    schema_toks = len(json.dumps(schemas, ensure_ascii=False)) // 3 if schemas else 0

    total_used = sys_toks + mem_toks + history_toks + pinned_toks + schema_toks
    from engine.remote import resolve_session_ctx_limit

    ctx_limit, ctx_meta = resolve_session_ctx_limit(session)
    pct = (total_used / ctx_limit * 100.0) if ctx_limit > 0 else 0.0
    compact_pct = int(getattr(session, "ctx_compact_pct", 65) or 65)

    eff_online = str(getattr(session, "online_mode", "offline") or "offline").strip().lower()
    bal_cur = getattr(session, "_remote_balance_usd", None)
    bal_start = getattr(session, "_remote_start_balance_usd", None)
    spent_usd = max(0.0, float(bal_start) - float(bal_cur)) if (bal_cur is not None and bal_start is not None) else None

    from engine.chat_client import get_prompt_cache_stats

    cache_stats = get_prompt_cache_stats()

    return {
        "online_mode": eff_online,
        "kv_static": True,
        "ctx_limit": int(ctx_limit),
        "ctx_meta": ctx_meta,
        "compact_pct": compact_pct,
        "total_tokens": total_used,
        "used_pct": pct,
        "system_tokens": sys_toks,
        "memory_tokens": mem_toks,
        "pinned_count": len(pinned_refs),
        "pinned_refs": pinned_refs,
        "pinned_tokens": pinned_toks,
        "history_count": len(history_msgs),
        "history_tokens": history_toks,
        "schema_count": len(schemas),
        "schema_tokens": schema_toks,
        "stream_tokens": int(getattr(session, "_stream_tokens", 0) or 0),
        "balance_usd": bal_cur,
        "spent_usd": spent_usd,
        "cache_stats": cache_stats,
    }


def handle_context_cmd(session: ReplSession, arg: str = "") -> None:
    """Display context-window token breakdown, KV prefix cache status, and session cost."""
    from rich import box
    from rich.table import Table

    stats = collect_context_breakdown(session)
    ctx_limit = int(stats["ctx_limit"])
    total_toks = int(stats["total_tokens"])
    used_pct = float(stats["used_pct"])
    kv_label = "static msgs[0] (KV cache ON)" if stats["kv_static"] else "dynamic per-turn (local)"
    cs = stats.get("cache_stats") or {}
    if cs.get("hit_rate") is not None:
        kv_label += f" · hit={cs['hit_rate'] * 100.0:.1f}% ({cs['cache_read']:,}/{cs['total_prompt']:,} tok)"
    ctx_meta = stats.get("ctx_meta") or {}
    ctx_note = ""
    if int(ctx_meta.get("model_ctx") or 0) > 0:
        m_ctx = int(ctx_meta["model_ctx"])
        if ctx_meta.get("source") == "remote_capped":
            ctx_note = f" | cap={ctx_limit:,}/{m_ctx:,}"
        elif ctx_meta.get("source") == "hybrid_local_safe":
            ctx_note = f" | hybrid local-safe (model={m_ctx:,})"
        else:
            ctx_note = f" | model_ctx={m_ctx:,}"

    bal_txt = f"${stats['balance_usd']:.2f}" if stats["balance_usd"] is not None else "n/a"
    spent_txt = f"${stats['spent_usd']:.4f}" if stats["spent_usd"] is not None else "$0.0000"

    if session.async_term is not None or session.ui.is_interactive:
        tbl = Table(
            title=f"Context & Cost ({total_toks:,} / {ctx_limit:,} tok · {used_pct:.1f}% · compact@{stats['compact_pct']}%)",
            box=box.ROUNDED,
            border_style="cyan",
            expand=True,
        )
        tbl.add_column("Bucket", style="bold cyan", no_wrap=True)
        tbl.add_column("Items", justify="right", width=10)
        tbl.add_column("Est. Tokens", justify="right", width=12)
        tbl.add_column("Share", justify="right", width=8)

        denom = max(1, ctx_limit or total_toks or 1)
        rows = [
            ("System prompt", "1", int(stats["system_tokens"])),
            ("Memory & state", "2 files", int(stats["memory_tokens"])),
            ("Pinned files (/pin)", str(stats["pinned_count"]), int(stats["pinned_tokens"])),
            ("Chat history", f"{stats['history_count']} msgs", int(stats["history_tokens"])),
            ("Tool schemas", f"{stats['schema_count']} tools", int(stats["schema_tokens"])),
        ]
        for label, items, toks in rows:
            tbl.add_row(label, items, f"{toks:,}", f"{toks / denom * 100.0:.1f}%")
        session._print_renderable(tbl)
        session._println(
            f"  [cost] route={stats['online_mode']}{ctx_note} | cache={kv_label} | "
            f"streamed={stats['stream_tokens']} tok | balance={bal_txt} | session_spent={spent_txt}"
        )
        return

    session._println(
        f"  [context] total={total_toks}/{ctx_limit} tok ({used_pct:.1f}%, compact@{stats['compact_pct']}%{ctx_note}) | cache={kv_label}"
    )
    session._println(
        f"  [buckets] system={stats['system_tokens']} | mem+state={stats['memory_tokens']} | "
        f"pinned({stats['pinned_count']})={stats['pinned_tokens']} | "
        f"history({stats['history_count']})={stats['history_tokens']} | "
        f"schemas({stats['schema_count']})={stats['schema_tokens']}"
    )
    session._println(
        f"  [cost] route={stats['online_mode']} | streamed={stats['stream_tokens']} tok | "
        f"balance={bal_txt} | session_spent={spent_txt}"
    )


def handle_pin_cmd(session: ReplSession, arg: str = "", *, action: str = "pin") -> None:
    """Pin/unpin @file[:L1-L20] refs across turns cleanly (`/pin`, `/add`, `/drop`)."""
    from engine.repl_turns import _parse_at_ref_range, render_at_text_ref

    pins: list[str] = list(getattr(session.state, "pinned_files", None) or [])
    raw = (arg or "").strip()
    parts = raw.split(None, 1)
    head = parts[0].lower() if parts else ""
    rest = parts[1].strip() if len(parts) > 1 else ""

    if action in ("drop", "unpin"):
        target = raw.lstrip("@")
        if not target:
            session._println("  [pin] usage: /drop <@file|index|all>")
            return
        head = "drop"
        rest = target
    elif not raw or head in ("ls", "list", "status"):
        if not pins:
            session._println("  [pin] no pinned files (use /pin @path/to/file.py or /pin @file#L1-L60)")
            return
        cwd = getattr(session.state, "cwd", "") or ""
        session._println(f"  [pin] {len(pins)} pinned ref(s):")
        for idx, ref in enumerate(pins, 1):
            blk = render_at_text_ref(ref, cwd=cwd, label="Pinned", max_lines=120, max_chars=3600)
            tok = (len(blk) // 3) if blk else 0
            session._println(f"    {idx}. @{ref} (~{tok} tok)")
        return

    if head in ("clear", "reset") or (head == "drop" and rest.lower() in ("all", "*")):
        session.state.pinned_files = []
        session._println(f"  [pin] cleared {len(pins)} pinned file(s)")
        return

    if head in ("drop", "rm", "del", "unpin"):
        target = rest.lstrip("@").strip()
        if not target:
            session._println("  [pin] usage: /pin drop <@file|index|all>")
            return
        new_pins = list(pins)
        if target.isdigit():
            idx = int(target) - 1
            if 0 <= idx < len(new_pins):
                removed = new_pins.pop(idx)
                session.state.pinned_files = new_pins
                session._println(f"  [pin] dropped @{removed}")
                return
        filtered = [p for p in new_pins if p != target]
        if len(filtered) == len(new_pins):
            session._println(f"  [pin] not pinned: @{target}")
            return
        session.state.pinned_files = filtered
        session._println(f"  [pin] dropped @{target}")
        return

    # Support adding multiple space-separated @file refs in one command.
    tokens = [t.strip().lstrip("@") for t in raw.split() if t.strip().lstrip("@")]
    cwd = getattr(session.state, "cwd", "") or ""
    added: list[str] = []
    for ref in tokens:
        if len(pins) >= 8:
            session._println("  [pin] limit reached (max 8 pinned files); drop one first with /pin drop <file>")
            break
        file_part, _, _ = _parse_at_ref_range(ref)
        blk = render_at_text_ref(ref, cwd=cwd, label="Pinned", max_lines=120, max_chars=3600)
        if not blk:
            session._println(f"  [pin] cannot pin '{ref}' (missing, binary, or non-text file)")
            continue
        if ref not in pins:
            pins.append(ref)
            added.append(f"@{ref} (~{len(blk) // 3} tok)")
    session.state.pinned_files = pins
    if added:
        session._println(f"  [✓] pinned {', '.join(added)} ({len(pins)}/8 active)")
    elif tokens:
        session._println(f"  [pin] unchanged ({len(pins)}/8 active)")


def handle_var_cmd(session: ReplSession, arg: str = "") -> None:
    """Manage conversation-scoped Lego-brick variables (`/var [NAME=value | unset NAME | clear]`)."""
    from engine.conv_vars import dispatch_native_var

    raw = (arg or "").strip()
    cmd = f"[tool] var {raw}".strip() if raw else "[tool] var"
    out = dispatch_native_var(cmd, state=session.state) or ""
    for line in out.splitlines():
        session._println(f"  {line}")


def handle_toolbox_cmd(session: ReplSession, arg: str = "") -> None:
    """Inspect or switch active modular Toolboxes (`/toolbox [auto|all|coding|creative_3d|vision|web|memory|research|swarm]`)."""
    from engine.toolboxes import (
        estimate_toolbox_tokens,
        format_toolbox_catalog,
        parse_toolbox_spec,
    )

    raw = (arg or "").strip()
    if not raw or raw.lower() in ("ls", "list", "status", "show"):
        cur = str(getattr(session.state, "active_toolbox", "auto") or "auto")
        for ln in format_toolbox_catalog(cur).splitlines():
            session._println(f"  {ln}")
        return
    names, err = parse_toolbox_spec(raw)
    if err:
        session._println(f"  [toolbox] error: {err}")
        return
    spec = ",".join(names)
    session.state.active_toolbox = spec
    cnt, tok = estimate_toolbox_tokens(spec)
    all_n, all_tok = estimate_toolbox_tokens("all")
    saved = max(0, all_tok - tok)
    session._println(
        f"  [toolbox] active={spec} ({cnt}/{all_n} tools, ~{tok} tok"
        + (f", saves ~{saved} tok/turn" if saved > 0 else "")
        + ")"
    )


def handle_prior_art_cmd(session: ReplSession, arg: str = "") -> None:
    """Search offline Philosopher's Stone corpus ($0) + opt-in VPN-guarded Stack Overflow / GitHub."""
    from engine.prior_art import native_prior_art

    out = native_prior_art(
        arg,
        cwd=getattr(session.state, "cwd", None),
        online_mode=str(getattr(session, "online_mode", "offline") or "offline"),
        require_vpn=str(getattr(session, "require_vpn", "mullvad") or "mullvad"),
    )
    for ln in out.splitlines():
        session._println(f"  {ln}")


def handle_codemap_cmd(session: ReplSession, arg: str = "") -> None:
    """Display a PageRank codebase map or regenerate `docs/CODEMAP.md` (`/codemap [query|--regen]`)."""
    from pathlib import Path
    from engine.context import build_repo_map
    from engine.remote import resolve_session_ctx_limit
    from gintools.mapgen import render_markdown, scan_modules

    cwd = getattr(getattr(session, "state", None), "cwd", "") or "."
    raw = (arg or "").strip()
    if raw in ("--regen", "regen", "--write", "write"):
        root = Path(cwd).expanduser().resolve()
        out = root / "docs" / "CODEMAP.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        idx = scan_modules(root)
        out.write_text(render_markdown(idx), encoding="utf-8")
        idx = scan_modules(root)
        out.write_text(render_markdown(idx), encoding="utf-8")
        st = idx["stats"]
        session._println(
            f"  [codemap] wrote {out} ({st['files']} files, {st['py_files']} .py, "
            f"{st['symbols']} symbols, {st['edges']} edges)"
        )
        return

    ctx_limit, _ = resolve_session_ctx_limit(session)
    budget = 1400 if ctx_limit >= 65536 else 900
    rmap = build_repo_map(cwd, max_tokens=budget, query_text=raw)
    if not rmap:
        session._println(f"  [codemap] no indexed source files under {cwd}")
        return
    session._println(f"  [codemap] {cwd}" + (f" (query='{raw}')" if raw else ""))
    for ln in rmap.splitlines():
        session._println(f"  {ln}")


def handle_palette_cmd(session: ReplSession, arg: str = "") -> None:
    """Search 100% of Prometheus workflows, commands, subcommands & settings (`/palette [@cat|query]`, `/k`)."""
    from engine.ux_actions import (
        PALETTE_CATEGORIES,
        QuickAction,
        all_palette_entries,
        palette_category_counts,
        search_palette,
        set_session_actions,
    )

    query = (arg or "").strip()
    total_indexed = len(all_palette_entries(session=session))
    hits = search_palette(query, limit=8, session=session)
    if not hits:
        session._println(f"  [palette] no entries matched '{query}' (try `/k @3d`, `/k @settings`, or `/k` to browse all {total_indexed})")
        return
    hdr = (
        f"Command Palette — '{query}' ({len(hits)} shown / {total_indexed} indexed)"
        if query
        else f"Command Palette ({total_indexed} indexed · Alt+P / Ctrl+G / Space Space)"
    )
    session._println(f"  [{hdr}]")
    bound: list[QuickAction] = []
    for idx, ent in enumerate(hits, 1):
        session._println(f"    /{idx}  [{ent.category:<8}] {ent.title}")
        session._println(f"         -> {ent.command}")
        bound.append(QuickAction(label=ent.title[:24], command=ent.command, hint=ent.category))
    set_session_actions(session, bound)
    if not query:
        counts = palette_category_counts(session=session)
        cats_line = " · ".join(f"@{c.lower()}({counts.get(c, 0)})" for c in PALETTE_CATEGORIES if counts.get(c, 0))
        session._println(f"  [cats] {cats_line}")
    session._println("  [tip] run via /1../8, Alt+1..4, or <Space>1..4 · filter by @3d/@vision/@privacy/@settings · Alt+P live picker")


def handle_actions_cmd(session: ReplSession, arg: str = "") -> None:
    """List or trigger active contextual quick actions (`/actions [1-9]`, `/next [1-9]`)."""
    from engine.ux_actions import QuickAction, resolve_quick_action

    raw = (arg or "").strip()
    if raw:
        act = resolve_quick_action(session, raw)
        if act is None:
            session._println(f"  [actions] no quick action in slot '{raw}' (run `/actions` to list)")
            return
        session._println(f"  [next -> {act.label}] {act.command}")
        session.handle_line(act.command)
        return
    actions: list[QuickAction] = list(getattr(session, "quick_actions", None) or [])
    if not actions:
        session._println("  [actions] no contextual actions queued yet (try `/palette`, `/3d`, `/img`, `/see`, `/plan`, or `/diff`)")
        return
    session._println("  [actions] run via /1../9, Alt+1..4, or Vim <Space>1..4:")
    for idx, act in enumerate(actions, 1):
        session._println(f"    /{idx}  {act.label:<16} -> {act.command}")
