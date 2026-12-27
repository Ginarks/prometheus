"""Composable teacher-lens mode (`/teach`) and grounded architectural explanations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from engine.cli_helpers import build_chat_system_prompt
from engine.context import build_repo_map
from engine.fs_ops import resolve_cwd_path
from engine.prompts import VALID_TEACH_MODES, normalize_teach_mode
from engine.router import TIER_CAVEMAN, RouteDecision, get_tier_models


def sync_chat_system_prompt(session: Any) -> None:
    """Refresh static `msgs[0]` when `/teach` or `/incognito` mode changes mid-session."""
    msgs = getattr(getattr(session, "state", None), "msgs", None)
    if not isinstance(msgs, list) or not msgs or msgs[0].get("role") != "system":
        return
    is_incog = bool(getattr(session, "incognito", False) or getattr(session.state, "incognito", False))
    msgs[0]["content"] = build_chat_system_prompt(
        "",
        getattr(session.state, "cwd", "") or "",
        incognito=is_incog,
        teach_mode=getattr(session, "teach_mode", "off"),
    )


def build_teach_query_prompt(topic: str, *, cwd: str = "") -> str:
    """Ground a one-shot `/teach <target>` query in real repo files or PageRank codebase map."""
    clean = (topic or "").strip()
    if not clean:
        return ""
    head = clean.split(maxsplit=1)[0].lstrip("@")
    candidate = head.split(":", 1)[0]
    snippets: list[str] = []
    if cwd and candidate and ("/" in candidate or "." in candidate):
        try:
            target = resolve_cwd_path(candidate, cwd)
            if target.is_file():
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                body = "\n".join(f"{i + 1}: {ln}" for i, ln in enumerate(lines[:140]))
                if len(lines) > 140:
                    body += f"\n... ({len(lines) - 140} more lines; use [tool] read_sym / read for details)"
                snippets.append(f"Inspected `{candidate}` ({len(lines)} lines):\n```text\n{body}\n```")
        except (OSError, ValueError):
            pass
    if cwd and not snippets:
        rmap = build_repo_map(cwd, max_tokens=500, query_text=clean)
        if rmap:
            snippets.append(f"Relevant workspace map:\n{rmap}")

    header = (
        f"[One-shot /teach request] Explain cleanly to help me understand and build mental models for: {clean}\n"
        "Use direct structure: (1) Purpose & entry points, (2) Data/control flow, "
        "(3) Key design choices & trade-offs, (4) Any gotchas to watch out for. "
        "Cite exact inspected files/symbols; read more if needed."
    )
    if snippets:
        return f"{header}\n\n" + "\n\n".join(snippets)
    return header


def emit_post_do_teach_debrief(session: Any, plan: dict[str, Any], res: Any) -> None:
    """Emit a concise post-`/do` architectural debrief when `teach_mode` is active."""
    t_mode = normalize_teach_mode(getattr(session, "teach_mode", "off"))
    if t_mode == "off" or getattr(res, "plan_status", "") != "done":
        return
    chat_fn = getattr(session, "chat_fn", None)
    if chat_fn is None:
        return
    steps = [str(s.get("text") or "").strip() for s in (plan.get("steps") or []) if s.get("status") == "done"]
    files = sorted({str(p) for s in (plan.get("steps") or []) for p in (s.get("files") or []) if str(p).strip()})
    goal = str(plan.get("goal") or "").strip()
    if not goal and not steps:
        return

    models = get_tier_models()
    dec = RouteDecision(
        tier=TIER_CAVEMAN,
        model=models.get(TIER_CAVEMAN, ""),
        wrap_up=True,
        reason="teach-debrief",
        use_tools=False,
    )
    depth_note = (
        "4-6 crisp bullets covering what changed, why those modules interact that way, and 1 thing to verify next"
        if t_mode == "deep"
        else "3 crisp bullets explaining what changed and the key design rationale"
    )
    prompt = (
        f"Provide a short post-run Teacher Debrief ({depth_note}; plain text, NO tool calls).\n"
        f"Goal: {goal[:220]}\n"
        + (f"Steps completed: {'; '.join(steps[:8])}\n" if steps else "")
        + (f"Files touched: {', '.join(files[:12])}\n" if files else "")
    )
    try:
        reply, _ = chat_fn([{"role": "user", "content": prompt}], dec)
    except Exception:
        return
    cleaned = (reply or "").strip()
    if cleaned:
        session._println(f"\n  [teach debrief ({t_mode})]\n" + "\n".join(f"  {ln}" for ln in cleaned.splitlines()))


def handle_teach_cmd(session: Any, arg: str = "") -> None:
    """Handle `/teach [off|brief|deep|status|<topic_or_file>]` without bloating `cli.py`."""
    raw = (arg or "").strip()
    low = raw.lower()
    if not raw or low == "status":
        cur = normalize_teach_mode(getattr(session, "teach_mode", "off"))
        session._println(
            f"  [teach] mode={cur} (valid: {', '.join(VALID_TEACH_MODES)}) | "
            "try `/teach brief`, `/teach deep`, `/teach off`, or `/teach <file|topic>`"
        )
        return

    if low in ("off", "on", "brief", "deep", "normal", "concise", "full", "detailed", "socratic", "0", "1", "true", "false"):
        new_mode = normalize_teach_mode(low)
        session.teach_mode = new_mode
        sync_chat_system_prompt(session)
        save_fn = getattr(session, "save_runtime_settings", None)
        if callable(save_fn):
            save_fn()
        state_desc = {
            "off": "disabled (direct concise replies only)",
            "brief": "brief (`Why / How it works` notes in chat + short /do debrief)",
            "deep": "deep (architecture walkthroughs, trade-offs & check questions)",
        }[new_mode]
        session._println(f"  [teach] -> {new_mode}: {state_desc}")
        return

    # One-shot teaching prompt grounded in the workspace without permanently changing persistent mode.
    grounded = build_teach_query_prompt(raw, cwd=getattr(getattr(session, "state", None), "cwd", "") or "")
    run_turn = getattr(session, "_run_chat_turn", None)
    if callable(run_turn):
        prev_mode = getattr(session, "teach_mode", "off")
        if prev_mode == "off":
            session.teach_mode = "deep"
            sync_chat_system_prompt(session)
        try:
            run_turn(grounded)
        finally:
            if prev_mode == "off":
                session.teach_mode = prev_mode
                sync_chat_system_prompt(session)
    else:
        session._println(grounded)
