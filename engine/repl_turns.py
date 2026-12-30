"""Extracted chat turn, planner generation, and blocker recovery loops for ReplSession."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
import re
import time
from typing import Any

from core.sessions import compact_conversation_messages
from core.state import AgentState, BASE_DIR, _now_iso, load_plan, save_plan
from engine.adapters import ChatInterrupted, LlamaChatError, get_llama_ctx
from engine.context import estimate_tokens
from engine.fs_ops import before_write_hook, resolve_cwd_path
from engine.cli_helpers import (
    build_chat_system_prompt,
    format_tool_preview,
    get_planner_system_prompt,
    get_replanner_system_prompt,
    parse_plan_response,
    parse_plan_steps,
    prune_filler_plan_steps,
    reset_web_budget_safe,
)
from engine.context import build_workspace_snapshot, build_workspace_symbol_map, compact_subturns, estimate_tokens
from engine.executor import has_tool_failure, has_unexecuted_tool_call
from engine.hooks import load_project_instructions
from engine.router import RouteDecision
from engine.server import ServerError

_STREAM_XML_START_RE = re.compile(r"<\s*(?:tool_call|function=|invoke)\b", re.IGNORECASE)
_STREAM_XML_CLOSE_RE = re.compile(r"</\s*(?:tool_call|function|invoke)\s*>", re.IGNORECASE)
_STREAM_XML_JUNK_RE = re.compile(r"</?(?:tool_call|function|parameter|invoke)[^>]*>", re.IGNORECASE)
_STREAM_TOOL_LINE_RE = re.compile(
    r"^\s*`?\s*\[(?:tool|run|read|ls|grep|cd|workdir|web|fetch|lookup|pdf-fetch|"
    r"note|remember|recall|forget|inv|see|speak|match|img|find|replace)\b",
    re.IGNORECASE,
)
_STREAM_INLINE_TOOL_RE = re.compile(r"(?:^|\s)`?\[(?:tool|write|append|edit|run)\]\s+", re.IGNORECASE)
_STREAM_BLOCK_START_RE = re.compile(r"^\s*`?\s*\[(?:write|append|edit|run)\b", re.IGNORECASE)


class ChatStreamFilter:
    """Suppress raw tool/XML call blocks from live chat streaming unless verbose."""

    def __init__(
        self,
        emit_fn: Callable[[str], None],
        *,
        verbose_fn: Callable[[], bool] | None = None,
        flush_fn: Callable[[], None] | None = None,
    ) -> None:
        self.emit_fn = emit_fn
        self.verbose_fn = verbose_fn or (lambda: False)
        self.flush_fn = flush_fn
        self._partial = ""
        self._in_xml_tool = False
        self._in_block_tool = False

    def _filter_line(self, line: str) -> str | None:
        """Return filtered text to emit for line, or None to suppress it."""
        if self.verbose_fn():
            return line
        s = line.strip()
        low = s.lower()

        if self._in_xml_tool:
            m_close = _STREAM_XML_CLOSE_RE.search(line)
            if m_close:
                self._in_xml_tool = False
                after = _STREAM_XML_JUNK_RE.sub("", line[m_close.end() :]).strip()
                return after if after else None
            return None

        if self._in_block_tool:
            if s == "END":
                self._in_block_tool = False
                return None
            if _STREAM_TOOL_LINE_RE.match(s):
                self._in_block_tool = False
                return None
            return None

        m_xml = _STREAM_XML_START_RE.search(line)
        if m_xml:
            prefix = line[: m_xml.start()].rstrip()
            rest = line[m_xml.start() :]
            if not _STREAM_XML_CLOSE_RE.search(rest):
                self._in_xml_tool = True
            return prefix if prefix else None

        if "</tool_call>" in low or "</function>" in low or "</invoke>" in low:
            cleaned = _STREAM_XML_JUNK_RE.sub("", line).rstrip()
            return cleaned if cleaned.strip() else None

        if _STREAM_BLOCK_START_RE.match(s):
            self._in_block_tool = True
            return None

        if _STREAM_TOOL_LINE_RE.match(s) or s == "END":
            return None

        m_inline = _STREAM_INLINE_TOOL_RE.search(line)
        if m_inline:
            prefix = line[: m_inline.start()].rstrip()
            if "[write]" in m_inline.group(0).lower() or "[edit]" in m_inline.group(0).lower() or "[append]" in m_inline.group(0).lower() or "[run]" in m_inline.group(0).lower():
                self._in_block_tool = True
            return prefix if prefix else None

        return line

    def feed(self, delta: str) -> None:
        if not delta:
            return
        if self.verbose_fn():
            if self._partial:
                self.emit_fn(self._partial + delta)
                self._partial = ""
            else:
                self.emit_fn(delta)
            return
        self._partial += delta
        while "\n" in self._partial:
            line, self._partial = self._partial.split("\n", 1)
            filtered = self._filter_line(line)
            if filtered is not None:
                self.emit_fn(filtered + "\n")

    def flush(self) -> None:
        if self._partial:
            rem = self._partial
            self._partial = ""
            filtered = self._filter_line(rem)
            if filtered is not None:
                self.emit_fn(filtered)
        self._in_xml_tool = False
        self._in_block_tool = False
        if self.flush_fn is not None:
            self.flush_fn()


def _flush_session_stream(session: Any) -> None:
    if hasattr(session, "_flush_chat_stream"):
        session._flush_chat_stream()
    else:
        term = getattr(session, "async_term", None)
        if term is not None:
            term.flush_stream()


_WEB_VISUAL_GOAL_RE = re.compile(
    r"\b(?:three\.?js|webgl|diorama|index\.html|html\s*(?:5|app|game|page)?|browser\s+(?:3d|game|app|scene)|canvas)\b",
    re.IGNORECASE,
)


_SPURIOUS_SNAP_CLAUSE_RE = re.compile(
    r"(?:,\s*then\s+|\s+and\s+)?(?:complete\s+)?(?:mandatory\s+)?(?:live\s+)?(?:HTTP\s+)?`?\[tool\]\s*(?:snap|see)`?.*$",
    re.IGNORECASE,
)


def _strip_non_web_snap_steps(steps: list[str], clean_goal: str, cwd: str = "") -> list[str]:
    """Remove spurious browser `[tool] snap`/`see` steps when the goal and repo are not web/visual."""
    if not steps:
        return steps
    if _WEB_VISUAL_GOAL_RE.search(clean_goal or "") or re.search(
        r"\b(?:snap|screenshot|http|html|browser|webgl|three\.?js|render|canvas)\b",
        clean_goal or "",
        re.IGNORECASE,
    ):
        return steps
    if cwd:
        try:
            root = Path(cwd)
            if (root / "index.html").is_file() or any(root.glob("*.html")):
                return steps
        except OSError:
            pass

    cleaned: list[str] = []
    for st in steps:
        if "[tool] snap" in st.lower() or "[tool] see" in st.lower():
            trimmed = _SPURIOUS_SNAP_CLAUSE_RE.sub("", st).strip(" ,;.")
            if (
                trimmed
                and len(trimmed) >= 12
                and not re.match(r"^(?:serve\b|start\s+(?:an?\s+)?http\b|run$)", trimmed, re.IGNORECASE)
                and not re.search(r"\b(?:snap|see)\b", trimmed, re.IGNORECASE)
            ):
                cleaned.append(trimmed + ".")
            continue
        cleaned.append(st)
    return cleaned or list(steps)


def _ensure_web_snap_step(steps: list[str], clean_goal: str) -> list[str]:
    """Ensure web/3D plans finish with a live HTTP [tool] snap + [tool] see verification step."""
    if not steps or not _WEB_VISUAL_GOAL_RE.search(clean_goal or ""):
        return steps
    if any(re.search(r"\b(?:snap|screenshot)\b", st, flags=re.IGNORECASE) for st in steps):
        return steps
    snap_step = (
        "Serve locally over HTTP, run `[tool] snap http://127.0.0.1:<port>/ | assets/live_snap.png` and "
        "`[tool] see assets/live_snap.png` to confirm non-blank 3D rendering, then kill server PID."
    )
    out = list(steps)
    if len(out) >= 12:
        out[-1] = snap_step
    else:
        out.append(snap_step)
    return out


def generate_plan_spec(session: Any, clean_goal: str) -> tuple[list[str], str]:
    """Use the planner tier to break clean_goal into (atomic_steps, api_contract)."""
    decision = session.router.route(
        session.state,
        step_text=clean_goal,
        attempt=1,
        subturn=1,
        max_subturns=2,
        is_final_step=False,
        route_mode=session.route_mode,
        app_mode="planner",
    )
    is_incog = bool(getattr(session, "incognito", False) or getattr(session.state, "incognito", False))
    snap = build_workspace_snapshot(session.state.cwd)
    syms = build_workspace_symbol_map(session.state.cwd, max_chars=1200)
    proj_inst = "" if is_incog else load_project_instructions(session.state.cwd, max_chars=1000)
    is_brownfield = bool(snap and "existing=" in snap)
    parts = [f"Working Directory: {session.state.cwd}"] if session.state.cwd else []
    if proj_inst:
        parts.append(f"Project Instructions:\n{proj_inst}")
    if snap:
        parts.append(f"Workspace: {snap}")
    if syms:
        parts.append(f"Module Symbols:\n{syms}")
    goal_payload = expand_inline_attachments(session, clean_goal) if "@" in clean_goal else clean_goal
    if len(goal_payload) > 6000:
        goal_payload = goal_payload[:6000] + "\n...[truncated attachment]"
    parts.append(f"Goal: {goal_payload}")
    user_content = "\n".join(parts)
    planner_msgs = [
        {"role": "system", "content": get_planner_system_prompt()},
        {"role": "user", "content": user_content},
    ]
    try:
        reply, _ = session.chat_fn(planner_msgs, decision)
        steps, contract = parse_plan_response(reply)
        if len(steps) <= 1 and len(clean_goal) >= 40:
            target_range = "3 to 7 concrete numbered steps" if is_brownfield else "5 to 10 concrete numbered steps"
            retry_msgs = [
                *planner_msgs,
                {"role": "assistant", "content": reply},
                {
                    "role": "user",
                    "content": (
                        f"Too few steps. Do NOT emit [tool] calls or prose; output ONLY a single `CONTRACT: ...` line "
                        f"followed by {target_range} starting directly with `1. `, `2. `, `3. ` covering each target module and test file."
                    ),
                },
            ]
            reply2, _ = session.chat_fn(retry_msgs, decision)
            steps2, contract2 = parse_plan_response(reply2)
            if len(steps2) >= 2:
                steps = steps2
            if contract2:
                contract = contract2
        steps = prune_filler_plan_steps(steps, has_existing_code=is_brownfield)
        steps = _strip_non_web_snap_steps(steps, clean_goal, cwd=session.state.cwd)
        steps = _ensure_web_snap_step(steps, clean_goal)
        return steps, contract
    except ChatInterrupted:
        session._println("  [plan] planner interrupted; creating single-step plan")
        return [], ""
    except (ServerError, LlamaChatError) as exc:
        session._println(f"  [plan] planner model error ({exc}); creating single-step plan")
        return [], ""
    finally:
        _flush_session_stream(session)


def generate_plan_steps(session: Any, clean_goal: str) -> list[str]:
    """Use the planner tier to break clean_goal into atomic, workspace-aware steps."""
    steps, _ = generate_plan_spec(session, clean_goal)
    return steps


def replan_from_blocker(
    session: Any,
    plan: dict[str, Any],
    blocked_step: dict[str, Any],
    state: AgentState,
) -> list[str] | None:
    """Ask the planner model for 2-4 focused recovery/sub-steps using live workspace symbols."""
    snap = build_workspace_snapshot(state.cwd)
    syms = build_workspace_symbol_map(state.cwd, max_chars=1200)
    parts = [f"Goal: {plan.get('goal')}"]
    if plan.get("contract"):
        parts.append(f"API Contract: {plan.get('contract')}")
    if state.cwd:
        parts.append(f"Working Directory: {state.cwd}")
    if snap:
        parts.append(f"Workspace Snapshot: {snap}")
    if syms:
        parts.append(f"Live Module Symbols on Disk:\n{syms}")
    parts.append(f"Target Step #{blocked_step.get('id')}: {blocked_step.get('instruction')}")
    err_txt = str(blocked_step.get("last_error") or "").strip()
    if err_txt:
        parts.append(f"Previous Blocker/Error: {err_txt}")
    recent_scratch = "\n".join(f"- {s}" for s in (plan.get("scratchpad") or [])[-5:])
    if recent_scratch:
        parts.append(f"Recent Scratchpad:\n{recent_scratch}")
    prompt = "\n".join(parts)
    decision = session.router.route(
        state,
        step_text=prompt,
        attempt=2,
        subturn=1,
        max_subturns=2,
        is_final_step=False,
        route_mode=session.route_mode,
        app_mode="planner",
    )
    msgs = [
        {"role": "system", "content": get_replanner_system_prompt()},
        {"role": "user", "content": prompt},
    ]
    reply, _ = session.chat_fn(msgs, decision)
    steps = parse_plan_steps(reply)
    if not steps:
        return None
    non_read = [
        s
        for s in steps
        if not re.match(
            r"^(?:re-?)?(?:open\b|read\b|inspect\b|examine\b|verify-read\b|check\s+lines\b|find\b|locate\b)",
            s,
            flags=re.IGNORECASE,
        )
    ]
    from engine.plan_ops import extract_non_trivial_targets

    chosen = non_read or steps
    # Avoid shredding a single source file into 3-4 tiny fragment steps; cap single-file recovery to 2 steps.
    if len(extract_non_trivial_targets(str(blocked_step.get("instruction") or ""))) <= 1 and len(chosen) > 2:
        return chosen[:2]
    return chosen


_POLISH_REVIEW_SYSTEM_PROMPT = (
    "You are prometheus in SENIOR REVIEWER & POLISH mode. Inspect the workspace snapshot, recent results, and goal. "
    "Decide if the project is already polished, bug-free, visually strong, and well-tested, OR needs high-impact improvements. "
    "For browser/HTML/Three.js projects, verify that index.html container/entrypoint matches js exports (`boot`/`mount`), all FX modules are wired, and live `[tool] snap` + `[tool] see` confirmed non-blank 3D rendering (>10KB PNG). "
    "If nothing genuinely worthwhile remains, output ONLY: `SATISFIED: <concise reason>`. "
    "Otherwise output ONLY 1 to 3 concise numbered polish steps (`1. ...` through `3. ...`, <= 25 words each) "
    "targeting real quality gains — NEVER emit `<tool_call>` or `[tool]` tags in review mode."
)


def generate_polish_steps(
    session: Any,
    plan: dict[str, Any],
    state: AgentState,
    *,
    round_idx: int = 1,
) -> tuple[bool, list[str], str]:
    """Ask the reviewer tier whether to stop (`SATISFIED`) or run another polish round of 1-3 steps."""
    snap = build_workspace_snapshot(state.cwd)
    syms = build_workspace_symbol_map(state.cwd, max_chars=1200)
    proj_inst = load_project_instructions(state.cwd, max_chars=1000)
    parts = [
        f"Polish Round: #{round_idx}",
        f"Original Goal: {plan.get('goal') or '(none)'}",
    ]
    if plan.get("contract"):
        parts.append(f"API Contract: {plan.get('contract')}")
    if state.cwd:
        parts.append(f"Working Directory: {state.cwd}")
    if proj_inst:
        parts.append(f"Project Instructions:\n{proj_inst}")
    if snap:
        parts.append(f"Workspace Snapshot: {snap}")
    if syms:
        parts.append(f"Live Module Symbols on Disk:\n{syms}")
    recent_done = [
        f"- #{s.get('id')}: {s.get('instruction')} -> {s.get('summary') or s.get('status')}"
        for s in (plan.get("steps") or [])[-6:]
    ]
    if recent_done:
        parts.append("Recent Completed Steps:\n" + "\n".join(recent_done))
    prompt = "\n".join(parts)

    decision = session.router.route(
        state,
        step_text=prompt,
        attempt=2,
        subturn=1,
        max_subturns=2,
        is_final_step=False,
        route_mode=session.route_mode,
        app_mode="planner",
    )
    msgs = [
        {"role": "system", "content": _POLISH_REVIEW_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        reply, _ = session.chat_fn(msgs, decision)
    finally:
        _flush_session_stream(session)

    raw = (reply or "").strip()
    if re.search(r"^\s*SATISFIED\b", raw, flags=re.IGNORECASE | re.MULTILINE):
        return True, [], raw.splitlines()[0].strip()
    steps = prune_filler_plan_steps(parse_plan_steps(raw), has_existing_code=True)[:3]
    if not steps:
        return True, [], "no actionable polish steps returned"
    return False, steps, ""


def run_polish_loop(
    session: Any,
    *,
    deadline_ts: float,
    max_rounds: int = 6,
    on_step: Callable[..., Any] | None = None,
) -> int:
    """Iteratively critique and polish a completed plan until `SATISFIED` or `deadline_ts` expires."""
    rounds_run = 0
    for round_idx in range(1, max(1, int(max_rounds)) + 1):
        if session.worker.cancel_event.is_set():
            break
        rem = deadline_ts - time.time()
        if rem <= 1.0:
            session._println("  [polish] deadline reached; finishing")
            break

        plan = load_plan(session.plan_path)
        if plan.get("status") != "done":
            break
        session._println(f"  [polish #{round_idx}] reviewing workspace ({int(rem)}s left until deadline)...")
        try:
            satisfied, new_steps, note = generate_polish_steps(session, plan, session.state, round_idx=round_idx)
        except Exception as exc:
            session._println(f"  [polish] review aborted ({exc})")
            break
        if satisfied or not new_steps:
            session._println(f"  [polish] {note or 'SATISFIED'} — stopping polish loop")
            break

        existing = list(plan.get("steps") or [])
        next_id = max((int(s.get("id") or 0) for s in existing), default=0) + 1
        for instr in new_steps:
            existing.append(
                {
                    "id": next_id,
                    "instruction": instr,
                    "status": "pending",
                    "attempts": 0,
                    "last_error": "",
                    "summary": "",
                }
            )
            next_id += 1
        plan["steps"] = existing
        plan["status"] = "active"
        plan["updated_at"] = _now_iso()
        save_plan(plan, session.plan_path)
        session._println(f"  [polish #{round_idx}] queued {len(new_steps)} improvement step(s)")
        rounds_run += 1

        res = session.executor.run_until_done(
            session.state,
            plan,
            max_cycles=max(len(new_steps) + 4, 8),
            backoff_seconds=getattr(session, "loop_backoff_seconds", 0.5),
            summary_path=getattr(session, "overnight_summary_path", None),
            on_step=on_step,
        )
        if res.plan_status != "done":
            session._println(f"  [polish #{round_idx}] halted ({res.plan_status}: {res.halted_reason or 'incomplete'})")
            break
    return rounds_run


def run_chat_turn_loop(session: Any, user_text: str) -> None:
    """Execute one interactive user turn with subturn routing, compaction, and tool dispatch."""
    reset_web_budget_safe()
    undo_store = getattr(session, "undo_store", None)
    stack = ExitStack()
    if undo_store is not None:
        stack.enter_context(undo_store.batch(f"chat: {' '.join((user_text or '').split())[:50]}"))
        stack.enter_context(before_write_hook(lambda tgt, op: undo_store.record_before_write(tgt, label=op)))
    try:
        return _run_chat_turn_impl(session, user_text)
    finally:
        stack.close()


_AT_REF_RE = re.compile(r"(?<![A-Za-z0-9_.])@([A-Za-z0-9_./~-]+(?:#L\d+(?:-(?:L)?\d+)?)?)")
_IMAGE_OR_3D_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".glb", ".gltf", ".obj", ".stl"})


def _parse_at_ref_range(raw_ref: str) -> tuple[str, int | None, int | None]:
    """Split `path/to/file.py#L10-L25` into `(path_str, start_line_1based, end_line_1based)`."""
    if "#L" not in raw_ref:
        return raw_ref, None, None
    path_part, span = raw_ref.split("#L", 1)
    if "-" in span:
        s_raw, e_raw = span.split("-", 1)
        e_raw = e_raw.lstrip("L")
        s_num = max(1, int(s_raw)) if s_raw.isdigit() else 1
        e_num = max(s_num, int(e_raw)) if e_raw.isdigit() else s_num
        return path_part, s_num, e_num
    if span.isdigit():
        num = max(1, int(span))
        return path_part, num, num
    return path_part, None, None


def render_at_text_ref(
    raw_ref: str,
    *,
    cwd: str = "",
    label: str = "Attached file",
    max_lines: int = 140,
    max_chars: int = 6000,
) -> str:
    """Read a text file or `#Lstart-end` slice referenced via `@ref`, returning formatted block or ''."""
    ref_path_str, l_start, l_end = _parse_at_ref_range(raw_ref)
    if not ref_path_str or ref_path_str.lower() == "chat":
        return ""
    ext = Path(ref_path_str).suffix.lower()
    if ext in _IMAGE_OR_3D_EXTS:
        return ""
    if not ext and l_start is None and not resolve_cwd_path(ref_path_str, cwd).is_file():
        return ""
    fp = resolve_cwd_path(ref_path_str, cwd)
    if not fp.is_file():
        return ""
    try:
        raw_bytes = fp.read_bytes()
    except OSError:
        return ""
    if b"\x00" in raw_bytes[:512]:
        return ""
    lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
    if l_start is not None:
        s_idx = max(0, l_start - 1)
        e_idx = min(len(lines), (l_end if l_end is not None else l_start))
        numbered = "\n".join(f"{i + 1}: {lines[i]}" for i in range(s_idx, e_idx))
        if len(numbered) > max_chars:
            numbered = numbered[:max_chars] + "\n... [truncated]"
    else:
        numbered = "\n".join(f"{i + 1}: {ln}" for i, ln in enumerate(lines[:max_lines]))
        if len(numbered) > max_chars:
            numbered = numbered[:max_chars] + "\n... [truncated]"
        elif len(lines) > max_lines:
            numbered += f"\n... (+{len(lines) - max_lines} more lines)"
    return f"[{label} @{raw_ref}]\n{numbered}"


def build_pinned_files_context(
    pinned_refs: list[str],
    *,
    cwd: str = "",
    exclude_refs: set[str] | None = None,
    max_total_chars: int = 12000,
) -> str:
    """Format persisted `/pin` working files cleanly within a bounded character budget."""
    if not pinned_refs:
        return ""
    excluded = exclude_refs or set()
    blocks: list[str] = []
    used_chars = 0
    for ref in pinned_refs[:8]:
        if ref in excluded:
            continue
        blk = render_at_text_ref(ref, cwd=cwd, label="Pinned file", max_lines=120, max_chars=3600)
        if not blk:
            continue
        if used_chars + len(blk) > max_total_chars and blocks:
            break
        blocks.append(blk)
        used_chars += len(blk)
    return "\n\n".join(blocks)


def expand_inline_attachments(session: Any, user_text: str) -> str:
    """Resolve `@file`, `@file#L10-L25`, `@chat#L10-L20`, and `@image` references cleanly."""
    from engine.cli_commands import emit_inline_preview
    from engine.media_ops import native_see
    from ui.img_preview import resolve_preview_target

    refs = list(dict.fromkeys(m.group(1) for m in _AT_REF_RE.finditer(user_text or "")))
    if not refs:
        return user_text

    attachments: list[str] = []
    cwd = getattr(session.state, "cwd", "") or ""
    for raw_ref in refs[:4]:
        ref_path_str, l_start, l_end = _parse_at_ref_range(raw_ref)
        if ref_path_str.lower() == "chat":
            term = getattr(session, "async_term", None)
            getter = getattr(term, "get_feed_slice", None) if term is not None else None
            if callable(getter):
                excerpt = getter(l_start, l_end)
                if excerpt:
                    attachments.append(f"[Attached conversation @{raw_ref}]\n{excerpt}")
            continue

        ext = Path(ref_path_str).suffix.lower()
        if not ext and l_start is None:
            continue
        if ext in _IMAGE_OR_3D_EXTS:
            img_t = resolve_preview_target(ref_path_str, cwd=cwd, base_dir=BASE_DIR)
            if img_t is None or not img_t.is_file():
                continue
            emit_inline_preview(session, img_t, force=True)
            desc = ""
            if getattr(session, "server_manager", None) and session.server_manager.check_health():
                try:
                    see_res = native_see(
                        f"{img_t} | Describe key visual details for: {user_text[:100]}",
                        cwd=cwd,
                        base_url=session.server_manager.base_url,
                    )
                    if see_res and not see_res.lower().startswith("error:"):
                        desc = see_res.strip()[:1200]
                except Exception:
                    desc = ""
            if desc:
                attachments.append(f"[Attached visual @{raw_ref} -> {img_t}]\n{desc}")
            else:
                attachments.append(f"[Attached visual @{raw_ref} -> {img_t}]")
            continue

        blk = render_at_text_ref(raw_ref, cwd=cwd, label="Attached file", max_lines=140, max_chars=6000)
        if blk:
            attachments.append(blk)

    if not attachments:
        return user_text
    return user_text + "\n\n" + "\n\n".join(attachments)


def _print_chat_subturn_limit(session: Any, goal_hint: str = "") -> None:
    """Inform the user cleanly when a plain chat turn exhausts max_chat_subturns and bind /1 handoff."""
    session._println(
        f"  [chat] reached max_chat_subturns={session.max_chat_subturns} "
        "(raise via /settings chat_subturns <N> or GIN_MAX_CHAT_SUBTURNS, or press /1 to continue in /do)"
    )
    try:
        from engine.ux_actions import QuickAction, emit_session_actions

        clean_goal = " ".join((goal_hint or "").split())[:220]
        next_cap = int(getattr(session, "max_chat_subturns", 6) or 6) + 4
        actions = [
            QuickAction(
                "continue in /do",
                f"/do {clean_goal}" if clean_goal else "/plan",
            ),
            QuickAction("raise cap (+4)", f"/settings max_chat_subturns {next_cap}"),
            QuickAction("coding toolbox", "/toolbox coding"),
            QuickAction("status", "/status"),
        ]
        emit_session_actions(session, actions)
    except Exception:
        pass


def _extract_escalate_goal(reply: str) -> str | None:
    """Return goal text if `reply` emits `[tool] escalate [goal]`, else None."""
    if not reply or "escalate" not in reply.lower():
        return None
    from engine.tool_norm import normalize_tool_syntax

    norm = normalize_tool_syntax(reply)
    for raw_ln in norm.splitlines():
        s = raw_ln.strip()
        if s == "[tool] escalate":
            return ""
        if s.startswith("[tool] escalate "):
            return s[len("[tool] escalate ") :].strip()
    return None


def _try_handle_chat_escalation(session: Any, reply: str, user_text: str) -> bool:
    """Handle explicit model-initiated `[tool] escalate <goal>` promotion from chat -> /do."""
    esc_goal = _extract_escalate_goal(reply)
    if esc_goal is None:
        return False
    from engine.swarm import _is_inside_swarm_soldier

    if _is_inside_swarm_soldier() or getattr(session, "_in_plan_exec", False):
        session._println("  [escalate] blocked inside active plan/swarm execution")
        return False
    if not (hasattr(session, "create_plan") and hasattr(session, "run_plan_execution")):
        return False
    goal = " ".join((esc_goal or user_text or "").split()).strip()
    if not goal:
        return False
    session.state.msgs.append({"role": "assistant", "content": reply})
    session._println(f"  [escalate] promoting chat task -> /do: {goal[:90]}")
    try:
        session.create_plan(goal, announce_next=False)
    except Exception as exc:
        session._println(f"  [escalate] plan creation failed: {exc}")
        return True
    autonomy = str(getattr(session.state, "autonomy", "cautious") or "cautious").strip().lower()
    if autonomy == "cautious":
        session._println("  [escalate] plan ready (autonomy=cautious — run `/exec loop` or press `/1` to execute)")
        try:
            from engine.ux_actions import bind_contextual_actions

            bind_contextual_actions(session, "plan")
        except Exception:
            pass
        return True
    session._in_plan_exec = True
    try:
        session.run_plan_execution(until_done=True)
    finally:
        session._in_plan_exec = False
    return True


def _run_chat_final_wrapup(
    session: Any,
    last_decision: RouteDecision,
    *,
    reason_note: str,
) -> bool:
    """Run one tool-free synthesis call when plain chat hits max_chat_subturns."""
    wrap_decision = RouteDecision(
        tier=last_decision.tier,
        model=last_decision.model,
        wrap_up=True,
        reason="chat wrap-up",
        use_tools=False,
        tool_profile="chat",
    )
    wrap_msgs = compact_subturns(session.state.msgs, keep_latest_results=3) + [
        {"role": "user", "content": reason_note}
    ]
    try:
        wrap_reply, _ = session.chat_fn(wrap_msgs, wrap_decision)
    except ChatInterrupted:
        _flush_session_stream(session)
        session._println("  [turn interrupted]")
        return False
    except (ServerError, LlamaChatError) as exc:
        _flush_session_stream(session)
        session._println(f"  [!] chat wrap-up error on {last_decision.tier}: {exc}")
        return True
    _flush_session_stream(session)
    if wrap_reply:
        session.state.msgs.append({"role": "assistant", "content": wrap_reply})
    return True


def _run_chat_turn_impl(session: Any, user_text: str) -> None:
    prepared_text = expand_inline_attachments(session, user_text)
    pinned_refs = list(getattr(session.state, "pinned_files", None) or [])
    if pinned_refs:
        inline_refs = {m.group(1) for m in _AT_REF_RE.finditer(user_text or "")}
        pinned_blk = build_pinned_files_context(
            pinned_refs,
            cwd=getattr(session.state, "cwd", "") or "",
            exclude_refs=inline_refs,
        )
        if pinned_blk:
            prepared_text = f"{prepared_text}\n\n{pinned_blk}"
    conv_vars = getattr(session.state, "conv_vars", None) or {}
    if conv_vars:
        from engine.conv_vars import format_conv_vars_card

        vars_blk = format_conv_vars_card(conv_vars)
        if vars_blk:
            prepared_text = f"{prepared_text}\n\n{vars_blk}"
    eff_online = str(getattr(session, "online_mode", "offline") or "offline").strip().lower()
    is_incog = bool(getattr(session, "incognito", False) or getattr(session.state, "incognito", False))
    # Keep msgs[0] strictly static across offline, hybrid, and online turns so llama-server LCP
    # and remote prefix caches stay hot; pass per-turn recall/state on the current user message.
    if not session.state.msgs or session.state.msgs[0].get("role") != "system":
        base_sys = build_chat_system_prompt(
            "",
            session.state.cwd,
            incognito=is_incog,
            teach_mode=getattr(session, "teach_mode", "off"),
        )
        session.state.msgs.insert(0, {"role": "system", "content": base_sys})
    if not is_incog:
        try:
            from engine.memory_ops import build_turn_memory_context

            turn_ctx = build_turn_memory_context(
                user_text,
                cwd=getattr(session.state, "cwd", "") or "",
                state_path=getattr(session, "state_path", None),
                recall_limit=3,
            )
            if turn_ctx:
                prepared_text = f"{prepared_text}\n\n{turn_ctx}"
        except Exception:
            pass

    from engine.chat_client import ContextOverflowError
    from engine.remote import resolve_session_ctx_limit

    ctx_limit, _ctx_meta = resolve_session_ctx_limit(session)
    keep_recent_msgs = 14 if ctx_limit >= 65536 else 8
    keep_latest_tools = 4 if ctx_limit >= 65536 else 3
    # Adaptive Compaction Triad (browser-use + google/mantis + learn-claude-code):
    #   1) Dynamic high-watermark sized from the active model's real context window.
    #   2) Hysteresis (cool down after compacting until tokens climb past high watermark again).
    #   3) Compact-once-and-retry if a provider still returns ContextOverflowError.
    high_pct = max(35, min(90, int(getattr(session, "ctx_compact_pct", 65))))
    low_pct = max(25, high_pct - 18)
    est_toks = estimate_tokens(session.state.msgs)
    armed = bool(getattr(session, "_compact_armed", True))
    if ctx_limit > 0 and est_toks <= int(ctx_limit * (low_pct / 100.0)):
        armed = True
        session._compact_armed = True
    if (
        armed
        and ctx_limit > 0
        and len(session.state.msgs) > (keep_recent_msgs + 2)
        and est_toks >= int(ctx_limit * (high_pct / 100.0))
    ):
        comp_fn = getattr(session, "compact_history", None)
        if comp_fn is not None:
            try:
                dropped = comp_fn(use_llm=True, keep_recent_msgs=keep_recent_msgs)
            except TypeError:
                dropped = comp_fn(use_llm=True)
            if dropped > 0:
                session._compact_armed = False
                if getattr(session, "verbose", False):
                    session._println(f"  [compact] auto-compacted {dropped} older messages (hysteresis reset@{low_pct}%)")

    overflow_compacted_once = False
    session.state.msgs.append({"role": "user", "content": prepared_text})
    try:
        for subturn in range(1, session.max_chat_subturns + 1):
            if session.worker.cancel_event.is_set():
                session._println("  [turn cancelled]")
                return
            try:
                decision = session.router.route(
                    session.state,
                    step_text=user_text,
                    attempt=1,
                    subturn=subturn,
                    max_subturns=session.max_chat_subturns,
                    is_final_step=False,
                    route_mode=session.route_mode,
                    app_mode="normal",
                )
            except RuntimeError as exc:
                session._println(f"  [router] {exc}")
                return

            if session.verbose:
                session._println(f"  [route -> {decision.tier} | {decision.reason}]")
            call_decision = RouteDecision(
                tier=decision.tier,
                model=decision.model,
                wrap_up=False,
                reason=decision.reason,
                use_tools=True,
                tool_profile="chat",
            )
            try:
                window_msgs = compact_subturns(session.state.msgs, keep_latest_results=keep_latest_tools)
                reply, done_reason = session.chat_fn(window_msgs, call_decision)
            except ChatInterrupted:
                _flush_session_stream(session)
                session._println("  [turn interrupted]")
                return
            except ContextOverflowError as exc:
                _flush_session_stream(session)
                if not overflow_compacted_once:
                    comp_fn = getattr(session, "compact_history", None)
                    if comp_fn is not None:
                        overflow_compacted_once = True
                        try:
                            dropped = comp_fn(use_llm=False, keep_recent_msgs=max(4, keep_recent_msgs // 2))
                        except TypeError:
                            dropped = comp_fn(use_llm=False)
                        if dropped > 0:
                            session._compact_armed = False
                            session._println(f"  [compact] overflow recovery compacted {dropped} older messages — retrying once")
                            try:
                                window_msgs = compact_subturns(session.state.msgs, keep_latest_results=max(2, keep_latest_tools - 1))
                                reply, done_reason = session.chat_fn(window_msgs, call_decision)
                            except (ServerError, LlamaChatError) as exc2:
                                _flush_session_stream(session)
                                session._println(f"  [!] server/chat error after overflow compaction: {exc2}")
                                return
                        else:
                            session._println(f"  [!] context overflow (nothing left to compact): {exc}")
                            return
                    else:
                        session._println(f"  [!] context overflow: {exc}")
                        return
                else:
                    session._println(f"  [!] context overflow after retry: {exc}")
                    return
            except (ServerError, LlamaChatError) as exc:
                _flush_session_stream(session)
                err_s = str(exc)
                low_e = err_s.lower()
                st_code = getattr(exc, "status_code", None)
                session._println(f"  [!] server/chat error on {decision.tier}: {exc}")
                # Don't burn 3x retries across xs -> caveman -> xl against the exact same remote endpoint
                # on VPN/auth/rate-limit failures or pure `online` mode.
                if (
                    eff_online == "online"
                    or "[vpn-guard]" in low_e
                    or "no api key set" in low_e
                    or st_code in (401, 402, 403, 429)
                ):
                    return
                session.state.failed_tiers.add(decision.tier)
                continue
            _flush_session_stream(session)

            if session.route_mode != "auto" and session.state.manual_ttl > 0:
                session.state.manual_ttl -= 1
                if session.state.manual_ttl == 0:
                    session.route_mode = session.prev_route_mode
                    session.prev_route_mode = "auto"
                    if session.verbose:
                        session._println(f"  [model] manual lock expired -> {session.route_mode}")

            if _try_handle_chat_escalation(session, reply, user_text):
                return

            tool_res = session.tool_fn(reply, session.state)
            if tool_res is not None:
                out = tool_res.output if hasattr(tool_res, "output") else str(tool_res)
                failed = tool_res.failed if hasattr(tool_res, "failed") else has_tool_failure(out)
                if failed:
                    session.state.tool_fail_streak += 1
                    session.state.clean_tool_streak = 0
                    session.state.last_tool_error = (out or "").splitlines()[0][:200] if out else "tool error"
                    if session.state.tool_fail_streak >= 2:
                        session.state.latched_caveman = True
                else:
                    session.state.tool_fail_streak = 0
                    session.state.clean_tool_streak += 1
                    session.state.last_tool_error = ""

                session._println(f"  -> {format_tool_preview(out)}")
                from engine.cli_commands import emit_inline_preview_for_tool_output

                emit_inline_preview_for_tool_output(session, out)
                session.state.msgs.append({"role": "assistant", "content": reply})
                session.state.msgs.append({"role": "user", "content": f"tool result:\n{out}"})
                if subturn < session.max_chat_subturns:
                    continue
                if _run_chat_final_wrapup(
                    session,
                    decision,
                    reason_note=(
                        "[wrap-up] You reached max_chat_subturns. Do NOT emit any tool call; "
                        "summarize what you found from the tool outputs so far for the user."
                    ),
                ):
                    _print_chat_subturn_limit(session, goal_hint=user_text)
                return

            if has_unexecuted_tool_call(reply):
                session.state.tool_fail_streak += 1
                session.state.clean_tool_streak = 0
                session.state.last_tool_error = "unexecuted tool call"
                session.state.msgs.append({"role": "assistant", "content": reply})
                session.state.msgs.append(
                    {
                        "role": "user",
                        "content": (
                            "tool result:\nerror: tool call was not parsed or executed; "
                            "emit exact [tool] <verb> <arg> or [write]/[edit] ... END syntax."
                        ),
                    }
                )
                if subturn < session.max_chat_subturns:
                    continue
                if _run_chat_final_wrapup(
                    session,
                    decision,
                    reason_note=(
                        "[wrap-up] You reached max_chat_subturns without executing that tool call. "
                        "Do NOT emit any tool syntax; explain concisely what is completed or needed."
                    ),
                ):
                    _print_chat_subturn_limit(session, goal_hint=user_text)
                return

            if reply:
                session.state.msgs.append({"role": "assistant", "content": reply})
            if done_reason == "length":
                if subturn < session.max_chat_subturns:
                    session.state.msgs.append(
                        {"role": "user", "content": "[continue] Resume without repeating."}
                    )
                    continue
                if _run_chat_final_wrapup(
                    session,
                    decision,
                    reason_note=(
                        "[wrap-up] Output reached length at max_chat_subturns. Do NOT emit tool calls; "
                        "finish concisely."
                    ),
                ):
                    _print_chat_subturn_limit(session, goal_hint=user_text)
                return
            return
    finally:
        save_fn = getattr(session, "save_session_state", None)
        if save_fn is not None:
            save_fn()

    _print_chat_subturn_limit(session, goal_hint=user_text)
