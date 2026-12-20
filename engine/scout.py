"""Read-only fast `xs` scout pass and `[tool] scout <query>` native dispatcher."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import re
from typing import Any

from core.state import AgentState
from engine.context import build_repo_map, build_workspace_snapshot, build_workspace_symbol_map
from engine.fs_ops import dispatch_native_block_or_line
from engine.lsp_ops import diagnose_workspace_targets, dispatch_native_lsp
from engine.router import RouteDecision, TIER_XS
from engine.tool_norm import normalize_tool_syntax

_READONLY_SCOUT_VERBS = frozenset({"ls", "read", "read_sym", "refs", "grep", "diag"})

SCOUT_SYSTEM_PROMPT = (
    "You are a fast READ-ONLY codebase scout (`xs` pass). Your ONLY job is to locate exact files, "
    "line spans, symbols, and call sites relevant to the target step.\n"
    "A PageRank-ranked Repo Map of the highest-signal files is provided below; use it to pick "
    "where to look before reading anything.\n"
    "Allowed tools ONLY: [tool] ls [path], [tool] grep <pattern> [path], "
    "[tool] refs <Symbol> [path], [tool] read_sym <path> <Symbol>, "
    "[tool] read <path> [start] [end], [tool] diag [path].\n"
    "NEVER write, edit, or execute shell commands.\n"
    "After inspecting, reply with plain text ONLY (no tool tags): a tight Scout Brief <= 12 lines "
    "listing exact `path:start-end`, symbol names, and key interfaces/warnings found."
)

_QUERY_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{2,}")
_QUERY_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "this",
        "that",
        "step",
        "file",
        "files",
        "check",
        "verify",
        "update",
        "create",
        "build",
        "make",
        "ensure",
        "using",
        "where",
        "find",
    }
)


def execute_readonly_scout_tools(reply: str, *, cwd: str | None = None) -> tuple[str, bool]:
    """Execute ONLY read-only inspection `[tool]` calls from a scout reply.

    Returns `(combined_output, had_tool_calls)`. Blocked write/exec actions return explicit errors.
    """
    normalized = normalize_tool_syntax(reply or "")
    if not normalized:
        return "", False

    outputs: list[str] = []
    called = False
    for raw_line in normalized.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith(("[write]", "[edit]", "[append]", "[run]")):
            called = True
            outputs.append(f"error: scout pass is read-only; blocked `{line.split()[0]}`")
            continue
        if not low.startswith("[tool] "):
            continue
        called = True
        toks = line.split()
        verb = toks[1].lower() if len(toks) >= 2 else ""
        if verb not in _READONLY_SCOUT_VERBS:
            outputs.append(f"error: scout pass allows only read/ls/grep/refs/read_sym/diag (blocked '{verb}')")
            continue
        res = dispatch_native_lsp(line, cwd=cwd) if verb == "diag" else dispatch_native_block_or_line(line, cwd=cwd)
        if res is not None:
            outputs.append(res)
        if len(outputs) >= 4:
            break
    return "\n---\n".join(outputs), called


def _deterministic_local_scout(query: str, *, cwd: str | None = None, max_chars: int = 900) -> str:
    """Zero-LLM fallback scout summarizing relevant workspace symbols, grep hits, and web/LSP diag."""
    if not cwd or not Path(os.path.expanduser(cwd)).is_dir():
        return "scout: no valid working directory provided"
    parts: list[str] = []
    snap = build_workspace_snapshot(cwd)
    if snap:
        parts.append(f"Workspace: {snap}")
    repo_map = build_repo_map(cwd, max_tokens=220, query_text=query)
    if repo_map:
        parts.append("Repo Map:\n" + repo_map)
    syms = build_workspace_symbol_map(cwd, max_chars=520, query_text=query)
    if syms:
        parts.append("Relevant Symbols:\n" + syms)

    keywords = [
        tok
        for tok in _QUERY_WORD_RE.findall(query or "")
        if tok.lower() not in _QUERY_STOPWORDS
    ][:3]
    for kw in keywords:
        hit = dispatch_native_block_or_line(f"[tool] grep {kw} .", cwd=cwd)
        if hit and not hit.startswith(("error:", "no matches")):
            lines = hit.splitlines()[:5]
            parts.append(f"Grep `{kw}`:\n" + "\n".join(lines))
            break

    ok_diag, diag_txt = diagnose_workspace_targets([cwd], cwd=cwd, use_lsp=False)
    if not ok_diag and diag_txt:
        parts.append("Cross-file Issues:\n" + diag_txt)

    out = "\n\n".join(parts).strip() or "scout: workspace is empty"
    return out if len(out) <= max_chars else out[: max_chars - 3] + "..."


def run_read_only_scout(
    query: str,
    *,
    cwd: str | None = None,
    state: AgentState | None = None,
    chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]] | None = None,
    router: Any = None,
    max_turns: int = 3,
    max_chars: int = 900,
) -> str:
    """Run a fast `xs` read-only codebase scout (or deterministic local scan if `chat_fn` is None)."""
    clean_query = (query or "").strip()
    if not clean_query:
        return "error: usage: scout <query>"
    active_cwd = (cwd or (state.cwd if state else "") or "").strip() or None
    if chat_fn is None:
        return _deterministic_local_scout(clean_query, cwd=active_cwd, max_chars=max_chars)

    snap = build_workspace_snapshot(active_cwd) if active_cwd else ""
    syms = build_workspace_symbol_map(active_cwd, max_chars=900, query_text=clean_query) if active_cwd else ""
    user_parts = [f"Scout Target: {clean_query}"]
    if active_cwd:
        user_parts.append(f"Working Directory: {active_cwd}")
    if snap:
        user_parts.append(f"Workspace Snapshot: {snap}")
    if syms:
        user_parts.append(f"Initial Symbols:\n{syms}")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SCOUT_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]

    scout_state = state or AgentState(cwd=active_cwd or str(Path.cwd()))
    last_brief = ""
    for turn in range(1, max(1, max_turns) + 1):
        if router is not None:
            decision = router.route(
                scout_state,
                step_text=clean_query,
                attempt=1,
                subturn=turn,
                max_subturns=max_turns,
                is_final_step=(turn == max_turns),
                route_mode=TIER_XS,
                app_mode="scout",
            )
        else:
            decision = RouteDecision(
                tier=TIER_XS,
                model="",
                wrap_up=(turn == max_turns),
                reason="scout->xs",
            )
        reply, _ = chat_fn(messages, decision)
        reply_txt = (reply or "").strip()
        if not reply_txt:
            break
        tool_out, had_tools = execute_readonly_scout_tools(reply_txt, cwd=active_cwd)
        if not had_tools:
            last_brief = reply_txt
            break
        messages.append({"role": "assistant", "content": reply_txt})
        wrap_hint = "\nFinal turn: summarize the Scout Brief in plain text now." if turn >= max_turns - 1 else ""
        messages.append({"role": "user", "content": f"Scout tool output:\n{tool_out[:1800]}{wrap_hint}"})
        last_brief = tool_out[:max_chars]

    brief = (last_brief or _deterministic_local_scout(clean_query, cwd=active_cwd, max_chars=max_chars)).strip()
    return brief if len(brief) <= max_chars else brief[: max_chars - 3] + "..."


def make_step_scout_fn(
    *,
    chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]],
    router: Any = None,
    min_existing_files: int = 4,
    max_turns: int = 3,
    max_chars: int = 900,
    online_mode_fn: Callable[[], str] | None = None,
) -> Callable[[dict[str, Any], dict[str, Any], AgentState], str | None]:
    """Build a `StepExecutor`-compatible pre-step `xs` scout callback for multi-file workspaces."""

    def _scout(plan: dict[str, Any], step: dict[str, Any], state: AgentState) -> str | None:
        cwd = (state.cwd or "").strip()
        if not cwd or not Path(os.path.expanduser(cwd)).is_dir():
            return None
        snap = build_workspace_snapshot(cwd)
        if not snap:
            return None
        if "existing=" in snap:
            try:
                count_str = snap.split("existing=", 1)[1].split()[0].rstrip(")")
                if int(count_str) < min_existing_files:
                    return None
            except ValueError:
                pass
        elif "files=" in snap:
            items = [x.strip() for x in snap.split("files=", 1)[1].split(",") if x.strip()]
            source_items = [x for x in items if not x.startswith(("plan.json(", "state.md("))]
            if len(source_items) < min_existing_files:
                return None
        else:
            return None
        instr = str(step.get("instruction") or "").strip()
        if not instr:
            return None
        goal = str(plan.get("goal") or "").strip()
        query = f"{instr} (Goal: {goal[:120]})" if goal else instr
        eff_online = (
            str(online_mode_fn() if online_mode_fn is not None else os.environ.get("GIN_ONLINE_MODE", "offline")).strip().lower()
        )
        # In pure `online` mode, avoid spending 3 paid LLM turns on pre-step scouting;
        # the deterministic local symbol scan gives an instant 0-token brief.
        eff_chat_fn = None if eff_online == "online" else chat_fn
        try:
            brief = run_read_only_scout(
                query,
                cwd=cwd,
                state=state,
                chat_fn=eff_chat_fn,
                router=router,
                max_turns=max_turns,
                max_chars=max_chars,
            )
            return brief if brief and not brief.startswith("error:") else None
        except Exception:
            return None

    return _scout


def dispatch_native_scout(
    line: str,
    *,
    cwd: str | None = None,
    state: AgentState | None = None,
    chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]] | None = None,
    router: Any = None,
) -> str | None:
    """Handle `[tool] scout <query>` native calls cleanly."""
    stripped = (line or "").strip()
    if stripped != "[tool] scout" and not stripped.startswith("[tool] scout "):
        return None
    query = stripped[len("[tool] scout") :].strip()
    return run_read_only_scout(query, cwd=cwd, state=state, chat_fn=chat_fn, router=router)
