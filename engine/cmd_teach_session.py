"""CLI handler for `/session` — the persistent one-step-at-a-time teaching loop.

Backed by `engine.teach_session`. Unlike `/tutor` (static dojo) and `/teach`
(explanation lens), this command runs a persisted step -> check -> repair cycle.
"""
from __future__ import annotations

import json
from pathlib import Path

from engine.teach_session import (
    DEFAULT_SESSION_PATH,
    GraphValidationError,
    KnowledgeGraph,
    NoDerivationError,
    Proposition,
    ReasoningStep,
    SessionStateError,
    TeachingSession,
    create_session,
)

_GRAPH_FILE = Path("data/lesson_graph.json")


def _println(session, text: str) -> None:
    session._println(f"  [session] {text}")


def _load_graph() -> KnowledgeGraph:
    if not _GRAPH_FILE.exists():
        raise SessionStateError(
            f"no lesson graph at {_GRAPH_FILE} — create it first (see /session new <goal> <graph.json>)"
        )
    data = json.loads(_GRAPH_FILE.read_text(encoding="utf-8"))
    return KnowledgeGraph.from_dict(data.get("graph", data))


def _fmt_step(view: dict) -> str:
    step = view.get("step") or {}
    lines = [f"— {step.get('assertion', '')}", f"  check: {step.get('check_question', '')}"]
    return "\n".join(lines)


def handle_session_cmd(session, arg: str = "") -> None:
    """Delegate `/session` to the persistent teaching-session core."""
    parts = (arg or "").split()
    sub = (parts[0] if parts else "status").lower()
    rest = parts[1:]
    try:
        if sub == "new":
            _cmd_new(session, rest)
        elif sub == "resume":
            _cmd_resume(session)
        elif sub == "teach":
            _cmd_teach(session)
        elif sub == "check":
            _cmd_check(session, rest)
        elif sub == "repair":
            _cmd_repair(session, rest)
        elif sub == "status":
            _cmd_status(session)
        elif sub == "graph":
            _cmd_graph(session)
        else:
            _println(session, "usage: /session [new <goal> [graph.json] | resume | teach | check <answer> | repair [note] | status | graph]")
    except (SessionStateError, GraphValidationError, NoDerivationError) as exc:
        _println(session, f"error: {exc}")


def _cmd_new(session, rest: list[str]) -> None:
    goal = rest[0] if rest else ""
    if not goal:
        raise SessionStateError("usage: /session new <goal> [graph.json]")
    graph_path = Path(rest[1]) if len(rest) > 1 else _GRAPH_FILE
    data = json.loads(graph_path.read_text(encoding="utf-8"))
    graph = KnowledgeGraph.from_dict(data.get("graph", data))
    session_obj = create_session(graph, goal, path=DEFAULT_SESSION_PATH)
    _println(session, f"session created for goal {goal!r}; foundations auto-held: {sorted(session_obj.held)}")
    _println(session, "type /session teach to begin, /session status to inspect")


def _cmd_resume(session) -> None:
    session_obj = TeachingSession.load(DEFAULT_SESSION_PATH)
    status = session_obj.status()
    _println(session, f"resumed session (goal {status['goal']!r}, phase {status['phase']})")


def _cmd_teach(session) -> None:
    session_obj = TeachingSession.load(DEFAULT_SESSION_PATH)
    view = session_obj.teach()
    if view.get("phase") == "complete":
        _println(session, "session complete — goal held. /session new to restart.")
        return
    _println(session, _fmt_step(view))


def _cmd_check(session, rest: list[str]) -> None:
    if not rest:
        raise SessionStateError("usage: /session check <your answer>")
    answer = " ".join(rest)
    session_obj = TeachingSession.load(DEFAULT_SESSION_PATH)
    status = session_obj.check(answer)
    _println(session, f"phase: {status['phase']}; completed: {status['completed_steps']}")
    if status["phase"] == "step":
        _println(session, "check failed — type /session repair to re-teach, then /session check again")


def _cmd_repair(session, rest: list[str]) -> None:
    note = " ".join(rest)
    session_obj = TeachingSession.load(DEFAULT_SESSION_PATH)
    view = session_obj.repair(note)
    _println(session, _fmt_step(view))


def _cmd_status(session) -> None:
    session_obj = TeachingSession.load(DEFAULT_SESSION_PATH)
    status = session_obj.status()
    _println(session, f"goal: {status['goal']}  complete: {status['complete']}")
    _println(session, f"held: {status['held']}")
    _println(session, f"completed steps: {status['completed_steps'] or 'none'}")
    _println(session, f"repairs recorded: {len(status['repairs'])}")


def _cmd_graph(session) -> None:
    graph = _load_graph()
    _println(session, f"{len(graph.propositions)} propositions, {len(graph.steps)} steps; goal must be one of {sorted(graph.propositions)}")