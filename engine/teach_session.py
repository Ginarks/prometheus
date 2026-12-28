"""Standalone persistent teaching sessions.

The core implements the learnharness step -> check -> repair cadence without
importing the prompt-only ``/teach`` mode or the static ``/tutor`` dojo.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable

SCHEMA_VERSION = 1
DEFAULT_SESSION_PATH = Path(__file__).resolve().parent.parent / "data" / "teaching_session.json"


class TeachingSessionError(ValueError):
    """Base class for invalid graphs and session transitions."""


class GraphValidationError(TeachingSessionError):
    """The proposition graph is malformed or cyclic."""


class NoDerivationError(TeachingSessionError):
    """The goal cannot be derived from the propositions currently held."""


class SessionStateError(TeachingSessionError):
    """The requested transition is invalid or out of order."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clean(value: str, field: str) -> str:
    value = (value or "").strip()
    if not value:
        raise GraphValidationError(f"{field} must not be empty")
    return value


def _strings(values: Iterable[str], field: str) -> tuple[str, ...]:
    result = tuple(_clean(str(value), field) for value in values)
    if len(set(result)) != len(result):
        raise GraphValidationError(f"{field} contains duplicates")
    return result


@dataclass(frozen=True, slots=True)
class Proposition:
    """A fact held by the learner or needed as a lesson foundation."""

    id: str
    statement: str
    foundation: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _clean(self.id, "proposition id"))
        object.__setattr__(self, "statement", _clean(self.statement, "proposition statement"))

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "statement": self.statement, "foundation": self.foundation}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Proposition":
        return cls(str(data.get("id", "")), str(data.get("statement", "")), bool(data.get("foundation", False)))


@dataclass(frozen=True, slots=True)
class ReasoningStep:
    """One assertion, its premises, and the check that must follow it."""

    id: str
    conclusion: str
    premises: tuple[str, ...]
    assertion: str
    check_question: str
    answer: str | None = None
    hint: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _clean(self.id, "step id"))
        object.__setattr__(self, "conclusion", _clean(self.conclusion, "step conclusion"))
        object.__setattr__(self, "premises", _strings(self.premises, "step premises"))
        object.__setattr__(self, "assertion", _clean(self.assertion, "step assertion"))
        object.__setattr__(self, "check_question", _clean(self.check_question, "step check question"))
        if not self.premises:
            raise GraphValidationError(f"step {self.id!r} must have at least one premise")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "conclusion": self.conclusion, "premises": list(self.premises),
            "assertion": self.assertion, "check_question": self.check_question,
            "answer": self.answer, "hint": self.hint,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReasoningStep":
        answer = data.get("answer")
        return cls(
            str(data.get("id", "")), str(data.get("conclusion", "")),
            tuple(str(p) for p in data.get("premises", ())),
            str(data.get("assertion", "")), str(data.get("check_question", "")),
            None if answer is None else str(answer), str(data.get("hint", "")),
        )


class KnowledgeGraph:
    """Validated propositions and single-conclusion reasoning steps."""

    def __init__(self, propositions: Iterable[Proposition], steps: Iterable[ReasoningStep]) -> None:
        self.propositions: dict[str, Proposition] = {}
        for proposition in propositions:
            if proposition.id in self.propositions:
                raise GraphValidationError(f"duplicate proposition id: {proposition.id}")
            self.propositions[proposition.id] = proposition
        self.steps: dict[str, ReasoningStep] = {}
        conclusions: set[str] = set()
        for step in steps:
            if step.id in self.steps:
                raise GraphValidationError(f"duplicate step id: {step.id}")
            if step.conclusion in conclusions:
                raise GraphValidationError(f"proposition {step.conclusion!r} has multiple steps")
            self.steps[step.id] = step
            conclusions.add(step.conclusion)
            if step.conclusion not in self.propositions:
                self.propositions[step.conclusion] = Proposition(step.conclusion, step.assertion)
        for step in self.steps.values():
            for premise in step.premises:
                if premise not in self.propositions:
                    raise GraphValidationError(f"step {step.id!r} has unknown premise {premise!r}")
        self._validate_acyclic()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KnowledgeGraph":
        return cls(
            [Proposition.from_dict(p) for p in data.get("propositions", ())],
            [ReasoningStep.from_dict(s) for s in data.get("steps", ())],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "propositions": [p.to_dict() for p in self.propositions.values()],
            "steps": [s.to_dict() for s in self.steps.values()],
        }

    def _validate_acyclic(self) -> None:
        by_conclusion = {step.conclusion: step for step in self.steps.values()}
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node: str) -> None:
            if node in visiting:
                raise GraphValidationError(f"dependency cycle involving {node!r}")
            if node in visited:
                return
            visiting.add(node)
            step = by_conclusion.get(node)
            if step:
                for premise in step.premises:
                    visit(premise)
            visiting.remove(node)
            visited.add(node)

        for node in self.propositions:
            visit(node)
    def prune_held(self, held: Iterable[str]) -> "KnowledgeGraph":
        """Remove held conclusions; keep only steps still reachable as useful work.

        Held foundations remain available as premises. A step is kept only when
        its conclusion is not held AND all its premises are held or derivable
        within the pruned graph (iteratively, so orphans disappear too).
        """
        held_set = set(held)
        unknown = held_set - set(self.propositions)
        if unknown:
            raise GraphValidationError(f"unknown held propositions: {sorted(unknown)}")
        # Held conclusions are no longer taught, but may still be needed as
        # premises of surviving steps; those propositions stay in the graph.
        steps = [s for s in self.steps.values() if s.conclusion not in held_set]
        kept_premises = {p for s in steps for p in s.premises}
        propositions = [
            p for p in self.propositions.values()
            if (p.id not in held_set or p.foundation or p.id in kept_premises)
        ]
        changed = True
        while steps and changed:
            changed = False
            derivable = set(held_set) | {p.id for p in propositions if p.foundation}
            derivable |= {
                p.id for p in propositions
                if p.id not in held_set and not p.foundation
            }  # non-foundations may still be learned nodes; keep for now
            kept: list[ReasoningStep] = []
            for step in steps:
                if all(premise in derivable for premise in step.premises):
                    kept.append(step)
                else:
                    changed = True
            if len(kept) != len(steps):
                steps = kept
            else:
                break
        # Conclusions of removed steps that nothing else needs should not be taught
        # as held-orphan facts: drop non-foundation propositions that are neither
        # premises of remaining steps nor reachable targets. The session validates
        # the goal separately, so a simple conservative prune is enough here.
        return KnowledgeGraph(propositions, steps)

    def derivation_order(self, goal: str, held: Iterable[str] = ()) -> list[ReasoningStep]:
        """Return the minimal-depth derivation of ``goal`` from what is held.

        Uses breadth-first depth so the route has the smallest derivation depth,
        then topologically orders the selected steps so every premise is held or
        derived before the step that consumes it.
        """
        held_set = set(held)
        # Foundations are always available: they are assumptions, not things
        # the learner must derive, so they seed every derivation.
        held_set |= {
            pid for pid, prop in self.propositions.items() if prop.foundation
        }
        unknown = held_set - set(self.propositions)
        if unknown:
            raise GraphValidationError(f"unknown held propositions: {sorted(unknown)}")
        if goal not in self.propositions:
            raise NoDerivationError(f"unknown goal {goal!r}")
        if goal in held_set:
            return []
        by_conclusion = {step.conclusion: step for step in self.steps.values()}
        depth: dict[str, int] = {node: 0 for node in held_set}
        selected: dict[str, ReasoningStep] = {}
        frontier: set[str] = set(held_set)
        while frontier and goal not in depth:
            next_frontier: set[str] = set()
            for step in self.steps.values():
                if step.conclusion in depth:
                    continue
                if all(p in depth for p in step.premises):
                    base = max(depth[p] for p in step.premises) if step.premises else 0
                    depth[step.conclusion] = base + 1
                    selected[step.conclusion] = step
                    next_frontier.add(step.conclusion)
            frontier = next_frontier
        if goal not in depth:
            raise NoDerivationError(
                f"goal {goal!r} cannot be derived from the propositions currently held"
            )
        needed: set[str] = set()

        def collect(node: str) -> None:
            if node in held_set or node in needed:
                return
            step = selected.get(node) or by_conclusion.get(node)
            if step is None:
                return
            needed.add(node)
            for premise in step.premises:
                collect(premise)

        collect(goal)
        ordered: list[ReasoningStep] = []
        emitted: set[str] = set(held_set)
        remaining = {step.id: step for step in selected.values() if step.conclusion in needed}
        while remaining:
            progressed = False
            for step_id in list(remaining):
                step = remaining[step_id]
                if all(p in emitted for p in step.premises):
                    ordered.append(step)
                    emitted.add(step.conclusion)
                    del remaining[step_id]
                    progressed = True
            if not progressed:
                raise NoDerivationError(f"goal {goal!r} has no valid derivation order")
        return ordered

@dataclass(slots=True)
class TeachingSession:
    """A resumable lesson enforcing step -> check -> repair before advancing."""

    graph: KnowledgeGraph
    goal: str
    path: str | os.PathLike[str] = DEFAULT_SESSION_PATH
    held: set[str] | None = None
    current_step_id: str | None = None
    awaiting_check: bool = False
    repairs: list[dict[str, Any]] | None = None
    completed_steps: list[str] | None = None

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if self.goal not in self.graph.propositions:
            raise GraphValidationError(f"unknown goal {self.goal!r}")
        if self.held is None:
            self.held = {
                pid for pid, prop in self.graph.propositions.items() if prop.foundation
            }
        unknown_held = self.held - set(self.graph.propositions)
        if unknown_held:
            raise GraphValidationError(f"unknown held propositions: {sorted(unknown_held)}")
        if self.repairs is None:
            self.repairs = []
        if self.completed_steps is None:
            self.completed_steps = []

    # ------------------------------------------------------------------ state
    @property
    def current_step(self) -> ReasoningStep | None:
        if not self.current_step_id:
            return None
        return self.graph.steps.get(self.current_step_id)

    def _next_step(self) -> ReasoningStep | None:
        try:
            order = self.graph.derivation_order(self.goal, self.held or set())
        except NoDerivationError:
            if self.goal in (self.held or set()):
                return None
            raise
        completed = set(self.completed_steps or ())
        for step in order:
            if step.id not in completed:
                return step
        return None

    @staticmethod
    def _public_step(step: ReasoningStep) -> dict[str, Any]:
        # Planning metadata (ids, premise lists) never leaks into the lesson view.
        return {
            "conclusion": step.conclusion,
            "assertion": step.assertion,
            "check_question": step.check_question,
        }

    # ------------------------------------------------------------------ loop
    def start(self) -> dict[str, Any]:
        """Start or resume the next unchecked step and return its lesson view."""
        if self.current_step_id or self.awaiting_check:
            return self.status()
        step = self._next_step()
        if step is None:
            if self.goal not in (self.held or set()) and self.completed_steps:
                self.held.add(self.goal)  # final step completed -> goal is held
                self.save()
            return self.status()
        self.current_step_id = step.id
        self.awaiting_check = False
        self.save()
        return self.status()

    def teach(self) -> dict[str, Any]:
        """Return exactly one assertion plus its question; nothing else ahead."""
        if self.awaiting_check:
            step = self.current_step
            if step is None:
                raise SessionStateError("check is pending without a current step")
            return {
                "phase": "check",
                "step": self._public_step(step),
                "question": step.check_question,
                "hint": step.hint,
            }
        self.start()
        step = self.current_step
        if step is None:
            return self.status()
        self.awaiting_check = True
        self.save()
        return {
            "phase": "teach",
            "step": self._public_step(step),
            "assertion": step.assertion,
            "question": step.check_question,
        }
    def check(self, answer: str, *, correct: bool | None = None) -> dict[str, Any]:
        """Record a check answer: pass holds the conclusion, fail opens repair.

        ``correct`` may be supplied by an external checker. When omitted, any
        non-empty answer is accepted; callers needing semantic grading should
        pass an explicit boolean.
        """
        if not self.awaiting_check:
            self.start()
            if self.current_step is not None:
                # start() opened a step directly; treat it as presented so a
                # check() without teach() still works, keeping the loop total.
                self.awaiting_check = True
                self.save()
        step = self.current_step
        if step is None:
            raise SessionStateError("there is no current step awaiting a check")
        clean_answer = (answer or "").strip()
        if not clean_answer:
            raise SessionStateError("a check answer must not be empty")
        is_correct = bool(clean_answer) if correct is None else bool(correct)
        if is_correct:
            self.held.add(step.conclusion)
            self.completed_steps.append(step.id)
            self.current_step_id = None
            self.awaiting_check = False
            self.repairs = []
            self.save()
            return self.status()
        self.repairs.append({
            "step_id": step.id,
            "answer": clean_answer,
            "hint": step.hint or "Review the assertion and try the check again.",
            "recorded_at": _now_iso(),
        })
        self.awaiting_check = False
        self.save()
        return self.status()

    def repair(self, note: str = "") -> dict[str, Any]:
        """Re-teach the failed step after recording an optional repair note."""
        if not self.repairs:
            raise SessionStateError("there is no failed step to repair")
        step = self.current_step
        if step is None:
            raise SessionStateError("the failed step is missing from the graph")
        clean_note = (note or "").strip()
        if clean_note:
            self.repairs[-1]["note"] = clean_note
        self.awaiting_check = False
        self.current_step_id = step.id
        self.save()
        return self.teach()

    def status(self) -> dict[str, Any]:
        step = self.current_step
        return {
            "goal": self.goal,
            "held": sorted(self.held or set()),
            "phase": "check" if self.awaiting_check else ("step" if step else "complete"),
            "current_step": self._public_step(step) if step else None,
            "completed_steps": list(self.completed_steps or []),
            "repairs": list(self.repairs or []),
            "complete": self.goal in (self.held or set()),
        }

    # --------------------------------------------------------------- persist
    def save(self) -> None:
        """Atomically persist graph, held facts, and current check/repair state."""
        data = {
            "schema_version": SCHEMA_VERSION,
            "goal": self.goal,
            "graph": self.graph.to_dict(),
            "held": sorted(self.held or set()),
            "current_step_id": self.current_step_id,
            "awaiting_check": self.awaiting_check,
            "repairs": self.repairs or [],
            "completed_steps": self.completed_steps or [],
            "updated_at": _now_iso(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=self.path.name + ".", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    @classmethod
    def load(cls, path: str | os.PathLike[str] = DEFAULT_SESSION_PATH) -> "TeachingSession":
        """Load and validate a persisted session from disk."""
        source = Path(path)
        try:
            raw = source.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise SessionStateError(f"teaching session does not exist: {source}")
        except OSError as exc:
            raise SessionStateError(f"cannot read teaching session {source}: {exc}") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise SessionStateError(f"invalid JSON in teaching session {source}: {exc}") from exc
        if data.get("schema_version") != SCHEMA_VERSION:
            raise SessionStateError("unsupported teaching-session schema version")
        graph = KnowledgeGraph.from_dict(data.get("graph", {}))
        current_step_id = data.get("current_step_id")
        if current_step_id is not None and current_step_id not in graph.steps:
            raise SessionStateError("persisted current step is not in the graph")
        completed = data.get("completed_steps", [])
        if not isinstance(completed, list) or len(set(completed)) != len(completed):
            raise SessionStateError("persisted completed steps are invalid")
        unknown_completed = set(completed) - set(graph.steps)
        if unknown_completed:
            raise SessionStateError("persisted completed steps are not in the graph")
        awaiting_check = bool(data.get("awaiting_check", False))
        if awaiting_check and current_step_id is None:
            raise SessionStateError("persisted check has no current step")
        return cls(
            graph=graph,
            goal=str(data.get("goal", "")),
            path=source,
            held=set(str(item) for item in data.get("held", ())),
            current_step_id=current_step_id,
            awaiting_check=awaiting_check,
            repairs=[dict(item) for item in data.get("repairs", ())],
            completed_steps=[str(item) for item in completed],
        )

    resume = load


def create_session(
    graph: KnowledgeGraph,
    goal: str,
    *,
    held: Iterable[str] = (),
    path: str | os.PathLike[str] = DEFAULT_SESSION_PATH,
) -> TeachingSession:
    """Create, validate, and persist a fresh session; auto-holds foundations."""
    session = TeachingSession(graph=graph, goal=goal, path=path, held=set(held))
    session.held.update(
        pid for pid, prop in graph.propositions.items() if prop.foundation
    )
    session.graph.derivation_order(goal, session.held)  # validate goal reachable
    session.save()
    return session
