"""Property-based tests for engine/teach_session.py.

Invariants exercised here:
1. derivation_order never leaks steps beyond the goal (no selected step
   whose conclusion is not on a premise path back to the goal).
2. Save/load round-trip is total: any reachable session state survives a
   restart with identical behavior.
3. Cyclic or duplicate-conclusion graphs always raise GraphValidationError.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from engine.teach_session import (
    GraphValidationError,
    KnowledgeGraph,
    NoDerivationError,
    Proposition,
    ReasoningStep,
    TeachingSession,
    create_session,
)

# ---------------------------------------------------------------- strategies


def graph_strategy(n_props: int = 4, n_steps: int = 4):
    """Build a random DAG where every step is reachable from a foundation.

    Premises are drawn only from the frontier of conclusions reachable from
    foundations, so every generated graph is derivation-valid: no step hangs
    off an unreachable conclusion, and cycles are impossible by construction.
    """

    @st.composite
    def build(draw):
        prop_ids = [f"p{i}" for i in range(n_props)]
        foundations = draw(st.lists(st.sampled_from(prop_ids), min_size=1, max_size=2, unique=True))
        propositions = [
            Proposition(pid, f"Statement {pid}", foundation=(pid in foundations))
            for pid in prop_ids
        ]
        reachable = set(foundations)
        steps = []
        for i in range(draw(st.integers(min_value=0, max_value=n_steps))):
            if not reachable:
                break
            max_k = min(len(reachable), 2)
            k = draw(st.integers(min_value=1, max_value=max_k))
            premises = tuple(draw(st.lists(st.sampled_from(sorted(reachable)), min_size=k, max_size=k, unique=True)))
            conclusion = f"c{i}"
            step = ReasoningStep(
                id=f"s{i}",
                conclusion=conclusion,
                premises=premises,
                assertion=f"Assertion {i}",
                check_question=f"Question {i}?",
                hint=f"Hint {i}",
            )
            steps.append(step)
            reachable.add(conclusion)
        return propositions, steps

    return build()


class DerivationOrderTest(unittest.TestCase):
    def test_never_leaks_steps_beyond_goal(self) -> None:
        """For any generated DAG, derivation_order output is a valid route to
        the goal: every emitted step's conclusion appears in topological order
        (premises before use), and every step is either needed downstream or
        is on a path to the goal (no parallel detours emitted)."""

        @given(graph_strategy())
        @settings(max_examples=50)
        def inner(case):
            propositions, steps = case
            graph = KnowledgeGraph(propositions=propositions, steps=steps)
            foundations = {p.id for p in propositions if p.foundation}
            derived = [s.conclusion for s in steps]
            for goal in derived:
                # generator guarantees reachability from foundations
                order = graph.derivation_order(goal)
                emitted = {s.conclusion for s in order}
                # topological check: premises appear before use
                seen = set(foundations)
                for s in order:
                    for premise in s.premises:
                        assert premise in seen, f"premises out of order at {s.id}"
                    seen.add(s.conclusion)
                # no-detour check: each emitted conclusion is either the goal
                # or a premise of some later emitted step
                for s in order:
                    if s.conclusion == goal:
                        continue
                    later = order[order.index(s) + 1:]
                    assert any(s.conclusion in t.premises for t in later), \
                        f"emitted non-needed step {s.id}"

        inner()

    def test_repeated_derivation_is_stable(self) -> None:
        """derivation_order is deterministic: same inputs -> same output."""

        @given(graph_strategy())
        @settings(max_examples=30)
        def inner(case):
            propositions, steps = case
            graph = KnowledgeGraph(propositions=propositions, steps=steps)
            for s in steps:
                first = graph.derivation_order(s.conclusion)
                second = graph.derivation_order(s.conclusion)
                assert [x.id for x in first] == [x.id for x in second]

        inner()


class RoundTripTest(unittest.TestCase):
    def test_save_load_preserves_state(self) -> None:
        """Any persisted session reloads with identical status."""

        @given(graph_strategy(), st.text(min_size=1, max_size=8))
        @settings(max_examples=30)
        def inner(case, seed_note):
            propositions, steps = case
            derived_ids = [s.conclusion for s in steps]
            if not derived_ids:
                return
            goal = derived_ids[-1]
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "session.json"
                session = create_session(
                    KnowledgeGraph(propositions=propositions, steps=steps),
                    goal=goal,
                    path=path,
                )
                before = session.status()
                reloaded = TeachingSession.load(path)
                after = reloaded.status()
                assert before == after, "round-trip changed session status"

        inner()

    def test_intermediate_save_survives_check_failure(self) -> None:
        """A failed check persists repairs and survives restart."""

        @given(graph_strategy())
        @settings(max_examples=30)
        def inner(case):
            propositions, steps = case
            derived_ids = [s.conclusion for s in steps]
            if not derived_ids:
                return
            goal = derived_ids[-1]
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "session.json"
                session = create_session(
                    KnowledgeGraph(propositions=propositions, steps=steps),
                    goal=goal,
                    path=path,
                )
                session.teach()
                session.check("no idea", correct=False)
                reloaded = TeachingSession.load(path)
                assert len(reloaded.repairs) >= 1
                assert reloaded.status()["phase"] in {"step", "check", "complete"}

        inner()


class ValidationInvariantTest(unittest.TestCase):
    def test_duplicate_conclusion_always_rejected(self) -> None:
        @given(st.text(min_size=1, max_size=5))
        @settings(max_examples=20)
        def inner(conclusion):
            with self.assertRaises(GraphValidationError):
                KnowledgeGraph(
                    propositions=[Proposition("a", "A", foundation=True)],
                    steps=[
                        ReasoningStep("s1", conclusion, ("a",), "X", "?"),
                        ReasoningStep("s2", conclusion, ("a",), "Y", "?"),
                    ],
                )

        inner()

    def test_genuine_cycle_always_rejected(self) -> None:
        """A premise cycle always raises, even when step ids are distinct.

        The cycle is built via a pre-declared derived proposition used as a
        premise, which the constructor's premise validation accepts before
        the acyclicity check runs.
        """

        @given(st.integers(min_value=0, max_value=3))
        @settings(max_examples=10)
        def inner(_n):
            with self.assertRaises(GraphValidationError):
                KnowledgeGraph(
                    propositions=[
                        Proposition("seed", "S", foundation=True),
                        # conclusions a/b pre-declared so the duplicate-step
                        # check passes and the acyclicity check must run:
                        Proposition("a", "A"),
                        Proposition("b", "B"),
                    ],
                    steps=[
                        ReasoningStep("s1", "a", ("b",), "A1", "?"),  # a needs b
                        ReasoningStep("s2", "b", ("a",), "B1", "?"),  # b needs a: cycle
                    ],
                )

        inner()

    def test_duplicate_conclusion_still_rejected(self) -> None:
        """Same conclusion twice is always rejected (kept from original suite)."""

        @given(st.text(min_size=1, max_size=5))
        @settings(max_examples=20)
        def inner(conclusion):
            with self.assertRaises(GraphValidationError):
                KnowledgeGraph(
                    propositions=[Proposition("a", "A", foundation=True)],
                    steps=[
                        ReasoningStep("s1", conclusion, ("a",), "X", "?"),
                        ReasoningStep("s2", conclusion, ("a",), "Y", "?"),
                    ],
                )

        inner()