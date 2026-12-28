"""Focused tests for engine/teach_session.py (isolated from /tutor and /teach)."""
import json
import tempfile
import unittest
from pathlib import Path

from engine.teach_session import (
    GraphValidationError,
    KnowledgeGraph,
    NoDerivationError,
    Proposition,
    ReasoningStep,
    SessionStateError,
    TeachingSession,
    create_session,
)


def lesson_graph() -> KnowledgeGraph:
    return KnowledgeGraph(
        propositions=[
            Proposition("axiom", "All cats are mammals.", foundation=True),
            Proposition("obs", "Whiskers is a cat.", foundation=True),
        ],
        steps=[
            ReasoningStep(
                id="s1",
                conclusion="is-mammal",
                premises=("obs", "axiom"),
                assertion="Because Whiskers is a cat and cats are mammals, Whiskers is a mammal.",
                check_question="Why does Whiskers qualify as a mammal?",
                answer="Because Whiskers is a cat and cats are mammals, Whiskers is a mammal.",
                hint="Name both premises.",
            ),
            ReasoningStep(
                id="s2",
                conclusion="goal",
                premises=("is-mammal",),
                assertion="Therefore mammals have metabolisms.",
                check_question="What did we establish before reaching this step?",
                answer="We established Whiskers is a mammal.",
                hint="",
            ),
        ],
    )


class GraphValidationTest(unittest.TestCase):
    def test_unknown_premise_rejected(self) -> None:
        with self.assertRaises(GraphValidationError):
            KnowledgeGraph(
                propositions=[],
                steps=[ReasoningStep("s", "c", ("missing",), "a", "q")],
            )

    def test_cycle_rejected(self) -> None:
        props = [
            Proposition("a", "A", foundation=True),
            Proposition("b", "B"),
            Proposition("c", "C"),
        ]
        steps = [
            ReasoningStep("s1", "b", ("a", "c"), "b asserted", "qb", "b"),
            ReasoningStep("s2", "c", ("b",), "c asserted", "qc", "c"),
            ReasoningStep("s3", "a", ("c",), "a restated", "qa", "a"),
        ]
        with self.assertRaises(GraphValidationError):
            KnowledgeGraph(props, steps)

    def test_duplicate_conclusion_rejected(self) -> None:
        props = [Proposition("a", "A", foundation=True)]
        steps = [
            ReasoningStep("s1", "b", ("a",), "first", "q1", "b"),
            ReasoningStep("s2", "b", ("a",), "second", "q2", "b"),
        ]
        with self.assertRaises(GraphValidationError):
            KnowledgeGraph(props, steps)


class DerivationTest(unittest.TestCase):
    def test_order_is_topological_and_minimal(self) -> None:
        graph = lesson_graph()
        order = graph.derivation_order("goal")
        self.assertEqual([s.id for s in order], ["s1", "s2"])

    def test_missing_premise_raises(self) -> None:
        broken = KnowledgeGraph(
            propositions=[Proposition("obs", "Whiskers is a cat.", foundation=True)],
            steps=[],
        )
        self.assertRaises(NoDerivationError, broken.derivation_order, "goal")

    def test_goal_already_held_returns_empty(self) -> None:
        graph = lesson_graph()
        self.assertEqual(graph.derivation_order("goal", {"goal"}), [])

    def test_prune_removes_held_steps_and_keeps_needed_work(self) -> None:
        graph = lesson_graph()
        pruned = graph.prune_held({"is-mammal"})
        remaining = [s.id for s in pruned.steps.values()]
        self.assertEqual(remaining, ["s2"])
        # the held premise is still usable as a foundation-free available premise
        order = pruned.derivation_order("goal", {"is-mammal"})
        self.assertEqual([s.id for s in order], ["s2"])


class SessionLoopTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "session.json"
        self.session = create_session(lesson_graph(), "goal", path=self.path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_foundations_auto_held(self) -> None:
        self.assertIn("axiom", self.session.held)
        self.assertIn("obs", self.session.held)

    def test_teach_exposes_exactly_one_step(self) -> None:
        view = self.session.teach()
        self.assertEqual(view["phase"], "teach")
        self.assertEqual(view["step"]["conclusion"], "is-mammal")
        self.assertNotIn("premises", view["step"])
        self.assertNotIn("s1", json.dumps(view))
        # later steps are never revealed
        self.assertNotIn("goal asserted", json.dumps(view).lower())

    def test_check_pass_advances_and_holds_conclusion(self) -> None:
        self.session.teach()
        status = self.session.check(
            "Because Whiskers is a cat and cats are mammals, Whiskers is a mammal.",
            correct=True,
        )
        self.assertIn("is-mammal", status["held"])
        self.assertEqual(status["completed_steps"], ["s1"])
        # the next teach call surfaces the next step only
        view = self.session.teach()
        self.assertEqual(view["step"]["conclusion"], "goal")

    def test_check_fail_opens_repair_then_reteaches_same_step(self) -> None:
        self.session.teach()
        status = self.session.check("I don't know", correct=False)
        self.assertEqual(status["phase"], "step")
        self.assertEqual(len(status["repairs"]), 1)
        self.assertEqual(status["repairs"][0]["step_id"], "s1")
        relearn = self.session.repair("review the premises")
        self.assertEqual(relearn["phase"], "teach")
        self.assertEqual(relearn["step"]["conclusion"], "is-mammal")

    def test_check_without_answer_rejected(self) -> None:
        self.session.teach()
        with self.assertRaises(SessionStateError):
            self.session.check("   ")

    def test_cannot_advance_before_check(self) -> None:
        # after a failed check, the same step is still pending; goal not held
        self.session.teach()
        self.session.check("nope", correct=False)
        self.assertNotIn("goal", self.session.held)

    def test_full_completion_marks_goal_held(self) -> None:
        self.session.teach()
        self.session.check("because premises", correct=True)
        self.session.teach()
        status = self.session.check("established is-mammal", correct=True)
        self.assertTrue(status["complete"])
        self.assertEqual(status["completed_steps"], ["s1", "s2"])

    def test_repair_without_failure_rejected(self) -> None:
        with self.assertRaises(SessionStateError):
            self.session.repair()


class PersistenceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "session.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_roundtrip_mid_lesson(self) -> None:
        session = create_session(lesson_graph(), "goal", path=self.path)
        session.teach()
        session.check("wrong", correct=False)
        session.save()  # failed check mutates state but leaves it in memory only
        reloaded = TeachingSession.load(self.path)
        self.assertEqual(reloaded.goal, "goal")
        self.assertNotIn("is-mammal", reloaded.held)
        self.assertEqual(len(reloaded.repairs), 1)
        # resume re-teaches the same pending step, no earlier steps skipped
        view = reloaded.teach()
        self.assertEqual(view["phase"], "teach")
        self.assertEqual(view["step"]["conclusion"], "is-mammal")

    def test_missing_file_raises_state_error(self) -> None:
        with self.assertRaises(SessionStateError):
            TeachingSession.load(self.path)

    def test_corrupt_json_raises_state_error(self) -> None:
        self.path.write_text("{not json", encoding="utf-8")
        with self.assertRaises(SessionStateError):
            TeachingSession.load(self.path)

    def test_persisted_check_state_survives_reload(self) -> None:
        session = create_session(lesson_graph(), "goal", path=self.path)
        session.teach()
        self.assertTrue(session.awaiting_check)
        reloaded = TeachingSession.load(self.path)
        self.assertTrue(reloaded.awaiting_check)
        status = reloaded.check("established via premises", correct=True)
        self.assertIn("is-mammal", status["held"])

    def test_schema_version_guard(self) -> None:
        session = create_session(lesson_graph(), "goal", path=self.path)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        data["schema_version"] = 99
        self.path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(SessionStateError):
            TeachingSession.load(self.path)


if __name__ == "__main__":
    unittest.main()