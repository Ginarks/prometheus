"""Unit tests for subturn ceiling unification, routing wrap_up, streak scaling, swarm forwarding, and chat wrap-up."""

from __future__ import annotations

import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cli
from core.settings import MAX_CHAT_SUBTURNS_CEILING, MAX_SUBTURNS_CEILING, sanitize_settings
from core.state import AgentState, default_plan, load_plan
from engine import adapters, executor, repl_turns, swarm
from engine.router import TIER_CAVEMAN, TIER_XL, route_step


class _DummyServerManager:
    active_model = None
    active_ctx = 32768

    def check_health(self, _timeout: float = 0.5) -> bool:
        return True

    def ensure_tier(self, *_args, **_kwargs) -> None:
        return None


def _make_session(tmp: str, *, chat_fn, max_subturns: int = 14, max_chat_subturns: int = 8) -> tuple[cli.ReplSession, io.StringIO]:
    root = Path(tmp)
    buf = io.StringIO()
    sess = cli.ReplSession(
        state=AgentState(cwd=str(root), autonomy="unleashed"),
        chat_fn=chat_fn,
        server_manager=_DummyServerManager(),
        plan_path=root / "plan.json",
        allow_path=root / "allow.json",
        settings_path=root / "settings.json",
        sessions_dir=root / "sessions",
        max_subturns=max_subturns,
        max_chat_subturns=max_chat_subturns,
        out=buf,
    )
    return sess, buf


class TestSubturnBudget(unittest.TestCase):
    def test_apply_settings_and_sanitize_preserve_ceiling_40(self) -> None:
        clean = sanitize_settings({"max_subturns": 99, "max_chat_subturns": 99})
        self.assertEqual(clean["max_subturns"], MAX_SUBTURNS_CEILING)
        self.assertEqual(clean["max_chat_subturns"], MAX_CHAT_SUBTURNS_CEILING)

        with tempfile.TemporaryDirectory() as tmp:
            sess, _ = _make_session(tmp, chat_fn=lambda _m, _d: ("ok", "stop"))
            sess.apply_settings_dict({"max_subturns": 40, "max_chat_subturns": 30})
            self.assertEqual(sess.max_subturns, 40)
            self.assertEqual(sess.executor.max_subturns, 40)
            self.assertEqual(sess.max_chat_subturns, 30)

            sess.apply_settings_dict({"max_subturns": 99, "max_chat_subturns": 99})
            self.assertEqual(sess.max_subturns, MAX_SUBTURNS_CEILING)
            self.assertEqual(sess.max_chat_subturns, MAX_CHAT_SUBTURNS_CEILING)

    def test_route_step_does_not_force_wrap_up_on_subturn_1_for_final_step(self) -> None:
        st = AgentState(cwd=".", latched_caveman=True)
        d1 = route_step(st, "implement feature", attempt=1, subturn=1, max_subturns=40, is_final_step=True)
        self.assertFalse(d1.wrap_up)

        d_late = route_step(st, "implement feature", attempt=1, subturn=39, max_subturns=40, is_final_step=True)
        self.assertTrue(d_late.wrap_up)
        self.assertEqual(d_late.tier, TIER_CAVEMAN)

        d_retry = route_step(st, "implement feature", attempt=2, subturn=39, max_subturns=40, is_final_step=True)
        self.assertEqual(d_retry.tier, TIER_XL)

        d_err = route_step(st, "implement feature", attempt=1, subturn=39, max_subturns=40, stream_error=True)
        self.assertEqual(d_err.tier, TIER_XL)

        d_plan = route_step(st, "plan", attempt=1, subturn=39, max_subturns=40, is_final_step=True, app_mode="planner")
        self.assertFalse(d_plan.wrap_up)

    def test_executor_call_decision_wrap_up_tracks_active_wrap_up_only_and_reports_cap_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = default_plan("Build targets", ["Create mod.py and missing.py cleanly"])
            seen_wrap: list[bool] = []
            seen_use_tools: list[bool] = []

            def _chat(msgs, dec):
                seen_wrap.append(bool(dec.wrap_up))
                seen_use_tools.append(bool(dec.use_tools))
                if len(seen_wrap) == 1:
                    return "[write] mod.py\nVAL = 1\nEND", "stop"
                if len(seen_wrap) == 2:
                    return "[tool] run python3 -m unittest nonexistent_check", "stop"
                return "[write] mod.py\nVAL = 2\nEND", "stop"

            ex = executor.StepExecutor(
                chat_fn=_chat,
                tool_fn=adapters.make_tool_fn(allow_path=root / "allow.json"),
                plan_path=root / "plan.json",
                state_path=root / "state.json",
                max_subturns=6,
                max_step_attempts=2,
            )
            res = ex.run_step(AgentState(cwd=str(root), autonomy="unleashed"), plan, plan["steps"][0], is_final_step=True)
            self.assertEqual(res.status, "checkpointed")
            self.assertEqual(seen_wrap[:5], [False] * 5)
            self.assertTrue(len(seen_wrap) >= 6 and all(seen_wrap[5:]))
            self.assertEqual(seen_use_tools[:5], [True] * 5)
            self.assertTrue(not any(seen_use_tools[5:]))
            self.assertIn("step exceeded subturn cap", res.last_error)
            self.assertIn("used=6/6", res.last_error)
            self.assertIn("edited=1", res.last_error)
            self.assertIn("last_err=", res.last_error)
            persisted = load_plan(root / "plan.json")
            self.assertEqual(persisted["steps"][0]["last_error"], res.last_error)

    def test_read_only_and_no_edit_thresholds_scale_with_max_subturns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")

            # At max_subturns=40, read_only_abort = min(12, 40 // 3) = 12 (doesn't abort at 6).
            plan_ro = default_plan("Edit app", ["Update app.py cleanly"])
            ro_turns = 0

            def _ro_chat(_msgs, _dec):
                nonlocal ro_turns
                ro_turns += 1
                return "[tool] read app.py", "stop"

            ex_ro = executor.StepExecutor(
                chat_fn=_ro_chat,
                tool_fn=adapters.make_tool_fn(allow_path=root / "allow.json"),
                plan_path=root / "plan_ro.json",
                state_path=root / "state_ro.json",
                max_subturns=40,
            )
            res_ro = ex_ro.run_step(AgentState(cwd=str(root), autonomy="unleashed"), plan_ro, plan_ro["steps"][0])
            self.assertIn("read-only loop", res_ro.last_error)
            self.assertEqual(ro_turns, 12)
            self.assertEqual(res_ro.subturns_used, 12)

            # At max_subturns=40, no_edit_fail_abort = min(10, 40 // 4) = 10 (doesn't abort at 5).
            plan_tf = default_plan("Fix test", ["Fix failing test in app.py"])
            tf_turns = 0

            def _tf_chat(_msgs, _dec):
                nonlocal tf_turns
                tf_turns += 1
                return "[tool] run python3 -m unittest nonexistent_check", "stop"

            ex_tf = executor.StepExecutor(
                chat_fn=_tf_chat,
                tool_fn=adapters.make_tool_fn(allow_path=root / "allow.json"),
                plan_path=root / "plan_tf.json",
                state_path=root / "state_tf.json",
                max_subturns=40,
            )
            res_tf = ex_tf.run_step(AgentState(cwd=str(root), autonomy="unleashed"), plan_tf, plan_tf["steps"][0])
            self.assertIn("across 10 turns", res_tf.last_error)
            self.assertEqual(tf_turns, 10)
            self.assertEqual(res_tf.subturns_used, 10)

    def test_swarm_tool_forwards_session_max_subturns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sess, _ = _make_session(tmp, chat_fn=lambda _m, _d: ("ok", "stop"), max_subturns=28)
            seen_waves_subturns: list[int] = []
            seen_race_subturns: list[int] = []

            def _fake_waves(*_args, **kwargs):
                seen_waves_subturns.append(kwargs.get("max_subturns"))
                return swarm.SwarmSummary(mode="waves", completed_steps=2, total_steps=2, candidates_run=0, waves_executed=1)

            def _fake_race(*_args, **kwargs):
                seen_race_subturns.append(kwargs.get("max_subturns"))
                return (
                    executor.StepResult(step_id=1, status="done", attempts=1, subturns_used=1),
                    swarm.SwarmSummary(mode="best_of_n", completed_steps=1, total_steps=1, candidates_run=2, waves_executed=1, notes=["ok"]),
                )

            with mock.patch.object(swarm, "run_swarm_waves", side_effect=_fake_waves), mock.patch.object(
                swarm, "race_best_of_n_step", side_effect=_fake_race
            ):
                res_w = sess.tool_fn("[tool] swarm task one | task two", sess.state)
                res_r = sess.tool_fn("[tool] swarm race 2 | solve one", sess.state)

            self.assertIsNotNone(res_w)
            self.assertIsNotNone(res_r)
            self.assertEqual(seen_waves_subturns, [28])
            self.assertEqual(seen_race_subturns, [28])

    def test_plain_chat_runs_wrapup_and_surfaces_configurable_limit_notice(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "notes.txt").write_text("hello world\n", encoding="utf-8")
            calls: list[tuple[bool, bool]] = []

            def _chat(_msgs, dec):
                calls.append((bool(dec.use_tools), bool(dec.wrap_up)))
                if dec.use_tools:
                    return "[tool] read notes.txt", "stop"
                return "Synthesized summary from notes.txt.", "stop"

            sess, buf = _make_session(tmp, chat_fn=_chat, max_chat_subturns=2)
            repl_turns.run_chat_turn_loop(sess, "inspect notes")
            out = buf.getvalue()

            self.assertEqual(calls, [(True, False), (True, False), (False, True)])
            self.assertIn("reached max_chat_subturns=2", out)
            self.assertIn("/settings chat_subturns <N>", out)
            self.assertIn("GIN_MAX_CHAT_SUBTURNS", out)
            self.assertEqual(sess.state.msgs[-1]["role"], "assistant")
            self.assertEqual(sess.state.msgs[-1]["content"], "Synthesized summary from notes.txt.")

    def test_plain_chat_unexecuted_tool_at_cap_wraps_up_and_notifies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            calls: list[tuple[bool, bool]] = []

            def _chat(_msgs, dec):
                calls.append((bool(dec.use_tools), bool(dec.wrap_up)))
                if dec.use_tools:
                    return "[tool] nonexistent_verb arg", "stop"
                return "Partial wrap-up answer.", "stop"

            sess, buf = _make_session(tmp, chat_fn=_chat, max_chat_subturns=1)
            repl_turns.run_chat_turn_loop(sess, "do something")
            out = buf.getvalue()

            self.assertEqual(calls, [(True, False), (False, True)])
            self.assertIn("reached max_chat_subturns=1", out)
            self.assertEqual(sess.state.msgs[-1]["content"], "Partial wrap-up answer.")


if __name__ == "__main__":
    unittest.main()
