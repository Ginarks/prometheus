"""Unit tests for unattended /exec loop mode, circuit breakers, overnight summary, and clean CLI formatting."""

from __future__ import annotations

import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cli
from core.state import AgentState, default_plan, load_plan, save_plan
from engine import adapters, executor
from engine.router import MODEL_XS, RouteDecision
from engine.server import LlamaServerManager


class TestUnattendedExecLoop(unittest.TestCase):
    def _make_session(self, tmp_dir: Path, chat_fn, tool_fn=None, *, max_step_attempts: int = 2, max_subturns: int = 4):
        mgr = mock.MagicMock(spec=LlamaServerManager)
        mgr.base_url = "http://127.0.0.1:8080"
        mgr.check_health.return_value = True

        out = io.StringIO()
        st = AgentState(cwd=str(tmp_dir))
        session = cli.ReplSession(
            state=st,
            server_manager=mgr,
            chat_fn=chat_fn,
            tool_fn=tool_fn or (lambda r, s: None),
            plan_path=tmp_dir / "plan.json",
            state_path=tmp_dir / "state.md",
            allow_path=tmp_dir / "allow.txt",
            overnight_summary_path=tmp_dir / "last_overnight_run.md",
            loop_backoff_seconds=0.0,
            max_subturns=max_subturns,
            out=out,
        )
        session.executor.max_step_attempts = max_step_attempts
        return session, out

    def test_exec_loop_completes_plan_and_writes_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            plan = default_plan("Complete multi-step job", ["Step alpha", "Step beta", "Step gamma"])
            save_plan(plan, tmp_dir / "plan.json")

            session, out = self._make_session(tmp_dir, chat_fn=lambda m, d: ("Verified step.", "stop"))
            self.assertTrue(session.handle_line("/exec loop"))

            output = out.getvalue()
            self.assertIn("[→] exec loop | goal=Complete multi-step job | steps=3 | max_cycles=50", output)
            self.assertIn("[✓] step 1/3 | status=done | subturns=1", output)
            self.assertIn("[✓] step 2/3 | status=done | subturns=1", output)
            self.assertIn("[✓] step 3/3 | status=done | subturns=1", output)
            self.assertIn("[✓] exec loop | status=done | 3/3 steps", output)

            summary_path = tmp_dir / "last_overnight_run.md"
            self.assertTrue(summary_path.is_file())
            summary_txt = summary_path.read_text(encoding="utf-8")
            self.assertIn("**Goal:** Complete multi-step job", summary_txt)
            self.assertIn("**Final Status:** done", summary_txt)
            self.assertIn("**Steps:** 3/3 completed (cycles=3)", summary_txt)

    def test_circuit_breaker_stops_after_consecutive_failures_on_same_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            plan = default_plan("Stuck step", ["Edit broken.py", "Follow up"])
            save_plan(plan, tmp_dir / "plan.json")

            # Allow high max_step_attempts so circuit breaker (3 consecutive fails) triggers first.
            session, out = self._make_session(
                tmp_dir,
                chat_fn=lambda m, d: ("prose only without tools", "stop"),
                max_step_attempts=10,
                max_subturns=1,
            )
            self.assertTrue(session.handle_line("/exec --until-done"))

            output = out.getvalue()
            self.assertIn("circuit breaker: step 1 failed 3 consecutive times", output)
            self.assertIn("[!] exec loop | status=blocked | 0/2 steps", output)

            persisted = load_plan(tmp_dir / "plan.json")
            self.assertEqual(persisted["status"], "blocked")
            self.assertEqual(persisted["steps"][0]["status"], "blocked")

            summary_txt = (tmp_dir / "last_overnight_run.md").read_text(encoding="utf-8")
            self.assertIn("**Final Status:** blocked", summary_txt)
            self.assertIn("circuit breaker: step 1 failed 3 consecutive times", summary_txt)

    def test_exec_loop_respects_max_cycles_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            plan = default_plan("Four steps", ["One", "Two", "Three", "Four"])
            save_plan(plan, tmp_dir / "plan.json")

            session, out = self._make_session(tmp_dir, chat_fn=lambda m, d: ("ok", "stop"))
            self.assertTrue(session.handle_line("/exec loop 2"))

            output = out.getvalue()
            self.assertIn("[!] exec loop | status=capped | 2/4 steps | max_cycles (2) reached", output)
            persisted = load_plan(tmp_dir / "plan.json")
            self.assertEqual(persisted["steps"][0]["status"], "done")
            self.assertEqual(persisted["steps"][1]["status"], "done")
            self.assertIn(persisted["steps"][2]["status"], ("pending", "in_progress"))
            self.assertEqual(persisted["steps"][2]["attempts"], 0)

            summary_txt = (tmp_dir / "last_overnight_run.md").read_text(encoding="utf-8")
            self.assertIn("**Final Status:** capped", summary_txt)
            self.assertIn("max_cycles (2) reached", summary_txt)

    def test_exec_loop_handles_keyboard_interrupt_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            plan = default_plan("Interruptible", ["First", "Second"])
            save_plan(plan, tmp_dir / "plan.json")

            calls = 0

            def chat_fn(msgs, dec):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return "first done", "stop"
                raise KeyboardInterrupt

            session, out = self._make_session(tmp_dir, chat_fn=chat_fn)
            self.assertTrue(session.handle_line("/exec --until-done"))

            output = out.getvalue()
            self.assertIn("[!] exec loop | status=interrupted | 1/2 steps | interrupted by user (Ctrl+C)", output)

            persisted = load_plan(tmp_dir / "plan.json")
            self.assertEqual(persisted["steps"][0]["status"], "done")
            self.assertEqual(persisted["steps"][1]["last_error"], "interrupted by user (Ctrl+C)")

            summary_txt = (tmp_dir / "last_overnight_run.md").read_text(encoding="utf-8")
            self.assertIn("**Final Status:** interrupted", summary_txt)


class TestCleanCliFormatting(unittest.TestCase):
    def test_thoughts_and_routing_suppressed_by_default_and_togglable(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out = io.StringIO()
            mgr = mock.MagicMock(spec=LlamaServerManager)
            mgr.base_url = "http://127.0.0.1:8080"
            mgr.check_health.return_value = True

            st = AgentState(cwd=str(tmp_dir), active_server_pid=123, active_server_model=MODEL_XS)
            session = cli.ReplSession(
                state=st,
                server_manager=mgr,
                plan_path=tmp_dir / "plan.json",
                state_path=tmp_dir / "state.md",
                allow_path=tmp_dir / "allow.txt",
                overnight_summary_path=tmp_dir / "last_overnight_run.md",
                out=out,
            )
            self.assertFalse(session.show_thoughts)
            self.assertFalse(session.verbose)

            sse_lines = [
                b'data: {"choices":[{"delta":{"reasoning_content":"secret-thought"}}]}\n',
                b'data: {"choices":[{"delta":{"content":"visible-answer"},"finish_reason":"stop"}]}\n',
                b"data: [DONE]\n",
            ]

            class _Resp:
                def __enter__(self):
                    return self
                def __exit__(self, *a):
                    return False
                def __iter__(self):
                    return iter(sse_lines)

            with mock.patch("engine.adapters.urllib.request.urlopen", return_value=_Resp()):
                session.handle_line("hello")
            first_out = out.getvalue()
            self.assertIn("visible-answer", first_out)
            self.assertNotIn("secret-thought", first_out)
            self.assertNotIn("[route ->", first_out)

            # Enable /thoughts on and /verbose on dynamically
            out.truncate(0)
            out.seek(0)
            session.handle_line("/thoughts on")
            session.handle_line("/verbose on")
            with mock.patch("engine.adapters.urllib.request.urlopen", return_value=_Resp()):
                session.handle_line("hello again")
            second_out = out.getvalue()
            self.assertIn("secret-thought", second_out)
            self.assertIn("[route ->", second_out)

    def test_status_markers_and_bounded_preview(self):
        self.assertEqual(cli.status_marker("done"), "[✓]")
        self.assertEqual(cli.status_marker("in_progress"), "[→]")
        self.assertEqual(cli.status_marker("blocked"), "[!]")
        self.assertEqual(cli.status_marker("pending"), "[·]")

        long_out = "\n".join(f"line {i}" for i in range(20))
        preview = cli._format_tool_preview(long_out, max_chars=80, max_lines=3)
        self.assertIn("line 0", preview)
        self.assertNotIn("line 19", preview)
        self.assertIn("chars]", preview)

    def test_granular_plan_parsing_and_exec_loop_auto_splits_blocked_step(self):
        from engine.cli_helpers import parse_plan_steps

        many = "\n".join(f"{i}. Task item {i}" for i in range(1, 17))
        parsed = parse_plan_steps(many)
        self.assertEqual(len(parsed), 16)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            plan = default_plan(
                "Build package",
                ["Step one", "Huge step two", "Step three"],
            )
            save_plan(plan, tmp_dir / "plan.json")

            def _chat_fn(msgs, dec):
                if "PLANNER mode" in msgs[0]["content"]:
                    return "1. Small part A of two\n2. Small part B of two", "stop"
                user_msg = msgs[1]["content"]
                if "Huge step two" in user_msg:
                    return "<function=broken_unparsed>", "stop"
                return "Completed small step.", "stop"

            mgr = mock.MagicMock(spec=LlamaServerManager)
            mgr.base_url = "http://127.0.0.1:8080"
            mgr.check_health.return_value = True
            out = io.StringIO()
            st = AgentState(cwd=str(tmp_dir))
            session = cli.ReplSession(
                state=st,
                server_manager=mgr,
                chat_fn=_chat_fn,
                tool_fn=lambda r, s: None,
                plan_path=tmp_dir / "plan.json",
                state_path=tmp_dir / "state.md",
                allow_path=tmp_dir / "allow.txt",
                overnight_summary_path=tmp_dir / "last_overnight_run.md",
                loop_backoff_seconds=0.0,
                max_subturns=1,
                out=out,
            )
            session.handle_line("/exec loop 10")
            persisted = load_plan(tmp_dir / "plan.json")
            self.assertEqual(persisted["status"], "done")
            self.assertEqual(len(persisted["steps"]), 4)
            self.assertEqual(persisted["replan_count"], 1)
            self.assertIn("Small part A of two", persisted["steps"][1]["instruction"])
            self.assertIn("Step three", persisted["steps"][3]["instruction"])
            self.assertIn("[replan] expanded step 2 (depth 0->1) into 2 sub-steps", out.getvalue())

    def test_recursive_proactive_decomposition_tree_rollup_and_depth_cap(self):
        from engine.cli_helpers import format_plan_summary
        from engine.plan_ops import expand_step_children, step_needs_decomposition
        from engine.router import ModelRouter

        st = AgentState(autonomy="autonomous")
        router = ModelRouter()
        plan_dec = router.route(
            st,
            step_text="Plan multi-module pkg",
            attempt=1,
            subturn=1,
            max_subturns=1,
            is_final_step=True,
            app_mode="planner",
        )
        self.assertFalse(plan_dec.wrap_up)

        # Trivial 1-file/verify steps stay flat; signature commas inside () don't trigger over-splitting
        self.assertFalse(step_needs_decomposition({"instruction": "Write taskflow/__init__.py with version only"}))
        self.assertFalse(
            step_needs_decomposition(
                {
                    "instruction": (
                        "Add taskflow/filters.py with pure helpers matches(task, priority=None, tags=None, done=None) "
                        'and parse_tags("a,b") for reuse and testing.'
                    )
                }
            )
        )
        self.assertFalse(
            step_needs_decomposition(
                {
                    "depth": 1,
                    "instruction": "[write] taskflow/filters.py (~55 lines) with normalize_tags and parse_tags " + ("x" * 180),
                }
            )
        )
        self.assertFalse(step_needs_decomposition({"instruction": "Run python3 -m unittest discover -s tests -v"}))
        self.assertTrue(
            step_needs_decomposition(
                {"instruction": "Implement taskflow/db.py and taskflow/store.py SQLite layers"}
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            st.cwd = str(tmp_dir)
            plan = default_plan(
                "Build taskflow",
                [
                    "Write taskflow/models.py",
                    "Implement taskflow/db.py and taskflow/store.py",
                    "Run unittest discover",
                ],
            )
            save_plan(plan, tmp_dir / "plan.json")

            def _rec_chat(msgs, dec):
                if "PLANNER mode" in msgs[0]["content"]:
                    # Depth-1 child #2 is intentionally multi-file ("Write taskflow/store.py and taskflow/extra.py"),
                    # testing both parent roll-up and that max_depth=1 blocks further depth-2 recursion.
                    return "1. Write taskflow/db.py\n2. Write taskflow/store.py and taskflow/extra.py", "stop"
                u = msgs[1]["content"]
                if "Write taskflow/models.py" in u:
                    return "[write] taskflow/models.py\nMODEL_OK = True\nEND", "stop"
                if "Write taskflow/db.py" in u:
                    return "[write] taskflow/db.py\nDB_OK = True\nEND", "stop"
                if "Write taskflow/store.py" in u:
                    return (
                        "[write] taskflow/store.py\nSTORE_OK = True\nEND\n"
                        "[write] taskflow/extra.py\nEXTRA_OK = True\nEND"
                    ), "stop"
                if "Run unittest discover" in u:
                    if "Latest Tool Output:" in u:
                        return "All tests verified cleanly.", "stop"
                    return "[tool] run python3 --version", "stop"
                return "Step verified.", "stop"

            mgr = mock.MagicMock(spec=LlamaServerManager)
            mgr.base_url = "http://127.0.0.1:8080"
            mgr.check_health.return_value = True
            out = io.StringIO()
            session = cli.ReplSession(
                state=st,
                server_manager=mgr,
                chat_fn=_rec_chat,
                tool_fn=adapters.make_tool_fn(),
                plan_path=tmp_dir / "plan.json",
                state_path=tmp_dir / "state.md",
                allow_path=tmp_dir / "allow.txt",
                overnight_summary_path=tmp_dir / "last_overnight_run.md",
                loop_backoff_seconds=0.0,
                max_subturns=4,
                out=out,
            )
            session.executor.max_depth = 1
            session.handle_line("/exec loop 20")

            persisted = load_plan(tmp_dir / "plan.json")
            self.assertEqual(persisted["status"], "done")
            # 3 original + 2 depth-1 children under step 2 = 5 steps total, all rolled up 'done'
            self.assertEqual(len(persisted["steps"]), 5)
            self.assertTrue(all(s["status"] == "done" for s in persisted["steps"]))
            self.assertEqual(persisted["steps"][1].get("depth", 0), 0)
            self.assertIn("Rolled up subtasks:", persisted["steps"][1]["summary"])
            self.assertEqual(persisted["steps"][2]["depth"], 1)
            self.assertEqual(persisted["steps"][2]["parent_uid"], persisted["steps"][1]["uid"])
            self.assertIn("[decompose] expanded step 2 (depth 0->1) into 2 sub-steps", out.getvalue())

            rendered = format_plan_summary(persisted)
            self.assertIn("      [✓] 3. (x1) Write taskflow/db.py", rendered)

            # replan_from_blocker filters pure read-only steps when coding steps exist
            from engine.repl_turns import replan_from_blocker
            session_ro = cli.ReplSession(
                state=st,
                server_manager=mgr,
                chat_fn=lambda _m, _d: (
                    "1. Read taskflow/models.py lines 1-60\n2. Write taskflow/stats.py\n3. Run py_compile",
                    "stop",
                ),
                tool_fn=lambda _r, _s: None,
                plan_path=tmp_dir / "plan_ro.json",
                state_path=tmp_dir / "state_ro.md",
                out=io.StringIO(),
            )
            filtered_steps = replan_from_blocker(session_ro, persisted, persisted["steps"][0], st)
            self.assertEqual(filtered_steps, ["Write taskflow/stats.py", "Run py_compile"])

            # generate_plan_spec retries once when planner emits only 1 milestone step, preserving CONTRACT
            from engine.repl_turns import generate_plan_spec
            gp_calls = 0

            def _one_then_many(_msgs, _dec):
                nonlocal gp_calls
                gp_calls += 1
                if gp_calls == 1:
                    return "CONTRACT: Store(db)->Task\n1. Build full taskflow package", "stop"
                return "1. Create models.py\n2. Create store.py\n3. Write tests\n4. Run unittest", "stop"

            session_gp = cli.ReplSession(
                state=st,
                server_manager=mgr,
                chat_fn=_one_then_many,
                tool_fn=lambda _r, _s: None,
                plan_path=tmp_dir / "plan_gp.json",
                state_path=tmp_dir / "state_gp.md",
                out=io.StringIO(),
            )
            gp_steps, gp_contract = generate_plan_spec(
                session_gp,
                "Build a complete taskflow CLI package with SQLite storage and unit tests",
            )
            self.assertEqual(gp_calls, 2)
            self.assertEqual(len(gp_steps), 4)
            self.assertEqual(gp_contract, "Store(db)->Task")


if __name__ == "__main__":
    unittest.main()
