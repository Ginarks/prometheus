"""Unit tests for smoke-test fixes: autonomous 2>&1/unittest, ls flags, </tool>, wrap-up, and pasted /plan."""

from __future__ import annotations

import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cli
from core.policy import should_auto_approve_shell
from core.state import AgentState, default_plan, load_plan
from engine import adapters, context, executor
from engine.router import MODEL_XS, RouteDecision
from engine.server import LlamaServerManager


class TestAutonomousPolicyEnhancements(unittest.TestCase):
    def test_fd_redirection_and_dev_checks_in_autonomous(self):
        for safe_cmd in (
            'python3 -m unittest discover -s tests -p "test_v2_*.py" -v 2>&1 | tail -60',
            f"cd {Path(__file__).resolve().parents[1]} && python3 --version && ls -la",
            "python3 -m pip list | grep -i torch",
            "ls 2>/dev/null | sort | uniq",
            "echo ok 1>&2",
            "test -f cli.py && echo present",
            "systemctl status sshd",
            "git ls-files tests/ && git check-ignore -v tests/test_v2_fixes.py",
            'python3 -m unittest discover -s tests -p "test_v2_*.py" -v > /tmp/v2_test_out.txt 2>&1; echo "EXIT_CODE=$?"; echo "--- lines: $(wc -l < /tmp/v2_test_out.txt) ---"; tail -n 20 /tmp/v2_test_out.txt',
            "ls > /tmp/out.txt",
            "ls &> /tmp/out.txt",
        ):
            self.assertTrue(
                should_auto_approve_shell(safe_cmd, "autonomous"),
                f"Expected autonomous auto-approve: {safe_cmd}",
            )

        # Cautious mode still blocks /tmp writes and subshells
        self.assertFalse(should_auto_approve_shell("ls > /tmp/out.txt", "cautious"))
        self.assertFalse(should_auto_approve_shell("echo $(wc -l < /tmp/out.txt)", "cautious"))

        for unsafe_cmd in (
            "ls > cli.py",
            "ls > /tmp/../etc/passwd",
            "ls &> /etc/passwd",
            "ls > /tmp/sub/out.txt",
            "echo $(rm -rf /tmp/x)",
            "$(echo rm) -rf /tmp/x",
            "echo $(python3 -c 'print(1)')",
            "python3 -c 'import os; print(1)'",
            "python3 -m pip install requests",
            "sudo python3 -m unittest",
            "rm -rf /tmp/foo",
            "ls &",
        ):
            self.assertFalse(
                should_auto_approve_shell(unsafe_cmd, "autonomous"),
                f"Expected autonomous rejection: {unsafe_cmd}",
            )


class TestAdaptersSanitizationAndLs(unittest.TestCase):
    def test_stray_tool_tag_stripped_and_ls_flags_normalized(self):
        raw = "[tool] run python3 --version\n</tool>"
        self.assertEqual(adapters.normalize_tool_syntax(raw), "[tool] run python3 --version")

        dispatched_calls: list[str] = []
        fake_tools = mock.MagicMock()
        fake_tools.dispatch.side_effect = lambda arg: dispatched_calls.append(arg) or f"ok:{arg}"

        st = AgentState(autonomy="autonomous")
        tool_fn = adapters.make_tool_fn(tools_module=fake_tools)

        res_ls = tool_fn("[tool] ls -la /tmp", st)
        self.assertIsNotNone(res_ls)
        self.assertEqual(dispatched_calls, ["[tool] ls /tmp"])

        # Unrecognized verb reports actionable error instead of returning None
        fake_tools.dispatch.side_effect = lambda arg: None
        res_bad = tool_fn("[tool] python3 --version", st)
        self.assertIsNotNone(res_bad)
        self.assertTrue(res_bad.failed)
        self.assertIn("unknown tool verb 'python3'", res_bad.output)

    def test_suppress_stream_silences_tokens(self):
        st = AgentState(active_server_pid=10, active_server_model=MODEL_XS)
        mgr = mock.MagicMock(spec=LlamaServerManager)
        mgr.base_url = "http://127.0.0.1:8080"
        mgr.check_health.return_value = True

        buf = io.StringIO()
        chat_fn = adapters.make_chat_fn(
            st,
            mgr,
            show_thoughts=True,
            use_heartbeat=False,
            suppress_stream=True,
            stream_out=buf,
        )
        sse = [
            b'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"quiet reply"},"finish_reason":"stop"}]}\n',
            b"data: [DONE]\n",
        ]

        class _Resp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def __iter__(self):
                return iter(sse)

        with mock.patch("engine.adapters.urllib.request.urlopen", return_value=_Resp()):
            reply, reason = chat_fn([{"role": "user", "content": "hi"}], RouteDecision("xs", MODEL_XS, False, "test"))
        self.assertEqual(reply, "quiet reply")
        self.assertEqual(reason, "stop")
        self.assertEqual(buf.getvalue(), "")


class TestExecutorWrapUpAndConditionalSteps(unittest.TestCase):
    def test_conditional_step_does_not_force_redundant_tool_call(self):
        plan = default_plan(
            "Test flow",
            [
                "Run unittest",
                "If any test fails, inspect traceback",
                "Record discovery count and per-test results",
                "Cross-reference failing tests with modified files",
            ],
        )
        plan["steps"][0]["status"] = "done"
        self.assertTrue(executor.step_requires_tool_action(plan["steps"][0], plan))
        self.assertFalse(executor.step_requires_tool_action(plan["steps"][1], plan))
        self.assertFalse(executor.step_requires_tool_action(plan["steps"][2], plan))
        self.assertFalse(executor.step_requires_tool_action(plan["steps"][3], plan))

    def test_has_tool_failure_handles_exit_code_zero_accurately(self):
        self.assertFalse(executor.has_tool_failure("EXIT_CODE=0\nRan 18 tests in 0.1s\nOK"))
        self.assertFalse(executor.has_tool_failure("EXIT=0\n25 /tmp/v2_run.txt"))
        self.assertTrue(executor.has_tool_failure("exit 1: failure"))
        self.assertTrue(executor.has_tool_failure("EXIT_CODE=2"))
        self.assertTrue(executor.has_tool_failure("error: missing file"))
        self.assertTrue(executor.has_tool_failure("denied"))

    def test_state_card_retains_richer_prior_step_summary(self):
        plan = default_plan("Run tests", ["Run suite", "Summarize"])
        long_summary = "Ran 18 tests in 0.221s OK; all tests in test_v2_fixes, test_v2_overnight, and test_v2_smoke_fixes passed with zero errors; git status clean."
        plan["steps"][0]["status"] = "done"
        plan["steps"][0]["summary"] = long_summary
        card = context.build_state_card(plan, plan["steps"][1])
        self.assertIn("git status clean.", card)

    def test_wrap_up_synthesis_completes_after_last_subturn_tool_and_edit_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            plan = default_plan("Inspect", ["Run check"])
            st = AgentState(cwd=str(tmp_dir))

            tool_previews: list[tuple[str, bool]] = []
            calls = 0

            def chat_fn(msgs, dec):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return "[edit] missing.py\n[find]\nold\n[replace]\nnew\nEND", "stop"
                if calls == 2:
                    return "[tool] run python3 --version", "stop"
                # Triggered wrap-up synthesis call after subturn 2 tool
                self.assertTrue(dec.wrap_up)
                self.assertIn("do NOT emit new [tool] calls", msgs[1]["content"])
                return "Completed inspection after fixing edit.", "stop"

            def tool_fn(reply, state):
                if reply.startswith("[edit]"):
                    return executor.ToolExecution(
                        output="error: [find] not found - must match EXACTLY",
                        failed=True,
                    )
                return executor.ToolExecution(output="Python 3.14.10", failed=False)

            ex = executor.StepExecutor(
                chat_fn=chat_fn,
                tool_fn=tool_fn,
                plan_path=tmp_dir / "plan.json",
                state_path=tmp_dir / "state.md",
                max_subturns=2,
                on_tool=lambda out, failed: tool_previews.append((out, failed)),
            )
            res = ex.run_plan(st, plan)
            self.assertEqual(res.plan_status, "done")
            self.assertEqual(calls, 3)
            self.assertEqual(len(tool_previews), 2)
            self.assertIn("Hint: re-read target lines", tool_previews[0][0])


class TestCliPastedPlanAndExecQuietOutput(unittest.TestCase):
    def test_pasted_multiline_plan_saves_steps_directly_and_exec_shows_tool_previews(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out = io.StringIO()
            mgr = mock.MagicMock(spec=LlamaServerManager)
            mgr.base_url = "http://127.0.0.1:8080"
            mgr.check_health.return_value = True

            st = AgentState(cwd=str(tmp_dir), autonomy="autonomous")
            chat_calls = 0

            def chat_fn(msgs, dec):
                nonlocal chat_calls
                chat_calls += 1
                if chat_calls == 1:
                    return "[tool] run python3 --version", "stop"
                return "Verified Python version.", "stop"

            fake_tools = mock.MagicMock()
            fake_tools.t_run.return_value = "Python 3.14.10"
            tool_fn = adapters.make_tool_fn(tools_module=fake_tools, allow_path=tmp_dir / "allow.txt")

            session = cli.ReplSession(
                state=st,
                server_manager=mgr,
                chat_fn=chat_fn,
                tool_fn=tool_fn,
                plan_path=tmp_dir / "plan.json",
                state_path=tmp_dir / "state.md",
                allow_path=tmp_dir / "allow.txt",
                overnight_summary_path=tmp_dir / "last_overnight_run.md",
                out=out,
            )

            pasted = (
                "/plan Check Python\n\n"
                "1. Run python3 --version\n"
                "2. Report version"
            )
            self.assertTrue(session.handle_line(pasted))
            # Planner LLM was NOT called because numbered steps were pasted directly
            self.assertEqual(chat_calls, 0)
            loaded = load_plan(tmp_dir / "plan.json")
            self.assertEqual(len(loaded["steps"]), 2)
            self.assertEqual(loaded["steps"][0]["instruction"], "Run python3 --version")

            self.assertTrue(session.handle_line("/exec"))
            rendered = out.getvalue()
            self.assertIn("[·] -> Python 3.14.10", rendered)
            self.assertIn("[✓] step 1/2 | status=done", rendered)

    def test_final_step_active_subturns_allow_tools_and_checkpoint_tracks_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pkg = tmp_dir / "taskflow"
            pkg.mkdir()
            plan_path = tmp_dir / "plan.json"
            state_path = tmp_dir / "state.md"
            plan = default_plan("Write db.py", ["Create taskflow/db.py and verify"])
            st = AgentState(cwd=str(tmp_dir), autonomy="autonomous")
            seen_cards: list[str] = []

            calls = 0

            def chat_fn(msgs, _dec):
                nonlocal calls
                calls += 1
                seen_cards.append(msgs[1]["content"])
                # Exceed subturn cap while writing on attempt 1 so checkpoint preserves artifacts
                if calls <= 2:
                    return f"[write] taskflow/db.py\nVAL = {calls}\nEND", "stop"
                return "Done writing db.py.", "stop"

            tool_fn = adapters.make_tool_fn(allow_path=tmp_dir / "allow.txt")
            ex = executor.StepExecutor(
                chat_fn=chat_fn,
                tool_fn=tool_fn,
                plan_path=plan_path,
                state_path=state_path,
                max_subturns=2,
                max_step_attempts=2,
            )
            res = ex.run_plan(st, plan)
            self.assertEqual(res.plan_status, "done")
            self.assertNotIn("do NOT emit new [tool] calls", seen_cards[0])
            self.assertIn("taskflow/db.py(", context.build_workspace_snapshot(str(tmp_dir)))
            # Test checkpoint artifact tracking when max_subturns is exceeded mid-step
            plan2 = default_plan("Write db2.py", ["Create taskflow/db2.py"])
            calls2 = 0

            def _cap_chat(msgs, _dec):
                nonlocal calls2
                calls2 += 1
                if calls2 == 1:
                    return "[write] taskflow/db2.py\nX = 1\nEND", "stop"
                return "[tool] ls taskflow", "stop"

            ex2 = executor.StepExecutor(
                chat_fn=_cap_chat,
                tool_fn=tool_fn,
                plan_path=tmp_dir / "plan2.json",
                state_path=state_path,
                max_subturns=1,
                max_step_attempts=2,
            )
            res2 = ex2.run_step(st, plan2, plan2["steps"][0], is_final_step=True)
            self.assertEqual(res2.status, "checkpointed")
            persisted = load_plan(tmp_dir / "plan2.json")
            self.assertIn(str((pkg / "db2.py").resolve()), persisted["steps"][0].get("artifacts") or [])
            self.assertTrue(
                any("existing files already written" in item for item in persisted.get("scratchpad") or [])
            )

            # Repeated identical clean writes inject notice and auto-finalize only when named deliverables exist
            plan3 = default_plan("Write pkg files", ["Create taskflow/mod.py cleanly"])
            seen_prompts3: list[str] = []

            def _repeat_chat(msgs, _dec):
                seen_prompts3.append(msgs[-1]["content"])
                return "[write] taskflow/mod.py\nOK = True\nEND", "stop"

            ex3 = executor.StepExecutor(
                chat_fn=_repeat_chat,
                tool_fn=tool_fn,
                plan_path=tmp_dir / "plan3.json",
                state_path=state_path,
                max_subturns=6,
                max_step_attempts=1,
            )
            res3 = ex3.run_step(st, plan3, plan3["steps"][0], is_final_step=False)
            self.assertEqual(res3.status, "done")
            self.assertEqual(res3.subturns_used, 3)
            self.assertTrue(any("Do NOT repeat it" in p for p in seen_prompts3))

            # Truncated done_reason="length" write with unclosed block must NOT write partial code
            plan4 = default_plan("Write safe.py", ["Create safe.py"])
            calls4 = 0

            def _trunc_chat(msgs, _dec):
                nonlocal calls4
                calls4 += 1
                if calls4 == 1:
                    return "[write] safe.py\ndef f():\n    return (", "length"
                if calls4 == 2:
                    return "[write] safe.py\ndef f():\n    return 1\nEND", "stop"
                return "Created safe.py cleanly.", "stop"

            ex4 = executor.StepExecutor(
                chat_fn=_trunc_chat,
                tool_fn=tool_fn,
                plan_path=tmp_dir / "plan4.json",
                state_path=state_path,
                max_subturns=4,
                max_step_attempts=1,
            )
            res4 = ex4.run_step(st, plan4, plan4["steps"][0], is_final_step=False)
            self.assertEqual(res4.status, "done")
            self.assertEqual((tmp_dir / "safe.py").read_text(encoding="utf-8"), "def f():\n    return 1")


if __name__ == "__main__":
    unittest.main()
