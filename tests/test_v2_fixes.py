"""Unit tests for v2 working directory (cwd/cd), XML tool normalization, and executor completion."""

from __future__ import annotations

import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cli
from core.state import AgentState, default_plan, load_plan
from engine import adapters, context, executor
from engine.router import MODEL_XS
from engine.server import LlamaServerManager


class TestCwdAndCd(unittest.TestCase):
    def test_default_cwd_and_state_card(self):
        st = AgentState()
        expected_gintools = (Path.home() / ".gintools").resolve()
        if expected_gintools.is_dir():
            self.assertEqual(Path(st.cwd).resolve(), expected_gintools)
        else:
            self.assertEqual(st.cwd, os.getcwd())

        plan = default_plan("Inspect repo", ["Check files"])
        card = context.build_state_card(plan, plan["steps"][0], cwd=st.cwd)
        self.assertIn(f"Working Directory: {st.cwd}", card)

    def test_cd_tool_and_shell_cwd_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            sub = base / "subproj"
            sub.mkdir()

            st = AgentState(autonomy="autonomous", cwd=str(base))
            observed_cwds: list[str] = []

            fake_tools = mock.MagicMock()

            def fake_t_run(cmd):
                observed_cwds.append(os.path.realpath(os.getcwd()))
                return f"ran:{cmd}"

            fake_tools.t_run.side_effect = fake_t_run
            fake_tools.dispatch.return_value = "ok"

            tool_fn = adapters.make_tool_fn(
                tools_module=fake_tools,
                allow_path=base / "allow.txt",
            )

            # Relative cd updates state.cwd
            res_cd = tool_fn("[tool] cd subproj", st)
            self.assertIsNotNone(res_cd)
            self.assertFalse(res_cd.failed)
            self.assertEqual(res_cd.output, str(sub))
            self.assertEqual(st.cwd, str(sub))

            # Shell execution runs inside updated state.cwd
            res_run = tool_fn("[tool] run pwd", st)
            self.assertIsNotNone(res_run)
            self.assertEqual(observed_cwds, [str(sub)])

            # Invalid directory returns error and leaves state.cwd unchanged
            res_bad = tool_fn("[tool] workdir missing_dir", st)
            self.assertTrue(res_bad.failed)
            self.assertIn("error:", res_bad.output)
            self.assertEqual(st.cwd, str(sub))

    def test_cli_cwd_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            nested = base / "nested"
            nested.mkdir()

            out = io.StringIO()
            mgr = mock.MagicMock(spec=LlamaServerManager)
            mgr.base_url = "http://127.0.0.1:8080"
            mgr.check_health.return_value = True

            st = AgentState(cwd=str(base))
            session = cli.ReplSession(
                state=st,
                server_manager=mgr,
                chat_fn=lambda m, d: ("ok", "stop"),
                tool_fn=lambda r, s: None,
                plan_path=base / "plan.json",
                state_path=base / "state.md",
                allow_path=base / "allow.txt",
                out=out,
            )

            self.assertTrue(session.handle_line("/cwd"))
            self.assertIn(str(base), out.getvalue())

            self.assertTrue(session.handle_line("/cwd nested"))
            self.assertEqual(session.state.cwd, str(nested))

            self.assertTrue(session.handle_line("/cwd does_not_exist"))
            self.assertEqual(session.state.cwd, str(nested))
            self.assertIn("error:", out.getvalue())


class TestXmlNormalization(unittest.TestCase):
    def test_function_parameter_variants(self):
        xml_exec = (
            "<tool_call><function=exec><parameter=command>pytest -q</parameter>"
            "</function></tool_call>"
        )
        self.assertEqual(adapters.normalize_tool_syntax(xml_exec), "[tool] run pytest -q")

        xml_run = (
            "<tool_call>\n<function=run>\n<parameter=cmd>ls -la</parameter>\n</function>\n</tool_call>"
        )
        self.assertEqual(adapters.normalize_tool_syntax(xml_run), "[tool] run ls -la")

        xml_read = (
            "<tool_call><function=read><parameter=path>core/state.py</parameter>"
            "<parameter=start>1</parameter><parameter=end>20</parameter></function></tool_call>"
        )
        self.assertEqual(adapters.normalize_tool_syntax(xml_read), "[tool] read core/state.py 1 20")

        xml_write = (
            "<tool_call><function=write><parameter=path>a.py</parameter>"
            "<parameter=content>x = 1</parameter></function></tool_call>"
        )
        self.assertEqual(adapters.normalize_tool_syntax(xml_write), "[write] a.py\nx = 1\nEND")

        xml_edit = (
            "<tool_call><function=edit><parameter=path>a.py</parameter>"
            "<parameter=find>x = 1</parameter><parameter=replace>x = 2</parameter>"
            "</function></tool_call>"
        )
        self.assertEqual(
            adapters.normalize_tool_syntax(xml_edit),
            "[edit] a.py\n[find]\nx = 1\n[replace]\nx = 2\nEND",
        )

        xml_ls = "<tool_call><function=ls></function></tool_call>"
        self.assertEqual(adapters.normalize_tool_syntax(xml_ls), "[tool] ls .")

        xml_grep = (
            "<tool_call><function=grep><parameter=pattern>def main</parameter>"
            "<parameter=path>cli.py</parameter></function></tool_call>"
        )
        self.assertEqual(adapters.normalize_tool_syntax(xml_grep), "[tool] grep 'def main' cli.py")


class TestExecutorStrictCompletion(unittest.TestCase):
    def test_unexecuted_tool_call_retries_and_does_not_mark_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            plan_path = tmp_dir / "plan.json"
            state_path = tmp_dir / "state.md"
            plan = default_plan("Fix module", ["Edit sample.py"])
            st = AgentState(cwd=str(tmp_dir))

            replies = [
                "<tool_call><function=unknown_bad></function></tool_call>",
                "<tool_call><function=unknown_bad></function></tool_call>",
            ]

            def chat_fn(msgs, dec):
                return replies.pop(0), "stop"

            ex = executor.StepExecutor(
                chat_fn=chat_fn,
                tool_fn=lambda r, s: None,
                plan_path=plan_path,
                state_path=state_path,
                max_subturns=2,
                max_step_attempts=1,
            )
            res = ex.run_plan(st, plan)
            self.assertNotEqual(res.plan_status, "done")
            self.assertEqual(res.completed_steps, 0)
            self.assertEqual(res.step_results[0].status, "blocked")
            self.assertIn("unparsed or unexecuted tool call", res.step_results[0].last_error)

            persisted = load_plan(plan_path)
            self.assertEqual(persisted["steps"][0]["status"], "blocked")

    def test_code_step_cannot_complete_on_prose_alone_then_succeeds_with_tool(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            plan_path = tmp_dir / "plan.json"
            state_path = tmp_dir / "state.md"
            target_py = tmp_dir / "hello.py"

            plan = default_plan("Create hello.py", ["Write hello.py and verify"])
            st = AgentState(cwd=str(tmp_dir))

            turns = 0

            def chat_fn(msgs, dec):
                nonlocal turns
                turns += 1
                sys_prompt = msgs[0]["content"]
                for token in (
                    "[tool] run <shell command>",
                    "[tool] read <path> [start] [end]",
                    "[tool] ls [path]",
                    "[tool] grep <pattern> [path]",
                    "[tool] cd <path>",
                    "[write] <path>\n<content>\nEND",
                    "[append] <path>\n<content>\nEND",
                    "[edit] <path>\n[find]\n<old>\n[replace]\n<new>\nEND",
                    "never wrap single-line [tool] calls in END, XML, or code fences.",
                ):
                    self.assertIn(token, sys_prompt)
                self.assertIn(f"Working Directory: {tmp_dir}", msgs[1]["content"])
                if turns == 1:
                    return "I wrote hello.py and verified it.", "stop"
                if turns == 2:
                    return f"[write] hello.py\ndef greet():\n    return 'hi'\nEND", "stop"
                return "hello.py written and verified.", "stop"

            def tool_fn(reply, state):
                if reply.startswith("[write]"):
                    target_py.write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
                    return executor.ToolExecution(
                        output=f"wrote {target_py}",
                        failed=False,
                        edited_paths=[str(target_py)],
                    )
                return None

            ex = executor.StepExecutor(
                chat_fn=chat_fn,
                tool_fn=tool_fn,
                plan_path=plan_path,
                state_path=state_path,
                max_subturns=4,
            )
            res = ex.run_plan(st, plan)
            self.assertEqual(res.plan_status, "done")
            self.assertEqual(turns, 3)
            self.assertEqual(res.step_results[0].status, "done")

    def test_inline_backticks_web_aliases_and_unclosed_write_boundary(self):
        self.assertEqual(adapters.normalize_tool_syntax("`[tool] run pwd`"), "[tool] run pwd")
        self.assertEqual(adapters.normalize_tool_syntax("[tool] run` echo ok"), "[tool] run echo ok")
        self.assertEqual(
            adapters.normalize_tool_syntax(
                "<tool_call><function=fetch_url><parameter=url>https://example.com</parameter></function></tool_call>"
            ),
            "[tool] fetch https://example.com",
        )
        self.assertEqual(
            adapters.normalize_tool_syntax(
                "<tool_call><function=web_search><parameter=query>cat breeds</parameter></function></tool_call>"
            ),
            "[tool] web cat breeds",
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            st = AgentState(cwd=str(tmp_dir), autonomy="autonomous")
            tool_fn = adapters.make_tool_fn(allow_path=tmp_dir / "allow.txt", confirm_fn=lambda _p: "y")

            # Unclosed [write] before a top-level [tool] run must NOT swallow [tool] run into the .py file!
            reply = (
                "[write] calc.py\n"
                "def add(a, b):\n"
                "    return a + b\n"
                "[tool] run python3 -c \"import calc; print(calc.add(2, 3))\""
            )
            res = tool_fn(reply, st)
            self.assertIsNotNone(res)
            assert res is not None
            self.assertFalse(res.failed, res.output)
            self.assertIn("5", res.output)
            written = (tmp_dir / "calc.py").read_text(encoding="utf-8")
            self.assertNotIn("[tool]", written)
            self.assertEqual(written, "def add(a, b):\n    return a + b")

            # Truncated [write] at EOF without closing END refuses to corrupt file
            bad_res = tool_fn("[write] broken.py\nx = (", st)
            self.assertIsNotNone(bad_res)
            assert bad_res is not None
            self.assertTrue(bad_res.failed)
            self.assertIn("missing closing END", bad_res.output)
            self.assertFalse((tmp_dir / "broken.py").exists())

            # Shorthand [web]/[fetch]/[lookup] normalize cleanly & unclosed shell quote doesn't prompt
            self.assertEqual(
                adapters.normalize_tool_syntax('[web] search tor "most popular cat breeds"'),
                '[tool] web search tor "most popular cat breeds"',
            )
            self.assertEqual(
                adapters.normalize_tool_syntax("[fetch] https://example.com"),
                "[tool] fetch https://example.com",
            )
            self.assertTrue(executor.has_unexecuted_tool_call('[web] search tor "cat breeds"'))

            prompted = False

            def _never_prompt(_p: str) -> str:
                nonlocal prompted
                prompted = True
                return "y"

            cautious_tool = adapters.make_tool_fn(allow_path=tmp_dir / "allow.txt", confirm_fn=_never_prompt)
            quote_res = cautious_tool('[tool] run python3 -c "', AgentState(cwd=str(tmp_dir), autonomy="cautious"))
            self.assertIsNotNone(quote_res)
            assert quote_res is not None
            self.assertTrue(quote_res.failed)
            self.assertIn("unclosed quote", quote_res.output)
            self.assertFalse(prompted)

            # Multi-line XML <function=run> and multi-line raw [tool] run preserve newlines via [run]...END
            xml_multiline = (
                "<tool_call>\n"
                "<function=run>\n"
                "<parameter=command>\n"
                "python3 -c \"\n"
                "a = 6\n"
                "b = 7\n"
                "print(a * b)\n"
                "\"\n"
                "</parameter>\n"
                "</function>\n"
                "</tool_call>"
            )
            norm_ml = adapters.normalize_tool_syntax(xml_multiline)
            self.assertTrue(norm_ml.startswith("[run]\n"))
            self.assertIn("a = 6\nb = 7", norm_ml)
            self.assertTrue(norm_ml.endswith("\nEND"))
            ml_res = tool_fn(xml_multiline, st)
            self.assertIsNotNone(ml_res)
            assert ml_res is not None
            self.assertFalse(ml_res.failed, ml_res.output)
            self.assertEqual(ml_res.output.strip(), "42")

            raw_ml = "[tool] run python3 -c \"\nx = 10\nprint(x + 5)\n\""
            raw_ml_res = tool_fn(raw_ml, st)
            self.assertIsNotNone(raw_ml_res)
            assert raw_ml_res is not None
            self.assertFalse(raw_ml_res.failed, raw_ml_res.output)
            self.assertEqual(raw_ml_res.output.strip(), "15")

            # Native store/memory shorthands normalize cleanly
            self.assertEqual(adapters.normalize_tool_syntax("[note] find Smoke"), "[tool] note find Smoke")
            self.assertEqual(adapters.normalize_tool_syntax("[remember] test-pref"), "[tool] remember test-pref")


if __name__ == "__main__":
    unittest.main()
