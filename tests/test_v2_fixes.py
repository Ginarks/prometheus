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

            # Closing [/run], [/tool], and [/write] tags normalize cleanly
            self.assertEqual(
                adapters.normalize_tool_syntax("[tool] run ls /tmp/taskflow[/run]"),
                "[tool] run ls /tmp/taskflow",
            )
            self.assertEqual(
                adapters.normalize_tool_syntax("[tool] web mdn[/tool]"),
                "[tool] web mdn",
            )
            self.assertEqual(
                adapters.normalize_tool_syntax("[write] a.py\nx = 1[/write]"),
                "[write] a.py\nx = 1\nEND",
            )

            # Inline END inside [tool] run command stays intact, heredocs merge into [run]...END, and mkdir/touch alias to run
            self.assertEqual(
                adapters.normalize_tool_syntax('[tool] run echo "=== END ==="'),
                '[tool] run echo "=== END ==="',
            )
            self.assertEqual(
                adapters.normalize_tool_syntax("[tool] mkdir -p sub/dir"),
                "[tool] run mkdir -p sub/dir",
            )
            self.assertEqual(
                adapters.normalize_tool_syntax("[mkdir] -p sub/dir2"),
                "[tool] run mkdir -p sub/dir2",
            )
            hd_reply = "[tool] run cat > hd.txt <<'EOF'\nhello heredoc\nEOF"
            self.assertEqual(
                adapters.normalize_tool_syntax(hd_reply),
                "[run]\ncat > hd.txt <<'EOF'\nhello heredoc\nEOF\nEND",
            )
            hd_res = tool_fn(hd_reply, st)
            self.assertIsNotNone(hd_res)
            assert hd_res is not None
            self.assertFalse(hd_res.failed, hd_res.output)
            self.assertEqual((tmp_dir / "hd.txt").read_text(encoding="utf-8").strip(), "hello heredoc")

            # [python] alias, cd && cmd chaining, and immediate .py SyntaxError detection
            self.assertEqual(
                adapters.normalize_tool_syntax('[python] -c "print(1)"'),
                '[tool] run python -c "print(1)"',
            )
            sub_dir = tmp_dir / "nested_cd"
            sub_dir.mkdir()
            cd_chain = tool_fn(f"[tool] cd {sub_dir} && pwd", st)
            self.assertIsNotNone(cd_chain)
            assert cd_chain is not None
            self.assertFalse(cd_chain.failed, cd_chain.output)
            self.assertEqual(Path(st.cwd).resolve(), sub_dir.resolve())
            self.assertIn(str(sub_dir.resolve()), cd_chain.output)

            syn_res = tool_fn("[write] broken_syn.py\ndef oops(:\n    pass\nEND", st)
            self.assertIsNotNone(syn_res)
            assert syn_res is not None
            self.assertTrue(syn_res.failed)
            self.assertIn("SyntaxError", syn_res.output)

            # XML append/edit preserves leading indentation on line 1
            cls_file = tmp_dir / "models.py"
            cls_file.write_text("class Task:\n    x = 1\n", encoding="utf-8")
            xml_append = (
                "<tool_call>\n<function=append>\n"
                f"<parameter=path>{cls_file}</parameter>\n"
                "<parameter=content>\n    @classmethod\n    def make(cls):\n        return cls()\n</parameter>\n"
                "</function>\n</tool_call>"
            )
            norm_app = adapters.normalize_tool_syntax(xml_append)
            self.assertIn("\n    @classmethod\n", norm_app)
            app_res = tool_fn(xml_append, st)
            self.assertIsNotNone(app_res)
            assert app_res is not None
            self.assertFalse(app_res.failed, app_res.output)
            self.assertIn("    @classmethod", cls_file.read_text(encoding="utf-8"))

            xml_edit = (
                "<tool_call><function=edit>"
                f"<parameter=path>{cls_file}</parameter>"
                "<parameter=find>\n    def make(cls):\n        return cls()\n</parameter>"
                "<parameter=replace>\n    def make(cls):\n        return None\n</parameter>"
                "</function></tool_call>"
            )
            edit_res = tool_fn(xml_edit, st)
            self.assertIsNotNone(edit_res)
            assert edit_res is not None
            self.assertFalse(edit_res.failed, edit_res.output)
            self.assertIn("return None", cls_file.read_text(encoding="utf-8"))

            # Empty append rejects instead of reporting 0-char success
            empty_app = tool_fn(f"[append] {cls_file}\nEND", st)
            self.assertIsNotNone(empty_app)
            assert empty_app is not None
            self.assertTrue(empty_app.failed)
            self.assertIn("cannot be empty", empty_app.output)

            # Unclosed heredoc refuses to run and does NOT wipe existing file
            readme = tmp_dir / "README_GUARD.md"
            readme.write_text("keep me", encoding="utf-8")
            hd_bad = tool_fn(f"[tool] run cat > {readme} << 'MDEOF'", st)
            self.assertIsNotNone(hd_bad)
            assert hd_bad is not None
            self.assertTrue(hd_bad.failed)
            self.assertIn("unclosed heredoc", hd_bad.output)
            self.assertEqual(readme.read_text(encoding="utf-8"), "keep me")

            # Duplicate leading 'run ' is stripped automatically (while here-string <<< stays valid)
            self.assertEqual(
                adapters.normalize_tool_syntax("<function=run><parameter=command>run echo hi</parameter></function>"),
                "[tool] run echo hi",
            )
            dup_res = tool_fn("[tool] run run echo hello-v2", st)
            self.assertIsNotNone(dup_res)
            assert dup_res is not None
            self.assertFalse(dup_res.failed, dup_res.output)
            self.assertEqual(dup_res.output.strip(), "hello-v2")

            # [tool] write/edit/append/run prefix normalization & execution
            self.assertEqual(
                adapters.normalize_tool_syntax("[tool] write sub.py\nx = 1\nEND"),
                "[write] sub.py\nx = 1\nEND",
            )
            self.assertEqual(
                adapters.normalize_tool_syntax("[tool] run\necho ok\nEND"),
                "[run]\necho ok\nEND",
            )
            tw_res = tool_fn("[tool] write tw.py\nVAL = 42\nEND", st)
            self.assertIsNotNone(tw_res)
            assert tw_res is not None
            self.assertFalse(tw_res.failed, tw_res.output)
            self.assertEqual((Path(st.cwd) / "tw.py").read_text(encoding="utf-8"), "VAL = 42")

            # Missing stdlib import detection (e.g. re.split without import re) vs valid/bound usage
            miss_res = tool_fn("[write] miss_re.py\ndef f(s):\n    return re.split(',', s)\nEND", st)
            self.assertIsNotNone(miss_res)
            assert miss_res is not None
            self.assertTrue(miss_res.failed)
            self.assertIn("missing import for stdlib module(s)", miss_res.output)
            self.assertIn("re", miss_res.output)

            ok_re = tool_fn("[write] ok_re.py\nimport re\ndef f(s):\n    return re.split(',', s)\nEND", st)
            self.assertIsNotNone(ok_re)
            assert ok_re is not None
            self.assertFalse(ok_re.failed, ok_re.output)

            # _UNEXECUTED_TOOL_RE does not trigger on plain prose labels like [read-only]
            self.assertFalse(executor.has_unexecuted_tool_call("[read-only] verified package files cleanly."))
            self.assertTrue(executor.has_unexecuted_tool_call("[write] a.py\nx = 1\nEND"))

            # repeat_loop mid-block truncation is caught and retried instead of treated as unparsed tool
            plan_rl = default_plan("Write file", ["Write mod.py cleanly"])
            calls_rl = 0

            def _repeat_loop_chat(_msgs, _dec):
                nonlocal calls_rl
                calls_rl += 1
                if calls_rl == 1:
                    return "<tool_call><function=write><parameter=path>mod.py</parameter><parameter=content>x=1", "repeat_loop"
                if calls_rl == 2:
                    return "[write] mod.py\nx = 1\nEND", "stop"
                return "Completed mod.py cleanly.", "stop"

            ex_rl = executor.StepExecutor(
                chat_fn=_repeat_loop_chat,
                tool_fn=tool_fn,
                plan_path=tmp_dir / "plan_rl.json",
                state_path=tmp_dir / "state_rl.md",
                max_subturns=4,
                max_step_attempts=1,
            )
            res_rl = ex_rl.run_step(st, plan_rl, plan_rl["steps"][0], is_final_step=False)
            self.assertEqual(res_rl.status, "done")
            self.assertEqual((Path(st.cwd) / "mod.py").read_text(encoding="utf-8"), "x = 1")

            # Rescue <parameter=find] + inline [replace] ... END typo inside XML <function=edit>
            typo_edit = (
                "<tool_call><function=edit>"
                f"<parameter=path>{Path(st.cwd) / 'mod.py'}</parameter>"
                "<parameter=find]\nx = 1\n[replace]\nx = 99\nEND\n</parameter>"
                "</function></tool_call>"
            )
            typo_res = tool_fn(typo_edit, st)
            self.assertIsNotNone(typo_res)
            assert typo_res is not None
            self.assertFalse(typo_res.failed, typo_res.output)
            self.assertEqual((Path(st.cwd) / "mod.py").read_text(encoding="utf-8"), "x = 99")

            # Anti-read-loop hint injects after 3 consecutive reads on a write step
            plan_rd = default_plan("Write db", ["Write db.py with TaskStore"])
            seen_rd: list[str] = []
            calls_rd = 0

            def _read_loop_chat(msgs, _dec):
                nonlocal calls_rd
                seen_rd.append(msgs[-1]["content"])
                calls_rd += 1
                if calls_rd <= 3:
                    return f"[tool] read mod.py 1 {calls_rd}", "stop"
                if calls_rd == 4:
                    return "[write] db.py\nclass TaskStore:\n    pass\nEND", "stop"
                return "Created db.py.", "stop"

            ex_rd = executor.StepExecutor(
                chat_fn=_read_loop_chat,
                tool_fn=tool_fn,
                plan_path=tmp_dir / "plan_rd.json",
                state_path=tmp_dir / "state_rd.md",
                max_subturns=6,
                max_step_attempts=1,
            )
            res_rd = ex_rd.run_step(st, plan_rd, plan_rd["steps"][0], is_final_step=False)
            self.assertEqual(res_rd.status, "done")
            self.assertTrue(any("read/inspected files 3+ times without writing" in p for p in seen_rd))

            # Stray </think>, glued pathEND (without hurting APPEND), and unix flags in native_grep
            self.assertEqual(adapters.normalize_tool_syntax("[tool] ls /tmp/dir</think>"), "[tool] ls /tmp/dir")
            self.assertEqual(adapters.normalize_tool_syntax("[tool] ls /tmp/dirEND"), "[tool] ls /tmp/dir")
            self.assertEqual(adapters.normalize_tool_syntax("[tool] run echo APPEND"), "[tool] run echo APPEND")
            grep_res = tool_fn(f"[tool] grep -ni 'STATUS' {Path(st.cwd) / 'mod.py'}", st)
            self.assertIsNotNone(grep_res)
            assert grep_res is not None
            self.assertFalse(grep_res.failed, grep_res.output)
            self.assertIn("no matches", grep_res.output)

            # Inline backticked `[tool] run ...` is rejected as unexecuted summary, while verified deliverable finalizes on final subturn
            self.assertTrue(executor.has_unexecuted_tool_call("Let me check `[tool] run ls -la`"))
            plan_wrap = default_plan("Final subturn hygiene", ["Write wrap_mod.py"])
            calls_wrap = 0

            def _wrap_hygiene_chat(_msgs, _dec):
                nonlocal calls_wrap
                calls_wrap += 1
                if calls_wrap == 1:
                    return "[write] wrap_mod.py\nVAL = 7\nEND", "stop"
                return "Let me double check `[tool] run python3 wrap_mod.py`", "stop"

            ex_wrap = executor.StepExecutor(
                chat_fn=_wrap_hygiene_chat,
                tool_fn=tool_fn,
                plan_path=tmp_dir / "plan_wrap.json",
                state_path=tmp_dir / "state_wrap.md",
                max_subturns=2,
                max_step_attempts=1,
            )
            res_wrap = ex_wrap.run_step(st, plan_wrap, plan_wrap["steps"][0], is_final_step=False)
            self.assertEqual(res_wrap.status, "done")
            self.assertNotIn("[tool] run", res_wrap.summary)

            # native_append adds blank line before top-level def/class/@ and native_edit [blankline-normalized] matches cleanly
            pep_path = Path(st.cwd) / "pep.py"
            pep_path.write_text("def a():\n    return 1", encoding="utf-8")
            pep_app = tool_fn("[append] pep.py\n@classmethod\ndef b(cls):\n    return 2\nEND", st)
            self.assertIsNotNone(pep_app)
            assert pep_app is not None
            self.assertFalse(pep_app.failed, pep_app.output)
            self.assertIn("return 1\n\n@classmethod", pep_path.read_text(encoding="utf-8"))

            bl_edit = tool_fn(
                "[edit] pep.py\n[find]\ndef a():\n    return 1\n@classmethod\ndef b(cls):\n[replace]\ndef a():\n    return 10\n\n@classmethod\ndef b(cls):\nEND",
                st,
            )
            self.assertIsNotNone(bl_edit)
            assert bl_edit is not None
            self.assertFalse(bl_edit.failed, bl_edit.output)
            self.assertIn("blankline-normalized", bl_edit.output)
            self.assertIn("return 10", pep_path.read_text(encoding="utf-8"))

            # extract_goal_workspace_dir auto-switches from default BASE_DIR to target external workspace
            from core.state import BASE_DIR
            ext_ws = executor.extract_goal_workspace_dir(
                f"Build project in {tmp_dir} with tests",
                str(BASE_DIR),
            )
            self.assertEqual(ext_ws, str(tmp_dir.resolve()))
            self.assertIsNone(
                executor.extract_goal_workspace_dir(f"Build in {tmp_dir}", str(Path(st.cwd)))
            )

            # [tool] run cat|ls inspection commands count toward anti-read-loop hint,
            # and shell-created deliverables finalize cleanly at max_subturns
            self.assertTrue(executor._is_read_only_reply("[tool] run cat pyproject.toml"))
            self.assertFalse(executor._is_read_only_reply("[tool] run python3 check.py"))

            plan_sh = default_plan("Verify check_shell.py", ["Create check_shell.py and verify"])
            calls_sh = 0
            seen_sh: list[str] = []

            def _shell_deliverable_chat(msgs, _dec):
                nonlocal calls_sh
                seen_sh.append(msgs[-1]["content"])
                calls_sh += 1
                if calls_sh <= 3:
                    return "[tool] run ls -la", "stop"
                if calls_sh == 4:
                    return f"[tool] run printf 'OK = 1\\n' > {Path(st.cwd) / 'check_shell.py'} && python3 {Path(st.cwd) / 'check_shell.py'}", "stop"
                return "Wait `[tool] run ls`", "stop"

            ex_sh = executor.StepExecutor(
                chat_fn=_shell_deliverable_chat,
                tool_fn=tool_fn,
                plan_path=tmp_dir / "plan_sh.json",
                state_path=tmp_dir / "state_sh.md",
                max_subturns=5,
                max_step_attempts=1,
            )
            res_sh = ex_sh.run_step(st, plan_sh, plan_sh["steps"][0], is_final_step=False)
            self.assertEqual(res_sh.status, "done")
            self.assertTrue(any("read/inspected files 3+ times without writing" in p for p in seen_sh))

            # Verb quirk normalization: [tool] read], [tool] cat, [tool] <path>, and [tool] ls -A
            self.assertEqual(adapters.normalize_tool_syntax("[tool] read] mod.py"), "[tool] read mod.py")
            self.assertEqual(adapters.normalize_tool_syntax("[tool] /tmp/queries.py"), "[tool] read /tmp/queries.py")
            self.assertEqual(adapters.normalize_tool_syntax("[tool] mod.py 1 20"), "[tool] read mod.py 1 20")
            self.assertEqual(adapters.normalize_tool_syntax("[tool] cat mod.py"), "[tool] read mod.py")
            self.assertEqual(adapters.normalize_tool_syntax("[tool] cat -n mod.py"), "[tool] run cat -n mod.py")
            ls_a_res = tool_fn("[tool] ls -A", st)
            self.assertIsNotNone(ls_a_res)
            assert ls_a_res is not None
            self.assertFalse(ls_a_res.failed, ls_a_res.output)
            self.assertIn("mod.py", ls_a_res.output)

            # Stub-only .py deliverable (docstring + imports, zero defs/logic) MUST fail verification on Implement steps
            plan_stub = default_plan("Build stats", ["Implement stats.py with compute_stats()"])
            calls_stub = 0

            def _stub_chat(_msgs, _dec):
                nonlocal calls_stub
                calls_stub += 1
                if calls_stub == 1:
                    return '[write] stats.py\n"""Stats helpers."""\nfrom datetime import datetime\nEND', "stop"
                return "Completed stats.py.", "stop"

            ex_stub = executor.StepExecutor(
                chat_fn=_stub_chat,
                tool_fn=tool_fn,
                plan_path=tmp_dir / "plan_stub.json",
                state_path=tmp_dir / "state_stub.md",
                max_subturns=2,
                max_step_attempts=1,
            )
            res_stub = ex_stub.run_step(st, plan_stub, plan_stub["steps"][0], is_final_step=False)
            self.assertEqual(res_stub.status, "blocked")
            self.assertIn("stub-only", res_stub.last_error)

            # Persistent read_only_streak across failed grep inspections halts runaway read loops at 6 reads
            plan_loop = default_plan("Extend io", ["Extend mod.py with export_json()"])
            loop_calls = 0

            def _persistent_read_chat(_msgs, _dec):
                nonlocal loop_calls
                loop_calls += 1
                if loop_calls == 2:
                    return "[tool] run grep -q DEFINITELY_MISSING mod.py", "stop"
                return "[tool] read mod.py 1 20", "stop"

            ex_loop = executor.StepExecutor(
                chat_fn=_persistent_read_chat,
                tool_fn=tool_fn,
                plan_path=tmp_dir / "plan_loop.json",
                state_path=tmp_dir / "state_loop.md",
                max_subturns=10,
                max_step_attempts=1,
            )
            res_loop = ex_loop.run_step(st, plan_loop, plan_loop["steps"][0], is_final_step=False)
            self.assertEqual(res_loop.status, "blocked")
            self.assertLess(res_loop.subturns_used, 10)
            self.assertIn("read-only loop", res_loop.last_error)

            # Reading source files containing "failed"/"error:"/"missing" must NEVER mark tool_exec.failed=True
            (Path(st.cwd) / "err_words.py").write_text(
                'def handle():\n    return "error: missing task; failed status"\n',
                encoding="utf-8",
            )
            read_err_words = tool_fn("[tool] read err_words.py 1 10", st)
            self.assertIsNotNone(read_err_words)
            assert read_err_words is not None
            self.assertFalse(read_err_words.failed, read_err_words.output)
            cat_err_words = tool_fn("[tool] run cat -n err_words.py", st)
            self.assertIsNotNone(cat_err_words)
            assert cat_err_words is not None
            self.assertFalse(cat_err_words.failed, cat_err_words.output)
            self.assertTrue(executor._is_read_only_reply("[tool] run awk 'NR>=1' err_words.py"))

            # build_state_card keeps Module Symbols when Latest Tool Output is large
            big_out = "\n".join(f"line {n}: " + ("x" * 60) for n in range(30))
            sym_card = context.build_state_card(
                default_plan("Build app", ["Extend err_words.py"]),
                latest_tool_output=big_out,
                cwd=st.cwd,
                target_tokens=800,
            )
            self.assertIn("Module Symbols:", sym_card)
            self.assertIn("err_words.py", sym_card)

            # Leaked toolu_* call IDs and phantom str: XML fragments normalize cleanly
            self.assertEqual(
                adapters.normalize_tool_syntax("[tool] read mod.py 1 20 toolu_01UO1v3Y2QqjQ1Y2n9sW1uZ9u"),
                "[tool] read mod.py 1 20",
            )
            self.assertEqual(
                adapters.normalize_tool_syntax("<tool_call><id>toolu_01UO1v3Y2QqjQ1Y2n9sW1xHu</id></tool_call>"),
                "",
            )
            self.assertEqual(
                adapters.normalize_tool_syntax(
                    "<tool_call><id>toolu_01abc1234567890</id><function=read>"
                    "<parameter=path>mod.py</parameter><parameter=id>toolu_01abc1234567890</parameter>"
                    "</function></tool_call>"
                ),
                "[tool] read mod.py",
            )
            self.assertEqual(adapters.normalize_tool_syntax("<tool_call>str: int</tool_call>"), "")

            # "make ..." coding steps must count as step_expects_edit=True and never finalize done on read-only loops
            plan_make = default_plan("Build helper", ["In mod.py, make Helper return 42"])
            ex_make = executor.StepExecutor(
                chat_fn=lambda _m, _d: ("[tool] read mod.py 1 20", "stop"),
                tool_fn=tool_fn,
                plan_path=tmp_dir / "plan_make.json",
                state_path=tmp_dir / "state_make.md",
                max_subturns=8,
                max_step_attempts=1,
            )
            res_make = ex_make.run_step(st, plan_make, plan_make["steps"][0], is_final_step=False)
            self.assertEqual(res_make.status, "blocked")
            self.assertIn("read-only loop", res_make.last_error)

            # Empty model reply appends explicit nudge to history and surfaces on_tool before retrying
            plan_empty = default_plan("Empty retry", ["Create empty_ok.py"])
            empty_calls = 0
            empty_previews: list[tuple[str, bool]] = []

            def _empty_then_write_chat(msgs, _dec):
                nonlocal empty_calls
                empty_calls += 1
                if empty_calls == 1:
                    return "", "stop"
                if empty_calls == 2:
                    self.assertIn("empty reply", msgs[-1]["content"].lower())
                    return "[write] empty_ok.py\nVAL = 1\nEND", "stop"
                return "Created empty_ok.py.", "stop"

            ex_empty = executor.StepExecutor(
                chat_fn=_empty_then_write_chat,
                tool_fn=tool_fn,
                plan_path=tmp_dir / "plan_empty.json",
                state_path=tmp_dir / "state_empty.md",
                max_subturns=4,
                max_step_attempts=1,
                on_tool=lambda out, failed: empty_previews.append((out, failed)),
            )
            res_empty = ex_empty.run_step(st, plan_empty, plan_empty["steps"][0], is_final_step=False)
            self.assertEqual(res_empty.status, "done")
            self.assertTrue(any(failed and "empty reply" in out for out, failed in empty_previews))

            # Anthropic <invoke name="edit"><parameter name="old_str">...</invoke> normalizes cleanly
            inv_edit = (
                '<invoke name="edit">'
                '<parameter name="path">empty_ok.py</parameter>'
                '<parameter name="old_str">VAL = 1</parameter>'
                '<parameter name="new_str">VAL = 2</parameter>'
                "</invoke>"
            )
            inv_res = tool_fn(inv_edit, st)
            self.assertIsNotNone(inv_res)
            assert inv_res is not None
            self.assertFalse(inv_res.failed, inv_res.output)
            self.assertEqual((Path(st.cwd) / "empty_ok.py").read_text(encoding="utf-8"), "VAL = 2")

            # Pending unittest failure blocks step from finalizing on a follow-up read until tests pass
            plan_tf = default_plan("Fix test", ["Update empty_ok.py and run unittest"])
            tf_calls = 0

            def _test_fail_then_read(_msgs, _dec):
                nonlocal tf_calls
                tf_calls += 1
                if tf_calls == 1:
                    return "[write] empty_ok.py\nVAL = 3\nEND", "stop"
                if tf_calls == 2:
                    return "[tool] run python3 -c \"import sys; print('unittest fail'); sys.exit(1)\"", "stop"
                if tf_calls == 3:
                    return "[tool] read empty_ok.py 1 10", "stop"
                return "All done.", "stop"

            ex_tf = executor.StepExecutor(
                chat_fn=_test_fail_then_read,
                tool_fn=tool_fn,
                plan_path=tmp_dir / "plan_tf.json",
                state_path=tmp_dir / "state_tf.md",
                max_subturns=3,
                max_step_attempts=1,
            )
            res_tf = ex_tf.run_step(st, plan_tf, plan_tf["steps"][0], is_final_step=False)
            self.assertEqual(res_tf.status, "blocked")

            # Unparsed tool call repetition bails early at streak 4 with specific parse diagnosis
            plan_up = default_plan("Unparsed bail", ["Update empty_ok.py"])
            up_seen: list[str] = []

            def _bad_edit_chat(msgs, _dec):
                up_seen.append(msgs[-1]["content"])
                return "<tool_call><function=edit><parameter=path>empty_ok.py</parameter><parameter=find>VAL</parameter></function></tool_call>", "stop"

            ex_up = executor.StepExecutor(
                chat_fn=_bad_edit_chat,
                tool_fn=tool_fn,
                plan_path=tmp_dir / "plan_up.json",
                state_path=tmp_dir / "state_up.md",
                max_subturns=8,
                max_step_attempts=1,
            )
            res_up = ex_up.run_step(st, plan_up, plan_up["steps"][0], is_final_step=False)
            self.assertEqual(res_up.status, "blocked")
            self.assertEqual(res_up.subturns_used, 4)
            self.assertTrue(any("missing [replace]" in s for s in up_seen))

            # <function=tool] and positional <function=write] bracket typos normalize cleanly
            self.assertEqual(
                adapters.normalize_tool_syntax("<tool_call> <function=tool] read empty_ok.py 1 20 END </tool]"),
                "[tool] read empty_ok.py 1 20",
            )
            self.assertEqual(
                adapters.normalize_tool_syntax("<tool_call> <function=tool] run ls taskflow </parameter> </function> </tool_"),
                "[tool] run ls taskflow",
            )
            self.assertEqual(
                adapters.normalize_tool_syntax("<tool_call> <function=write] sub_pos.py\nVAL = 9\n</function></tool_call>"),
                "[write] sub_pos.py\nVAL = 9\nEND",
            )

            # Unindented def test_foo(self) outside TestCase fails verification
            (Path(st.cwd) / "test_bad_indent.py").write_text(
                "import unittest\nclass Base(unittest.TestCase):\n    pass\ndef test_oops(self):\n    pass\n",
                encoding="utf-8",
            )
            ok_tst, msg_tst = executor.default_verify_paths(
                ["test_bad_indent.py"],
                cwd=st.cwd,
                step_text="Write test_bad_indent.py",
            )
            self.assertFalse(ok_tst)
            self.assertIn("unindented test method", msg_tst)

            # Post-test-failure unedited read/re-run churn halts at 5 turns instead of burning 10
            plan_nf = default_plan("Fix fail test", ["Run unittest and fix test"])
            nf_calls = 0
            nf_seen: list[str] = []

            def _fail_then_churn(msgs, _dec):
                nonlocal nf_calls
                nf_seen.append(msgs[-1]["content"])
                nf_calls += 1
                if nf_calls == 1:
                    return "[tool] run python3 -c \"import sys; print('unittest error'); sys.exit(1)\"", "stop"
                if nf_calls % 2 == 0:
                    return "[tool] read empty_ok.py 1 10", "stop"
                return "[tool] run python3 -c \"import sys; print('unittest error'); sys.exit(1)\"", "stop"

            ex_nf = executor.StepExecutor(
                chat_fn=_fail_then_churn,
                tool_fn=tool_fn,
                plan_path=tmp_dir / "plan_nf.json",
                state_path=tmp_dir / "state_nf.md",
                max_subturns=10,
                max_step_attempts=1,
            )
            res_nf = ex_nf.run_step(st, plan_nf, plan_nf["steps"][0], is_final_step=False)
            self.assertEqual(res_nf.status, "blocked")
            self.assertEqual(res_nf.subturns_used, 5)
            self.assertIn("tests failing and no file edited", res_nf.last_error)

            # Hybrid <function[tool]>, <function[append] <path>>, <parameter=path </parameter>, and <parameter=[find]
            self.assertEqual(
                adapters.normalize_tool_syntax(
                    "<tool_call> <function[tool] read taskflow/cli.py 1 400 </parameter> </function> </tool_call>"
                ),
                "[tool] read taskflow/cli.py 1 400",
            )
            self.assertEqual(
                adapters.normalize_tool_syntax(
                    "<tool_call> <function[append] <taskflow/cli.py>\ndef _h():\n    return 1\n</tool_call>"
                ),
                "[append] taskflow/cli.py\ndef _h():\n    return 1\nEND",
            )
            self.assertEqual(
                adapters.normalize_tool_syntax(
                    "<tool_call> <function=write> <parameter=taskflow/cli.py </parameter> <parameter=content>\nX = 1\n</parameter></tool_call>"
                ),
                "[write] taskflow/cli.py\nX = 1\nEND",
            )
            self.assertEqual(
                adapters.normalize_tool_syntax(
                    "<tool_call> <function=read> <parameter> <parameter=taskflow/cli.py </parameter> <parameter=start> 1 </parameter> </tool_call>"
                ),
                "[tool] read taskflow/cli.py 1",
            )
            self.assertEqual(
                adapters.normalize_tool_syntax(
                    "<tool_call> <function=edit> <parameter=taskflow/cli.py </parameter> <parameter=[find] X = 1\n[replace]\nX = 2\nEND </tool_call>"
                ),
                "[edit] taskflow/cli.py\n[find]\nX = 1\n[replace]\nX = 2\nEND",
            )


if __name__ == "__main__":
    unittest.main()
