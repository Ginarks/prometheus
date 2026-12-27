"""Tests for amnesic incognito mode (`--incognito` / `/incognito`)."""

from __future__ import annotations

import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from rich.console import Console

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cli
from core.config import load_runtime_config
from core.state import AgentState
from engine import adapters, cli_helpers, executor, repl_turns
from engine.router import ModelRouter, RouteDecision
from ui.async_term import AsyncTerminal
from ui.tui import build_welcome_panel, setup_readline


class TestIncognitoMode(unittest.TestCase):
    def test_cli_arg_aliases_and_initial_state(self) -> None:
        parser = cli._build_arg_parser()
        for flag in ("--incognito", "--ephemeral", "--amnesic"):
            args = parser.parse_args([flag])
            self.assertTrue(args.incognito)
            st = cli._build_initial_state(args)
            self.assertIsNotNone(st)
            assert st is not None
            self.assertTrue(st.incognito)

    def test_build_chat_system_prompt_incognito_omits_repo_instructions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "PROMETHEUS.md").write_text("SECRET_PROMETHEUS_RULE\n", encoding="utf-8")
            (root / "AGENTS.md").write_text("SECRET_AGENT_RULE\n", encoding="utf-8")
            prom_dir = root / ".prometheus"
            prom_dir.mkdir(parents=True, exist_ok=True)
            (prom_dir / "lessons.md").write_text("- SECRET_LEARNED_LESSON\n", encoding="utf-8")

            normal_prompt = cli_helpers.build_chat_system_prompt("base", tmp, incognito=False)
            incog_prompt = cli_helpers.build_chat_system_prompt("base", tmp, incognito=True)

            self.assertIn("SECRET_PROMETHEUS_RULE", normal_prompt)
            self.assertIn("SECRET_LEARNED_LESSON", normal_prompt)
            self.assertNotIn("SECRET_PROMETHEUS_RULE", incog_prompt)
            self.assertNotIn("SECRET_AGENT_RULE", incog_prompt)
            self.assertNotIn("SECRET_LEARNED_LESSON", incog_prompt)

    def test_chat_turn_incognito_skips_memory_recall_and_instructions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "PROMETHEUS.md").write_text("PRIVATE_PROJECT_NOTE\n", encoding="utf-8")
            st = AgentState(cwd=tmp, incognito=True)
            seen_msgs: list[list[dict[str, str]]] = []

            def _chat(msgs, _dec):
                seen_msgs.append([dict(m) for m in msgs])
                return "Clean ephemeral reply", ""

            out = io.StringIO()
            sess = cli.ReplSession(
                state=st,
                chat_fn=_chat,
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                settings_path=root / "settings.json",
                sessions_dir=root / "sessions",
                out=out,
            )
            try:
                with mock.patch("engine.memory_ops.build_turn_memory_context", side_effect=AssertionError("must not recall")):
                    repl_turns._run_chat_turn_impl(sess, "hello there")
                self.assertTrue(seen_msgs)
                self.assertNotIn("PRIVATE_PROJECT_NOTE", seen_msgs[0][0]["content"])
                self.assertEqual(seen_msgs[0][-1]["content"], "hello there")
            finally:
                sess.shutdown()

    def test_step_executor_incognito_omits_memories_instructions_and_lessons(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_p = root / "plan.json"
            state_p = root / "state.md"
            st = AgentState(cwd=tmp, incognito=True)
            plan = {
                "goal": "Test step",
                "status": "pending",
                "steps": [
                    {
                        "id": 1,
                        "title": "Run quick check",
                        "status": "pending",
                        "attempts": 0,
                        "verify": "",
                        "files": [],
                    }
                ],
            }
            captured_flags: list[tuple[bool, bool]] = []
            orig_card = executor.build_state_card

            def _spy_card(*args, **kwargs):
                captured_flags.append((bool(kwargs.get("include_memory", True)), bool(kwargs.get("include_instructions", True))))
                return orig_card(*args, **kwargs)

            dec = RouteDecision("caveman", "mistral-5-nano", True, "test", use_tools=True)
            fake_router = mock.MagicMock(spec=ModelRouter)
            fake_router.route.return_value = dec
            ex = executor.StepExecutor(
                chat_fn=lambda _m, _d: ("step finished cleanly", ""),
                tool_fn=lambda _r, _s: None,
                router=fake_router,
                plan_path=plan_p,
                state_path=state_p,
                max_subturns=2,
                auto_record_lessons=True,
                enable_static_lint=False,
                enable_diff_critic=False,
            )
            with (
                mock.patch("engine.executor.build_state_card", side_effect=_spy_card),
                mock.patch("engine.hooks.record_project_lesson", side_effect=AssertionError("must not write lessons")),
            ):
                res = ex.run_step(st, plan, plan["steps"][0])

            self.assertTrue(captured_flags)
            self.assertTrue(all(pair == (False, False) for pair in captured_flags), captured_flags)

    def test_tool_fn_incognito_blocks_memory_note_patterns_and_traces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            st = AgentState(cwd=tmp, incognito=True)
            tf = adapters.make_tool_fn(allow_path=root / "allow.txt")
            with (
                mock.patch("engine.adapters.track_tool_outcome", side_effect=AssertionError("must not track patterns")),
                mock.patch("engine.adapters.TraceRecorder.observe", side_effect=AssertionError("must not record trace")),
                mock.patch("engine.adapters.dispatch_native_memory", side_effect=AssertionError("must not hit memory.db")),
                mock.patch("engine.adapters.dispatch_native_store", side_effect=AssertionError("must not hit notes.db")),
            ):
                out_rem = tf('[tool] remember keep this secret', st)
                out_rec = tf('[tool] recall secret', st)
                out_call = tf('remember("keep this secret")', st)
                out_note = tf('[tool] note scratch', st)
                out_ls = tf('[tool] ls .', st)
            self.assertIn("disabled in incognito mode", out_rem.output)
            self.assertIn("disabled in incognito mode", out_rec.output)
            self.assertIn("disabled in incognito mode", out_call.output)
            self.assertIn("disabled in incognito mode", out_note.output)
            self.assertIsNotNone(out_ls)

    def test_session_incognito_isolates_paths_badges_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "PROMETHEUS.md").write_text("DO_NOT_READ_ME\n", encoding="utf-8")
            settings_p = root / "settings.json"
            plan_p = root / "plan.json"
            state_p = root / "state.md"
            sessions_d = root / "sessions"
            out = io.StringIO()
            st = AgentState(cwd=tmp, incognito=True)
            sess = cli.ReplSession(
                state=st,
                plan_path=plan_p,
                state_path=state_p,
                settings_path=settings_p,
                sessions_dir=sessions_d,
                persist_settings=True,
                out=out,
            )
            incog_dir = sess.plan_path.parent
            try:
                self.assertTrue(sess.incognito)
                self.assertNotEqual(incog_dir.resolve(), root.resolve())
                self.assertTrue(incog_dir.exists())
                self.assertNotIn("DO_NOT_READ_ME", sess.state.msgs[0]["content"])

                # Persistence helpers become strict no-ops in incognito
                sess.state.msgs.append({"role": "user", "content": "ephemeral question"})
                self.assertIsNone(sess.save_runtime_settings(force=True))
                self.assertIsNone(sess.save_session_state(force=True))
                self.assertFalse(settings_p.exists())
                self.assertFalse(sessions_d.exists())

                # Indicators & banner
                self.assertIn("[incog]", sess.build_prompt())
                self.assertIn("incognito", sess.build_header_status(120))
                self.assertIn("incog", sess.build_dock_status(120))
                con = Console(width=95, record=True)
                con.print(build_welcome_panel(sess.state, load_runtime_config(), server_online=True, live_model="mistral-5-nano"))
                self.assertIn("incognito", con.export_text())

                # Quit consolidation & mutating commands are blocked cleanly
                self.assertFalse(sess.maybe_prompt_consolidation_on_quit())
                self.assertTrue(sess.handle_line("/consolidate"))
                self.assertIn("disabled in incognito mode", out.getvalue())
                out.truncate(0)
                out.seek(0)
                self.assertTrue(sess.handle_line("/vault init"))
                self.assertIn("disabled in incognito mode", out.getvalue())
            finally:
                sess.shutdown()

            self.assertFalse(incog_dir.exists())
            self.assertFalse(settings_p.exists())
            self.assertFalse((root / "events.jsonl").exists())

    def test_runtime_toggle_incognito_wipes_history_and_resolves_help(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "PROMETHEUS.md").write_text("REPO_CONTEXT_TAG\n", encoding="utf-8")
            out = io.StringIO()
            sess = cli.ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                settings_path=root / "settings.json",
                sessions_dir=root / "sessions",
                persist_settings=True,
                out=out,
            )
            try:
                self.assertIn("REPO_CONTEXT_TAG", sess.state.msgs[0]["content"])
                sess.state.msgs.append({"role": "user", "content": "prior normal turn"})

                self.assertTrue(sess.handle_line("/incognito on"))
                self.assertTrue(sess.incognito)
                self.assertEqual(len(sess.state.msgs), 1)
                self.assertNotIn("REPO_CONTEXT_TAG", sess.state.msgs[0]["content"])
                self.assertNotIn("prior normal turn", str(sess.state.msgs))
                self.assertIsNone(sess.save_session_state(force=True))

                out.truncate(0)
                out.seek(0)
                self.assertTrue(sess.handle_line("/incognito status"))
                self.assertIn("current=on", out.getvalue())

                out.truncate(0)
                out.seek(0)
                self.assertTrue(sess.handle_line("/help /amnesic"))
                self.assertIn("/incognito", out.getvalue())
                self.assertIn("Active  : on", out.getvalue())

                sess.state.msgs.append({"role": "user", "content": "secret temp turn"})
                self.assertTrue(sess.handle_line("/incognito off"))
                self.assertFalse(sess.incognito)
                self.assertEqual(len(sess.state.msgs), 1)
                self.assertIn("REPO_CONTEXT_TAG", sess.state.msgs[0]["content"])
                self.assertNotIn("secret temp turn", str(sess.state.msgs))
            finally:
                sess.shutdown()

    def test_async_terminal_and_readline_skip_history_io_when_incognito(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hist = Path(tmp) / ".cli_history"
            hist.write_text("prior secret command\n", encoding="utf-8")

            term = AsyncTerminal(
                in_stream=io.StringIO(""),
                out_stream=io.StringIO(),
                history_path=hist,
                persist_history=False,
            )
            self.assertEqual(term._history, [])
            term._history.append("incognito prompt line")
            term.save_history()
            self.assertEqual(hist.read_text(encoding="utf-8"), "prior secret command\n")

            saver = setup_readline(history_path=hist, persist_history=False)
            saver()
            self.assertEqual(hist.read_text(encoding="utf-8"), "prior secret command\n")

    def test_main_incognito_status_skips_first_run_and_vault_unlock(self) -> None:
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(cli, "_maybe_first_run_setup", side_effect=AssertionError("must not prompt setup")) as _m_setup,
            mock.patch.object(cli, "_maybe_unlock_vault_on_startup", side_effect=AssertionError("must not unlock vault")) as _m_vault,
            mock.patch("sys.stdout", new_callable=io.StringIO) as fake_out,
        ):
            rc = cli.main(["--incognito", "--status"])
        self.assertEqual(rc, 0)
        self.assertTrue(fake_out.getvalue().strip())


if __name__ == "__main__":
    unittest.main()
