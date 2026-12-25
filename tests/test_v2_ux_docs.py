"""Tests for grouped /help, context-aware autocompletion, /tutor walkthrough, and docs polish."""

from __future__ import annotations

import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cli
from core.state import AgentState
from engine import cmd_registry, tutor
from ui.async_term import AsyncTerminal
from ui.tui import build_help_panel, format_plain_help


class TestHelpCompletionAndTutor(unittest.TestCase):
    def test_help_overview_command_detail_alias_and_search(self) -> None:
        from rich.console import Console

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = io.StringIO()
            sess = cli.ReplSession(
                state=AgentState(cwd=tmp, reasoning_effort="high"),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                out=out,
            )
            try:
                # 1. Overview includes all groups cleanly within 32 lines
                con = Console(width=95, record=True)
                con.print(build_help_panel())
                rendered = con.export_text()
                for grp in ("Plan & Exec", "Routing & Gears", "Memory & Consolidation", "Modes & Media", "Session"):
                    self.assertIn(grp, rendered)
                self.assertLessEqual(len(rendered.splitlines()), 32)
                self.assertIn("Routing & Gears", format_plain_help())

                # 2. /help <command> via alias `/think` -> resolves single-source `/reasoning` + active state
                out.truncate(0)
                out.seek(0)
                self.assertTrue(sess.handle_line("/help /think"))
                detail_txt = out.getvalue()
                self.assertIn("/reasoning", detail_txt)
                self.assertIn("Aliases : /think", detail_txt)
                self.assertIn("Values  : auto, low, high, max, off, status", detail_txt)
                self.assertIn("Active  : high", detail_txt)

                # 3. /help --search <term> & keyword fallback
                out.truncate(0)
                out.seek(0)
                self.assertTrue(sess.handle_line("/help --search consolidate"))
                self.assertIn("/consolidate", out.getvalue())

                out.truncate(0)
                out.seek(0)
                self.assertTrue(sess.handle_line("/help scrubbing"))
                self.assertIn("/online", out.getvalue())
            finally:
                sess.shutdown()

    def test_context_aware_completion_and_inline_hints(self) -> None:
        # /reasoning & alias /think
        self.assertEqual(
            cmd_registry.complete_slash_line("/reasoning "),
            ["auto", "low", "high", "max", "off", "status"],
        )
        self.assertEqual(
            cmd_registry.complete_slash_line("/think h"),
            ["high"],
        )

        # /online
        online_opts = cmd_registry.complete_slash_line("/online ")
        for req in ("offline", "auto", "tee", "remote"):
            self.assertIn(req, online_opts)

        # /consolidate
        self.assertEqual(
            cmd_registry.complete_slash_line("/consolidate "),
            ["--dry-run", "--repo", "--limit"],
        )
        self.assertEqual(cmd_registry.complete_slash_line("/consolidate --d"), ["--dry-run"])

        # /settings & values
        self.assertIn("reasoning_effort", cmd_registry.complete_slash_line("/settings re"))
        self.assertEqual(
            cmd_registry.complete_slash_line("/settings reasoning_effort "),
            ["auto", "low", "high", "max", "off"],
        )

        # /help registered command names
        help_opts = cmd_registry.complete_slash_line("/help ")
        for cmd in ("/plan", "/reasoning", "/consolidate", "/tutor"):
            self.assertIn(cmd, help_opts)
        self.assertEqual(cmd_registry.complete_slash_line("/help tut"), ["tutor"])

        # Inline hints in cmd_registry + AsyncTerminal Tab menu
        hinted = dict(cmd_registry.complete_slash_with_hints("/reasoning "))
        self.assertTrue(hinted["low"])
        with tempfile.TemporaryDirectory() as tmp:
            out_buf = io.StringIO()
            term = AsyncTerminal(
                in_stream=io.StringIO(),
                out_stream=out_buf,
                history_path=Path(tmp) / "hist.txt",
            )
            term._get_term_size = lambda: (95, 24)  # type: ignore[method-assign]
            term._cols = 95
            term._buf = list("/consolidate ")
            term._cursor = len(term._buf)
            with term._io_lock:
                term._handle_tab_locked()
            tab_out = out_buf.getvalue()
            self.assertIn("--dry-run", tab_out)
            self.assertIn("preview lessons/merges", tab_out)

    def test_online_subcommand_shorthands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = io.StringIO()
            sess = cli.ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                out=out,
            )
            try:
                with mock.patch("engine.remote.verify_vpn_guard", return_value=(True, "Connected")):
                    sess.handle_line("/online auto")
                    self.assertEqual(sess.online_mode, "hybrid")
                    sess.handle_line("/online remote")
                    self.assertEqual(sess.online_mode, "online")
                    sess.handle_line("/online tee")
                    self.assertEqual(sess.remote_lane, "tee")
                    self.assertEqual(sess.remote_memory, "tee")
                    sess.handle_line("/online offline")
                    self.assertEqual(sess.online_mode, "offline")
            finally:
                sess.shutdown()

    def test_tutor_lessons_navigation_bounds_and_non_tty_cli(self) -> None:
        self.assertEqual(len(tutor.TUTOR_LESSONS), 6)

        # Navigation bounds: 1 + p (clamped) -> n (2) -> jump 6 -> n (clamped) -> q
        buf = io.StringIO()
        cmds = iter(["p", "n", "6", "n", "bogus", "q"])
        rc = tutor.run_tutor("1", out=buf, read_input=lambda _p: next(cmds), is_tty=True)
        self.assertEqual(rc, 0)
        txt = buf.getvalue()
        self.assertIn("Already at first lesson (1/6)", txt)
        self.assertIn("[tutor 2/6] Routing & Privacy", txt)
        self.assertIn("[tutor 6/6] Diagnostics & Recovery", txt)
        self.assertIn("Already at last lesson (6/6)", txt)
        self.assertIn("Unknown tutor topic 'bogus'", txt)

        # Non-TTY REPL `/tutor <n>` prints lesson without LLM calls and returns immediately
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = io.StringIO()
            sess = cli.ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                out=out,
                chat_fn=lambda *_a, **_kw: self.fail("/tutor must not invoke chat LLM"),
            )
            try:
                self.assertTrue(sess.handle_line("/tutor 5"))
                self.assertIn("[tutor 5/6] Offline Consolidation", out.getvalue())
                self.assertIn("/consolidate --dry-run", out.getvalue())
            finally:
                sess.shutdown()

        # CLI `--tutor` flag parses cleanly
        parser = cli._build_arg_parser()
        ns = parser.parse_args(["--tutor", "3"])
        self.assertEqual(ns.tutor, "3")
        ns_def = parser.parse_args(["--tutor"])
        self.assertEqual(ns_def.tutor, "1")


if __name__ == "__main__":
    unittest.main()
