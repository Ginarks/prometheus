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
        self.assertEqual(len(tutor.TUTOR_LESSONS), 8)

        with tempfile.TemporaryDirectory() as tmp:
            prog_file = Path(tmp) / "tutor_progress.json"
            # Navigation bounds + interactive drill + skill map + reset:
            # 1 -> p (clamped) -> n (2) -> d (drill: hint then pass) -> 8 -> n (clamped) -> m (map) -> bogus -> q
            buf = io.StringIO()
            cmds = iter(["p", "n", "d", "h", "/power eco", "8", "n", "m", "bogus", "q"])
            rc = tutor.run_tutor(
                "1",
                out=buf,
                read_input=lambda _p: next(cmds),
                is_tty=True,
                progress_path=prog_file,
            )
            self.assertEqual(rc, 0)
            txt = buf.getvalue()
            self.assertIn("Already at first lesson (1/8)", txt)
            self.assertIn("[tutor 2/8] Local Models, Gears & Linux Power", txt)
            self.assertIn("[✓ mastered 2/8]", txt)
            self.assertIn("[tutor 8/8] Offline Consolidation, Doctor & Recovery", txt)
            self.assertIn("Already at last lesson (8/8)", txt)
            self.assertIn("Prometheus Dojo Skill Tree", txt)
            self.assertIn("Unknown tutor topic 'bogus'", txt)
            self.assertEqual(tutor.load_tutor_progress(prog_file)["completed_drills"], [2])

            # Test all 8 real sandbox drills + security denylist check in Track 5
            drill_cases = [
                (1, "/k hands"),
                (2, "/reasoning high"),
                (3, "/online auto"),
                (4, "/do --worktree --for 15m Fix tests"),
                (5, "STYLE=stylized dark fantasy"),
                (5, "PATH=/tmp"),
                (6, "hero.glb | detailed | zoom:hands"),
                (7, ":k eco"),
                (8, "/consolidate --dry-run"),
            ]
            for num, attempt in drill_cases:
                lesson = tutor.TUTOR_LESSONS[num - 1]
                ok, fb = tutor.evaluate_drill(lesson, attempt)
                self.assertTrue(ok, f"drill {num} failed for {attempt!r}: {fb}")

            # Incognito mode never persists tutor progress
            incog_p = Path(tmp) / "incog_progress.json"
            self.assertFalse(tutor.save_tutor_progress({"completed_drills": [1], "visited": [1], "last_lesson": 1}, incog_p, incognito=True))
            self.assertFalse(incog_p.exists())

            # Non-TTY REPL `/tutor <n>` prints lesson without LLM calls, binds /1..4 chips, and renders Rich panels cleanly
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
                self.assertTrue(sess.handle_line("/tutor 8"))
                self.assertIn("[tutor 8/8] Offline Consolidation, Doctor & Recovery", out.getvalue())
                self.assertIn("/consolidate --dry-run", out.getvalue())
                self.assertEqual(len(sess.quick_actions), 4)

                # Rich panel builders succeed with live session probe
                p_card = tutor.build_tutor_panel(tutor.TUTOR_LESSONS[5], session=sess)
                p_map = tutor.build_skill_map_panel(tutor.load_tutor_progress(prog_file), session=sess)
                self.assertIn("Prometheus Dojo 6/8", str(p_card.title))
                self.assertIn("8-Track Mastery Skill Tree", str(p_map.title))
            finally:
                sess.shutdown()

        # CLI `--tutor` flag parses cleanly
        parser = cli._build_arg_parser()
        ns = parser.parse_args(["--tutor", "3"])
        self.assertEqual(ns.tutor, "3")
        ns_def = parser.parse_args(["--tutor"])
        self.assertEqual(ns_def.tutor, "1")

    def test_vim_colon_ex_commands_and_slash_find(self) -> None:
        from engine.keybinds import translate_ex_command

        self.assertEqual(translate_ex_command(":q!"), "/quit")
        self.assertEqual(translate_ex_command(":h reasoning"), "/help reasoning")
        self.assertEqual(translate_ex_command(":set autonomy=autonomous"), "/settings autonomy autonomous")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_buf = io.StringIO()
            term = AsyncTerminal(
                in_stream=io.StringIO(),
                out_stream=out_buf,
                keymap="vim",
                history_path=root / "hist.txt",
            )
            term.write_above_prompt("alpha line one")
            term.write_above_prompt("beta target line")
            term.write_above_prompt("gamma line three")
            term.write_above_prompt("delta target line")

            # Insert mode still allows literal `/help` slash commands
            self.assertEqual(term.feed_text("/status\r"), ["/status"])
            term.feed_text("\x1b")
            self.assertEqual(term.vim_state, "normal")

            # `:` enters Ex command mode + Tab completes keeping `:` prefix + Enter translates to `/command`
            term.feed_text(":rea\t")
            self.assertEqual(term.current_buffer, ":reasoning ")
            self.assertEqual(term.feed_text("low\r"), ["/reasoning low"])
            self.assertEqual(term.vim_state, "normal")

            # `/` enters Vim find mode, jumps across matches with `n`/`N` without emitting REPL commands!
            term.feed_text("gg")  # jump to top line 0
            term.feed_text("/")
            self.assertEqual(term.vim_state, "search")
            self.assertEqual(term.feed_text("target\r"), [])
            self.assertEqual(term.vim_state, "normal")
            self.assertTrue(term._browsing_buffer)
            self.assertEqual(term._sel_cur_line, 1)  # beta target line
            self.assertEqual(term._sel_cur_col, 5)
            term.feed_text("n")
            self.assertEqual(term._sel_cur_line, 3)  # delta target line
            term.feed_text("N")
            self.assertEqual(term._sel_cur_line, 1)  # back to beta target line

            # `?` searches backward
            term.feed_text("G")  # jump to bottom
            self.assertEqual(term.feed_text("?alpha\r"), [])
            self.assertEqual(term._sel_cur_line, 0)

    def test_customizable_keybinds_and_persistence(self) -> None:
        from core.settings import load_settings
        from engine.keybinds import key_notation_to_raw

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "settings.json"
            term = AsyncTerminal(in_stream=io.StringIO(), out_stream=io.StringIO(), keymap="vim", history_path=root / "h.txt")
            out = io.StringIO()
            sess = cli.ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                settings_path=cfg_path,
                persist_settings=True,
                async_term=term,
                out=out,
            )
            try:
                # 1. Customize Normal, Leader, and Insert keybinds via /keybind and `:nmap`
                self.assertTrue(sess.handle_line("/keybind set normal K /help"))
                self.assertTrue(sess.handle_line(":nmap gl /consolidate --dry-run"))
                self.assertTrue(sess.handle_line('/keybind set leader z "/tutor 2"'))
                self.assertTrue(sess.handle_line("/keybind set insert <C-g> /status"))
                self.assertTrue(sess.handle_line("/keybind leader ;"))

                term.feed_text("\x1b")  # normal
                self.assertEqual(term.feed_text("K"), ["/help"])
                self.assertEqual(term.feed_text("gl"), ["/consolidate --dry-run"])
                self.assertEqual(term.feed_text(";z"), ["/tutor 2"])
                term.feed_text("i")  # back to insert
                self.assertEqual(term.feed_text(key_notation_to_raw("<C-g>")), ["/status"])

                # Customizing Alt+Enter (<M-CR>), Alt+Backspace (<M-BS>), and Ctrl+Z (<C-z>)
                self.assertTrue(sess.handle_line("/keybind set insert <M-CR> /doctor"))
                self.assertTrue(sess.handle_line("/keybind set insert <M-BS> nop"))
                self.assertTrue(sess.handle_line("/keybind set insert <C-z> clear_line"))
                self.assertEqual(term.feed_text("\x1b\r"), ["/doctor"])
                term.feed_text("alpha beta")
                term.feed_text("\x1b\x7f")  # nop -> keeps "alpha beta"
                self.assertEqual(term.current_buffer, "alpha beta")
                term.feed_text("\x1a")     # rebound clear_line
                self.assertEqual(term.current_buffer, "")

                # 2. Verify persistence in settings.json and reload in fresh session
                saved = load_settings(cfg_path)
                self.assertEqual(saved["keybinds"]["normal"]["K"], "/help")
                self.assertEqual(saved["keybinds"]["insert"]["<C-g>"], "/status")

                term2 = AsyncTerminal(in_stream=io.StringIO(), out_stream=io.StringIO(), history_path=root / "h2.txt")
                sess2 = cli.ReplSession(
                    state=AgentState(cwd=tmp),
                    plan_path=root / "plan.json",
                    state_path=root / "state.md",
                    settings_path=cfg_path,
                    async_term=term2,
                    out=io.StringIO(),
                )
                try:
                    sess2.apply_settings_dict(saved)
                    sess2.keymap = "vim"
                    term2.set_keymap("vim")
                    term2.feed_text("\x1b")
                    self.assertEqual(term2.feed_text("K"), ["/help"])
                finally:
                    sess2.shutdown()

                # 3. Reset clears overrides
                self.assertTrue(sess.handle_line("/keybind reset normal K"))
                self.assertNotIn("K", load_settings(cfg_path)["keybinds"].get("normal", {}))
            finally:
                sess.shutdown()

    def test_interactive_completion_popup_select_filter_dismiss_and_zero_pollution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_buf = io.StringIO()
            term = AsyncTerminal(
                in_stream=io.StringIO(),
                out_stream=out_buf,
                keymap="vim",
                history_path=root / "hist.txt",
            )
            term._get_term_size = lambda: (95, 24)  # type: ignore[method-assign]
            term._active = True
            with term._io_lock:
                term._setup_dock_locked(clear_screen=True)
            term.write_above_prompt("existing chat row")
            feed_before = list(term.scrollback_lines)

            # 1. Tab on `/co` opens floating popup with `Complete (...)`, zero feed pollution
            term.feed_text("/co\t")
            self.assertTrue(term._comp_open)
            self.assertEqual(term._comp_idx, -1)
            self.assertEqual(list(term.scrollback_lines), feed_before)
            self.assertIn("Complete (", out_buf.getvalue())

            # 2. Keep typing (`ns`) live-narrows popup without forcing selection
            term.feed_text("n")
            self.assertEqual(term.current_buffer, "/con")
            self.assertTrue(any(c == "/consolidate" for c, _ in term._comp_items))

            # 3. Down/Up & Shift-Tab select item, Enter accepts into buffer WITHOUT submitting, and removes popup
            term.feed_text("\x1b[B")  # Down -> selects first match (/consolidate)
            self.assertEqual(term._comp_idx, 0)
            submitted = term.feed_text("\r")
            self.assertEqual(submitted, [])
            self.assertFalse(term._comp_open)
            self.assertEqual(term.current_buffer, "/consolidate ")
            self.assertEqual(term.vim_state, "insert")
            self.assertEqual(list(term.scrollback_lines), feed_before)

            # 4. Long list `/` scrolls cleanly past 8 items via Tab / Shift-Tab, Esc dismisses popup cleanly leaving buffer
            term.feed_text("\x15")  # clear
            term.feed_text("/\t")
            self.assertTrue(term._comp_open)
            self.assertGreater(len(term._comp_items), 12)
            for _ in range(10):
                term.feed_text("\t")
            self.assertEqual(term._comp_idx, 9)
            self.assertGreater(term._comp_scroll, 0)
            term.feed_text("\x1b[Z")  # Shift-Tab back one
            self.assertEqual(term._comp_idx, 8)
            term.feed_text("\x1b")  # Esc dismisses popup first, keeps Insert + buffer
            self.assertFalse(term._comp_open)
            self.assertEqual(term.vim_state, "insert")
            self.assertEqual(term.current_buffer, "/")

            # 5. Ignore selection (`_comp_idx == -1`) + type + Enter -> dismisses popup AND submits typed command
            term.feed_text("sta\t")
            self.assertEqual(term.current_buffer, "/status ")
            term.feed_text("\x15")
            term.feed_text("/s\t")
            self.assertTrue(term._comp_open)
            self.assertEqual(term._comp_idx, -1)
            term.feed_text("tatus")
            self.assertEqual(term.feed_text("\r"), ["/status"])
            self.assertFalse(term._comp_open)

    def test_quickfiles_at_completion_multiline_and_command_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "engine").mkdir()
            (root / "engine" / "router.py").write_text("# r\n", encoding="utf-8")
            (root / "engine" / "remote.py").write_text("# rem\n", encoding="utf-8")
            (root / "assets").mkdir()
            (root / "assets" / "hero.png").write_bytes(b"PNG")
            (root / "docs" / "guides").mkdir(parents=True)
            (root / "docs" / "guides" / "setup.md").write_text("# setup\n", encoding="utf-8")

            # Nested @ quickfiles without typing directory prefix + virtual @ refs + img:/refs:
            q_rout = cmd_registry.complete_slash_line("inspect @rout", cwd=tmp)
            self.assertEqual(q_rout, ["@engine/router.py"])
            q_setup = cmd_registry.complete_slash_line("see @setup", cwd=tmp)
            self.assertEqual(q_setup, ["@docs/guides/setup.md"])
            self.assertIn("@chat", cmd_registry.complete_slash_line("look @ch", cwd=tmp))
            self.assertEqual(cmd_registry.complete_slash_line("/3d knight | img:he", cwd=tmp), ["img:assets/hero.png"])
            self.assertIn("refs:assets/", cmd_registry.complete_slash_line("/3d knight | refs:ass", cwd=tmp))

            # Command, alias, 3rd-token, and trailing pipe/flag completions
            self.assertIn("/think", cmd_registry.complete_slash_line("/thi"))
            self.assertEqual(cmd_registry.complete_slash_line("/swarm hybrid "), ["on", "off", "status"])
            self.assertIn("auto", cmd_registry.complete_slash_line("/swarm model "))
            self.assertEqual(cmd_registry.complete_slash_line("/power persist "), ["eco", "overnight"])
            self.assertEqual(cmd_registry.complete_slash_line("/teach bri", cwd=tmp), ["brief"])
            self.assertIn("engine/router.py", cmd_registry.complete_slash_line("/teach rout", cwd=tmp))
            self.assertIn("@engine/router.py", cmd_registry.complete_slash_line("/pin rou", cwd=tmp))
            self.assertIn("engine/router.py", cmd_registry.complete_slash_line("/pin drop rou", cwd=tmp))
            self.assertEqual(cmd_registry.complete_slash_line("/3d knight | spl"), ["split", "split:fast"])
            self.assertIn("--swarm", cmd_registry.complete_slash_line("/do fix tests --sw"))
            self.assertIn("docs/", cmd_registry.complete_slash_line("/consolidate --repo d", cwd=tmp))

            # Multiline buffer Tab completion, trailing-space dismissal, and non-corrupting commonprefix
            term = AsyncTerminal(
                in_stream=io.StringIO(),
                out_stream=io.StringIO(),
                history_path=root / "hist.txt",
                cwd_fn=lambda: tmp,
            )
            term.feed_text("first line\x1b\rcheck @rout\t")
            self.assertEqual(term.current_buffer, "first line\ncheck @engine/router.py ")
            term.feed_text("\x15")
            term.feed_text("first line\x1b\r/teach bri\t")
            self.assertEqual(term.current_buffer, "first line\n/teach brief ")
            term.feed_text("\x15")

            # Multiple quickfiles (`@r` -> `@engine/router.py`, `@engine/remote.py`): keep `@r` filter, open menu, dismiss on space
            term.feed_text("check @r\t")
            self.assertTrue(term._comp_open)
            self.assertEqual(term.current_buffer, "check @r")
            term.feed_text(" ")
            self.assertFalse(term._comp_open)


if __name__ == "__main__":
    unittest.main()
