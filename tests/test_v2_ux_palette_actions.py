"""Tests for game-inspired UX: contextual `/1`..`/4` action chips, fuzzy `/palette` (`Alt+P`/`Ctrl+G`), lean schemas, and modular asset ops."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from cli import ReplSession
from core.state import AgentState
from engine import asset_blender_scripts, asset_helpers, asset_ops, cmd_registry, tool_registry, ux_actions
from ui.async_term import AsyncTerminal


class UXPaletteAndActionChipsTests(unittest.TestCase):
    def _make_session(self, tmp: str) -> tuple[ReplSession, io.StringIO]:
        buf = io.StringIO()
        sess = ReplSession(
            state=AgentState(cwd=tmp),
            plan_path=Path(tmp) / "plan.json",
            state_path=Path(tmp) / "state.md",
            allow_path=Path(tmp) / "allow.txt",
            events_path=Path(tmp) / "events.jsonl",
            heartbeat_path=Path(tmp) / "hb.json",
            heartbeat_md_path=Path(tmp) / "hb.md",
            control_path=Path(tmp) / "ctrl.json",
            settings_path=Path(tmp) / "settings.json",
            sessions_dir=Path(tmp) / "sessions",
            out=buf,
            headless=True,
        )
        return sess, buf

    def test_palette_fuzzy_search_and_slash_binding(self):
        hits = ux_actions.search_palette("hands", limit=5)
        self.assertTrue(hits)
        self.assertTrue(any("zoom:hands" in h.command or "hero+hands" in h.command for h in hits))

        eco_hits = ux_actions.search_palette("eco watt", limit=5)
        self.assertTrue(any(h.command == "/power eco" for h in eco_hits))

        # Subsequence fuzzy query ("zmh") still matches zoom:hands
        sub_hits = ux_actions.search_palette("zmh", limit=5)
        self.assertTrue(sub_hits)

        comp = cmd_registry.complete_slash_with_hints("/k hands")
        self.assertTrue(any("hands" in c[0] for c in comp))

    def test_contextual_action_chips_execution_and_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            sess, buf = self._make_session(tmp)
            sess.handle_line("/var STYLE=hand-painted")
            buf.truncate(0)
            buf.seek(0)
            ux_actions.emit_session_actions(
                sess,
                [
                    ux_actions.QuickAction("list vars", "/var"),
                    ux_actions.QuickAction("template 3d", "/3d <character prompt> | hero.glb | human"),
                ],
            )
            self.assertIn("[next] /1 list vars · /2 template 3d", buf.getvalue())

            # `/2` with <placeholder> prints template safely instead of executing raw placeholder
            buf.truncate(0)
            buf.seek(0)
            sess.handle_line("/2")
            self.assertIn("[template /2 -> template 3d]", buf.getvalue())

            # `/1` runs concrete action immediately
            buf.truncate(0)
            buf.seek(0)
            sess.handle_line("/1")
            out1 = buf.getvalue()
            self.assertIn("[next /1 -> list vars]", out1)
            self.assertIn("STYLE=hand-painted", out1)

            # `/status` includes active $VAR and /1..4 chips
            buf.truncate(0)
            buf.seek(0)
            sess.handle_line("/status")
            st_out = buf.getvalue()
            self.assertIn("[vars] 1 active: $STYLE", st_out)
            self.assertIn("/1 list vars", st_out)

            # Dock status line displays `vars:1` cleanly when wide
            dock = sess.build_dock_status(max_cols=120)
            self.assertIn("vars:1", dock)

            # `/reset` clears quick actions and vars
            sess.reset()
            self.assertEqual(sess.quick_actions, [])
            self.assertEqual(sess.state.conv_vars, {})

    def test_palette_command_binds_top_hits_to_quick_actions(self):
        with tempfile.TemporaryDirectory() as tmp:
            sess, buf = self._make_session(tmp)
            sess.handle_line("/k eco")
            out = buf.getvalue()
            self.assertIn("/power eco", out)
            self.assertGreaterEqual(len(sess.quick_actions), 1)
            self.assertTrue(any(a.command == "/power eco" for a in sess.quick_actions))

    def test_async_terminal_alt_p_and_ctrl_g_open_palette_and_pick_command(self):
        term = AsyncTerminal()
        # Alt+P opens live palette popup in insert mode
        term.feed_text("\x1bp")
        self.assertEqual("".join(term._buf), "/k ")
        self.assertTrue(term._comp_open)
        self.assertGreaterEqual(len(term._comp_items), 1)
        self.assertEqual(term._comp_idx, 0)

        # Typing filters live and keeps top match highlighted; Enter replaces whole prompt with workflow
        term.feed_text("eco")
        self.assertTrue(term._comp_open)
        self.assertEqual(term._comp_idx, 0)
        picked_cand = term._comp_items[0][0]
        self.assertIn("power", picked_cand)
        term.feed_text("\r")
        self.assertFalse(term._comp_open)
        self.assertEqual("".join(term._buf).strip(), picked_cand.strip())

        # Ctrl+G also opens palette cleanly
        term.clear_buffer()
        term.feed_text("\x07")
        self.assertEqual("".join(term._buf), "/k ")
        self.assertTrue(term._comp_open)

        # Alt+1..4 in Insert mode submit /1../4 and dismiss open popup cleanly
        sub = term.feed_text("\x1b1")
        self.assertEqual(sub, ["/1"])
        self.assertFalse(term._comp_open)
        self.assertEqual(term.feed_text("\x1b4"), ["/4"])

    def test_vim_leader_ex_commands_and_keybind_harmony(self):
        from engine.keybinds import translate_ex_command

        self.assertEqual(translate_ex_command(":k hands"), "/palette hands")
        self.assertEqual(translate_ex_command(":a"), "/actions")
        self.assertEqual(translate_ex_command(":eco"), "/power eco")
        self.assertEqual(translate_ex_command(":x"), "/context")
        self.assertEqual(translate_ex_command(":l"), "/var")
        self.assertEqual(translate_ex_command(":1"), "/1")

        term = AsyncTerminal()
        term.set_keymap("vim")
        term.feed_text("\x1b")  # Normal mode
        # Space Space opens fuzzy palette
        term.feed_text("  ")
        self.assertEqual("".join(term._buf), "/k ")
        self.assertTrue(term._comp_open)

        # Space 1..4 and Space l/x/w/i/e dispatch cleanly in Vim Normal
        term.feed_text("\x1b")  # dismiss popup
        term.feed_text("\x1b")  # Normal mode
        self.assertEqual(term.feed_text(" 1"), ["/1"])
        self.assertEqual(term.feed_text(" 3"), ["/3"])
        self.assertEqual(term.feed_text(" l"), ["/var"])
        self.assertEqual(term.feed_text(" x"), ["/context"])
        self.assertEqual(term.feed_text(" w"), ["/power status"])
        self.assertEqual(term.feed_text(" i"), ["/incognito"])
        self.assertEqual(term.feed_text(" e"), ["/teach"])

    def test_philosophy_aware_contextual_actions_across_all_groups_and_registry_completeness(self):
        with tempfile.TemporaryDirectory() as tmp:
            sess, _buf = self._make_session(tmp)
            # Online -> /online binds offline $0 in slot 1
            sess.online_mode = "online"
            sess.handle_line("/online status")
            self.assertEqual(sess.quick_actions[0].command, "/online offline")

            # Incognito -> /context and /doctor respect amnesic privacy (no /consolidate)
            sess.set_incognito(True)
            sess.handle_line("/context")
            ctx_cmds = [a.command for a in sess.quick_actions]
            self.assertNotIn("/consolidate --dry-run", ctx_cmds)
            self.assertIn("/incognito off", ctx_cmds)

            # Palette ranks /incognito off to the top while incognito
            pal = ux_actions.search_palette("", limit=5, session=sess)
            self.assertEqual(pal[0].command, "/incognito off")

            # Commands across Routing, Memory, and Learn groups bind contextual chips cleanly
            for cmd, expected_first in (
                ("/reasoning status", "/reasoning auto"),
                ("/power status", "/power eco"),
                ("/teach status", "/teach brief"),
                ("/pin ls", "/pin ls"),
            ):
                sess.handle_line(cmd)
                self.assertTrue(sess.quick_actions, f"no quick actions bound after {cmd}")
                self.assertEqual(sess.quick_actions[0].command, expected_first)

            # Every single registered SlashCmdSpec has examples & no immediate command is unregistered
            for spec in cmd_registry.SLASH_CMD_SPECS:
                self.assertTrue(spec.examples, f"{spec.name} missing examples in SLASH_CMD_SPECS")
            spec_all = {n for s in cmd_registry.SLASH_CMD_SPECS for n in (s.name, *s.aliases)}
            for cmd_name in sess._immediate_cmd_table():
                self.assertIn(cmd_name, spec_all, f"{cmd_name} missing from SLASH_CMD_SPECS")

    def test_lean_tool_schemas_and_modular_asset_reexports(self):
        chat_schemas = tool_registry.build_openai_tool_schemas(scope="chat", include_extras=False)
        exec_schemas = tool_registry.build_openai_tool_schemas(scope="executor")
        chat_toks = sum(len(json.dumps(x)) for x in chat_schemas) // 4
        exec_toks = sum(len(json.dumps(x)) for x in exec_schemas) // 4
        self.assertLess(chat_toks, 1850)
        self.assertLess(exec_toks, 1000)

        # Verify asset_ops modularization preserves public/internal re-exports
        self.assertIs(asset_ops._BLENDER_PROCEDURAL_SCRIPT, asset_blender_scripts._BLENDER_PROCEDURAL_SCRIPT)
        self.assertIs(asset_ops._BLENDER_ASSEMBLE_SCRIPT, asset_blender_scripts._BLENDER_ASSEMBLE_SCRIPT)
        self.assertIs(asset_ops._parse_asset_spec, asset_helpers._parse_asset_spec)
        self.assertIs(asset_ops.is_humanoid_prompt, asset_helpers.is_humanoid_prompt)

    def test_universal_palette_100pct_coverage_categories_and_live_session_items(self):
        from core.settings import SETTINGS_GROUPS
        from engine.tutor import TUTOR_LESSONS
        from engine import ux_palette

        entries = ux_palette.all_palette_entries()
        self.assertGreaterEqual(len(entries), 250)
        all_cmds = {e.command.strip().lower() for e in entries}

        # Every single registered slash command is represented (directly or via curated recipe)
        for spec in cmd_registry.SLASH_CMD_SPECS:
            self.assertTrue(
                any(c == spec.name or c.startswith(spec.name + " ") for c in all_cmds),
                f"{spec.name} missing from universal palette",
            )
        # Every single settings.json key is searchable in the palette
        for grp, keys in SETTINGS_GROUPS.items():
            for key in keys:
                hits = ux_palette.search_palette(key, limit=10)
                self.assertTrue(any(key in h.command or key in h.title for h in hits), f"setting {grp}.{key} not found")
        # All 8 Dojo lessons are directly searchable
        for lesson in TUTOR_LESSONS:
            hits = ux_palette.search_palette(f"dojo {lesson.num}", limit=10)
            self.assertTrue(any(h.command == f"/tutor {lesson.num}" for h in hits), f"Dojo {lesson.num} not found")

        # Category filtering (@3d, @settings, @privacy) works in search and live TUI completion
        hits_3d = ux_palette.search_palette("@3d", limit=20)
        self.assertTrue(hits_3d)
        self.assertTrue(all(h.category == "3D" for h in hits_3d))

        comp_cat = cmd_registry.complete_slash_with_hints("/k @privacy")
        self.assertTrue(comp_cat)
        self.assertTrue(all("[Privacy]" in h for _, h in comp_cat))

        # Live session items surface active $LAST_3D, $VAR bricks, and pinned files
        with tempfile.TemporaryDirectory() as tmp:
            sess, buf = self._make_session(tmp)
            sess.state.conv_vars["LAST_3D"] = "/tmp/knight.glb"
            sess.state.conv_vars["STYLE"] = "warm matte PBR"
            sess.state.pinned_files = ["cli.py"]

            live_hits = ux_palette.search_palette("live", limit=15, session=sess)
            live_cmds = [h.command for h in live_hits]
            self.assertIn("/see $LAST_3D | detailed | zoom:hands", live_cmds)
            self.assertIn("/var unset STYLE", live_cmds)
            self.assertIn("/pin drop cli.py", live_cmds)

            # Bare `/k` prints category directory and binds 8 quick actions
            sess.handle_line("/k")
            out = buf.getvalue()
            self.assertIn("[cats]", out)
            self.assertIn("@3d(", out)
            self.assertIn("@settings(", out)
            self.assertEqual(len(sess.quick_actions), 8)

    def test_open_multi_files_at_quickfiles_globs_vars_urls_and_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "assets").mkdir()
            f_png = root / "assets" / "hero.png"
            f_glb = root / "assets" / "hero.glb"
            f_pdf = root / "manual.pdf"
            f_png.write_bytes(b"png")
            f_glb.write_bytes(b"glb")
            f_pdf.write_bytes(b"pdf")

            sess, buf = self._make_session(tmp)
            opened: list[str] = []

            def _fake_launch(target: str) -> tuple[bool, str]:
                opened.append(target)
                return True, ""

            with mock.patch("engine.cmd_media._launch_system_viewer", side_effect=_fake_launch):
                # 1. Multi-file with @quickfiles (nested basename resolution) + #L line strip + URL
                sess.handle_line("/open @hero.png @hero.glb @manual.pdf#L1-L5 https://example.com")
                self.assertEqual(len(opened), 4)
                self.assertTrue(any(p.endswith("assets/hero.png") for p in opened))
                self.assertTrue(any(p.endswith("assets/hero.glb") for p in opened))
                self.assertTrue(any(p.endswith("manual.pdf") for p in opened))
                self.assertIn("https://example.com", opened)
                self.assertIn("opened 4 item(s)", buf.getvalue())

                # 2. Glob pattern expansion
                opened.clear()
                sess.handle_line("/open @assets/*")
                self.assertEqual(len(opened), 2)

                # 3. $LAST_PREVIEW expansion + bare `/open`
                opened.clear()
                sess.state.conv_vars["LAST_PREVIEW"] = str(f_png)
                sess.handle_line("/open")
                self.assertEqual(opened, [str(f_png)])

                # 4. Directory opening
                opened.clear()
                sess.handle_line("/open @assets/")
                self.assertEqual(len(opened), 1)
                self.assertTrue(opened[0].endswith("assets"))

            # Multi-token Tab completion works for 1st, 2nd, 3rd args (with or without @)
            c1 = cmd_registry.complete_slash_with_hints("/open @hero", cwd=tmp)
            self.assertTrue(any("hero.png" in c[0] and c[0].startswith("@") for c in c1))
            c2 = cmd_registry.complete_slash_with_hints("/open @assets/hero.png man", cwd=tmp)
            self.assertTrue(any("manual.pdf" in c[0] for c in c2))
            c3 = cmd_registry.complete_slash_with_hints("/open @assets/hero.png @man", cwd=tmp)
            self.assertTrue(any("@manual.pdf" in c[0] for c in c3))

            # Blender routing for .blend and .glb (headless import -> Material Preview .blend -> blender GUI)
            from engine import cmd_media

            prep_blend = root / "prepped.blend"
            prep_blend.write_bytes(b"BLENDER")
            spawned: list[list[str]] = []
            with (
                mock.patch("engine.cmd_media.shutil.which", side_effect=lambda b: f"/usr/bin/{b}"),
                mock.patch("engine.cmd_media._prep_mesh_blend_for_gui", return_value=(prep_blend, "")),
                mock.patch("engine.cmd_media.subprocess.Popen", side_effect=lambda argv, **_kw: spawned.append(argv)),
            ):
                ok_glb, err_glb = cmd_media._launch_system_viewer(str(f_glb))
                self.assertTrue(ok_glb, err_glb)
                self.assertEqual(spawned[-1], ["/usr/bin/blender", str(prep_blend)])

                ok_bl, err_bl = cmd_media._launch_system_viewer(str(prep_blend))
                self.assertTrue(ok_bl, err_bl)
                self.assertEqual(spawned[-1], ["/usr/bin/blender", str(prep_blend)])


if __name__ == "__main__":
    unittest.main()
