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
            ux_actions.emit_session_actions(
                sess,
                [
                    ux_actions.QuickAction("list vars", "/var"),
                    ux_actions.QuickAction("template 3d", "/3d <character prompt> | hero.glb | human"),
                ],
            )
            self.assertIn("[next] /1 list vars · /2 template 3d", buf.getvalue())

            # `/1` runs concrete action immediately
            sess.handle_line("/var STYLE=hand-painted")
            buf.truncate(0)
            buf.seek(0)
            sess.handle_line("/1")
            out1 = buf.getvalue()
            self.assertIn("[next /1 -> list vars]", out1)
            self.assertIn("STYLE=hand-painted", out1)

            # `/2` with <placeholder> prints template safely instead of executing raw placeholder
            buf.truncate(0)
            buf.seek(0)
            sess.handle_line("/2")
            self.assertIn("[template /2 -> template 3d]", buf.getvalue())

            # `/status` includes active $VAR and /1..2 chips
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

    def test_lean_tool_schemas_and_modular_asset_reexports(self):
        chat_schemas = tool_registry.build_openai_tool_schemas(scope="chat")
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


if __name__ == "__main__":
    unittest.main()
