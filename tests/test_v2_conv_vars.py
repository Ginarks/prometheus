"""Tests for conversation-scoped Lego-brick variables (`engine/conv_vars.py`, `[tool] var`, `/var`)."""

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
from engine.adapters import make_tool_fn
from engine.conv_vars import (
    MAX_CONV_VARS,
    auto_record_asset_vars,
    dispatch_native_var,
    expand_conv_vars,
    format_conv_vars_card,
    set_conv_var,
    validate_var_name,
)
from engine.tool_norm import normalize_tool_syntax
from engine.tool_registry import build_openai_tool_schemas


class TestConvVarsLegoBricks(unittest.TestCase):
    def test_security_denylist_blocks_protected_env_vars_and_bounds_count(self) -> None:
        for forbidden in (
            "PATH",
            "LD_PRELOAD",
            "LD_LIBRARY_PATH",
            "HOME",
            "PYTHONPATH",
            "GIN_ONLINE_MODE",
            "GIN_REQUIRE_VPN",
            "NANOGPT_API_KEY",
            "OPENAI_API_KEY",
            "HTTP_PROXY",
            "MY_SECRET",
            "AUTH_TOKEN",
            "DB_PASSWORD",
            "1BAD",
            "BAD-NAME",
        ):
            name, err = validate_var_name(forbidden)
            self.assertEqual(name, "", f"expected {forbidden} to be blocked")
            self.assertTrue(err)

        store: dict[str, str] = {}
        ok, _ = set_conv_var(store, "style", "stylized hand-painted cel-shaded fantasy")
        self.assertTrue(ok)
        self.assertEqual(store["STYLE"], "stylized hand-painted cel-shaded fantasy")

        for idx in range(MAX_CONV_VARS - 1):
            ok_i, _ = set_conv_var(store, f"VAR_{idx}", f"val_{idx}")
            self.assertTrue(ok_i)
        ok_over, msg_over = set_conv_var(store, "ONE_TOO_MANY", "nope")
        self.assertFalse(ok_over)
        self.assertIn("limit reached", msg_over)

    def test_expansion_composition_and_shell_env_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = AgentState(cwd=tmp, autonomy="autonomous")
            tool_fn = make_tool_fn(log_fn=lambda _m: None)

            # Compose Lego bricks via [tool] var (including referencing an earlier var)
            r1 = tool_fn("[tool] var STYLE=hand-painted fantasy, warm matte albedo\n[tool] var OUT_DIR=assets/v2\n[tool] var HERO=$OUT_DIR/hero.glb", state)
            self.assertIsNotNone(r1)
            self.assertEqual(state.conv_vars["STYLE"], "hand-painted fantasy, warm matte albedo")
            self.assertEqual(state.conv_vars["HERO"], "assets/v2/hero.glb")

            # Native expansion leaves unknown $HOME / $1 untouched
            self.assertEqual(
                expand_conv_vars("shield, $STYLE | ${HERO} | $UNKNOWN_VAR", state.conv_vars),
                "shield, hand-painted fantasy, warm matte albedo | assets/v2/hero.glb | $UNKNOWN_VAR",
            )

            # Shell [tool] run receives vars via subprocess env (safe even with shell metacharacters!)
            set_conv_var(state.conv_vars, "TRICKY", "safe; echo INJECTED")
            r_sh = tool_fn('[tool] run printf "%s|%s" "$STYLE" "$TRICKY"', state)
            self.assertIsNotNone(r_sh)
            self.assertIn("hand-painted fantasy, warm matte albedo|safe; echo INJECTED", r_sh.output)
            self.assertNotIn("\nINJECTED", r_sh.output)

            # Native asset tool receives expanded $STYLE & $HERO and auto-populates $LAST_3D / $LAST_PREVIEW
            seen_arg: dict[str, str] = {}

            def fake_gen_3d(arg, **kw):
                seen_arg["arg"] = arg
                return "[3d] generated assets/v2/hero.glb (4096B) | preview=assets/v2/hero.preview.png"

            with mock.patch("engine.asset_ops.native_gen_3d", side_effect=fake_gen_3d):
                r_3d = tool_fn("[tool] gen_3d warrior, $STYLE | $HERO | prop", state)
            self.assertIsNotNone(r_3d)
            self.assertEqual(seen_arg["arg"], "warrior, hand-painted fantasy, warm matte albedo | assets/v2/hero.glb | prop")
            self.assertEqual(state.conv_vars["LAST_3D"], "assets/v2/hero.glb")
            self.assertEqual(state.conv_vars["LAST_PREVIEW"], "assets/v2/hero.preview.png")

    def test_auto_record_asset_vars_and_tool_schema_normalization(self) -> None:
        store: dict[str, str] = {}
        auto_record_asset_vars(store, "gen_img", "[img] generated assets/ref.png (1200B)")
        self.assertEqual(store["LAST_IMG"], "assets/ref.png")
        auto_record_asset_vars(store, "snap", "[snap] captured assets/shot.png (9000B)")
        self.assertEqual(store["LAST_SNAP"], "assets/shot.png")
        auto_record_asset_vars(store, "gen_3d", "error: failed")
        self.assertNotIn("LAST_3D", store)

        schemas = {t["function"]["name"]: t["function"] for t in build_openai_tool_schemas()}
        self.assertIn("var", schemas)

        self.assertEqual(
            normalize_tool_syntax('<tool_call>{"name":"var","arguments":{"name":"STYLE","value":"cel-shaded"}}</tool_call>').strip(),
            "[tool] var STYLE=cel-shaded",
        )
        self.assertEqual(
            normalize_tool_syntax('<tool_call>{"name":"var","arguments":{"action":"unset","name":"STYLE"}}</tool_call>').strip(),
            "[tool] var unset STYLE",
        )

    def test_slash_var_session_persistence_kv_safety_and_incognito_wipe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = io.StringIO()
            captured_msgs: list[list[dict[str, object]]] = []

            def fake_chat(msgs, dec):
                captured_msgs.append([dict(m) for m in msgs])
                return "ok", ""

            sess = cli.ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                sessions_dir=root / "sessions",
                persist_settings=True,
                chat_fn=fake_chat,
                out=out,
            )
            try:
                self.assertTrue(sess.handle_line("/var STYLE=low-poly retro PS1, crunchy pixel textures"))
                self.assertEqual(sess.state.conv_vars["STYLE"], "low-poly retro PS1, crunchy pixel textures")

                # Chat turn injects compact Vars tray on the user message, NEVER mutating msgs[0]!
                sess._run_chat_turn("build a sword matching $STYLE")
                self.assertEqual(len(captured_msgs), 1)
                self.assertNotIn("STYLE=low-poly retro PS1", str(captured_msgs[0][0]["content"]))
                self.assertIn("STYLE=low-poly retro PS1", str(captured_msgs[0][-1]["content"]))

                # Save & resume restores conv_vars cleanly
                sess.save_session_state(force=True)
                saved_id = sess.session_id
                sess.reset()
                self.assertEqual(sess.state.conv_vars, {})
                self.assertTrue(sess.handle_line(f"/resume {saved_id}"))
                self.assertEqual(sess.state.conv_vars.get("STYLE"), "low-poly retro PS1, crunchy pixel textures")

                # Entering incognito wipes conv_vars cleanly
                sess.set_incognito(True)
                self.assertEqual(sess.state.conv_vars, {})
            finally:
                sess.shutdown()


if __name__ == "__main__":
    unittest.main()
