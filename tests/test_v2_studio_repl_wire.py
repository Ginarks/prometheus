"""unittest-compatible tests for Track #1: Studio & In-House 3D Engine wired into Prometheus REPL."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class TestStudioReplWire(unittest.TestCase):
    def test_tool_registry_and_toolbox_include_studio_tools(self) -> None:
        from engine import tool_registry, toolboxes

        names = {spec.name for spec in tool_registry.TOOL_SPECS}
        self.assertIn("inspect_3d", names)
        self.assertIn("studio_char", names)
        tb_3d = toolboxes.TOOLBOX_SPECS["creative_3d"]
        self.assertIn("inspect_3d", tb_3d.tools)
        self.assertIn("studio_char", tb_3d.tools)

    def test_cmd_registry_and_ux_palette_have_studio_entries(self) -> None:
        from engine import cmd_registry, ux_palette

        spec_3d = next(s for s in cmd_registry.SLASH_CMD_SPECS if s.name == "/3d")
        for sub in ("inspect", "studio", "char"):
            self.assertIn(sub, spec_3d.subcommands)
        hits = ux_palette.search_palette("@3d inspect", limit=10)
        self.assertTrue(any("/3d inspect" in h.command for h in hits))
        hits_st = ux_palette.search_palette("@3d studio", limit=10)
        self.assertTrue(any("/3d studio" in h.command for h in hits_st))
        hits_ch = ux_palette.search_palette("@3d char", limit=10)
        self.assertTrue(any("/3d char" in h.command for h in hits_ch))

    def test_dispatch_native_asset_routes_inspect_and_char(self) -> None:
        from engine.asset_ops import dispatch_native_asset

        self.assertIn("usage:", dispatch_native_asset("[tool] inspect_3d") or "")
        self.assertIn("usage:", dispatch_native_asset("[tool] studio_char") or "")
        with patch("engine.asset_ops.native_studio_inspect", return_value="[inspect_3d] ok") as m_i:
            res = dispatch_native_asset("[tool] inspect_3d hero.glb | out.jpg | clip=walk")
            self.assertEqual(res, "[inspect_3d] ok")
            m_i.assert_called_once()
        with patch("engine.asset_ops.native_studio_character", return_value="[studio_char] ok") as m_c:
            res = dispatch_native_asset("[tool] studio_char male | out.glb")
            self.assertEqual(res, "[studio_char] ok")
            m_c.assert_called_once()

    def test_live_inspect_3d_updates_last_preview_var(self) -> None:
        from engine.asset_ops import native_studio_inspect
        from engine.conv_vars import auto_record_asset_vars

        glb = Path("/tmp/male_studio_custom_anim.glb")
        if not glb.is_file():
            self.skipTest("male_studio_custom_anim.glb not available")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "sheet.jpg"
            res = native_studio_inspect(f"{glb} | {out} | clip=walk")
            self.assertIn("[inspect_3d]", res)
            self.assertIn("grade=PASS", res)
            self.assertIn(f"preview={out}", res)
            self.assertTrue(out.is_file())
            cv: dict[str, str] = {}
            auto_record_asset_vars(cv, "inspect_3d", res)
            self.assertEqual(cv.get("LAST_PREVIEW"), str(out))

    def test_cmd_media_3d_studio_launches_detached(self) -> None:
        from engine.cmd_media import handle_asset_cmd

        glb = Path("/tmp/male_studio_custom_anim.glb")
        if not glb.is_file():
            self.skipTest("male_studio_custom_anim.glb not available")
        lines: list[str] = []
        sess = SimpleNamespace(
            state=SimpleNamespace(cwd="/tmp", conv_vars={"LAST_3D": str(glb)}),
            server_manager=None,
            async_term=None,
            _println=lines.append,
        )
        with patch("subprocess.Popen") as m_pop:
            handle_asset_cmd(sess, "3d", "studio")
            m_pop.assert_called_once()
            cmd_arg = m_pop.call_args.args[0]
            self.assertIn("gintools.web_studio", cmd_arg)
            self.assertIn(str(glb), cmd_arg)
        self.assertTrue(any("launched WebGL Studio v5" in ln for ln in lines))


if __name__ == "__main__":
    unittest.main()
