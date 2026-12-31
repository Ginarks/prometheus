"""unittest-compatible tests for `gintools/scene_compose.py` & `/3d compose` REPL wiring."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class TestSceneCompose(unittest.TestCase):
    def test_compose_world_with_multiple_actors_and_grounding(self) -> None:
        from gintools.scene_compose import compose_scene_glb, parse_glb, sample_terrain_height
        from gintools.studio_inspect import inspect_character_glb
        from gintools.world_gen import generate_world_glb

        with tempfile.TemporaryDirectory() as td:
            world_p = Path(td) / "isle.glb"
            wrep = generate_world_glb(world_p, biome="island", seed=42, size_m=48.0, grid_res=32, tex_size=128)
            wdoc, wblob = parse_glb(world_p)
            sampled_y = sample_terrain_height(wdoc, wblob, 0.0, 0.0)
            self.assertIsNotNone(sampled_y)
            self.assertAlmostEqual(float(sampled_y or 0.0), wrep["spawn_xyz"][1], places=2)

            # Use a lightweight second world/prop mesh as synthetic actor so test stays fast & self-contained
            actor_p = Path(td) / "prop_actor.glb"
            generate_world_glb(actor_p, biome="desert", seed=3, size_m=2.0, grid_res=24, tex_size=64)

            out_p = Path(td) / "composed.glb"
            rep = compose_scene_glb(
                world_p,
                [
                    {"glb": str(actor_p), "name": "alpha", "x": 0.0, "z": 0.0, "yaw_deg": 15.0},
                    {"glb": str(actor_p), "name": "beta", "x": 3.0, "z": -2.0, "yaw_deg": -25.0, "scale": 1.2},
                ],
                out_p,
            )
            self.assertTrue(rep["ok"])
            self.assertTrue(out_p.is_file())
            self.assertEqual(out_p.read_bytes()[:4], b"glTF")
            self.assertEqual(len(rep["actors"]), 2)
            self.assertAlmostEqual(rep["actors"][0]["y"], wrep["spawn_xyz"][1], places=2)
            side = json.loads(out_p.with_suffix(".scene.json").read_text(encoding="utf-8"))
            self.assertEqual(len(side["actors"]), 2)

            srep = inspect_character_glb(out_p, Path(td) / "sheet.jpg", run_audit=False)
            self.assertEqual(srep["audit"]["grade"], "COMPOSED")
            self.assertEqual(srep["audit"]["actors"], 2)
            self.assertTrue(Path(srep["sheet"]).is_file())

    def test_repl_wiring_for_scene_compose(self) -> None:
        from engine import cmd_registry, executor, tool_registry, toolboxes, ux_palette
        from engine.asset_ops import dispatch_native_asset
        from engine.conv_vars import auto_record_asset_vars

        names = {spec.name for spec in tool_registry.TOOL_SPECS}
        self.assertIn("scene_compose", names)
        self.assertIn("scene_compose", toolboxes.TOOLBOX_SPECS["creative_3d"].tools)
        spec_3d = next(s for s in cmd_registry.SLASH_CMD_SPECS if s.name == "/3d")
        self.assertIn("compose", spec_3d.subcommands)
        hits = ux_palette.search_palette("@3d compose", limit=10)
        self.assertTrue(any("/3d compose" in h.command for h in hits))
        self.assertIsNotNone(executor._STEP_NEEDS_CHAT_TOOLS_RE.search("scene_compose hero on island"))

        self.assertIn("usage:", dispatch_native_asset("[tool] scene_compose") or "")
        with patch("engine.asset_ops.native_scene_compose", return_value="[scene_compose] ok") as m_sc:
            res = dispatch_native_asset("[tool] scene_compose w.glb | h.glb@0,0")
            self.assertEqual(res, "[scene_compose] ok")
            m_sc.assert_called_once()

        cv: dict[str, str] = {}
        auto_record_asset_vars(cv, "scene_compose", "[scene_compose] generated /tmp/s.glb (actors=2) | preview=/tmp/s_sheet.jpg")
        self.assertEqual(cv.get("LAST_3D"), "/tmp/s.glb")
        self.assertEqual(cv.get("LAST_PREVIEW"), "/tmp/s_sheet.jpg")


if __name__ == "__main__":
    unittest.main()
