"""unittest-compatible tests for Track #2: Procedural 3D World Generator (`gintools/world_gen.py`)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


class TestWorldGen(unittest.TestCase):
    def test_all_biomes_generate_valid_glb_and_sidecar(self) -> None:
        from gintools.world_gen import BIOMES, build_heightmap, generate_world_glb

        self.assertEqual(
            set(BIOMES),
            {"temperate", "alpine", "island", "desert", "volcanic", "forest", "cyber"},
        )
        with tempfile.TemporaryDirectory() as td:
            for biome, spec in BIOMES.items():
                # Center spawn pad stays flat and above water level
                hm = build_heightmap(48, spec, seed=42)
                c = hm[22:26, 22:26]
                self.assertLess(float(c.std()), 0.02, f"{biome} spawn pad should be gentle/flat")
                if spec.water_level > 0:
                    self.assertGreaterEqual(float(c.mean()), spec.water_level, f"{biome} spawn pad underwater")

                out_glb = Path(td) / f"w_{biome}.glb"
                rep = generate_world_glb(out_glb, biome=biome, seed=42, size_m=48.0, grid_res=32, tex_size=128)
                self.assertTrue(rep["ok"])
                self.assertTrue(out_glb.is_file())
                self.assertEqual(out_glb.read_bytes()[:4], b"glTF")
                sidecar = out_glb.with_suffix(".world.json")
                self.assertTrue(sidecar.is_file())
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                self.assertEqual(meta["biome"], biome)
                self.assertEqual(meta["seed"], 42)
                self.assertGreater(meta["triangles"], 500)

    def test_repl_wiring_for_gen_world(self) -> None:
        from engine import cmd_registry, executor, tool_registry, toolboxes, ux_palette
        from engine.asset_ops import dispatch_native_asset

        names = {spec.name for spec in tool_registry.TOOL_SPECS}
        self.assertIn("gen_world", names)
        self.assertIn("gen_world", toolboxes.TOOLBOX_SPECS["creative_3d"].tools)
        spec_3d = next(s for s in cmd_registry.SLASH_CMD_SPECS if s.name == "/3d")
        self.assertIn("world", spec_3d.subcommands)
        hits = ux_palette.search_palette("@3d world", limit=10)
        self.assertTrue(any("/3d world" in h.command for h in hits))
        self.assertIsNotNone(executor._STEP_NEEDS_CHAT_TOOLS_RE.search("generate a forest terrain biome"))

        self.assertIn("usage:", dispatch_native_asset("[tool] gen_world") or "")
        with patch("engine.asset_ops.native_gen_world", return_value="[gen_world] ok") as m_gw:
            res = dispatch_native_asset("[tool] gen_world island | out.glb | seed=7")
            self.assertEqual(res, "[gen_world] ok")
            m_gw.assert_called_once()

    def test_native_gen_world_and_aerial_inspect_record_vars(self) -> None:
        from engine.asset_ops import native_gen_world
        from engine.conv_vars import auto_record_asset_vars
        from gintools.studio_inspect import inspect_character_glb

        with tempfile.TemporaryDirectory() as td:
            out_glb = Path(td) / "isle.glb"
            res = native_gen_world(f"island | {out_glb} | seed=9,size=48,res=32,inspect=1")
            self.assertIn("[gen_world] generated", res)
            self.assertIn("biome=island", res)
            self.assertIn("preview=", res)
            sheet_p = out_glb.with_name("isle_sheet.jpg")
            self.assertTrue(out_glb.is_file())
            self.assertTrue(sheet_p.is_file())

            cv: dict[str, str] = {}
            auto_record_asset_vars(cv, "gen_world", res)
            self.assertEqual(cv.get("LAST_3D"), str(out_glb))
            self.assertEqual(cv.get("LAST_PREVIEW"), str(sheet_p))

            # Explicit WORLD grade check
            srep = inspect_character_glb(out_glb, Path(td) / "check.jpg")
            self.assertEqual(srep["audit"]["grade"], "WORLD")
            self.assertEqual(srep["audit"]["kind"], "world")

    def test_cpu_wide_scene_framing_renders_terrain(self) -> None:
        from gintools.cli_viewer import load_glb_scene, render_frame
        from gintools.world_gen import generate_world_glb

        with tempfile.TemporaryDirectory() as td:
            out_glb = Path(td) / "cpu_isle.glb"
            generate_world_glb(out_glb, biome="alpine", seed=3, size_m=64.0, grid_res=28, tex_size=128)
            scene = load_glb_scene(out_glb, max_tex_dim=128)
            rgb = render_frame(scene, width=160, height=120, yaw_deg=30.0, pitch_deg=32.0, zoom=0.92, bg_rgb=(17, 23, 32))
            self.assertEqual(rgb.shape, (120, 160, 3))
            # Center should contain lit terrain pixels, not flat background
            center_patch = rgb[35:85, 45:115].astype(np.float32)
            bg = np.array([17, 23, 32], dtype=np.float32)
            self.assertGreater(float(np.abs(center_patch - bg).mean()), 12.0)


if __name__ == "__main__":
    unittest.main()
