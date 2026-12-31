"""unittest-compatible tests for `gintools/creature_rig.py` (Mesh2Motion auto-rigger)."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path


class TestCreatureRig(unittest.TestCase):
    def test_resolve_rig_presets_and_aliases(self) -> None:
        from gintools.creature_rig import resolve_rig_preset

        for alias, expected in (
            ("wolf", "quadruped"),
            ("direwolf", "quadruped"),
            ("fox", "quadruped"),
            ("dragon", "dragon"),
            ("wyvern", "dragon"),
            ("eagle", "bird"),
            ("griffin", "bird"),
        ):
            key, preset = resolve_rig_preset(alias)
            self.assertEqual(key, expected)
            self.assertTrue(preset["rig_blend"].endswith(".blend"))
            self.assertTrue(preset["anims"])

        with self.assertRaises(ValueError):
            resolve_rig_preset("jellyfish_xyz")

    def test_auto_rig_mesh_to_mesh2motion_roundtrip(self) -> None:
        from gintools.cli_viewer import load_glb_scene
        from gintools.creature_gen import generate_creature_glb
        from gintools.creature_rig import DEFAULT_RIGS_DIR, rig_creature_to_mesh2motion

        if not shutil.which("blender") or not (DEFAULT_RIGS_DIR / "rig-fox.blend").is_file():
            self.skipTest("optional Blender or Mesh2Motion rigs not installed locally")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = td_p / "static_wolf.glb"
            out = td_p / "rigged_wolf.glb"
            generate_creature_glb(src, kind="wolf")
            rep = rig_creature_to_mesh2motion(src, out, rig="wolf")
            self.assertTrue(rep["ok"])
            self.assertGreater(rep["def_bones"], 20)
            self.assertIn("Idle_Loop", rep["clips"])
            self.assertIn("Walk_Loop", rep["clips"])
            sc = load_glb_scene(out)
            self.assertTrue(sc.skins)
            self.assertTrue(sc.clips)


if __name__ == "__main__":
    unittest.main()
