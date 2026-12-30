"""Unit tests for v16 native 3D upgrades: mesh_wrap symmetry guard, rigid_attach, rig_animate, character_qa."""

from __future__ import annotations

import unittest

import numpy as np

from engine.tool_registry import TOOL_SPECS
from engine.toolboxes import TOOLBOX_SPECS
from gintools.mesh_wrap import _detect_asymmetric_legs
from gintools.rig_animate import CLIP_PRESETS
from gintools.rigid_attach import resolve_bone_name


class TestV16Upgrades(unittest.TestCase):
    def test_tools_registered_in_prometheus(self):
        toolbox = TOOLBOX_SPECS["creative_3d"].tools
        spec_names = {s.name for s in TOOL_SPECS}
        for name in ("attach_part", "rig_anim", "char_qa"):
            self.assertIn(name, toolbox)
            self.assertIn(name, spec_names)

    def test_bone_alias_resolution(self):
        avail = ["Root", "pelvis", "spine_03", "hand_r", "hand_l", "head", "upperarm_l"]
        self.assertEqual(resolve_bone_name("r_hand", avail), "hand_r")
        self.assertEqual(resolve_bone_name("helmet", avail), "head")
        self.assertEqual(resolve_bone_name("pauldron_l", avail), "upperarm_l")
        self.assertEqual(resolve_bone_name("back", avail), "spine_03")
        self.assertEqual(resolve_bone_name("HEAD", avail), "head")

    def test_clip_presets_complete(self):
        for clip in ("idle_breathe", "walk_cycle", "combat_ready", "head_look", "wave", "rom_test"):
            self.assertIn(clip, CLIP_PRESETS)

    def test_asymmetric_leg_detector(self):
        ys = np.linspace(0.05, 0.75, 160)
        # Symmetric standing legs (left x=-0.10, right x=+0.10, both z=0)
        sym = np.vstack(
            [
                np.column_stack([np.full_like(ys, -0.10), ys, np.zeros_like(ys)]),
                np.column_stack([np.full_like(ys, 0.10), ys, np.zeros_like(ys)]),
            ]
        )
        is_asym, shift = _detect_asymmetric_legs(sym, 0.0, 1.45)
        self.assertFalse(is_asym)
        self.assertLess(shift, 0.01)

        # Crossed/walk-posed legs (one forward z=+0.12, one back z=-0.09)
        asym = np.vstack(
            [
                np.column_stack([np.full_like(ys, -0.05), ys, np.full_like(ys, 0.12)]),
                np.column_stack([np.full_like(ys, 0.05), ys, np.full_like(ys, -0.09)]),
            ]
        )
        is_asym2, shift2 = _detect_asymmetric_legs(asym, 0.0, 1.45)
        self.assertTrue(is_asym2)
        self.assertGreater(shift2, 0.15)


if __name__ == "__main__":
    unittest.main()
