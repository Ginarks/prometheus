"""Unit tests for v20 curvy/hourglass presets, assassin archetype, modular_rig registration & lively walk_cycle."""

from __future__ import annotations

import unittest

from engine.tool_registry import TOOL_SPECS
from engine.toolboxes import TOOLBOX_SPECS
from gintools.character_archetypes import CHARACTER_ARCHETYPES, PALETTES_60_30_10
from gintools.rig_animate import _eval_clip


class TestCurvyAssassinV20(unittest.TestCase):
    def test_assassin_archetype_and_palette_clean(self):
        self.assertNotIn("assassin", PALETTES_60_30_10)
        cfg = CHARACTER_ARCHETYPES["assassin"]
        self.assertEqual(cfg["proportions"], "curvy")
        self.assertTrue(cfg["rig"])
        self.assertEqual(cfg["cape_bones"], 4)
        self.assertEqual(cfg["weapon"], "crudesword")
        self.assertIn("walk_cycle", cfg["clips"])

    def test_modular_rig_registered_in_prometheus(self):
        self.assertIn("modular_rig", TOOLBOX_SPECS["creative_3d"].tools)
        names = {s.name for s in TOOL_SPECS}
        self.assertIn("modular_rig", names)
        bc = next(s for s in TOOL_SPECS if s.name == "build_character")
        self.assertIn("curvy", bc.description)
        self.assertIn("assassin", bc.description)

    def test_lively_walk_cycle_bounce_and_cape(self):
        s0, bob0 = _eval_clip("walk_cycle", 0.0, arm_drop=0.0)
        s1, bob1 = _eval_clip("walk_cycle", 0.125, arm_drop=0.0)
        s2, bob2 = _eval_clip("walk_cycle", 0.25, arm_drop=0.0)
        # Double-frequency vertical bounce varies cleanly across quarter-cycle
        self.assertGreater(abs(bob1 - bob2), 0.01)
        # Strong thigh stride + ball roll + lively cape trail
        self.assertGreater(abs(s2["thigh_l"][0]), 28.0)
        self.assertIn("ball_l", s0)
        self.assertIn("cape_04", s2)


if __name__ == "__main__":
    unittest.main()
