"""Unit tests for native Blender per-layer cloth sculpting & collision modifier engine (`gintools/cloth_mod.py`)."""

from __future__ import annotations

import unittest

from engine.tool_registry import TOOL_SPECS
from engine.toolboxes import TOOLBOX_SPECS
from gintools.cloth_mod import SUPPORTED_OPS, parse_ops_spec


class ClothModTests(unittest.TestCase):
    def test_parse_ops_spec_handles_chained_sculpt_and_collision_ops(self):
        ops = parse_ops_spec("folds:amp=0.02,freq=6;drape:colliders=Body+cargo_pants,frames=16;mask_under:Body")
        self.assertEqual([op for op, _ in ops], ["folds", "drape", "mask_under"])
        self.assertEqual(ops[0][1]["amp"], "0.02")
        self.assertEqual(ops[1][1]["colliders"], "Body+cargo_pants")
        self.assertEqual(ops[2][1]["target"], "Body")

    def test_parse_ops_spec_rejects_unknown_op(self):
        with self.assertRaises(ValueError):
            parse_ops_spec("teleport:x=1")

    def test_cloth_mod_registered_in_prometheus_creative_3d_toolbox(self):
        self.assertIn("cloth_mod", TOOLBOX_SPECS["creative_3d"].tools)
        spec = next(s for s in TOOL_SPECS if s.name == "cloth_mod")
        for op in ("relax", "inflate", "shrinkwrap", "tuck", "drape", "mask_under", "transfer_weights", "folds", "flare"):
            self.assertIn(op, SUPPORTED_OPS)
        self.assertIn("drape", spec.description.lower())

    def test_character_archetypes_60_30_10_themes_and_recipes(self):
        from gintools.character_archetypes import CHARACTER_ARCHETYPES, PALETTES_60_30_10, get_archetype, get_theme

        for name in ("ranger", "rogue", "warden", "paladin"):
            arch = get_archetype(name)
            self.assertIn(arch["theme"], PALETTES_60_30_10)
            theme = get_theme(arch["theme"])
            for k in ("wool_srgb", "leather_srgb", "dark_leather_srgb", "steel_srgb", "accent_metal_srgb"):
                self.assertEqual(len(theme[k]), 3)
            self.assertGreaterEqual(len(arch["assets"]), 5)
            self.assertTrue(arch["cloth_mod_stack"])
        self.assertGreaterEqual(len(CHARACTER_ARCHETYPES), 5)


if __name__ == "__main__":
    unittest.main()
