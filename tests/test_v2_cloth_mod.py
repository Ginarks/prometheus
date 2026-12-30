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
        for op in ("relax", "inflate", "shrinkwrap", "tuck", "drape", "mask_under", "folds", "flare"):
            self.assertIn(op, SUPPORTED_OPS)
        self.assertIn("drape", spec.description.lower())


if __name__ == "__main__":
    unittest.main()
