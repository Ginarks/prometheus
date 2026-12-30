"""Unit tests for native Prometheus `hybrid_outfit` tool registration."""

from __future__ import annotations

import unittest

from engine.tool_registry import TOOL_SPECS
from engine.toolboxes import TOOLBOX_SPECS
from pathlib import Path


class HybridOutfitTests(unittest.TestCase):
    def test_hybrid_outfit_registered_in_prometheus(self):
        self.assertIn("hybrid_outfit", TOOLBOX_SPECS["creative_3d"].tools)
        spec = next(s for s in TOOL_SPECS if s.name == "hybrid_outfit")
        self.assertIn("swap_hands", spec.description)
        self.assertIn("rig_from", spec.description)

    def test_hybrid_pipeline_playbook_exists(self):
        pb = Path("/home/ginarks/.gintools/data/3d_stone/hybrid_pipeline_playbook.md")
        self.assertTrue(pb.is_file())
        txt = pb.read_text(encoding="utf-8")
        self.assertIn("BYORig", txt)
        self.assertIn("KDTree", txt)


if __name__ == "__main__":
    unittest.main()
