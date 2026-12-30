"""Unit tests for native Prometheus `hybrid_outfit` tool registration."""

from __future__ import annotations

import unittest

from engine.tool_registry import TOOL_SPECS
from engine.toolboxes import TOOLBOX_SPECS


class HybridOutfitTests(unittest.TestCase):
    def test_hybrid_outfit_registered_in_prometheus(self):
        self.assertIn("hybrid_outfit", TOOLBOX_SPECS["creative_3d"].tools)
        spec = next(s for s in TOOL_SPECS if s.name == "hybrid_outfit")
        self.assertIn("swap_hands", spec.description)


if __name__ == "__main__":
    unittest.main()
