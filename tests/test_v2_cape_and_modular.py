"""Unit tests for v18 dynamic cape rig (`cape_rig`) and clean modular auto-rigger (`modular_rig`)."""

from __future__ import annotations

import unittest

from engine.tool_registry import TOOL_SPECS
from engine.toolboxes import TOOLBOX_SPECS
from gintools.rig_animate import _add_cape_wave, _eval_clip


class TestCapeAndModularRig(unittest.TestCase):
    def test_cape_rig_registered_in_prometheus(self):
        self.assertIn("cape_rig", TOOLBOX_SPECS["creative_3d"].tools)
        spec = next(s for s in TOOL_SPECS if s.name == "cape_rig")
        self.assertIn("cape_01", spec.description)

    def test_cape_wave_phase_lag(self):
        spec: dict[str, tuple[float, float, float]] = {}
        _add_cape_wave(spec, 0.25, trail=16.0, amp=10.0, sway=8.0)
        for i in range(4):
            self.assertIn(f"cape_{i + 1:02d}", spec)
        # All cape segments trail backward (+X > 0)
        self.assertTrue(all(v[0] > 0.0 for v in spec.values()))

    def test_apose_vs_tpose_arm_drop(self):
        t_spec, _ = _eval_clip("idle_breathe", 0.0, arm_drop=34.0)
        a_spec, _ = _eval_clip("idle_breathe", 0.0, arm_drop=0.0)
        self.assertGreater(t_spec["upperarm_l"][1], 30.0)
        self.assertAlmostEqual(a_spec["upperarm_l"][1], 0.0, places=3)


if __name__ == "__main__":
    unittest.main()
