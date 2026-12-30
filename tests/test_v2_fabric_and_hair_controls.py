"""Tests for fluid-fabric PBR presets, dedicated coarse beard atlas, and hair stiffness/tip_alpha controls."""

from __future__ import annotations

import unittest
import numpy as np

from gintools import fabric_presets, hair_card_atlas, hair_groom
from tests.test_v2_hair_card_atlas import _synthetic_humanoid


class FabricAndHairControlTests(unittest.TestCase):
    def test_all_fluid_fabric_presets_bake_pbr_maps(self):
        for name in ("linen", "knit", "nylon", "lace", "fishnet", "latex"):
            alb, nrm, mr, meta = fabric_presets.bake_fabric_pbr_maps(name, (60, 90, 120), sheen=0.4, size=128)
            self.assertEqual(meta["name"], name)
            self.assertEqual(nrm.size, (128, 128))
            self.assertEqual(mr.size, (128, 128))
            if name in ("lace", "fishnet"):
                self.assertEqual(alb.mode, "RGBA")
                a = np.asarray(alb)[:, :, 3]
                self.assertLess(int(a.min()), 40)
                self.assertGreater(int(a.max()), 200)
            else:
                self.assertEqual(alb.mode, "RGB")

    def test_dedicated_beard_atlas_is_coarser_and_more_matte_than_scalp_hair(self):
        _, _, h_mr = hair_card_atlas.bake_hair_card_atlas("chestnut", size=256)
        b_alb, b_nrm, b_mr = hair_card_atlas.bake_beard_card_atlas("chestnut", size=256)
        self.assertEqual(b_alb.mode, "RGBA")
        self.assertEqual(b_nrm.size, (256, 256))
        h_rough = float(np.asarray(h_mr)[:, :, 1].mean()) / 255.0
        b_rough = float(np.asarray(b_mr)[:, :, 1].mean()) / 255.0
        self.assertGreater(b_rough, h_rough + 0.12)

    def test_hair_stiffness_and_tip_alpha_controls(self):
        V, F = _synthetic_humanoid()
        hv_soft, _, _, _, _, _, st_soft = hair_groom.build_hair_groom(
            V, F, style="parted_lush", n_cards=220, stiffness=0.10, seed=7
        )
        hv_firm, _, _, _, _, _, st_firm = hair_groom.build_hair_groom(
            V, F, style="parted_lush", n_cards=220, stiffness=0.95, seed=7
        )
        self.assertAlmostEqual(st_soft["stiffness"], 0.10, places=2)
        self.assertAlmostEqual(st_firm["stiffness"], 0.95, places=2)
        # Sleeker low-stiffness free hair has noticeably narrower sideways spread!
        self.assertLess(float(np.abs(hv_soft[:, 0]).mean()), float(np.abs(hv_firm[:, 0]).mean()))

        # Tip alpha lowers bottom-row opacity smoothly
        alb_hi, _, _ = hair_card_atlas.bake_hair_card_atlas("auburn", size=256, tip_alpha=1.0)
        alb_lo, _, _ = hair_card_atlas.bake_hair_card_atlas("auburn", size=256, tip_alpha=0.35)
        self.assertLess(
            float(np.asarray(alb_lo)[200:, :, 3].mean()),
            float(np.asarray(alb_hi)[200:, :, 3].mean()),
        )


if __name__ == "__main__":
    unittest.main()
