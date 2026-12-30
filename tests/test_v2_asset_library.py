"""Tests for game-dev CC0 asset library, masculine hair/wardrobe outfits, and gender-aware skin paint."""

from __future__ import annotations

import json
import unittest

import numpy as np

from engine.asset_ops import dispatch_native_asset
from engine.toolboxes import TOOLBOX_SPECS
from gintools import asset_library, face_paint, hair_groom, mpfb_character, wardrobe
from tests.test_v2_hair_card_atlas import _synthetic_humanoid


class AssetLibraryAndMalePipelineTests(unittest.TestCase):
    def test_asset_library_search_and_tool_registration(self):
        self.assertIn("asset_search", TOOLBOX_SPECS["creative_3d"].tools)
        res = asset_library.search_assets("shirt cc0", source="catalog")
        ids = {p["id"] for p in res["packs"]}
        self.assertIn("shirts01", ids)

        raw = dispatch_native_asset("[tool] asset_search pants cc0")
        self.assertIsNotNone(raw)
        data = json.loads(raw)
        self.assertTrue(any(p["id"] == "pants01" for p in data["packs"]))

    def test_male_presets_include_v_taper_and_gender_style(self):
        for preset in ("marcus", "kai", "elder", "darius", "knight", "brute"):
            cfg = mpfb_character.IDENTITY_PRESETS[preset]
            self.assertEqual(cfg.get("gender_style"), "male")
            self.assertGreaterEqual(cfg["phenotype"]["gender"], 0.90)
            self.assertIn("torso/measure-shoulder-dist-incr", cfg["targets"])

    def test_face_paint_male_skips_lipstick_and_supports_stubble(self):
        V, _ = _synthetic_humanoid()
        fem = face_paint.paint_living_skin(V, tone="peach", style="female", seed=7)
        mal = face_paint.paint_living_skin(V, tone="peach", style="male", stubble=0.0, seed=7)
        stub = face_paint.paint_living_skin(V, tone="peach", style="male", stubble=0.75, seed=7)
        self.assertEqual(fem.shape, mal.shape)
        self.assertFalse(np.array_equal(fem, mal))
        self.assertLess(float(stub[:, :3].mean()), float(mal[:, :3].mean()))

    def test_short_masculine_hairstyles_build_cleanly(self):
        V, F = _synthetic_humanoid()
        for style in ("short_crop", "slick_back", "undercut"):
            self.assertIn(style, hair_groom.GROOM_STYLES)
            hv, hf, huv, hnrm, _, _, st = hair_groom.build_hair_groom(V, F, style=style, n_cards=180, seed=5)
            self.assertGreater(len(hv), 500)
            self.assertGreater(len(hf), 500)
            self.assertEqual(st["style"], style)

    def test_wardrobe_full_male_outfits_build_top_bottom_belt_shoes(self):
        V, F = _synthetic_humanoid()
        for style in ("shirt_pants", "tunic_pants", "jacket_pants"):
            (gv, gf, guv, gtex), belt_t, info = wardrobe.build_wardrobe_layers(
                V, F, garment_style=style, garment_color="navy", pants_color="charcoal"
            )
            self.assertGreater(len(gv), 200)
            self.assertGreater(len(gf), 200)
            self.assertIsNotNone(gtex)
            self.assertTrue(info["has_sleeves"])
            self.assertIn("bottom_layer", info)
            self.assertIn("shoes_layer", info)


if __name__ == "__main__":
    unittest.main()
