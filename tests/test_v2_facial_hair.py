"""Tests for modular 3D facial hair (`beards` & `mustaches`) and boosted `short_crop` hair volume."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import trimesh

from gintools import character_layers, facial_hair
from tests.test_v2_hair_card_atlas import _synthetic_humanoid


class FacialHairAndVolumeTests(unittest.TestCase):
    def test_all_beard_and_mustache_styles_build_cleanly(self):
        V, F = _synthetic_humanoid()
        ev, ef, _, _, st0 = facial_hair.build_facial_hair(V, F, style="none")
        self.assertEqual(len(ev), 0)
        self.assertEqual(st0["cards"], 0)
        for style in ("mustache", "goatee", "short_beard", "full_beard", "elder_beard"):
            hv, hf, huv, hn, st = facial_hair.build_facial_hair(V, F, style=style, seed=13)
            self.assertEqual(st["style"], style)
            self.assertGreater(len(hv), 0)
            self.assertGreater(len(hf), 0)
            self.assertEqual(huv.shape, (len(hv), 2))
            self.assertEqual(hn.shape, (len(hv), 3))

    def test_assemble_hero_glb_emits_separate_facial_hair_layer(self):
        V, F = _synthetic_humanoid()
        with tempfile.TemporaryDirectory() as tmp:
            body_p = Path(tmp) / "body.glb"
            out_p = Path(tmp) / "hero_beard.glb"
            trimesh.Trimesh(vertices=V, faces=F, process=False).export(str(body_p))
            stats = character_layers.assemble_hero_glb(
                body_p,
                out_p,
                style="short_crop",
                hair_color="raven",
                garment_style="dress_draped",
                gender_style="male",
                beard="full_beard",
                n_cards=220,
            )
            self.assertIn("FacialHair", stats["layers"])
            self.assertGreater(stats["beard"]["faces"], 500)


if __name__ == "__main__":
    unittest.main()
