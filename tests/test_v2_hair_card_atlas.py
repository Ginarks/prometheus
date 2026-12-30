"""Unit tests for AAA baked alpha Hair Cards (`hair_card_atlas.py`) and modular `character_layers.py`."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from gintools import character_layers, hair_card_atlas


def _synthetic_humanoid() -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    head = trimesh.creation.icosphere(subdivisions=3, radius=0.088)
    head.apply_scale([0.92, 1.08, 1.06])
    head.apply_translation([0.0, 1.50, 0.05])
    neck = trimesh.creation.cylinder(radius=0.052, height=0.14, sections=16)
    neck.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0]))
    neck.apply_translation([0.0, 1.37, 0.04])
    torso = trimesh.creation.box(extents=[0.32, 0.42, 0.16])
    torso.apply_translation([0.0, 1.12, 0.04])
    legs = trimesh.creation.box(extents=[0.24, 0.90, 0.14])
    legs.apply_translation([0.0, 0.45, 0.04])
    merged = trimesh.util.concatenate([head, neck, torso, legs])
    return np.asarray(merged.vertices, dtype=np.float64), np.asarray(merged.faces, dtype=np.int64)


class HairCardAtlasAndLayersTests(unittest.TestCase):
    def test_baked_atlas_textures_and_lightweight_ribbons(self):
        albedo, normal, mr = hair_card_atlas.bake_hair_card_atlas("chestnut", size=256, seed=7)
        self.assertEqual(albedo.mode, "RGBA")
        self.assertEqual(albedo.size, (256, 256))
        self.assertEqual(normal.mode, "RGB")
        self.assertEqual(mr.mode, "RGB")

        a_arr = np.asarray(albedo, dtype=np.float32)
        # Feathered root & tip edges fade toward alpha == 0
        self.assertLess(float(a_arr[0, :, 3].mean()), 25.0)
        self.assertLess(float(a_arr[-1, :, 3].mean()), 25.0)
        # Mid-card contains substantial hair fibre coverage
        self.assertGreater(float(a_arr[128, :, 3].mean()), 80.0)

        V, F = _synthetic_humanoid()
        hv, hf, huv, hnrm, (cv, cf), stats = hair_card_atlas.build_hair_cards(
            V, F, style="parted", color="chestnut", n_cards=60, n_pts=10
        )
        self.assertLess(len(hv), 5000)
        self.assertEqual(huv.shape, (len(hv), 2))
        self.assertEqual(hnrm.shape, (len(hv), 3))
        self.assertGreater(len(hf), 0)
        self.assertGreater(len(cf), 0)
        self.assertLessEqual(stats["face_hits"], 15)

    def test_assemble_hero_glb_exports_all_six_modular_layers(self):
        import trimesh

        V, F = _synthetic_humanoid()
        with tempfile.TemporaryDirectory() as tmp:
            body_p = Path(tmp) / "body.glb"
            out_p = Path(tmp) / "hero.glb"
            trimesh.Trimesh(vertices=V, faces=F, process=False).export(str(body_p))
            stats = character_layers.assemble_hero_glb(
                body_p,
                out_p,
                style="parted",
                hair_color="chestnut",
                eye_color="emerald",
                garment_color="navy",
                n_cards=40,
            )
            self.assertTrue(out_p.is_file())
            self.assertEqual(
                set(stats["layers"]),
                {"Body", "Eyes", "BrowsLashes", "ScalpRoot", "HairCards", "GarmentTop"},
            )
            raw = out_p.read_bytes()
            j_len = struct.unpack_from("<I", raw, 12)[0]
            doc = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
            mats = {m["name"]: m for m in doc.get("materials") or []}
            self.assertEqual(mats["HairCards_chestnut"].get("alphaMode"), "MASK")
            self.assertTrue(mats["HairCards_chestnut"].get("doubleSided"))
            self.assertEqual(mats["BrowsLashes"].get("alphaMode"), "MASK")
            self.assertGreaterEqual(len(doc.get("textures") or []), 4)


if __name__ == "__main__":
    unittest.main()
