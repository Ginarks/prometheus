"""Unit tests for AAA baked alpha Hair Cards (`hair_card_atlas.py`) and modular `character_layers.py`."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from gintools import character_layers, character_morph, face_paint, hair_card_atlas, hair_from_shell, hair_groom, mesh_wrap, wardrobe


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
        # Feathered root & tip edges fade toward alpha == 0 when root_opacity is low
        albedo_soft, _, _ = hair_card_atlas.bake_hair_card_atlas("chestnut", size=256, seed=7, root_opacity=0.0)
        a_soft = np.asarray(albedo_soft, dtype=np.float32)
        self.assertLess(float(a_soft[0, :, 3].mean()), 25.0)
        self.assertLess(float(a_soft[-1, :, 3].mean()), 25.0)
        # High root_opacity keeps top hairline dense & lush (zero bald peek!)
        self.assertGreater(float(a_arr[0, :, 3].mean()), float(a_soft[0, :, 3].mean()) + 60.0)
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
            self.assertTrue(
                {"Body", "Eyes", "BrowsLashes", "ScalpRoot", "HairCards", "GarmentTop"}.issubset(set(stats["layers"]))
            )
            raw = out_p.read_bytes()
            j_len = struct.unpack_from("<I", raw, 12)[0]
            doc = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
            mats = {m["name"]: m for m in doc.get("materials") or []}
            self.assertEqual(mats["HairCards_chestnut"].get("alphaMode"), "BLEND")
            self.assertTrue(mats["HairCards_chestnut"].get("doubleSided"))
            self.assertEqual(mats["BrowsLashes"].get("alphaMode"), "BLEND")
            self.assertGreaterEqual(len(doc.get("textures") or []), 4)

    def test_character_morph_presets_and_living_skin_paint(self):
        V, _ = _synthetic_humanoid()
        for preset in ("heroine", "stylized", "elf"):
            Vm, info = character_morph.apply_morphs(V, preset=preset)
            self.assertEqual(Vm.shape, V.shape)
            self.assertTrue(np.isfinite(Vm).all())
            self.assertEqual(info["preset"], preset)

        V_elf, _ = character_morph.apply_morphs(V, preset="elf")
        V_real, _ = character_morph.apply_morphs(V, preset="realistic")
        y_span = float(V[:, 1].max() - V[:, 1].min())
        self.assertGreater(
            float(V_elf[:, 1].max() - V_elf[:, 1].min()),
            y_span * 1.04,
        )
        self.assertGreater(
            float(np.abs(V_elf[V_elf[:, 1] > 1.45, 0]).max()),
            float(np.abs(V_real[V_real[:, 1] > 1.45, 0]).max()),
        )

        rgba = face_paint.paint_living_skin(V_elf, ref_V=V, tone="peach", freckles=0.25)
        self.assertEqual(rgba.shape, (len(V), 4))
        self.assertEqual(rgba.dtype, np.uint8)
        self.assertTrue((rgba[:, 3] == 255).all())
        # Cheek blush / lip tint / chin shadow produce distinct living RGB variation across vertices
        self.assertGreater(float(rgba[:, :3].std()), 2.0)

    def test_mesh_wrap_preserves_topology_and_shifts_face_smoothly(self):
        V, F = _synthetic_humanoid()
        # Construct a slightly sculpted/wider cheek reference copy at a different scale & height
        ref_V = V.copy() * 1.4
        ref_V[:, 1] += 0.3
        # Push front-face cheeks slightly forward/outward so wrap has real delta to transfer
        m = (V[:, 1] > 1.44) & (V[:, 1] < 1.54) & (V[:, 2] > 0.08)
        ref_V[m, 2] += 0.010 * 1.4
        wrapped, info = mesh_wrap.wrap_face_and_proportions(V, F, ref_V, F, head_blend=0.80, iters=2)
        self.assertEqual(wrapped.shape, V.shape)
        self.assertTrue(np.isfinite(wrapped).all())
        self.assertGreater(info["mean_face_shift_mm"], 0.1)
        self.assertLessEqual(info["max_face_shift_mm"], 14.01)

    def test_hair_from_shell_fills_extracted_volume(self):
        import trimesh

        V, F = _synthetic_humanoid()
        # Synthetic hair shell hovering snugly around upper back/sides of synthetic skull
        shell = trimesh.creation.icosphere(subdivisions=2, radius=0.105)
        shell.apply_translation([0.0, 1.51, 0.035])
        sV = np.asarray(shell.vertices, dtype=np.float64)
        sN = np.asarray(shell.vertex_normals, dtype=np.float64)
        keep = sV[:, 1] > 1.44
        hv, hf, huv, hnrm, (cv, cf), stats = hair_from_shell.build_hair_cards_from_shell(
            V, F, sV[keep], sN[keep], color="chestnut", n_cards=60, n_pts=10
        )
        self.assertEqual(stats["style"], "from_shell")
        self.assertEqual(len(hv), 60 * 10 * 3)
        self.assertEqual(huv.shape, (len(hv), 2))
        self.assertEqual(hnrm.shape, (len(hv), 3))
        self.assertGreater(len(cf), 0)

    def test_hair_groom_builds_all_eight_distinct_hairstyles(self):
        V, F = _synthetic_humanoid()
        for st in hair_groom.GROOM_STYLES:
            hv, hf, huv, hnrm, (cv, cf), (tv, tf), stats = hair_groom.build_hair_groom(
                V, F, style=st, color="chestnut", n_cards=60
            )
            self.assertEqual(stats["style"], st)
            self.assertGreater(len(hv), 1000)
            self.assertGreater(len(hf), 500)
            self.assertEqual(huv.shape, (len(hv), 2))
            self.assertEqual(hnrm.shape, (len(hv), 3))
            self.assertTrue(np.isfinite(hv).all())
            if st in ("ponytail", "twintails", "topbun", "braid"):
                self.assertGreater(len(tf), 0)

    def test_hair_recipe_composes_custom_space_buns_and_bangs(self):
        V, F = _synthetic_humanoid()
        recipe = [
            {"group": "gathered", "zone": "left", "anchor": [-0.07, 0.96, -0.02], "n_cards": 40},
            {"group": "gathered", "zone": "right", "anchor": [0.07, 0.96, -0.02], "n_cards": 40},
            {"group": "bun", "anchor": [-0.07, 1.04, -0.02], "radius": 0.036, "n_cards": 30, "tie": True},
            {"group": "bun", "anchor": [0.07, 1.04, -0.02], "radius": 0.036, "n_cards": 30, "tie": True},
            {"group": "bangs", "length": 0.068, "n_cards": 20},
        ]
        hv, hf, huv, hnrm, (cv, cf), (tv, tf), stats = hair_groom.build_hair_from_recipe(
            V, F, recipe, color="auburn"
        )
        self.assertEqual(stats["style"], "recipe")
        self.assertEqual(stats["groups"], 5)
        self.assertTrue(stats["has_tie_accessory"])
        self.assertGreater(len(hv), 2000)
        self.assertGreater(len(tf), 0)

    def test_eyes_outward_winding_tailored_garment_and_registered_tool(self):
        import trimesh
        from engine.asset_ops import dispatch_native_asset
        from engine.toolboxes import TOOLBOX_SPECS

        self.assertIn("build_character", TOOLBOX_SPECS["creative_3d"].tools)

        V, F = _synthetic_humanoid()
        with tempfile.TemporaryDirectory() as tmp:
            body_p = Path(tmp) / "body.glb"
            out_p = Path(tmp) / "hero_tool.glb"
            trimesh.Trimesh(vertices=V, faces=F, process=False).export(str(body_p))
            res = dispatch_native_asset(
                f"[tool] build_character {body_p} | {out_p} | style=ponytail,hair_color=chestnut,skin=peach,eye=hazel,garment=navy,cards=60"
            )
            self.assertIsNotNone(res)
            self.assertTrue(out_p.is_file())
            sc = trimesh.load(str(out_p))
            e = sc.geometry["Eyes"]
            ev = np.asarray(e.vertices, dtype=np.float64)
            ef = np.asarray(e.faces, dtype=np.int64)
            ctr_r = ev[ev[:, 0] > 0].mean(axis=0)
            tris = ev[ef]
            fc = tris.mean(axis=1)
            fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            rf = fc[:, 0] > 0
            dots = ((fc[rf] - ctr_r) * fn[rf]).sum(axis=1)
            # Zero inward-facing eyeball triangles (no invisible eyes in EEVEE/Three.js!)
            self.assertEqual(int((dots < -1e-12).sum()), 0)
            self.assertGreater(int((dots > 0).sum()), 500)
            # Clean smooth draped dress with straps & woven PBR texture (`64*29*2 + straps`)
            self.assertGreaterEqual(len(sc.geometry["GarmentTop"].faces), 3700)

    def test_wardrobe_draped_dress_has_straps_belt_and_woven_texture(self):
        V, F = _synthetic_humanoid()
        (gv, gf, guv, gtex), belt_t, info = wardrobe.build_wardrobe_layers(
            V, F, garment_style="dress_draped", garment_color="plum"
        )
        self.assertGreater(len(gv), 500)
        self.assertGreater(len(gf), 1000)
        self.assertEqual(guv.shape, (len(gv), 2))
        self.assertIsNotNone(gtex)
        self.assertIsNotNone(belt_t)
        self.assertTrue(info["has_belt"])
        self.assertTrue(info["has_straps"])


if __name__ == "__main__":
    unittest.main()
