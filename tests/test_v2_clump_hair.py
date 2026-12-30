"""Unit tests for gintools.clump_hair (collision proxies, UVs, neutral AO COLOR_0, PBR textures)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from gintools import clump_hair
from gintools.hair_cards import head_bbox


def _synthetic_head_and_torso() -> tuple[np.ndarray, np.ndarray]:
    """Build a lightweight Y-up, +Z-front synthetic head + neck + torso mesh for fast tests."""
    import trimesh

    head = trimesh.creation.icosphere(subdivisions=3, radius=0.088)
    head.apply_scale([0.92, 1.08, 1.06])
    head.apply_translation([0.0, 1.50, 0.05])

    neck = trimesh.creation.cylinder(radius=0.052, height=0.14, sections=16)
    rot_x = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0])
    neck.apply_transform(rot_x)
    neck.apply_translation([0.0, 1.37, 0.04])

    torso = trimesh.creation.box(extents=[0.36, 0.24, 0.16])
    torso.apply_translation([0.0, 1.22, 0.04])

    merged = trimesh.util.concatenate([head, neck, torso])
    return np.asarray(merged.vertices, dtype=np.float64), np.asarray(merged.faces, dtype=np.int64)


class ClumpHairTests(unittest.TestCase):
    def test_colliders_uv_neutral_ao_and_styles(self):
        V, F = _synthetic_head_and_torso()
        lo, hi = head_bbox(V, frac=0.28)
        col = clump_hair.BodyColliders.from_mesh(V, lo, hi)
        # Pushing a point inside the face corridor clears the front face cleanly
        pushed_face = col.push_out(np.array([0.0, col.head_c[1] - 0.01, col.face_z_limit + 0.05]))
        self.assertGreaterEqual(abs(pushed_face[0]), col.face_half_w)

        for style in ("parted", "bangs", "bob"):
            sv, sf, suv, scol, stats = clump_hair.build_clump_hair(
                V, F, style=style, color="chestnut", n_clumps=40, strands_per=3, n_pts=8, seed=7
            )
            self.assertEqual(suv.shape, (len(sv), 2))
            self.assertEqual(scol.shape, (len(sv), 4))
            self.assertGreater(len(sf), 0)
            self.assertEqual(stats["face_hits"], 0)
            # Neutral AO colors (R == G == B so texture * COLOR_0 never double-darkens)
            self.assertTrue(np.array_equal(scol[:, 0], scol[:, 1]))
            self.assertTrue(np.array_equal(scol[:, 1], scol[:, 2]))

    def test_export_glb_has_standard_color0_uv_and_pbr_textures(self):
        import trimesh

        V, F = _synthetic_head_and_torso()
        with tempfile.TemporaryDirectory() as tmp:
            body_p = Path(tmp) / "body.glb"
            out_p = Path(tmp) / "out.glb"
            trimesh.Trimesh(vertices=V, faces=F, process=False).export(str(body_p))
            stats = clump_hair.export_hair_scene(
                body_p, out_p, style="parted", color="auburn", n_clumps=25, strands_per=2, seed=3
            )
            self.assertTrue(out_p.is_file())
            self.assertEqual(stats["face_hits"], 0)
            raw = out_p.read_bytes()
            j_len = struct.unpack_from("<I", raw, 12)[0]
            gltf = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
            clump_mesh = next(m for m in gltf["meshes"] if m.get("name") == "Clumps")
            attrs = set(clump_mesh["primitives"][0]["attributes"].keys())
            self.assertIn("POSITION", attrs)
            self.assertIn("TEXCOORD_0", attrs)
            self.assertIn("COLOR_0", attrs)
            self.assertNotIn("_color_0", attrs)
            self.assertGreaterEqual(len(gltf.get("textures") or []), 2)


if __name__ == "__main__":
    unittest.main()
