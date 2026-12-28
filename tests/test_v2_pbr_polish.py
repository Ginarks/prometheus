"""Tests for studio PBR post-bake texture polish, normal map synthesis, and concept pose auto-detection."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from engine.character_base import detect_concept_pose
from engine.pbr_polish import refine_human_pbr_maps


class StudioPBRPolishAndPoseTests(unittest.TestCase):
    def test_refine_human_pbr_maps_harmonizes_limbs_calibrates_pbr_and_writes_normal(self):
        with tempfile.TemporaryDirectory() as tmp:
            maps = Path(tmp) / "maps"
            maps.mkdir()
            h = w = 256
            # Warm studio skin base across torso + limbs
            albedo = np.full((h, w, 3), [215, 168, 146], dtype=np.uint8)
            # Inject an olive-yellow drifted arm patch outside the head island
            albedo[40:110, 10:50] = [175, 178, 95]
            # Inject a cool pastel-blue cloth patch that must NOT be shifted to skin
            albedo[70:100, 90:130] = [165, 195, 205]
            Image.fromarray(albedo, mode="RGB").save(maps / "albedo.png")

            # Noisy metallic (high accidental metal on skin) & glossy roughness
            metal = np.full((h, w), 180, dtype=np.uint8)
            rough = np.full((h, w), 30, dtype=np.uint8)
            Image.fromarray(metal, mode="L").save(maps / "metallic.png")
            Image.fromarray(rough, mode="L").save(maps / "roughness.png")

            stats = refine_human_pbr_maps(maps, is_mpfb_uv=True)
            self.assertTrue(stats["ok"])
            self.assertTrue(stats["normal_written"])
            self.assertGreater(stats["harmonized_pct"], 0.5)
            self.assertTrue((maps / "normal.png").is_file())

            # Check normal map is RGB and centered near neutral blue (z > 0.85 -> B > 220)
            norm_arr = np.asarray(Image.open(maps / "normal.png").convert("RGB"), dtype=np.float32)
            self.assertEqual(norm_arr.shape, (h, w, 3))
            self.assertGreater(float(norm_arr[..., 2].mean()), 230.0)

            # Check metallic on interior torso skin was clamped near 0
            m_after = np.asarray(Image.open(maps / "metallic.png").convert("L"), dtype=np.float32) / 255.0
            self.assertLess(float(m_after[140, 140]), 0.10)

            # Check skin roughness moved into studio range (~0.36-0.62 from glossy 0.12)
            r_after = np.asarray(Image.open(maps / "roughness.png").convert("L"), dtype=np.float32) / 255.0
            self.assertGreater(float(r_after[140, 140]), 0.36)
            self.assertLess(float(r_after[140, 140]), 0.62)

            # Check drifted arm moved closer to warm torso (R > B increased, G drop)
            a_after = np.asarray(Image.open(maps / "albedo.png").convert("RGB"), dtype=np.float32)
            arm_px = a_after[75, 30]
            self.assertGreater(arm_px[0], arm_px[1])  # No longer olive-green!
            # Cool cloth stayed cool (B > R)
            cloth_px = a_after[85, 110]
            self.assertGreater(cloth_px[2], cloth_px[0])

    def test_detect_concept_pose_distinguishes_t_pose_and_a_pose_on_gradient_backdrop(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Build synthetic vertical studio gradient backdrop (dark top -> lighter bottom)
            grad = np.zeros((192, 192, 3), dtype=np.uint8)
            for y in range(192):
                v = int(95 + (y / 191.0) * 45)
                grad[y, :, :] = (v, v, v)

            # Strict T-pose silhouette
            t_img = grad.copy()
            t_img[14:182, 82:110] = (220, 170, 145)  # torso + legs
            t_img[45:60, 16:176] = (220, 170, 145)   # wide horizontal arms at shoulder height
            t_path = Path(tmp) / "tpose.png"
            Image.fromarray(t_img, mode="RGB").save(t_path)
            self.assertEqual(detect_concept_pose(t_path), "t")

            # Angled A-pose silhouette (narrow at shoulders, wider near hips)
            a_img = grad.copy()
            a_img[14:182, 82:110] = (220, 170, 145)
            for y in range(48, 108):
                dx = int((y - 48) * 0.55)
                a_img[y, max(0, 82 - dx) : max(1, 88 - dx)] = (220, 170, 145)
                a_img[y, min(191, 104 + dx) : min(192, 110 + dx)] = (220, 170, 145)
            a_path = Path(tmp) / "apose.png"
            Image.fromarray(a_img, mode="RGB").save(a_path)
            self.assertEqual(detect_concept_pose(a_path), "a")


if __name__ == "__main__":
    unittest.main()
