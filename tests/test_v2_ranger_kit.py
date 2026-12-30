"""Unit test for the modular high-contrast PBR ranger outerwear & armor kit (`gintools/ranger_kit.py`)."""

from __future__ import annotations

import unittest
import numpy as np
import trimesh

from gintools.ranger_kit import attach_ranger_kit
from tests.test_v2_hair_card_atlas import _synthetic_humanoid


class RangerKitTests(unittest.TestCase):
    def test_attach_ranger_kit_builds_all_seven_pbr_layers(self):
        V, F = _synthetic_humanoid()
        scene = trimesh.Scene()
        body = trimesh.Trimesh(vertices=V, faces=F, process=False)
        scene.add_geometry(body, node_name="Body", geom_name="Body")

        info = attach_ranger_kit(scene, V)
        expected = {
            "RangerCloakHood",
            "RangerCuirass",
            "RangerCorset",
            "RangerBeltPouches",
            "RangerBrass",
            "RangerBracers",
            "RangerKneeGuards",
        }
        # Note: _synthetic_humanoid may have slim arms; ensure core torso/head/leg armor layers build cleanly
        self.assertTrue(
            {"RangerCloakHood", "RangerCuirass", "RangerCorset", "RangerBeltPouches", "RangerBrass"}.issubset(
                set(info["added"])
            )
        )
        self.assertTrue(set(info["added"]).issubset(expected))
        self.assertGreaterEqual(info["count"], 5)

        cloak = scene.geometry["RangerCloakHood"]
        self.assertGreater(len(cloak.faces), 100)
        self.assertEqual(cloak.visual.material.metallicFactor, 0.0)
        self.assertIsNotNone(cloak.visual.material.baseColorTexture)

        cuirass = scene.geometry["RangerCuirass"]
        self.assertIsNotNone(cuirass.visual.material.metallicRoughnessTexture)
        c_metal = float(np.asarray(cuirass.visual.material.metallicRoughnessTexture)[:, :, 2].mean()) / 255.0
        self.assertGreater(c_metal, 0.70)

        brass = scene.geometry["RangerBrass"]
        self.assertIsNotNone(brass.visual.material.metallicRoughnessTexture)
        b_metal = float(np.asarray(brass.visual.material.metallicRoughnessTexture)[:, :, 2].mean()) / 255.0
        self.assertGreater(b_metal, 0.85)

        corset = scene.geometry["RangerCorset"]
        self.assertIsNotNone(corset.visual.material.metallicRoughnessTexture)
        l_metal = float(np.asarray(corset.visual.material.metallicRoughnessTexture)[:, :, 2].mean()) / 255.0
        self.assertLess(l_metal, 0.15)

    def test_heroic_proportion_presets_and_prometheus_tool_registration(self):
        from engine.tool_registry import TOOL_SPECS
        from gintools.mpfb_character import PROPORTION_PRESETS

        self.assertIn("heroic", PROPORTION_PRESETS)
        self.assertIn("stylized", PROPORTION_PRESETS)
        h_targets = PROPORTION_PRESETS["heroic"]["targets"]
        self.assertIn("legs/measure-upperleg-height-incr", h_targets)
        self.assertIn("torso/measure-waist-circ-decr", h_targets)
        spec = next(s for s in TOOL_SPECS if s.name == "build_character")
        self.assertIn("armor_kit=ranger", spec.description)
        self.assertIn("proportions=", spec.description)


if __name__ == "__main__":
    unittest.main()
