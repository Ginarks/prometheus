"""Unit tests for parametric body triangle & per-part morph slider engine (`gintools/body_sliders.py`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gintools.body_sliders import (
    load_dna,
    normalize_triangle,
    parse_kv_floats,
    resolve_body_morph,
    save_dna,
)


class TestBodySliders(unittest.TestCase):
    def test_triangle_normalization(self):
        tri = normalize_triangle({"slim": 2, "muscular": 6, "heavy": 2})
        self.assertAlmostEqual(sum(tri.values()), 1.0, places=3)
        self.assertAlmostEqual(tri["muscular"], 0.6, places=3)

    def test_female_and_male_triangle_resolution(self):
        pf, tf, df = resolve_body_morph(
            base_preset="curvy",
            gender="female",
            triangle={"slim": 0.1, "muscular": 0.3, "heavy": 0.6},
            sliders={"waist": -0.7, "hips": 0.8, "bust": 0.6},
        )
        self.assertIn("cupsize", pf)
        self.assertIn("torso/measure-waist-circ-decr", tf)
        self.assertIn("torso/measure-hips-circ-incr", tf)
        self.assertEqual(df["gender"], "female")

        pm, tm, dm = resolve_body_morph(
            base_preset="muscular",
            gender="male",
            triangle={"slim": 0.0, "muscular": 0.8, "heavy": 0.2},
            sliders={"shoulders": 0.75, "chest": 0.7, "arms": 0.8},
        )
        self.assertNotIn("cupsize", pm)
        self.assertIn("torso/torso-muscle-pectoral-incr", tm)
        self.assertIn("arms/l-upperarm-muscle-incr", tm)
        self.assertEqual(dm["gender"], "male")

    def test_dna_roundtrip_and_kv_parser(self):
        parsed = parse_kv_floats("waist:-0.6;hips:0.7,shoulders=0.4")
        self.assertAlmostEqual(parsed["waist"], -0.6)
        self.assertAlmostEqual(parsed["shoulders"], 0.4)
        _, _, dna = resolve_body_morph(base_preset="heavy", gender="female", sliders=parsed)
        with tempfile.TemporaryDirectory() as td:
            p = save_dna(Path(td) / "hero.dna.json", dna)
            loaded = load_dna(p)
            self.assertEqual(loaded["base_preset"], "heavy")
            self.assertAlmostEqual(loaded["sliders"]["waist"], -0.6)


if __name__ == "__main__":
    unittest.main()
