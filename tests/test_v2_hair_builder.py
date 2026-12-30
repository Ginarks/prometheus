"""Tests for Phase 3 modular hair build system & 7 live bipolar hair morph sliders."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from gintools.hair_builder import (
    HAIR_KITBASH_PRESETS,
    HAIR_SLIDERS,
    build_hair_kitbash,
    extract_guide_splines_from_recipe,
    load_hair_recipe,
    save_hair_recipe,
)


def test_hair_recipe_roundtrip_and_7_morphs(tmp_path: Path) -> None:
    rec = HAIR_KITBASH_PRESETS["high_ponytail"]
    rp = save_hair_recipe(tmp_path / "ponytail.hair.json", rec)
    loaded = load_hair_recipe(rp)
    assert loaded["name"] == "high_ponytail"
    assert len(loaded["groups"]) == len(rec["groups"])

    from gintools.cli_viewer import load_glb_scene

    mp = Path("/tmp/male_regions_animated.glb")
    if not mp.is_file():
        return
    sc = load_glb_scene(mp, max_tex_dim=64)
    body = max(sc.prims, key=lambda p: len(p.pos))
    built = build_hair_kitbash(body.pos, body.indices, "wolf_rugged")
    assert len(built["verts"]) > 200 and len(built["faces"]) > 200
    assert built["facial_hair"] is not None and len(built["facial_hair"]["verts"]) > 100
    assert set(built["morphs"].keys()) == set(HAIR_SLIDERS)
    for k, d in built["morphs"].items():
        assert d.shape == (len(built["verts"]), 3), k
        assert float(np.linalg.norm(d, axis=1).max()) > 0.005, f"{k} zero delta"

    # Guide spline extraction + brushed round-trip rebuild (Phase 4 contract!)
    guides = extract_guide_splines_from_recipe(body.pos, body.indices, "french_bob", n_guides=24, pts_per_guide=6)
    assert len(guides) >= 8 and len(guides[0]) == 6
    rebuilt = build_hair_kitbash(body.pos, body.indices, "french_bob", guides_override=guides)
    assert rebuilt["stats"]["style"] == "brushed_guides"
    assert len(rebuilt["verts"]) > 50 and len(rebuilt["faces"]) > 50
