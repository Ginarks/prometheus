"""Tests for the unified 1-command Studio Character pipeline (`gintools/studio_character.py`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gintools.character_qa import audit_character_glb
from gintools.studio_character import GARMENT_REGION_BONES, build_studio_character, fit_and_rig_glb_to_body, list_attachable_assets, list_studio_catalog


def test_list_attachable_assets_finds_local_cc0_packs() -> None:
    assets = list_attachable_assets()
    assert "equipment01" in assets and len(assets["equipment01"]) >= 6
    assert "hats02" in assets and len(assets["hats02"]) >= 4


def test_studio_catalog_has_both_genders() -> None:
    cat = list_studio_catalog()
    assert set(cat["genders"]) == {"female", "male"}
    assert cat["female"]["meshes"] == 22
    assert cat["male"]["meshes"] == 26
    assert "BeardViking" in cat["male"]["beard_presets"]
    assert "heroic" in cat["face_presets"] and "rugged" in cat["face_presets"]
    assert len(cat["default_clips"]) >= 6


def test_build_studio_character_validation() -> None:
    with pytest.raises(ValueError, match="Unsupported gender"):
        build_studio_character("/tmp/never.glb", gender="alien")
    with pytest.raises(ValueError, match="not both"):
        build_studio_character("/tmp/never.glb", gender="male", custom_ref="a.glb", image_path="b.png")
    assert {"full", "torso", "jacket", "pants", "dress", "arms", "cape"} <= set(GARMENT_REGION_BONES)
    assert "calf_l" not in GARMENT_REGION_BONES["jacket"] and "spine_02" in GARMENT_REGION_BONES["jacket"]
    with pytest.raises(ValueError, match="Unsupported region"):
        fit_and_rig_glb_to_body("/tmp/male_studio_custom_anim.glb", "/tmp/never_out.glb", mode="garment", region="wings")


def test_male_custom_ref_animated_artifact() -> None:
    p = Path("/tmp/male_studio_custom_anim.glb")
    if not p.is_file():
        pytest.skip("male_studio_custom_anim.glb not generated yet")
    mf = p.with_suffix(".studio.json")
    assert mf.is_file()
    data = json.loads(mf.read_text(encoding="utf-8"))
    assert data["ok"] is True and data["gender"] == "male"
    assert data["audit"]["grade"] == "PASS"
    assert data["audit"]["issues"] == [] and data["audit"]["warnings"] == []

    rep = audit_character_glb(p)
    assert rep["ok"] is True and rep["grade"] == "PASS"
    assert rep["meshes"] == 26 and rep["joints"] == 53 and rep["morph_targets"] == 27
    assert len(rep["animations"]) >= 6

    from gintools.cli_viewer import load_glb_scene

    sc = load_glb_scene(p, max_tex_dim=256)
    by_n = {pr.name: pr for pr in sc.prims}
    for nm in ("base", "CompressionSuit", "Polo_t-shirt", "jacket_tie_pants"):
        pr = by_n[nm]
        assert "custom_fit" in pr.morph_names
        idx = pr.morph_names.index("custom_fit")
        assert float(np.linalg.norm(pr.morph_deltas[idx], axis=1).max()) > 0.015
