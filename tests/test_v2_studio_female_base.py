"""QA & GPU integration tests for uncropped artist-sculpted MPFB2 studio base GLBs (v1 & v3)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gintools.character_qa import audit_character_glb


def test_female_studio_v1_uncropped_and_real_mpfb2_morphs() -> None:
    p = Path("/tmp/female_studio_v1_anim.glb")
    if not p.is_file():
        pytest.skip("female_studio_v1_anim.glb not generated yet")
    rep = audit_character_glb(p)
    assert rep["ok"] is True and rep["grade"] == "PASS"
    assert rep["issues"] == []
    assert rep["meshes"] >= 5
    assert rep["joints"] == 53
    assert rep["morph_targets"] == 15
    assert len(rep["animations"]) >= 6
    names = {m["name"] for m in rep["mesh_details"]}
    assert "base" in names and "o4saken_long01" in names and "dress_bodice_ruffle_skirt" in names

    from gintools.cli_viewer import load_glb_scene
    from gintools.gpu_renderer import try_create_gpu_renderer

    sc = load_glb_scene(p, max_tex_dim=512)
    base_p = next(pr for pr in sc.prims if pr.name == "base")
    # Body MUST be 100% uncropped head-to-toe (feet near floor y <= 0.05, head y >= 1.50)!
    assert float(base_p.pos[:, 1].min()) < 0.05
    assert float(base_p.pos[:, 1].max()) > 1.50

    gpu = try_create_gpu_renderer(sc, width=320, height=240)
    if gpu is None:
        pytest.skip("Headless EGL GPU not available")
    try:
        a = gpu.render(yaw_deg=35, clip_idx=0, t_sec=0.2, mode="textured")
        b = gpu.render(yaw_deg=35, clip_idx=0, t_sec=0.2, morph_weights={"chest_flat": 1.0}, mode="textured")
        c = gpu.render(yaw_deg=35, clip_idx=0, t_sec=0.2, morph_weights={"chest_full": 1.0}, mode="textured")
        assert np.abs(b.astype(np.float32) - a.astype(np.float32)).mean() > 0.02
        assert np.abs(c.astype(np.float32) - b.astype(np.float32)).mean() > 0.15
    finally:
        gpu.close()


def test_female_studio_v3_26morphs_boots_and_face_sync() -> None:
    p = Path("/tmp/female_studio_v3_anim.glb")
    if not p.is_file():
        pytest.skip("female_studio_v3_anim.glb not generated yet")
    rep = audit_character_glb(p)
    assert rep["ok"] is True and rep["grade"] == "PASS"
    assert rep["issues"] == []
    assert rep["warnings"] == []
    assert rep["meshes"] == 22
    assert rep["joints"] == 53
    assert rep["morph_targets"] == 26
    assert len(rep["animations"]) >= 6
    names = {m["name"] for m in rep["mesh_details"]}
    assert {"base", "Eyes", "boots_ankle", "heroine_boots_1", "heroine_suit_1", "HighSocks", "Gloves", "frenchbra", "string3", "suspender_belt", "stockings_fishnet_medium", "o4saken_long01", "mind_eyebrows_03", "mind_eyelashes_02"} <= names

    from gintools.cli_viewer import load_glb_scene

    sc = load_glb_scene(p, max_tex_dim=256)
    by_name = {pr.name: pr for pr in sc.prims}
    base_p = by_name["base"]
    foot_pos = base_p.pos[base_p.pos[:, 1] < 0.14]
    # Both AnkleBoots and HeroBoots must wrap BOTH toes (+Z) and heel (-Z) with positive margin!
    for bname in ("boots_ankle", "heroine_boots_1"):
        bp = by_name[bname].pos
        low_b = bp[bp[:, 1] < 0.14]
        assert float(low_b[:, 2].max() - foot_pos[:, 2].max()) > 0.005, f"{bname} toe margin too tight"
        assert float(foot_pos[:, 2].min() - low_b[:, 2].min()) > 0.005, f"{bname} heel margin too tight"

    # Bodysuit must be single-walled (inner lining stripped so tears cut straight to bare skin!)
    from scipy.spatial import cKDTree
    suit_p = by_name["heroine_suit_1"]
    _, sj = cKDTree(base_p.pos).query(suit_p.pos)
    assert float(np.sum(suit_p.nrm * base_p.nrm[sj], axis=1).mean()) > 0.75

    # All 10 face morphs active on base, synced on brows/lashes, ZERO bleed on Bodysuit!
    face_keys = ("face_width", "jaw_width", "chin_length", "cheekbones", "nose_size", "nose_width", "brow_height", "eye_size", "eye_spacing", "lip_fullness")
    for fk in face_keys:
        idx = base_p.morph_names.index(fk)
        assert float(np.linalg.norm(base_p.morph_deltas[idx], axis=1).max()) > 0.0012, f"weak face morph {fk}"
        suit_p = by_name["heroine_suit_1"]
        sidx = suit_p.morph_names.index(fk)
        assert float(np.linalg.norm(suit_p.morph_deltas[sidx], axis=1).max()) < 1e-4, f"face bleed on suit for {fk}"
    assert float(np.linalg.norm(by_name["mind_eyebrows_03"].morph_deltas[by_name["mind_eyebrows_03"].morph_names.index("brow_height")], axis=1).max()) > 0.005
    assert float(np.linalg.norm(by_name["mind_eyelashes_02"].morph_deltas[by_name["mind_eyelashes_02"].morph_names.index("eye_size")], axis=1).max()) > 0.001


def test_female_studio_v3_custom_ref_27morphs() -> None:
    p = Path("/tmp/female_studio_v3_custom.glb")
    if not p.is_file():
        pytest.skip("female_studio_v3_custom.glb not generated yet")
    rep = audit_character_glb(p)
    assert rep["ok"] is True and rep["grade"] == "PASS"
    assert rep["issues"] == []
    assert rep["warnings"] == []
    assert rep["meshes"] == 22
    assert rep["joints"] == 53
    assert rep["morph_targets"] == 27

    from gintools.cli_viewer import load_glb_scene

    sc = load_glb_scene(p, max_tex_dim=256)
    by_name = {pr.name: pr for pr in sc.prims}
    for nm in ("base", "heroine_suit_1", "dress_bodice_ruffle_skirt", "mini_skirt_01", "turtleneck_halter"):
        pr = by_name[nm]
        assert "custom_fit" in pr.morph_names
        idx = pr.morph_names.index("custom_fit")
        assert float(np.linalg.norm(pr.morph_deltas[idx], axis=1).max()) > 0.02, f"weak custom_fit on {nm}"
    # Hands & feet stay pivot/grip-safe!
    for safe_nm in ("Gloves", "boots_ankle"):
        pr = by_name[safe_nm]
        idx = pr.morph_names.index("custom_fit")
        assert float(np.linalg.norm(pr.morph_deltas[idx], axis=1).max()) < 1e-4, f"{safe_nm} should stay locked"
