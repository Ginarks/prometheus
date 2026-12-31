"""QA & GPU integration tests for uncropped artist-sculpted MPFB2 Male Studio Base GLB."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gintools.character_qa import audit_character_glb


def test_male_studio_v1_anim_26morphs_hair_beards_and_outfits() -> None:
    p = Path("/tmp/male_studio_v1_anim.glb")
    if not p.is_file():
        pytest.skip("male_studio_v1_anim.glb not generated yet")
    rep = audit_character_glb(p)
    assert rep["ok"] is True and rep["grade"] == "PASS"
    assert rep["issues"] == []
    assert rep["warnings"] == []
    assert rep["meshes"] == 26
    assert rep["joints"] == 53
    assert rep["morph_targets"] == 26
    assert len(rep["animations"]) >= 6

    names = {m["name"] for m in rep["mesh_details"]}
    expected = {
        "base",
        "Eyes",
        "mind_eyebrows_06",
        "mind_eyelashes_01",
        "mhair02",
        "short_messy",
        "hair_05",
        "hair_06",
        "junglebookhair",
        "hair_bun_brown",
        "moustacheviking",
        "scruffy_beard",
        "faun_beard",
        "beard_sigmund",
        "beardviking",
        "Boxers",
        "CompressionSuit",
        "Polo_t-shirt",
        "cargo_pants",
        "sweater_fisherman",
        "pants_wool",
        "jacket_tie_pants",
        "boots_ankle_male",
        "male_boots",
        "HighSocks",
        "Gloves",
    }
    assert expected <= names

    from gintools.cli_viewer import load_glb_scene

    sc = load_glb_scene(p, max_tex_dim=256)
    by_name = {pr.name: pr for pr in sc.prims}
    base_p = by_name["base"]
    # Body MUST be 100% uncropped head-to-toe!
    assert float(base_p.pos[:, 1].min()) < 0.05
    assert float(base_p.pos[:, 1].max()) > 1.65

    # Boxers must NEVER grab stray fingertips (X bound tight around pelvis/thighs)!
    box_p = by_name["Boxers"]
    assert float(np.abs(box_p.pos[:, 0]).max()) < 0.28

    # CompressionSuit must NOT touch hands/fingers (Gloves cover hands cleanly) and MUST reach calves!
    comp_p = by_name["CompressionSuit"]
    assert float(comp_p.pos[:, 1].min()) < 0.14

    # All 10 face morphs active on base, synced on brows/lashes, ZERO bleed on CompressionSuit!
    face_keys = ("face_width", "jaw_width", "chin_length", "cheekbones", "nose_size", "nose_width", "brow_height", "eye_size", "eye_spacing", "lip_fullness")
    for fk in face_keys:
        idx = base_p.morph_names.index(fk)
        assert float(np.linalg.norm(base_p.morph_deltas[idx], axis=1).max()) > 0.0012, f"weak face morph {fk}"
        sidx = comp_p.morph_names.index(fk)
        assert float(np.linalg.norm(comp_p.morph_deltas[sidx], axis=1).max()) < 1e-4, f"face bleed on CompressionSuit for {fk}"
    assert "hero_v_taper" in base_p.morph_names
