"""Unit & integration tests for the BodySlide-style morph-synced wardrobe (`gintools/morph_wardrobe.py`)."""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from gintools.character_qa import audit_character_glb
from gintools.morph_wardrobe import EYE_COLORS, SKIN_TONES, generate_iris_texture


def test_skin_tones_and_iris_texture_gen(tmp_path: Path) -> None:
    for name, rgb in SKIN_TONES.items():
        assert len(rgb) == 3, name
        assert all(0.0 < c < 1.0 for c in rgb), f"{name} out of linear range: {rgb}"
    for eye_col in ("emerald", "sapphire", "amber"):
        assert eye_col in EYE_COLORS
        out = generate_iris_texture(tmp_path / f"iris_{eye_col}.png", eye_color=eye_col, size=256)
        assert out.is_file()
        img = Image.open(out)
        assert img.size == (256, 256)
        assert img.mode == "RGB"
        # Center pixel must be dark pupil
        r, g, b = img.getpixel((128, 128))[:3]
        assert max(r, g, b) < 35, f"{eye_col} center pixel not dark pupil: {(r, g, b)}"


def test_dressed_morph_synced_ranger_glb_qa() -> None:
    p = Path("/tmp/female_penta_ranger_anim.glb")
    if not p.is_file():
        pytest.skip("female_penta_ranger_anim.glb not generated yet")
    rep = audit_character_glb(p)
    assert rep["ok"] is True
    assert rep["grade"] == "PASS"
    assert rep["issues"] == []
    assert rep["warnings"] == []
    assert rep["joints"] == 60
    assert rep["max_influences"] <= 4
    assert rep["unweighted_verts"] == 0
    assert rep["weight_drift_verts"] == 0
    assert rep["textures"] >= 15
    assert rep["morph_targets"] == 5
    assert len(rep["animations"]) >= 6
    # Verify EVERY SINGLE mesh (body, eyes, armor, corset, belt, pants, boots, cape, hood, hair!) carries all 5 morphs!
    expected = ["slim", "curvy", "heavy", "athletic", "stylized"]
    for mr in rep["mesh_details"]:
        assert mr["morph_targets"] == 5, f"{mr['name']} missing morph targets ({mr['morph_targets']})"
        assert mr["morph_names"] == expected, f"{mr['name']} mismatched morph names: {mr['morph_names']}"
