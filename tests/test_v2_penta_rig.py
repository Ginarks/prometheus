"""Unit & integration tests for the 60-bone Penta-Slider CC0 auto-rigger (`gintools/penta_rig.py`)."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from gintools.anim_retarget import TARGET_TO_SOURCE_ALIASES
from gintools.character_qa import audit_character_glb
from gintools.penta_rig import _joint_layout


@pytest.mark.parametrize("gender,h", (("female", 1.6394), ("male", 1.6900)))
def test_joint_layout_matches_53_bones_and_mirrors(gender: str, h: float) -> None:
    layout = _joint_layout(gender, h)
    # Exact 53 bones = Root + 52 humanoid bones matching TARGET_TO_SOURCE_ALIASES!
    assert len(layout) == 53
    assert "Root" in layout
    for bn in TARGET_TO_SOURCE_ALIASES:
        assert bn in layout, f"{gender} missing bone {bn}"

    # Every bone has positive length & fits inside [0, h]
    for bn, (hd, tl) in layout.items():
        blen = math.dist(hd, tl)
        assert blen > 0.005, f"{gender}/{bn} collapsed ({blen:.5f}m)"
        assert -0.02 <= hd[2] <= h + 0.02
        assert -0.02 <= tl[2] <= h + 0.02

    # Exact left/right mirror symmetry
    for bn, (lhd, ltl) in layout.items():
        if bn.endswith("_l"):
            rbn = bn[:-2] + "_r"
            assert rbn in layout
            rhd, rtl = layout[rbn]
            assert math.isclose(lhd[0], -rhd[0], abs_tol=1e-6)
            assert math.isclose(lhd[1], rhd[1], abs_tol=1e-6)
            assert math.isclose(lhd[2], rhd[2], abs_tol=1e-6)
            assert math.isclose(ltl[0], -rtl[0], abs_tol=1e-6)
            assert math.isclose(ltl[1], rtl[1], abs_tol=1e-6)
            assert math.isclose(ltl[2], rtl[2], abs_tol=1e-6)


@pytest.mark.parametrize(
    "glb_path,expected_axes",
    (
        ("/tmp/female_penta_animated.glb", ["slim", "curvy", "heavy", "athletic", "stylized"]),
        ("/tmp/male_penta_animated.glb", ["slim", "muscular", "heavy", "athletic", "heroic"]),
    ),
)
def test_animated_morphed_penta_glb_qa(glb_path: str, expected_axes: list[str]) -> None:
    p = Path(glb_path)
    if not p.is_file():
        pytest.skip(f"{glb_path} not generated yet")
    rep = audit_character_glb(p)
    assert rep["ok"] is True
    assert rep["grade"] == "PASS"
    assert rep["issues"] == []
    assert rep["warnings"] == []
    assert rep["joints"] == 60
    assert rep["max_influences"] <= 4
    assert rep["unweighted_verts"] == 0
    assert rep["weight_drift_verts"] == 0
    assert rep["morph_targets"] == 5
    assert len(rep["animations"]) >= 6
    for eye_name, ratio in rep["head_locked_ratio"].items():
        assert ratio >= 0.99, f"{eye_name} not rigidly head-locked ({ratio})"
    body_rep = next(m for m in rep["mesh_details"] if m["name"].startswith("Body_"))
    assert body_rep["morph_names"] == expected_axes
