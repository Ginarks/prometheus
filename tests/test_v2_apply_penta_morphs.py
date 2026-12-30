"""Integration tests for base-agnostic 5-axis morph injection (`gintools/apply_penta_morphs.py`)."""
from __future__ import annotations

from pathlib import Path

import pytest

from gintools.character_qa import audit_character_glb


def test_assassin_v25_morph_glb_qa() -> None:
    p = Path("/tmp/assassin_v25_morph.glb")
    if not p.is_file():
        pytest.skip("assassin_v25_morph.glb not generated yet")
    rep = audit_character_glb(p)
    assert rep["ok"] is True
    assert rep["grade"] == "PASS"
    assert rep["issues"] == []
    assert rep["warnings"] == []
    assert rep["meshes"] == 22
    assert rep["textures"] >= 20
    assert rep["joints"] == 60
    assert rep["max_influences"] <= 4
    assert rep["unweighted_verts"] == 0
    assert rep["weight_drift_verts"] == 0
    assert rep["morph_targets"] == 5
    assert len(rep["animations"]) >= 8
    for eye_name, ratio in rep["head_locked_ratio"].items():
        assert ratio >= 0.99, f"{eye_name} not rigidly head-locked ({ratio})"
    expected = ["slim", "curvy", "heavy", "athletic", "stylized"]
    for mr in rep["mesh_details"]:
        assert mr["morph_targets"] == 5, f"{mr['name']} missing morph targets"
        assert mr["morph_names"] == expected, f"{mr['name']} mismatched morph names"
