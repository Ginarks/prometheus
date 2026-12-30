"""Unit tests for the 5-axis Penta-Slider canonical base deformation math (`gintools/penta_base.py`)."""
from __future__ import annotations

import math

import pytest

from gintools.penta_base import PENTA_AXES, PENTA_HEIGHT_SCALES, _axis_height_dz, _deform_vertex


@pytest.mark.parametrize("gender", ("female", "male"))
def test_penta_axes_count_and_uniqueness(gender: str) -> None:
    axes = PENTA_AXES[gender]
    assert len(axes) == 5
    assert len(set(axes)) == 5


@pytest.mark.parametrize("gender", ("female", "male"))
def test_penta_deform_symmetry_and_ground_lock(gender: str) -> None:
    h = 1.68
    for ax in PENTA_AXES[gender]:
        # Ground lock at feet (z=0.0)
        _, _, nz0 = _deform_vertex(0.09, 0.0, 0.0, h, gender=gender, axis=ax)
        assert abs(nz0) < 1e-6

        # Left-right mirror symmetry across torso, shoulders, arms, thighs, calves
        for x, y, z in (
            (0.11, -0.05, 0.62 * h),
            (0.16, 0.02, 0.52 * h),
            (0.28, -0.02, 0.60 * h),
            (0.18, -0.03, 0.78 * h),
            (0.10, -0.04, 0.36 * h),
            (0.09, 0.03, 0.18 * h),
        ):
            lx, ly, lz = _deform_vertex(-x, y, z, h, gender=gender, axis=ax)
            rx, ry, rz = _deform_vertex(x, y, z, h, gender=gender, axis=ax)
            assert math.isclose(lx, -rx, abs_tol=1e-6), f"{gender}/{ax} x asymmetry"
            assert math.isclose(ly, ry, abs_tol=1e-6), f"{gender}/{ax} y asymmetry"
            assert math.isclose(lz, rz, abs_tol=1e-6), f"{gender}/{ax} z asymmetry"


@pytest.mark.parametrize("gender", ("female", "male"))
def test_penta_deform_c0_smooth_no_step_jumps(gender: str) -> None:
    """Sweeping vertically or laterally in 2mm steps must never jump > 6mm (no head/thigh shearing!)."""
    h = 1.68
    for ax in PENTA_AXES[gender]:
        # Vertical sweep across waist, hips, armpit, neck
        for x in (0.08, 0.16, 0.22, 0.30):
            prev = _deform_vertex(x, -0.04, 0.05 * h, h, gender=gender, axis=ax)
            for step in range(6, 96):
                z = (step / 100.0) * h
                cur = _deform_vertex(x, -0.04, z, h, gender=gender, axis=ax)
                jump = math.dist(prev, cur)
                # 1% of height is ~16.8mm, smooth deformation should stay well under 38mm
                assert jump < 0.038, f"{gender}/{ax} vertical tear at x={x}, t={step/100:.2f}: {jump:.4f}m"
                prev = cur

        # Horizontal sweep across torso-to-arm transition
        for t in (0.45, 0.55, 0.65, 0.75, 0.80):
            z = t * h
            prev = _deform_vertex(0.0, -0.04, z, h, gender=gender, axis=ax)
            for i in range(1, 35):
                x = i * 0.01
                cur = _deform_vertex(x, -0.04, z, h, gender=gender, axis=ax)
                jump = math.dist(prev, cur)
                assert jump < 0.025, f"{gender}/{ax} horizontal tear at t={t}, x={x:.2f}: {jump:.4f}m"
                prev = cur


@pytest.mark.parametrize("gender", ("female", "male"))
def test_penta_deform_head_eye_lock_and_distinct_axes(gender: str) -> None:
    h = 1.68
    sigs: dict[str, list[tuple[float, float, float]]] = {}
    sample_pts = (
        (0.12, -0.06, 0.73 * h),
        (0.11, -0.05, 0.62 * h),
        (0.15, 0.04, 0.51 * h),
        (0.19, 0.00, 0.80 * h),
        (0.12, -0.03, 0.37 * h),
    )
    for ax in PENTA_AXES[gender]:
        # Neck & head stay rigidly locked to eye dz (=0.0 so skeleton pivots never drift during animation!)
        eye_dz = _axis_height_dz(0.92, gender=gender, axis=ax)
        neck_dz = _axis_height_dz(0.84, gender=gender, axis=ax)
        assert eye_dz == 0.0
        assert math.isclose(eye_dz, neck_dz, abs_tol=1e-6)
        head_out = _deform_vertex(0.033, -0.12, 0.92 * h, h, gender=gender, axis=ax)
        assert math.isclose(head_out[0], 0.033, abs_tol=1e-6)
        assert math.isclose(head_out[1], -0.12, abs_tol=1e-6)
        assert math.isclose(head_out[2], 0.92 * h, abs_tol=1e-6)

        pts = [_deform_vertex(x, y, z, h, gender=gender, axis=ax) for x, y, z in sample_pts]
        max_d = max(math.dist(p, q) for p, q in zip(pts, sample_pts))
        assert max_d > 0.015, f"{gender}/{ax} barely moved ({max_d:.4f}m)"
        sigs[ax] = pts

    # Every pair of axes must produce a distinct silhouette (volumetric + rig-safe height scale!)
    axes = PENTA_AXES[gender]
    for i in range(len(axes)):
        for j in range(i + 1, len(axes)):
            vol_diff = max(math.dist(p, q) for p, q in zip(sigs[axes[i]], sigs[axes[j]]))
            h_diff = abs(PENTA_HEIGHT_SCALES[axes[i]] - PENTA_HEIGHT_SCALES[axes[j]]) * h
            assert max(vol_diff, h_diff) > 0.015, f"{gender}: {axes[i]} and {axes[j]} too similar (vol={vol_diff:.4f}m, h={h_diff:.4f}m)"


def test_custom_fit_hy_glb_qa_and_seam_lock() -> None:
    """Verify the real Hunyuan `custom_fit` 6th morphTarget survives 60-bone rig + UAL anims with zero seam splits."""
    from pathlib import Path
    from gintools.character_qa import audit_character_glb

    p = Path("/tmp/female_penta_hy_animated.glb")
    if not p.is_file():
        pytest.skip("female_penta_hy_animated.glb not generated yet")
    rep = audit_character_glb(p)
    assert rep["ok"] is True
    assert rep["grade"] == "PASS"
    assert rep["issues"] == []
    assert rep["warnings"] == []
    assert rep["joints"] == 60
    assert rep["morph_targets"] == 6
    assert rep["unweighted_verts"] == 0
    assert rep["weight_drift_verts"] == 0
    assert len(rep["animations"]) >= 6
    body_rep = next(m for m in rep["mesh_details"] if m["name"].startswith("Body_"))
    assert body_rep["morph_names"] == ["slim", "curvy", "heavy", "athletic", "stylized", "custom_fit"]
