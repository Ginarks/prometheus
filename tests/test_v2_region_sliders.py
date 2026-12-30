"""Unit & GPU integration tests for bipolar per-region sliders (`gintools/region_sliders.py`)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from gintools.character_qa import audit_character_glb
from gintools.region_sliders import (
    REGION_PRESETS,
    REGION_SLIDERS,
    apply_region_dict,
    height_slider_to_scale,
    region_delta,
)


def test_region_sliders_symmetry_and_pivot_lock() -> None:
    h = 1.68
    assert len(REGION_SLIDERS) == 10
    for region in REGION_SLIDERS:
        # Feet grounded + head rigidly locked + strictly dz == 0.0
        assert region_delta(0.10, 0.0, 0.0, h, region=region) == (0.0, 0.0, 0.0)
        hx, hy, hz = region_delta(0.03, -0.10, 0.92 * h, h, region=region)
        assert (hx, hy, hz) == (0.0, 0.0, 0.0)

        for x, y, z in (
            (0.12, -0.05, 0.73 * h),
            (0.11, -0.04, 0.62 * h),
            (0.15, 0.03, 0.51 * h),
            (0.18, -0.02, 0.79 * h),
            (0.11, -0.03, 0.37 * h),
            (0.10, 0.03, 0.19 * h),
            (0.28, -0.02, 0.64 * h),
        ):
            lx, ly, lz = region_delta(-x, y, z, h, region=region, gender="female")
            rx, ry, rz = region_delta(x, y, z, h, region=region, gender="female")
            assert math.isclose(lx, -rx, abs_tol=1e-6), region
            assert math.isclose(ly, ry, abs_tol=1e-6), region
            assert lz == 0.0 and rz == 0.0, region


def test_skeleton_aware_wrist_guard_and_zero_belt_bleed() -> None:
    """Verify MPFB2 wide A-pose anchors keep gloves/fingers unwarped & belt free of arm bleed."""
    h = 1.945
    anchors = {
        "upperarm_l": (0.177, -0.022, 1.521),
        "lowerarm_l": (0.363, -0.030, 1.317),
        "hand_l": (0.488, -0.190, 1.180),
        "thigh_l": (0.103, -0.016, 1.031),
        "calf_l": (0.156, -0.050, 0.547),
        "foot_l": (0.188, -0.021, 0.075),
    }
    for region in ("arms", "muscle", "build", "hips", "shoulders"):
        # Fingertip & palm beyond hand_l stay strictly rigid (zero glove clawing!)
        for side in (-1.0, 1.0):
            dx, dy, dz = region_delta(side * 0.526, -0.235, 1.154, h, region=region, skeleton_anchors=anchors)
            assert math.sqrt(dx * dx + dy * dy + dz * dz) < 1e-4, f"{region} moved fingertip: {(dx, dy, dz)}"
            hx, hy, hz = region_delta(side * 0.488, -0.190, 1.180, h, region=region, skeleton_anchors=anchors)
            assert math.sqrt(hx * hx + hy * hy + hz * hz) < 1e-4, f"{region} moved wrist: {(hx, hy, hz)}"
        # Mid-upper-arm expands noticeably for `arms`
        if region == "arms":
            ux, uy, uz = region_delta(0.310, -0.070, 1.420, h, region="arms", skeleton_anchors=anchors)
            assert math.sqrt(ux * ux + uy * uy + uz * uz) > 0.008, "upperarm should expand under arms slider"
            # Left/right symmetry preserved
            lx, ly, lz = region_delta(-0.310, -0.070, 1.420, h, region="arms", skeleton_anchors=anchors)
            assert math.isclose(lx, -ux, abs_tol=1e-6)
            assert math.isclose(ly, uy, abs_tol=1e-6)
            assert math.isclose(lz, uz, abs_tol=1e-6)
            # Zero bleed onto RangerBelt corner!
            bx, by, bz = region_delta(0.179, -0.032, 1.170, h, region="arms", skeleton_anchors=anchors)
            assert math.sqrt(bx * bx + by * by + bz * bz) < 1e-4, f"arms bled onto belt: {(bx, by, bz)}"


def test_presets_and_height_scale() -> None:
    valid_keys = set(REGION_SLIDERS) | {"height"}
    for pname, rec in REGION_PRESETS.items():
        for k, v in rec.items():
            assert k in valid_keys, f"{pname}: invalid key {k}"
            assert -1.0 <= v <= 1.0, f"{pname}.{k}={v} out of [-1, 1]"
    assert math.isclose(height_slider_to_scale(-1.0), 0.90)
    assert math.isclose(height_slider_to_scale(0.0), 1.00)
    assert math.isclose(height_slider_to_scale(1.0), 1.10)
    merged = apply_region_dict({"waist": -1.5, "hips": 0.9}, preset="pear")
    assert merged["waist"] == -1.0
    assert merged["hips"] == 0.9


def test_assassin_v26_regions_glb_and_gpu_shader() -> None:
    p = Path("/tmp/assassin_v26_regions.glb")
    if not p.is_file():
        pytest.skip("assassin_v26_regions.glb not generated yet")
    rep = audit_character_glb(p)
    assert rep["ok"] is True
    assert rep["grade"] == "PASS"
    assert rep["issues"] == []
    assert rep["warnings"] == []
    assert rep["meshes"] == 22
    assert rep["joints"] == 60
    assert rep["morph_targets"] == 10
    assert len(rep["animations"]) >= 8
    for mr in rep["mesh_details"]:
        assert mr["morph_targets"] == 10, f"{mr['name']} missing region morphs"
        assert mr["morph_names"] == list(REGION_SLIDERS)

    from gintools.cli_viewer import load_glb_scene
    from gintools.gpu_renderer import try_create_gpu_renderer

    sc = load_glb_scene(p, max_tex_dim=512)
    gpu = try_create_gpu_renderer(sc, width=320, height=240)
    if gpu is None:
        pytest.skip("Headless EGL GPU not available")
    try:
        a = gpu.render(yaw_deg=18, clip_idx=0, t_sec=0.2, mode="textured")
        b = gpu.render(yaw_deg=18, clip_idx=0, t_sec=0.2, morph_weights={"build": -0.9, "waist": -0.8}, mode="textured")
        c = gpu.render(yaw_deg=18, clip_idx=0, t_sec=0.2, morph_weights={"build": 1.0, "hips": 1.0, "thighs": 0.8}, mode="textured")
        assert np.abs(b.astype(np.float32) - a.astype(np.float32)).mean() > 0.3
        assert np.abs(c.astype(np.float32) - b.astype(np.float32)).mean() > 0.8
    finally:
        gpu.close()


def test_male_regions_and_female_11morph_glbs() -> None:
    """Verify male 10-region GLB and female 11-morph (10 regions + Hunyuan custom_fit) GLB on GPU."""
    from gintools.cli_viewer import load_glb_scene
    from gintools.gpu_renderer import try_create_gpu_renderer

    mp = Path("/tmp/male_regions_animated.glb")
    if mp.is_file():
        mrep = audit_character_glb(mp)
        assert mrep["ok"] is True and mrep["grade"] == "PASS"
        assert mrep["issues"] == [] and mrep["joints"] == 60
        assert mrep["morph_targets"] == 10 and len(mrep["animations"]) >= 6
        for mr in mrep["mesh_details"]:
            assert mr["morph_names"] == list(REGION_SLIDERS)

    fp = Path("/tmp/assassin_v27_11morph.glb")
    if fp.is_file():
        frep = audit_character_glb(fp)
        assert frep["ok"] is True and frep["grade"] == "PASS"
        assert frep["issues"] == [] and frep["warnings"] == []
        assert frep["meshes"] == 22 and frep["joints"] == 60
        assert frep["morph_targets"] == 11 and len(frep["animations"]) >= 8
        expected = list(REGION_SLIDERS) + ["custom_fit"]
        for mr in frep["mesh_details"]:
            assert mr["morph_names"] == expected, mr["name"]
        sc = load_glb_scene(fp, max_tex_dim=512)
        gpu = try_create_gpu_renderer(sc, width=320, height=240)
        if gpu is not None:
            try:
                base = gpu.render(yaw_deg=18, clip_idx=7, t_sec=0.25, mode="textured")
                cf = gpu.render(yaw_deg=18, clip_idx=7, t_sec=0.25, morph_weights={"custom_fit": 1.0}, mode="textured")
                assert np.abs(cf.astype(np.float32) - base.astype(np.float32)).mean() > 0.05
            finally:
                gpu.close()


def test_split_chest_flat_to_g_and_bounce() -> None:
    from gintools.region_sliders import chest_split_delta, expand_chest_morph_weights

    h = 1.86
    anc = {"apex_x": 0.122, "apex_y": -0.210, "apex_z": 1.374, "rib_y": -0.155, "proj": 0.055}
    # Sternum stays pinned (cleavage preserved!)
    assert chest_split_delta(0.0, -0.156, 1.374, h, kind="chest_full", chest_anchors=anc) == (0.0, 0.0, 0.0)
    assert chest_split_delta(0.0, -0.156, 1.374, h, kind="chest_flat", chest_anchors=anc) == (0.0, 0.0, 0.0)
    # Left apex flattens back (+Y) under chest_flat & expands forward (-Y) under chest_full
    df = chest_split_delta(0.122, -0.210, 1.374, h, kind="chest_flat", chest_anchors=anc)
    dg = chest_split_delta(0.122, -0.210, 1.374, h, kind="chest_full", chest_anchors=anc)
    db = chest_split_delta(0.122, -0.210, 1.374, h, kind="chest_bounce", chest_anchors=anc)
    assert df[1] > 0.035, f"expected strong flat pullback, got {df}"
    assert dg[1] < -0.030, f"expected rounded G-cup projection, got {dg}"
    assert db[2] < -0.012, f"expected downward bounce delta, got {db}"
    # Seamless single chest slider expansion
    w_neg = expand_chest_morph_weights({"chest": -0.8})
    w_pos = expand_chest_morph_weights({"chest": 0.9})
    assert math.isclose(w_neg["chest_flat"], 0.8) and w_neg["chest_full"] == 0.0
    assert math.isclose(w_pos["chest_full"], 0.9) and w_pos["chest_flat"] == 0.0
