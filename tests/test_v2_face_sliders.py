"""Unit & GPU integration tests for bipolar per-region face sliders (`gintools/face_sliders.py`)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from gintools.character_qa import audit_character_glb
from gintools.face_sliders import (
    FACE_PRESETS,
    FACE_SLIDERS,
    apply_face_dict,
    default_face_anchors,
    face_delta,
)


def test_face_sliders_symmetry_and_eye_sync() -> None:
    assert len(FACE_SLIDERS) == 10
    anc = default_face_anchors(1.888)
    for sl in FACE_SLIDERS:
        # Neck/body below head untouched
        assert face_delta(0.05, -0.05, 1.20, slider=sl, anchors=anc) == (0.0, 0.0, 0.0)
        # Left/right symmetry on skin mesh
        for x, y, z in (
            (0.045, -0.115, 1.710),
            (0.052, -0.130, 1.745),
            (0.032, -0.145, 1.770),
            (0.015, -0.155, 1.735),
        ):
            lx, ly, lz = face_delta(-x, y, z, slider=sl, anchors=anc, layer_kind="body")
            rx, ry, rz = face_delta(x, y, z, slider=sl, anchors=anc, layer_kind="body")
            assert math.isclose(lx, -rx, abs_tol=1e-6), sl
            assert math.isclose(ly, ry, abs_tol=1e-6), sl
            assert math.isclose(lz, rz, abs_tol=1e-6), sl
    # Eyeballs strictly keep rigid translation on eye_spacing & uniform scale on eye_size
    ex_l = face_delta(0.0315, -0.122, 1.773, slider="eye_spacing", anchors=anc, layer_kind="eye")
    ex_r = face_delta(-0.0315, -0.122, 1.773, slider="eye_spacing", anchors=anc, layer_kind="eye")
    assert math.isclose(ex_l[0], -ex_r[0], abs_tol=1e-6) and ex_l[0] > 0.003
    assert ex_l[1] == 0.0 and ex_l[2] == 0.0
    # Presets stay in [-1, 1]
    for pn, rec in FACE_PRESETS.items():
        for k, v in rec.items():
            assert k in FACE_SLIDERS and -1.0 <= v <= 1.0, f"{pn}.{k}={v}"
    merged = apply_face_dict({"jaw_width": 2.0}, preset="elf")
    assert merged["jaw_width"] == 1.0 and merged["cheekbones"] == 0.75


def test_face_20_and_21_morph_glbs_on_gpu() -> None:
    from gintools.cli_viewer import load_glb_scene
    from gintools.gpu_renderer import try_create_gpu_renderer

    for path_s, expected_m in (("/tmp/male_v28_20morph.glb", 20), ("/tmp/assassin_v28_21morph.glb", 21)):
        p = Path(path_s)
        if not p.is_file():
            continue
        rep = audit_character_glb(p)
        assert rep["ok"] is True and rep["grade"] == "PASS", f"{p}: {rep}"
        assert rep["morph_targets"] == expected_m, f"{p}: {rep['morph_targets']}"
        sc = load_glb_scene(p, max_tex_dim=512)
        gpu = try_create_gpu_renderer(sc, width=320, height=240)
        if gpu is None:
            pytest.skip("Headless EGL GPU not available")
        try:
            a = gpu.render(yaw_deg=10, clip_idx=0, t_sec=0.25, mode="textured")
            b = gpu.render(yaw_deg=10, clip_idx=0, t_sec=0.25, morph_weights=apply_face_dict(None, preset="rugged"), mode="textured")
            c = gpu.render(yaw_deg=10, clip_idx=0, t_sec=0.25, morph_weights=apply_face_dict(None, preset="elf"), mode="textured")
            assert np.abs(b.astype(np.float32) - a.astype(np.float32)).mean() > 0.02
            assert np.abs(c.astype(np.float32) - b.astype(np.float32)).mean() > 0.02
        finally:
            gpu.close()
