"""Tests for Phase 1 GL_TEXTURE_BUFFER unlimited morphs (64 slots) & hair shader uniforms."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_tbo_25_simultaneous_morphs_and_hair_shader() -> None:
    from gintools.cli_viewer import _classify_slider_tab
    from gintools.gpu_renderer import _MAX_MORPHS, try_create_gpu_renderer

    assert _MAX_MORPHS >= 64
    assert _classify_slider_tab("waist") == "body"
    assert _classify_slider_tab("jaw_width") == "face"
    assert _classify_slider_tab("eye_size") == "face"
    assert _classify_slider_tab("custom_face_fit") == "face"
    assert _classify_slider_tab("hair_length") == "hair"
    assert _classify_slider_tab("root_opacity") == "hair"

    pos = np.array([[-0.3, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.8, 0.0]], dtype=np.float32)
    nrm = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], dtype=np.float32)
    idx = np.array([[0, 1, 2]], dtype=np.int32)
    names = [f"m{i}" for i in range(25)]
    deltas = [
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.15 if i == 24 else 0.0, 0.0, 0.0]], dtype=np.float32)
        for i in range(25)
    ]
    pr = SimpleNamespace(
        name="long_hair",
        pos=pos,
        nrm=nrm,
        uv=uv,
        indices=idx,
        joints=None,
        weights=None,
        skin_idx=-1,
        node_idx=-1,
        base_color=np.array([0.8, 0.5, 0.4], np.float32),
        tex_rgb=None,
        tex_alpha=None,
        alpha_cutoff=0.0,
        morph_names=names,
        morph_deltas=deltas,
    )
    syn = SimpleNamespace(
        path=Path("/tmp/syn.glb"),
        prims=[pr],
        skins=[],
        clips=[],
        node_t=[],
        node_r=[],
        node_s=[],
        node_mat=[],
        node_children=[],
        node_parents=[],
        center=np.array([0, 0.4, 0], np.float32),
        height=1.0,
        morph_names=names,
    )
    gpu = try_create_gpu_renderer(syn, width=160, height=160)
    if gpu is None:
        pytest.skip("Headless EGL GPU not available")
    try:
        f0 = gpu.render(yaw_deg=0, pitch_deg=0, mode="textured")
        f1 = gpu.render(yaw_deg=0, pitch_deg=0, morph_weights={"m24": 1.0}, mode="textured")
        assert np.abs(f1.astype(np.float32) - f0.astype(np.float32)).mean() > 1.0
        f2 = gpu.render(
            yaw_deg=0,
            pitch_deg=0,
            hair_params={"tint_mix": 1.0, "root_color": (0.1, 0.2, 0.95), "tip_color": (0.95, 0.1, 0.7)},
            mode="textured",
        )
        assert np.abs(f2.astype(np.float32) - f0.astype(np.float32)).mean() > 1.0
    finally:
        gpu.close()
