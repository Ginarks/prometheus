"""Unit & integration tests for the zero-dependency terminal 3D motor (`gintools/cli_viewer.py`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gintools.cli_viewer import (
    COLOR_PALETTES,
    _emit_ansi_halfblock,
    _emit_kitty_rgb,
    load_glb_scene,
    render_frame,
)


def test_encoders_ansi_and_kitty() -> None:
    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    rgb[:, :, 1] = 180
    ansi = _emit_ansi_halfblock(rgb, cols=32)
    assert "\x1b[38;2;" in ansi and "▀" in ansi
    kitty = _emit_kitty_rgb(rgb)
    assert kitty.startswith("\x1b[H\x1b_Ga=T,f=100") and kitty.endswith("\x1b\\")
    assert len(COLOR_PALETTES) >= 5


def test_load_and_render_assassin_v25_morph() -> None:
    p = Path("/tmp/assassin_v25_morph.glb")
    if not p.is_file():
        pytest.skip("assassin_v25_morph.glb not generated yet")
    sc = load_glb_scene(p)
    assert len(sc.prims) == 22
    assert len(sc.clips) >= 8
    assert sc.morph_names == ["slim", "curvy", "heavy", "athletic", "stylized"]

    f_base = render_frame(sc, width=220, height=160, yaw_deg=18, clip_idx=0, t_sec=0.2, mode="textured")
    f_curvy = render_frame(sc, width=220, height=160, yaw_deg=18, clip_idx=0, t_sec=0.2, morph_weights={"curvy": 1.0}, mode="textured")
    f_wire = render_frame(sc, width=220, height=160, yaw_deg=18, clip_idx=0, t_sec=0.2, mode="wire")
    for fr in (f_base, f_curvy, f_wire):
        assert fr.shape == (160, 220, 3)
        assert fr.dtype == np.uint8
        assert fr.std() > 8.0
    # Morph target must visibly change rendered pixels
    assert np.abs(f_curvy.astype(np.float32) - f_base.astype(np.float32)).mean() > 0.3


def test_gpu_egl_renderer_if_available() -> None:
    from gintools.gpu_renderer import try_create_gpu_renderer

    p = Path("/tmp/assassin_v25_morph.glb")
    if not p.is_file():
        pytest.skip("assassin_v25_morph.glb not generated yet")
    sc = load_glb_scene(p, max_tex_dim=512)
    gpu = try_create_gpu_renderer(sc, width=320, height=240)
    if gpu is None:
        pytest.skip("Headless EGL GPU not available in this environment")
    try:
        a = gpu.render(yaw_deg=18, clip_idx=0, t_sec=0.2, mode="textured")
        b = gpu.render(yaw_deg=18, clip_idx=0, t_sec=0.2, morph_weights={"curvy": 1.0}, mode="textured")
        c = gpu.render(yaw_deg=18, clip_idx=0, t_sec=0.2, mode="wire")
        assert a.shape == (240, 320, 3) and a.dtype == np.uint8 and a.std() > 10.0
        assert c.shape == (240, 320, 3)
        assert np.abs(b.astype(np.float32) - a.astype(np.float32)).mean() > 0.3
    finally:
        gpu.close()
