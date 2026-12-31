"""Tests for the in-house 3D Engine Inspector (`gintools/studio_inspect.py`)."""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from gintools.studio_inspect import inspect_character_glb, render_preset_thumbnail


def test_studio_inspect_male_sheet_and_thumbnail(tmp_path: Path) -> None:
    glb = Path("/tmp/male_studio_custom_anim.glb")
    if not glb.is_file():
        pytest.skip("male_studio_custom_anim.glb not available")

    sheet = tmp_path / "sheet.jpg"
    rep = inspect_character_glb(glb, sheet, clip_name="walk", panel_w=192, panel_h=224, max_tex_dim=256)
    assert rep["ok"] is True
    assert rep["backend"] in ("GPU EGL", "CPU")
    assert rep["audit"]["grade"] == "PASS"
    assert sheet.is_file()
    with Image.open(sheet) as im:
        assert im.size == (192 * 4, 224 + 34)

    thumb = tmp_path / "thumb.png"
    out_t = render_preset_thumbnail(glb, thumb, preset={"body": {"muscle": 0.6}}, size=128, max_tex_dim=128)
    assert out_t.is_file()
    with Image.open(out_t) as im:
        assert im.size == (128, 128)
