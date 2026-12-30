"""Unit tests for Phase 0 hardening of gen_3d / paint diagnostics / GLB audit."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from engine.asset_ops import _format_paint_failure, _inspect_paint_maps, inspect_glb_materials


def test_inspect_paint_maps_rejects_blank_and_flat(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    ok, msg = _inspect_paint_maps(empty_dir)
    assert not ok and "no image" in msg

    tiny_dir = tmp_path / "tiny"
    tiny_dir.mkdir()
    Image.new("RGB", (2, 2), (255, 255, 255)).save(tiny_dir / "albedo.png")
    ok, msg = _inspect_paint_maps(tiny_dir)
    assert not ok and "blank placeholder" in msg

    flat_dir = tmp_path / "flat"
    flat_dir.mkdir()
    Image.new("RGB", (64, 64), (128, 128, 128)).save(flat_dir / "albedo.png")
    ok, msg = _inspect_paint_maps(flat_dir)
    assert not ok and "flat single-color" in msg

    good_dir = tmp_path / "good"
    good_dir.mkdir()
    im = Image.new("RGB", (64, 64), (120, 80, 60))
    im.putpixel((10, 10), (240, 200, 180))
    im.save(good_dir / "albedo.png")
    ok, msg = _inspect_paint_maps(good_dir)
    assert ok and "1 map" in msg


def test_format_paint_failure_surfaces_rocm_fault_and_log(tmp_path: Path) -> None:
    log_p = tmp_path / "paint_last.log"
    out_p = tmp_path / "hero.glb"
    msg = _format_paint_failure(
        returncode=-11,
        stdout="Memory access fault by GPU node-1 (Agent handle: 0x123). Reason: Page not present",
        stderr="resource_tracker: leaked semaphore",
        log_path=log_p,
        why="maps not produced",
        vram_note="",
        out_path=out_p,
    )
    assert "SIGSEGV" in msg
    assert "ROCm/GPU fault" in msg
    assert "draft" in msg
    assert "penta_char" in msg
    assert "Memory access fault" in msg
    assert log_p.is_file() and "Memory access fault" in log_p.read_text()


def test_inspect_glb_materials_real_artifacts() -> None:
    p = Path("/tmp/assassin_v27_11morph.glb")
    if p.is_file():
        m = inspect_glb_materials(p)
        assert m["ok"] is True
        assert m["untextured"] is False
        assert m["meshes"] == 22
        assert m["morphs"] == 11
        assert m["joints"] == 60
        assert m["textures"] >= 10
    cp = Path("/tmp/cyberpunkmodel/cyberpunk_curvy_female.glb")
    if cp.is_file():
        mc = inspect_glb_materials(cp)
        assert mc["ok"] is True
        assert "untextured" in mc
