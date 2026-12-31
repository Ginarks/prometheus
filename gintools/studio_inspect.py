"""In-house 3D Engine Inspector & Contact-Sheet Renderer (`gintools/studio_inspect.py`).

Uses our native `cli_viewer.load_glb_scene` + `gpu_renderer.EGLGPURenderer` (with automatic
vectorized CPU fallback via `cli_viewer.render_frame`) and `character_qa.audit_character_glb`
— ZERO Blender, ZERO browser, ZERO external network!

Powers:
  1. Fast 4-panel turnaround + animation contact sheets for Prometheus & human QA.
  2. Direct Studio Preset JSON v2 previewing (layer visibility, body/face morphs, garment tints, height).
  3. Instant preset thumbnails rendered straight from the in-house 3D engine.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from gintools.character_qa import audit_character_glb
from gintools.cli_viewer import GLBScene, load_glb_scene, render_frame as cpu_render_frame
from gintools.gpu_renderer import try_create_gpu_renderer


def _hex_to_rgb01(h: str) -> np.ndarray | None:
    s = str(h or "").strip().lstrip("#")
    if len(s) != 6:
        return None
    try:
        return np.array([int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0], dtype=np.float32)
    except ValueError:
        return None


def _default_clean_prims(prims: list[Any]) -> list[Any]:
    """Filter duplicate outfits/hair/beards per actor prefix while always keeping world meshes."""
    world_keep = {"terrain", "water", "lava", "props_foliage", "props_stone"}

    def _split_prefix(nm: str) -> tuple[str, str]:
        if ":" in nm:
            pre, base = nm.split(":", 1)
            return pre, base.lower()
        return "", nm.lower()

    # Detect gender independently per actor prefix so mixed-gender casts never interfere!
    group_names: dict[str, list[str]] = {}
    for p in prims:
        pre, bl = _split_prefix(p.name)
        group_names.setdefault(pre, []).append(bl)
    group_is_male = {
        pre: any(n in ("boxers", "compressionsuit", "polo_t-shirt", "cargo_pants", "jacket_tie_pants") for n in nlist)
        for pre, nlist in group_names.items()
    }

    def keep(nm: str) -> bool:
        pre, nl = _split_prefix(nm)
        if nl in world_keep or nl.startswith("props_"):
            return True
        if any(k in nl for k in ("beard", "moustache", "mustache", "goatee", "stache")):
            return False
        if any(k in nl for k in ("hair", "waves", "bob", "braid", "ponytail", "mhair", "long01")):
            return nl in ("hair", "mhair02", "o4saken_long01")
        if group_is_male.get(pre, False):
            if any(k in nl for k in ("boxers", "compressionsuit", "sweater", "wool", "jacket_tie", "suit", "gloves", "hero_boots")):
                return False
            return True
        if nl in ("base", "body", "eyes", "eye", "eyebrows", "eyelashes") or nl.startswith("mind_eye"):
            return True
        return any(k in nl for k in ("bodysuit", "heroine_suit", "heroboots", "heroine_boots", "booties", "gloves"))
    kept = [p for p in prims if keep(p.name)]
    return kept if kept else prims


def _apply_preset_to_scene(
    scene: GLBScene,
    preset: dict[str, Any] | None,
    *,
    all_layers: bool = False,
) -> tuple[dict[str, float], float]:
    """Filter layers, tint garments & extract morph weights from a Studio Preset JSON v2."""
    morph_w: dict[str, float] = {}
    height_scale = 1.0
    if not preset:
        if not all_layers:
            scene.prims = _default_clean_prims(scene.prims)
        return morph_w, height_scale

    # 1. Body & face morph weights (skip non-morph 'height' which maps to height_scale)
    for sec in ("body", "face"):
        vals = preset.get(sec)
        if isinstance(vals, dict):
            for k, v in vals.items():
                if k == "height":
                    height_scale = 1.0 + 0.1 * float(v)
                else:
                    morph_w[str(k)] = float(v)

    # 2. Layer visibility filter
    layer_vis = preset.get("layer_vis")
    if isinstance(layer_vis, dict) and layer_vis:
        low_vis = {str(k).lower(): bool(v) for k, v in layer_vis.items()}
        kept = []
        for pr in scene.prims:
            pn = pr.name.lower()
            if pn in low_vis:
                if low_vis[pn]:
                    kept.append(pr)
                continue
            # Also match hair/beard explicitly when preset specifies them
            kept.append(pr)
        if kept:
            scene.prims = kept
    else:
        # Fallback: hide non-active hair/beard meshes if preset lists them
        active_hair = str(preset.get("hair", "")).lower()
        active_beard = str(preset.get("beard", "")).lower()
        if active_hair or "beard" in preset:
            kept = []
            for pr in scene.prims:
                pn = pr.name.lower()
                is_hair = any(t in pn for t in ("hair", "waves", "bob", "braid", "ponytail"))
                is_beard = any(t in pn for t in ("beard", "moustache", "mustache", "goatee", "stache"))
                if is_hair and active_hair and pn != active_hair:
                    continue
                if is_beard and (not active_beard or pn != active_beard):
                    continue
                kept.append(pr)
            if kept:
                scene.prims = kept

    # 3. Skin tone & garment style tints
    skin_rgb = _hex_to_rgb01(str(preset.get("skin_tint", "")))
    if skin_rgb is not None and not np.allclose(skin_rgb, 1.0):
        for pr in scene.prims:
            if pr.name.lower() in ("body", "base"):
                pr.base_color = np.clip(pr.base_color * skin_rgb, 0.0, 1.0)
                if pr.tex_rgb is not None:
                    pr.tex_rgb = np.clip(pr.tex_rgb * skin_rgb[None, None, :], 0.0, 1.0)

    g_styles = preset.get("garment_styles")
    if isinstance(g_styles, dict):
        low_gs = {str(k).lower(): v for k, v in g_styles.items() if isinstance(v, dict)}
        for pr in scene.prims:
            st = low_gs.get(pr.name.lower())
            if not st:
                continue
            col = _hex_to_rgb01(str(st.get("col", "")))
            tint = float(st.get("tint", 0.0))
            if col is not None and tint > 0.02:
                mix = min(1.0, max(0.0, tint))
                pr.base_color = (1.0 - mix) * pr.base_color + mix * col
                if pr.tex_rgb is not None and mix > 0.65:
                    pr.tex_rgb = np.broadcast_to(col[None, None, :], pr.tex_rgb.shape).copy()
                elif pr.tex_rgb is not None:
                    pr.tex_rgb = np.clip((1.0 - mix) * pr.tex_rgb + mix * col[None, None, :], 0.0, 1.0)

    return morph_w, height_scale


def _pick_clip_index(scene: GLBScene, preferred: str = "walk") -> tuple[int, float, str]:
    if not scene.clips:
        return 0, 0.0, "Rest"
    pl = preferred.strip().lower()
    for i, c in enumerate(scene.clips):
        if pl and pl in c.name.lower():
            return i, c.duration * 0.35, c.name
    return 0, scene.clips[0].duration * 0.35, scene.clips[0].name


def _render_view(
    scene: GLBScene,
    gpu: Any,
    *,
    width: int,
    height: int,
    yaw_deg: float,
    pitch_deg: float,
    zoom: float,
    clip_idx: int,
    t_sec: float,
    morph_w: dict[str, float],
    height_scale: float,
    bg_rgb: tuple[int, int, int],
    target_xyz: tuple[float, float, float] | None = None,
    frame_height: float | None = None,
) -> np.ndarray:
    if gpu is not None:
        return gpu.render(
            width=width,
            height=height,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            zoom=zoom,
            clip_idx=clip_idx,
            t_sec=t_sec,
            morph_weights=morph_w,
            height_scale=height_scale,
            bg_rgb=bg_rgb,
            target_xyz=target_xyz,
            frame_height=frame_height,
        )
    return cpu_render_frame(
        scene,
        width=width,
        height=height,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        zoom=zoom,
        clip_idx=clip_idx,
        t_sec=t_sec,
        morph_weights=morph_w,
        bg_rgb=bg_rgb,
        target_xyz=target_xyz,
        frame_height=frame_height,
    )


def render_preset_thumbnail(
    glb_path: str | Path,
    out_path: str | Path,
    *,
    preset: dict[str, Any] | None = None,
    size: int = 256,
    max_tex_dim: int = 256,
) -> Path:
    """Render a crisp square character thumbnail directly with our in-house 3D engine."""
    out_p = Path(out_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    scene = load_glb_scene(glb_path, max_tex_dim=max_tex_dim)
    morph_w, hs = _apply_preset_to_scene(scene, preset)
    gpu = try_create_gpu_renderer(scene, width=size, height=size)
    try:
        rgb = _render_view(
            scene, gpu, width=size, height=size,
            yaw_deg=18.0, pitch_deg=6.0, zoom=1.18,
            clip_idx=0, t_sec=0.0, morph_w=morph_w, height_scale=hs,
            bg_rgb=(18, 25, 36),
        )
    finally:
        if gpu is not None:
            gpu.close()
    Image.fromarray(rgb).save(out_p)
    return out_p


def inspect_character_glb(
    glb_path: str | Path,
    out_image: str | Path,
    *,
    preset: dict[str, Any] | None = None,
    clip_name: str = "walk",
    all_layers: bool = False,
    panel_w: int = 384,
    panel_h: int = 448,
    max_tex_dim: int = 512,
    run_audit: bool = True,
) -> dict[str, Any]:
    """Render a labeled 4-view contact sheet + run `audit_character_glb` via our in-house 3D engine."""
    t0 = time.perf_counter()
    src_p = Path(glb_path).expanduser().resolve()
    out_p = Path(out_image).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    scene = load_glb_scene(src_p, max_tex_dim=max_tex_dim)
    dx = float(scene.bbox_max[0] - scene.bbox_min[0])
    dy = float(scene.height)
    dz = float(scene.bbox_max[2] - scene.bbox_min[2])
    horiz = max(dx, dz)

    # Check for composed scene sidecar (`.scene.json`) produced by `gintools/scene_compose.py`
    scene_meta: dict[str, Any] | None = None
    side_scene_p = src_p.with_suffix(".scene.json")
    if side_scene_p.is_file():
        try:
            sm = json.loads(side_scene_p.read_text(encoding="utf-8"))
            if isinstance(sm, dict) and sm.get("actors"):
                scene_meta = sm
        except Exception:
            scene_meta = None

    is_composed = scene_meta is not None
    is_world = (not is_composed) and (horiz > 1.8 * max(0.1, dy) and not scene.skins)

    if is_composed and scene_meta is not None:
        if not all_layers:
            scene.prims = _default_clean_prims(scene.prims)
        wmin = scene_meta.get("world_bounds_min") or [float(scene.bbox_min[0]), 0.0, float(scene.bbox_min[2])]
        wmax = scene_meta.get("world_bounds_max") or [float(scene.bbox_max[0]), float(dy), float(scene.bbox_max[2])]
        dx = max(dx, float(wmax[0]) - float(wmin[0]))
        dy = max(dy, float(wmax[1]) - float(wmin[1]))
        dz = max(dz, float(wmax[2]) - float(wmin[2]))
        horiz = max(dx, dz)
        w_center = (
            0.5 * (float(wmin[0]) + float(wmax[0])),
            0.5 * (float(wmin[1]) + float(wmax[1])),
            0.5 * (float(wmin[2]) + float(wmax[2])),
        )
        actors = scene_meta["actors"]
        fpts = np.array([a.get("focus_xyz", w_center) for a in actors], dtype=np.float32)
        f0 = tuple(float(v) for v in fpts.mean(axis=0))
        ah = float(max(a.get("height_m", 1.75) for a in actors))
        spread = float(np.linalg.norm(fpts.max(axis=0) - fpts.min(axis=0))) if len(actors) > 1 else 0.0
        anim_idx, anim_t, anim_lbl = _pick_clip_index(scene, clip_name)
        audit = {
            "ok": True,
            "grade": "COMPOSED",
            "issues": [],
            "warnings": [],
            "kind": "composed",
            "actors": len(actors),
            "biome": scene_meta.get("biome"),
            "bounds_m": [round(dx, 1), round(dy, 1), round(dz, 1)],
            "tris": int(sum(len(pr.indices) for pr in scene.prims)),
        }
        morph_w: dict[str, float] = {}
        hs = 1.0
        if panel_w == 384 and panel_h == 448:
            panel_w, panel_h = 480, 340
        close_h = max(1.85, ah * 1.38, spread * 1.18)
        views: list[tuple[str, float, float, float, int, float, tuple[float, float, float] | None, float | None]] = [
            ("Hero Close" if len(actors) == 1 else "Cast Close", 12.0, 8.0, 1.02, 0, 0.0, f0, close_h),
            (f"Cast {anim_lbl}" if len(actors) > 1 else f"Hero {anim_lbl}", 34.0, 11.0, 1.0, anim_idx, anim_t, f0, max(close_h * 1.25, ah * 1.72)),
            ("Courtyard", -18.0, 22.0, 1.0, anim_idx, anim_t, f0, max(9.5, ah * 5.8)),
            ("World Overview", 28.0, 46.0, 0.90, 0, 0.0, w_center, None),
        ]
    elif is_world:
        # Wide terrain / environment map: keep all meshes, use aerial landscape framing!
        audit = {
            "ok": True,
            "grade": "WORLD",
            "issues": [],
            "warnings": [],
            "kind": "world",
            "bounds_m": [round(dx, 1), round(dy, 1), round(dz, 1)],
            "tris": int(sum(len(pr.indices) for pr in scene.prims)),
        }
        morph_w = {}
        hs = 1.0
        anim_lbl = "Overview"
        if panel_w == 384 and panel_h == 448:
            panel_w, panel_h = 480, 340
        views = [
            ("Front 32°", 0.0, 32.0, 0.92, 0, 0.0, None, None),
            ("3/4 34°", 38.0, 34.0, 0.88, 0, 0.0, None, None),
            ("Back 32°", 180.0, 32.0, 0.92, 0, 0.0, None, None),
            ("Overview 56°", 28.0, 56.0, 0.96, 0, 0.0, None, None),
        ]
    else:
        audit = audit_character_glb(src_p) if run_audit else {"ok": True, "grade": "SKIP", "issues": [], "warnings": []}
        morph_w, hs = _apply_preset_to_scene(scene, preset, all_layers=all_layers)
        anim_idx, anim_t, anim_lbl = _pick_clip_index(scene, clip_name)
        views = [
            ("Front", 0.0, 4.0, 1.08, 0, 0.0, None, None),
            ("3/4 View", 32.0, 6.0, 1.08, 0, 0.0, None, None),
            ("Back", 180.0, 4.0, 1.08, 0, 0.0, None, None),
            (f"{anim_lbl}", 24.0, 5.0, 1.05, anim_idx, anim_t, None, None),
        ]

    gpu = try_create_gpu_renderer(scene, width=panel_w, height=panel_h)
    backend = "GPU EGL" if gpu is not None else "CPU"
    try:
        panels: list[tuple[str, np.ndarray]] = []
        for label, yaw, pitch, zoom, c_idx, t_s, t_xyz, f_h in views:
            rgb = _render_view(
                scene, gpu, width=panel_w, height=panel_h,
                yaw_deg=yaw, pitch_deg=pitch, zoom=zoom,
                clip_idx=c_idx, t_sec=t_s, morph_w=morph_w, height_scale=hs,
                bg_rgb=(17, 23, 32),
                target_xyz=t_xyz,
                frame_height=f_h,
            )
            panels.append((label, rgb))
    finally:
        if gpu is not None:
            gpu.close()

    header_h = 34
    canvas = Image.new("RGB", (panel_w * 4, panel_h + header_h), (11, 16, 23))
    draw = ImageDraw.Draw(canvas)
    grade = str(audit.get("grade", "PASS"))
    badge_col = (
        (196, 181, 253) if grade == "COMPOSED"
        else ((125, 211, 252) if grade == "WORLD"
              else ((110, 231, 183) if grade == "PASS" else ((253, 224, 71) if grade == "WARN" else (248, 113, 113))))
    )
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    if is_composed:
        hdr = (
            f"IN-HOUSE 3D ENGINE ({backend})  ·  {src_p.name}  ·  "
            f"{audit['actors']} actor(s) in {dx:.0f}x{dy:.0f}x{dz:.0f}m {audit.get('biome') or 'world'}  ·  "
            f"{len(scene.prims)} meshes  ·  {elapsed_ms}ms  ·  COMPOSED"
        )
    elif is_world:
        hdr = (
            f"IN-HOUSE 3D ENGINE ({backend})  ·  {src_p.name}  ·  "
            f"{dx:.0f}x{dy:.0f}x{dz:.0f}m  ·  {len(scene.prims)} meshes  ·  "
            f"{audit['tris']:,} tris  ·  {elapsed_ms}ms  ·  WORLD"
        )
    else:
        hdr = (
            f"IN-HOUSE 3D ENGINE ({backend})  ·  {src_p.name}  ·  "
            f"{len(scene.prims)} visible meshes  ·  {audit.get('joints', 0)} bones  ·  "
            f"{audit.get('morph_targets', len(scene.morph_names))} morphs  ·  {elapsed_ms}ms  ·  QA: {grade}"
        )
    draw.text((12, 10), hdr, fill=badge_col)
    for i, (label, rgb) in enumerate(panels):
        x0 = i * panel_w
        canvas.paste(Image.fromarray(rgb), (x0, header_h))
        draw.rectangle((x0 + 8, header_h + 8, x0 + 10 + len(label) * 7 + 10, header_h + 28), fill=(12, 18, 26))
        draw.text((x0 + 14, header_h + 12), label, fill=(220, 235, 248))
        if i > 0:
            draw.line((x0, header_h, x0, header_h + panel_h), fill=(40, 56, 74), width=1)

    if out_p.suffix.lower() in (".jpg", ".jpeg"):
        canvas.save(out_p, quality=90)
    else:
        canvas.save(out_p)

    return {
        "ok": True,
        "glb": str(src_p),
        "sheet": str(out_p),
        "backend": backend,
        "elapsed_ms": elapsed_ms,
        "visible_meshes": len(scene.prims),
        "clip": anim_lbl,
        "audit": audit,
    }


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect a character GLB (+ optional Studio Preset JSON v2) using our in-house 3D engine.")
    ap.add_argument("glb", help="Path to .glb file")
    ap.add_argument("--preset", default="", help="Optional Studio Preset JSON v2 path")
    ap.add_argument("--clip", default="walk", help="Preferred animation clip substring for 4th panel")
    ap.add_argument("--out", default="/tmp/studio_inspect.jpg", help="Output contact-sheet path (.jpg/.png)")
    ap.add_argument("--json-out", default="", help="Optional JSON report output path")
    ap.add_argument("--ansi", action="store_true", help="Emit rendered sheet straight into the terminal")
    ap.add_argument("--all-layers", action="store_true", help="Render every layer stacked when no --preset is passed")
    args = ap.parse_args(argv)

    preset = None
    if args.preset:
        preset = json.loads(Path(args.preset).expanduser().read_text(encoding="utf-8"))
    rep = inspect_character_glb(args.glb, args.out, preset=preset, clip_name=args.clip, all_layers=args.all_layers)
    if args.json_out:
        jp = Path(args.json_out).expanduser().resolve()
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if args.ansi:
        from gintools.cli_viewer import _emit_ansi_halfblock, _emit_kitty_rgb, _supports_kitty

        arr = np.asarray(Image.open(rep["sheet"]).convert("RGB"))
        if _supports_kitty():
            sys.stdout.write(_emit_kitty_rgb(arr) + "\n")
        else:
            sys.stdout.write(_emit_ansi_halfblock(arr, cols=100) + "\n")
    print(json.dumps({
        "ok": rep["ok"],
        "backend": rep["backend"],
        "elapsed_ms": rep["elapsed_ms"],
        "grade": rep["audit"].get("grade"),
        "visible_meshes": rep["visible_meshes"],
        "sheet": rep["sheet"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
