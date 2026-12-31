"""Dedicated World & Composed-Scene Inspector & QA Suite (`gintools/world_inspect.py`).

Cleanly separates **environment / level / composed-scene testing** from character customization
(`gintools/studio_inspect.py`):
  - `audit_world_glb(glb_path)` — real game-dev metrics:
    bounds (`W × H × D` m), water coverage %, walkable area % (`slope < 30°`), steep cliff %,
    spawn pad flatness (`std`), obstacle clearance around spawn, triangle count, prop count,
    and per-actor grounding checks (for composed `.scene.json` scenes!).
  - `inspect_world_glb(glb_path, out_image)` — renders a 4-panel aerial turnaround (`WORLD`)
    OR a 4-panel Director's Sheet (`COMPOSED`: `Cast Close`, `Cast Walk_Loop`, `Courtyard`,
    `World Overview`) using our in-house GPU EGL / CPU 3D engine (`ZERO Blender, ZERO browser`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from gintools.cli_viewer import GLBScene, load_glb_scene, render_frame as cpu_render_frame
from gintools.gpu_renderer import try_create_gpu_renderer
from gintools.scene_compose import parse_glb, sample_terrain_height


def _is_world_mesh_name(name: str) -> bool:
    nl = name.split(":", 1)[-1].lower() if ":" in name else name.lower()
    return nl in ("terrain", "water", "lava", "props_foliage", "props_stone", "props_buildings", "paths") or nl.startswith(
        ("props_", "building_", "world_")
    )


def _clean_actor_prims_only(prims: list[Any]) -> list[Any]:
    """Keep all world meshes intact and clean duplicate outfits/hair/beards per actor prefix."""
    group_names: dict[str, list[str]] = {}
    for p in prims:
        if _is_world_mesh_name(p.name):
            continue
        pre = p.name.split(":", 1)[0] if ":" in p.name else ""
        bl = p.name.split(":", 1)[-1].lower() if ":" in p.name else p.name.lower()
        group_names.setdefault(pre, []).append(bl)
    group_is_male = {
        pre: any(n in ("boxers", "compressionsuit", "polo_t-shirt", "cargo_pants", "jacket_tie_pants") for n in nlist)
        for pre, nlist in group_names.items()
    }
    group_is_humanoid = {
        pre: group_is_male[pre] or any(
            n in ("heroine_suit_1", "bodysuit", "heroboots", "mind_eyebrows_03", "mind_eyebrows_06", "o4saken_long01", "dress_bodice_ruffle_skirt")
            for n in nlist
        )
        for pre, nlist in group_names.items()
    }

    def keep(nm: str) -> bool:
        if _is_world_mesh_name(nm):
            return True
        pre = nm.split(":", 1)[0] if ":" in nm else ""
        # Never strip meshes from non-humanoid creatures, props, or vehicles!
        if not group_is_humanoid.get(pre, False):
            return True
        nl = nm.split(":", 1)[-1].lower() if ":" in nm else nm.lower()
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


def is_world_or_composed_glb(glb_path: str | Path) -> bool:
    """Fast check whether a `.glb` is a world terrain or composed scene (vs a single character)."""
    p = Path(glb_path).expanduser().resolve()
    if p.with_suffix(".scene.json").is_file() or p.with_suffix(".world.json").is_file():
        return True
    try:
        doc, _blob = parse_glb(p)
        names = {str(m.get("name", "")).lower() for m in (doc.get("meshes") or [])}
        return "terrain" in names
    except Exception:
        return False


def audit_world_glb(glb_path: str | Path) -> dict[str, Any]:
    """Compute game-ready terrain walkability, water coverage, spawn safety & actor grounding QA."""
    p = Path(glb_path).expanduser().resolve()
    issues: list[str] = []
    warnings: list[str] = []

    world_meta: dict[str, Any] = {}
    scene_meta: dict[str, Any] = {}
    if p.with_suffix(".world.json").is_file():
        try:
            world_meta = json.loads(p.with_suffix(".world.json").read_text(encoding="utf-8"))
        except Exception:
            pass
    if p.with_suffix(".scene.json").is_file():
        try:
            scene_meta = json.loads(p.with_suffix(".scene.json").read_text(encoding="utf-8"))
        except Exception:
            pass

    scene = load_glb_scene(p, max_tex_dim=128)
    dx = float(scene.bbox_max[0] - scene.bbox_min[0])
    dy = float(scene.height)
    dz = float(scene.bbox_max[2] - scene.bbox_min[2])
    total_tris = int(sum(len(pr.indices) for pr in scene.prims))

    # Terrain slope / walkability / water metrics
    terrain_pr = next((pr for pr in scene.prims if "terrain" in pr.name.lower()), None)
    water_pr = next((pr for pr in scene.prims if pr.name.lower() in ("water", "lava")), None)
    walkable_pct = 100.0
    steep_pct = 0.0
    water_pct = 0.0
    spawn_flat_std = 0.0
    spawn_clearance_m = None

    if terrain_pr is not None and len(terrain_pr.nrm):
        ny = np.clip(terrain_pr.nrm[:, 1], -1.0, 1.0)
        slope_deg = np.degrees(np.arccos(ny))
        water_y = float(water_pr.pos[:, 1].mean()) if (water_pr is not None and len(water_pr.pos)) else -1e9
        vy = terrain_pr.pos[:, 1]
        above_water = vy >= water_y
        if water_pr is not None:
            water_pct = round(100.0 * float((~above_water).mean()), 1)
        land_slopes = slope_deg[above_water] if np.any(above_water) else slope_deg
        walkable_pct = round(100.0 * float((land_slopes < 30.0).mean()), 1)
        steep_pct = round(100.0 * float((land_slopes > 42.0).mean()), 1)

        # Spawn pad flatness inside 3m radius around (0, 0)
        rr = np.hypot(terrain_pr.pos[:, 0], terrain_pr.pos[:, 2])
        pad_pts = vy[rr <= 3.0]
        if len(pad_pts):
            spawn_flat_std = round(float(pad_pts.std()), 3)
            if spawn_flat_std > 0.35:
                warnings.append(f"uneven spawn pad (std={spawn_flat_std}m)")
        if water_pr is not None and len(pad_pts) and float(pad_pts.min()) < water_y:
            issues.append("spawn pad dips below water level")
        if walkable_pct < 35.0:
            warnings.append(f"low walkable area ({walkable_pct}%)")

    # Estimate nearest obstacle distance from Props_Stone / Props_Foliage / Props_Buildings
    prop_dists: list[float] = []
    for pr in scene.prims:
        pl = pr.name.lower()
        if pl.startswith("props_") or pl.startswith("building_"):
            if len(pr.pos):
                d = np.hypot(pr.pos[:, 0], pr.pos[:, 2])
                prop_dists.append(float(d.min()))
    if prop_dists:
        spawn_clearance_m = round(min(prop_dists), 2)
        if spawn_clearance_m < 1.8:
            warnings.append(f"obstacle close to spawn ({spawn_clearance_m}m)")

    # Per-actor grounding check for composed scenes
    actor_reports: list[dict[str, Any]] = []
    is_composed = bool(scene_meta.get("actors"))
    if is_composed:
        try:
            doc, blob = parse_glb(p)
        except Exception:
            doc, blob = {}, bytearray()
        for act in scene_meta["actors"]:
            ax, ay, az = float(act.get("x", 0.0)), float(act.get("y", 0.0)), float(act.get("z", 0.0))
            ty = sample_terrain_height(doc, blob, ax, az) if doc else None
            delta = round(ay - float(ty), 3) if ty is not None else 0.0
            if abs(delta) > 0.08:
                warnings.append(f"actor '{act.get('name')}' grounding delta {delta:+.3f}m")
            actor_reports.append({"name": act.get("name"), "xyz": [ax, ay, az], "ground_delta_m": delta})

    grade = "FAIL" if issues else ("WARN" if warnings else ("COMPOSED" if is_composed else "WORLD"))
    return {
        "ok": not issues,
        "kind": "composed" if is_composed else "world",
        "grade": grade,
        "biome": scene_meta.get("biome") or world_meta.get("biome") or "custom",
        "bounds_m": [round(dx, 1), round(dy, 1), round(dz, 1)],
        "tris": total_tris,
        "meshes": len(scene.prims),
        "walkable_pct": walkable_pct,
        "steep_pct": steep_pct,
        "water_pct": water_pct,
        "spawn_flat_std_m": spawn_flat_std,
        "spawn_clearance_m": spawn_clearance_m,
        "actors": len(actor_reports),
        "actor_checks": actor_reports,
        "buildings": int(world_meta.get("buildings", 0)),
        "trees": int(world_meta.get("trees", 0)),
        "rocks": int(world_meta.get("rocks", 0)),
        "ruins": int(world_meta.get("ruins", 0)),
        "issues": issues,
        "warnings": warnings,
    }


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
        bg_rgb=bg_rgb,
        target_xyz=target_xyz,
        frame_height=frame_height,
    )


def _load_sidecar(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}
    return {}


def _extract_grid_terrain(scene: GLBScene) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Return `(height_grid, slope_deg_grid, size_m, water_y)` for a Terrain heightmap mesh."""
    tp = next((pr for pr in scene.prims if "terrain" in pr.name.lower()), None)
    if tp is None or len(tp.pos) < 16:
        return None
    n_v = len(tp.pos)
    side = int(round(math.sqrt(n_v)))
    if side * side != n_v:
        return None
    wp = next((pr for pr in scene.prims if pr.name.lower() in ("water", "lava")), None)
    water_y = float(wp.pos[:, 1].mean()) if (wp is not None and len(wp.pos)) else -1e9
    h_grid = tp.pos[:, 1].reshape(side, side).astype(np.float32)
    ny = np.clip(tp.nrm[:, 1].reshape(side, side), -1.0, 1.0)
    slope_grid = np.degrees(np.arccos(ny)).astype(np.float32)
    size_m = float(max(tp.pos[:, 0].max() - tp.pos[:, 0].min(), tp.pos[:, 2].max() - tp.pos[:, 2].min()))
    return h_grid, slope_grid, max(1.0, size_m), water_y


def render_walkability_map(
    scene: GLBScene,
    world_meta: dict[str, Any] | None = None,
    scene_meta: dict[str, Any] | None = None,
    *,
    width: int = 480,
    height: int = 340,
) -> np.ndarray:
    """Top-down slope/walkability QA heatmap (green=<25°, amber=25-40°, red=>40°, blue=water)."""
    g = _extract_grid_terrain(scene)
    canvas = Image.new("RGB", (width, height), (14, 20, 28))
    draw = ImageDraw.Draw(canvas)
    if g is None:
        draw.text((16, height // 2), "No grid terrain mesh found", fill=(200, 210, 224))
        return np.asarray(canvas, dtype=np.uint8)
    h_grid, slope_grid, size_m, water_y = g
    land = h_grid >= water_y
    rgb = np.zeros((*h_grid.shape, 3), dtype=np.uint8)
    rgb[~land] = (34, 96, 152)
    rgb[land & (slope_grid < 25.0)] = (58, 178, 108)
    rgb[land & (slope_grid >= 25.0) & (slope_grid < 40.0)] = (232, 176, 56)
    rgb[land & (slope_grid >= 40.0)] = (224, 72, 72)

    map_sz = min(width - 28, height - 48)
    x0 = (width - map_sz) // 2
    y0 = 14
    im_map = Image.fromarray(rgb).resize((map_sz, map_sz), Image.Resampling.NEAREST)
    canvas.paste(im_map, (x0, y0))
    draw.rectangle((x0, y0, x0 + map_sz, y0 + map_sz), outline=(80, 110, 140), width=1)

    half = size_m * 0.5
    def to_px(wx: float, wz: float) -> tuple[int, int]:
        return (
            x0 + int((wx + half) / size_m * map_sz),
            y0 + int((wz + half) / size_m * map_sz),
        )

    # Spawn pad clearance ring
    sx, sy = to_px(0.0, 0.0)
    pad_r_px = max(4, int(float((world_meta or {}).get("pad_radius_m", 5.0)) / size_m * map_sz))
    draw.ellipse((sx - pad_r_px, sy - pad_r_px, sx + pad_r_px, sy + pad_r_px), outline=(255, 255, 255), width=2)
    # Buildings
    for b in (world_meta or {}).get("building_list") or []:
        bx, by = to_px(float(b["x"]), float(b["z"]))
        draw.rectangle((bx - 4, by - 4, bx + 4, by + 4), fill=(250, 204, 21), outline=(20, 20, 20))
    # Placed actors
    for a in (scene_meta or {}).get("actors") or []:
        ax, ay = to_px(float(a["x"]), float(a["z"]))
        draw.ellipse((ax - 4, ay - 4, ax + 4, ay + 4), fill=(56, 189, 248), outline=(255, 255, 255))

    leg_y = height - 20
    swatches = [
        ("Walk<25", (58, 178, 108)),
        ("Steep", (232, 176, 56)),
        ("Cliff>40", (224, 72, 72)),
        ("Water", (96, 165, 250)),
        ("Spawn", (248, 250, 252)),
        ("Bldg", (250, 204, 21)),
        ("Actor", (56, 189, 248)),
    ]
    lx = 10
    for lbl, col in swatches:
        draw.rectangle((lx, leg_y + 1, lx + 8, leg_y + 9), fill=col)
        draw.text((lx + 11, leg_y), lbl, fill=col)
        lx += 16 + len(lbl) * 6 + 6
    return np.asarray(canvas, dtype=np.uint8)


def render_elevation_map(
    scene: GLBScene,
    world_meta: dict[str, Any] | None = None,
    scene_meta: dict[str, Any] | None = None,
    *,
    width: int = 480,
    height: int = 340,
) -> np.ndarray:
    """Top-down hypsometric elevation map with crisp contour bands & water shoreline."""
    g = _extract_grid_terrain(scene)
    canvas = Image.new("RGB", (width, height), (14, 20, 28))
    draw = ImageDraw.Draw(canvas)
    if g is None:
        draw.text((16, height // 2), "No grid terrain mesh found", fill=(200, 210, 224))
        return np.asarray(canvas, dtype=np.uint8)
    h_grid, _slope, size_m, water_y = g
    hmin, hmax = float(h_grid.min()), float(h_grid.max())
    hn = (h_grid - hmin) / max(1e-4, hmax - hmin)
    # Hypsometric ramp: deep blue -> sand -> emerald -> olive -> stone -> snow
    r = np.interp(hn, [0.0, 0.22, 0.35, 0.62, 0.85, 1.0], [28, 198, 62, 118, 168, 244])
    g_c = np.interp(hn, [0.0, 0.22, 0.35, 0.62, 0.85, 1.0], [72, 188, 148, 134, 164, 246])
    b_c = np.interp(hn, [0.0, 0.22, 0.35, 0.62, 0.85, 1.0], [138, 132, 72, 92, 158, 250])
    rgb = np.stack([r, g_c, b_c], axis=-1)
    # Crisp topographic contour lines every 10% elevation
    contour = (np.abs((hn * 10.0) - np.round(hn * 10.0)) < 0.065) & (h_grid >= water_y)
    rgb[contour] *= 0.62
    water_mask = h_grid < water_y
    rgb[water_mask] = (24, 88, 138)
    shore = (h_grid >= water_y) & (h_grid < water_y + 0.03 * max(1.0, hmax - hmin))
    rgb[shore] = (224, 238, 246)

    map_sz = min(width - 28, height - 48)
    x0 = (width - map_sz) // 2
    y0 = 14
    canvas.paste(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((map_sz, map_sz), Image.Resampling.BILINEAR), (x0, y0))
    draw.rectangle((x0, y0, x0 + map_sz, y0 + map_sz), outline=(80, 110, 140), width=1)
    half = size_m * 0.5
    for a in (scene_meta or {}).get("actors") or []:
        ax = x0 + int((float(a["x"]) + half) / size_m * map_sz)
        ay = y0 + int((float(a["z"]) + half) / size_m * map_sz)
        draw.ellipse((ax - 4, ay - 4, ax + 4, ay + 4), fill=(244, 114, 182), outline=(255, 255, 255))
    draw.text((14, height - 20), f"Elevation: {hmin:.1f}m - {hmax:.1f}m  |  10 contour bands  |  size={size_m:.0f}m", fill=(203, 213, 225))
    return np.asarray(canvas, dtype=np.uint8)


def inspect_creature_glb(
    glb_path: str | Path,
    out_image: str | Path,
    *,
    clip_name: str = "walk",
    panel_w: int = 384,
    panel_h: int = 384,
) -> dict[str, Any]:
    """Dedicated 4-view turnaround + animation contact sheet for non-human creatures & props."""
    t0 = time.perf_counter()
    src_p = Path(glb_path).expanduser().resolve()
    out_p = Path(out_image).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    scene = load_glb_scene(src_p, max_tex_dim=256)
    anim_idx, anim_t, anim_lbl = _pick_clip_index(scene, clip_name)
    gpu = try_create_gpu_renderer(scene, width=panel_w, height=panel_h)
    backend = "GPU EGL" if gpu is not None else "CPU"
    views = [
        ("Front", 0.0, 8.0, 0.88, 0, 0.0),
        ("3/4 View", 36.0, 12.0, 0.86, 0, 0.0),
        ("Back", 180.0, 8.0, 0.88, 0, 0.0),
        (anim_lbl, 42.0, 10.0, 0.86, anim_idx, anim_t),
    ]
    try:
        panels = [
            (lbl, _render_view(scene, gpu, width=panel_w, height=panel_h, yaw_deg=y, pitch_deg=p, zoom=z, clip_idx=ci, t_sec=ts, bg_rgb=(17, 23, 32)))
            for lbl, y, p, z, ci, ts in views
        ]
    finally:
        if gpu is not None:
            gpu.close()
    header_h = 34
    canvas = Image.new("RGB", (panel_w * 4, panel_h + header_h), (10, 15, 22))
    draw = ImageDraw.Draw(canvas)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    tris = int(sum(len(pr.indices) for pr in scene.prims))
    hdr = f"CREATURE INSPECT ({backend})  ·  {src_p.name}  ·  {len(scene.prims)} meshes  ·  {tris} tris  ·  {len(scene.clips)} clips  ·  {elapsed_ms}ms  ·  CREATURE"
    draw.text((12, 10), hdr, fill=(134, 239, 172))
    for i, (lbl, rgb) in enumerate(panels):
        x0 = i * panel_w
        canvas.paste(Image.fromarray(rgb), (x0, header_h))
        draw.rectangle((x0 + 8, header_h + 8, x0 + 18 + len(lbl) * 7, header_h + 28), fill=(12, 18, 26))
        draw.text((x0 + 14, header_h + 12), lbl, fill=(220, 235, 248))
    canvas.save(out_p, quality=90 if out_p.suffix.lower() in (".jpg", ".jpeg") else None)
    return {"ok": True, "glb": str(src_p), "sheet": str(out_p), "backend": backend, "elapsed_ms": elapsed_ms, "grade": "CREATURE"}


def inspect_world_glb(
    glb_path: str | Path,
    out_image: str | Path,
    *,
    mode: str = "showcase",  # 'showcase' | 'qa'
    clip_name: str = "walk",
    all_layers: bool = False,
    panel_w: int = 480,
    panel_h: int = 340,
    max_tex_dim: int = 512,
) -> dict[str, Any]:
    """Render a dedicated 4-panel world or composed-scene sheet (`showcase` or `qa` heatmaps)."""
    t0 = time.perf_counter()
    src_p = Path(glb_path).expanduser().resolve()
    out_p = Path(out_image).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    audit = audit_world_glb(src_p)
    scene = load_glb_scene(src_p, max_tex_dim=max_tex_dim)
    world_meta = _load_sidecar(src_p.with_suffix(".world.json"))
    scene_meta = _load_sidecar(src_p.with_suffix(".scene.json"))
    if not scene_meta.get("actors"):
        scene_meta = {}
    elif not world_meta and scene_meta.get("world_glb"):
        world_meta = _load_sidecar(Path(scene_meta["world_glb"]).with_suffix(".world.json"))

    if scene_meta:
        if not all_layers:
            scene.prims = _clean_actor_prims_only(scene.prims)
        wmin = scene_meta.get("world_bounds_min") or [float(scene.bbox_min[0]), 0.0, float(scene.bbox_min[2])]
        wmax = scene_meta.get("world_bounds_max") or [float(scene.bbox_max[0]), float(scene.height), float(scene.bbox_max[2])]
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
        close_h = max(1.85, ah * 1.38, spread * 1.18)
        views: list[tuple[str, float, float, float, int, float, tuple[float, float, float] | None, float | None]] = [
            ("Cast Close" if len(actors) > 1 else "Hero Close", 12.0, 8.0, 1.02, 0, 0.0, f0, close_h),
            (f"Cast {anim_lbl}" if len(actors) > 1 else f"Hero {anim_lbl}", 34.0, 11.0, 1.0, anim_idx, anim_t, f0, max(close_h * 1.25, ah * 1.72)),
            ("Courtyard", -18.0, 22.0, 1.0, anim_idx, anim_t, f0, max(10.5, ah * 6.2)),
            ("World Overview", 28.0, 46.0, 0.90, 0, 0.0, w_center, None),
        ]
    else:
        anim_idx, anim_t, anim_lbl = 0, 0.0, "Overview"
        f0, close_h = None, None
        views = [
            ("Front 30°", 0.0, 30.0, 0.92, 0, 0.0, None, None),
            ("3/4 34°", 38.0, 34.0, 0.88, 0, 0.0, None, None),
            ("Back 30°", 180.0, 30.0, 0.92, 0, 0.0, None, None),
            ("Overview 54°", 28.0, 54.0, 0.96, 0, 0.0, None, None),
        ]

    gpu = try_create_gpu_renderer(scene, width=panel_w, height=panel_h)
    backend = "GPU EGL" if gpu is not None else "CPU"
    try:
        if mode == "qa":
            p0 = _render_view(
                scene, gpu, width=panel_w, height=panel_h,
                yaw_deg=34.0, pitch_deg=32.0, zoom=0.90, clip_idx=0, t_sec=0.0,
                bg_rgb=(17, 23, 32), target_xyz=w_center if scene_meta else None, frame_height=None,
            )
            p1 = render_walkability_map(scene, world_meta, scene_meta, width=panel_w, height=panel_h)
            p2 = render_elevation_map(scene, world_meta, scene_meta, width=panel_w, height=panel_h)
            if scene_meta:
                p3 = _render_view(
                    scene, gpu, width=panel_w, height=panel_h,
                    yaw_deg=14.0, pitch_deg=10.0, zoom=1.0, clip_idx=anim_idx, t_sec=anim_t,
                    bg_rgb=(17, 23, 32), target_xyz=f0, frame_height=close_h,
                )
                panels = [("3/4 World", p0), ("Walkability / Slope", p1), ("Elevation Contours", p2), ("Actor Grounding", p3)]
            else:
                p3 = _render_view(
                    scene, gpu, width=panel_w, height=panel_h,
                    yaw_deg=28.0, pitch_deg=56.0, zoom=0.95, clip_idx=0, t_sec=0.0,
                    bg_rgb=(17, 23, 32),
                )
                panels = [("3/4 World", p0), ("Walkability / Slope", p1), ("Elevation Contours", p2), ("Top Overview", p3)]
        else:
            panels = []
            for label, yaw, pitch, zoom, c_idx, t_s, t_xyz, f_h in views:
                rgb = _render_view(
                    scene, gpu, width=panel_w, height=panel_h,
                    yaw_deg=yaw, pitch_deg=pitch, zoom=zoom,
                    clip_idx=c_idx, t_sec=t_s,
                    bg_rgb=(17, 23, 32),
                    target_xyz=t_xyz,
                    frame_height=f_h,
                )
                panels.append((label, rgb))
    finally:
        if gpu is not None:
            gpu.close()

    header_h = 38
    canvas = Image.new("RGB", (panel_w * 4, panel_h + header_h), (10, 15, 22))
    draw = ImageDraw.Draw(canvas)
    grade = str(audit["grade"])
    badge_col = (
        (196, 181, 253) if grade == "COMPOSED"
        else ((125, 211, 252) if grade == "WORLD"
              else ((253, 224, 71) if grade == "WARN" else (248, 113, 113)))
    )
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    b = audit["bounds_m"]
    clr_txt = f"  ·  clr={audit['spawn_clearance_m']}m" if audit.get("spawn_clearance_m") is not None else ""
    bldg_txt = f"  ·  {audit['buildings']} bldgs" if audit.get("buildings") else ""
    mode_tag = "QA" if mode == "qa" else grade
    hdr = (
        f"WORLD INSPECT [{mode.upper()}] ({backend})  ·  {src_p.name}  ·  {audit['biome']} {b[0]:.0f}x{b[1]:.0f}x{b[2]:.0f}m  ·  "
        f"walk={audit['walkable_pct']}%  ·  steep={audit['steep_pct']}%  ·  water={audit['water_pct']}%  ·  "
        f"pad_std={audit['spawn_flat_std_m']}m{clr_txt}{bldg_txt}  ·  {elapsed_ms}ms  ·  {mode_tag}"
    )
    draw.text((12, 12), hdr, fill=badge_col)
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
        "ok": audit["ok"],
        "glb": str(src_p),
        "sheet": str(out_p),
        "backend": backend,
        "mode": mode,
        "elapsed_ms": elapsed_ms,
        "visible_meshes": len(scene.prims),
        "clip": anim_lbl,
        "audit": audit,
    }


def _build_world_panel_lines(
    audit: dict[str, Any],
    src_name: str,
    backend: str,
    *,
    preset_lbl: str,
    cam_presets: list[str],
    cur_mode: str,
    view_modes: tuple[str, ...],
    clip_nm: str,
    playing: bool,
    spin: bool,
    status: str,
    width: int = 36,
    max_rows: int = 32,
) -> list[str]:
    """Build crisp right-hand World Inspector & QA panel lines (mirrors term_studio 2-zone UX)."""
    w = max(26, width)
    sep = "\x1b[90m" + ("─" * min(w, 40)) + "\x1b[0m"
    b = audit.get("bounds_m") or [0, 0, 0]
    grade = str(audit.get("grade", "WORLD"))
    gcol = (
        "\x1b[95m" if grade == "COMPOSED"
        else ("\x1b[96m" if grade == "WORLD"
              else ("\x1b[93m" if grade == "WARN" else "\x1b[91m"))
    )
    lines = [
        f"\x1b[1;36mWORLD INSPECTOR\x1b[0m  {gcol}[{grade}]\x1b[0m",
        f"\x1b[1m{src_name[:w]}\x1b[0m",
        f"\x1b[90m{backend} · {audit.get('biome', 'custom')} · {b[0]:.0f}x{b[1]:.0f}x{b[2]:.0f}m\x1b[0m",
        sep,
        "\x1b[1;33mTERRAIN QA\x1b[0m",
        f"  Walkable (<30°): \x1b[92m{audit.get('walkable_pct', 0):5.1f}%\x1b[0m",
        f"  Steep cliffs:    \x1b[93m{audit.get('steep_pct', 0):5.1f}%\x1b[0m",
        f"  Water coverage:  \x1b[94m{audit.get('water_pct', 0):5.1f}%\x1b[0m",
        f"  Spawn pad std:   {audit.get('spawn_flat_std_m', 0):.3f} m",
        f"  Spawn clearance: {audit.get('spawn_clearance_m', '-')} m",
        f"  Geometry:        {audit.get('tris', 0):,} tris",
    ]
    if audit.get("buildings") or audit.get("trees"):
        lines.append(
            f"  Props: {audit.get('buildings', 0)}b · {audit.get('trees', 0)}t · {audit.get('rocks', 0)}r"
        )
    if audit.get("actor_checks"):
        lines.append(sep)
        lines.append(f"\x1b[1;35mACTORS ({len(audit['actor_checks'])})\x1b[0m  \x1b[90mΔground\x1b[0m")
        for ac in audit["actor_checks"][:6]:
            d = float(ac.get("ground_delta_m", 0.0))
            dc = "\x1b[92m" if abs(d) <= 0.05 else "\x1b[91m"
            lines.append(f"  {str(ac.get('name', '?'))[:18]:<18s} {dc}{d:+.3f}m\x1b[0m")
    lines.append(sep)
    lines.append("\x1b[1;32mCAMERA [v]\x1b[0m")
    for cp in cam_presets:
        mark = "\x1b[1;32m▸ " if cp == preset_lbl else "  \x1b[90m"
        lines.append(f"{mark}{cp}\x1b[0m")
    lines.append(sep)
    lines.append("\x1b[1;35mVIEW MODE [m]\x1b[0m")
    row_m = " ".join(
        (f"\x1b[1;35m[{vm}]\x1b[0m" if vm == cur_mode else f"\x1b[90m{vm}\x1b[0m")
        for vm in view_modes[:3]
    )
    row_m2 = " ".join(
        (f"\x1b[1;35m[{vm}]\x1b[0m" if vm == cur_mode else f"\x1b[90m{vm}\x1b[0m")
        for vm in view_modes[3:]
    )
    lines.append("  " + row_m)
    lines.append("  " + row_m2)
    lines.append(f"  Clip: \x1b[36m{clip_nm[:18]}\x1b[0m  {'PLAY' if playing else 'PAUSE'}  {'SPIN' if spin else ''}")
    lines.append(sep)
    lines.extend([
        "\x1b[90m[b] Big Cinema full screen\x1b[0m",
        "\x1b[90m[v] Camera  [m] Mode/QA map\x1b[0m",
        "\x1b[90m[a/d] Orbit [w/s] Pitch\x1b[0m",
        "\x1b[90m[+/-] Zoom  [r] Auto-spin\x1b[0m",
        "\x1b[90m[Space] Play [Tab] Clip\x1b[0m",
        "\x1b[90m[e] Export QA sheet [q] Quit\x1b[0m",
    ])
    if status:
        lines.append(status[: w + 12])
    return lines[: max(1, max_rows)]


def run_world_viewer(
    glb_path: str | Path,
    *,
    width: int = 860,
    height: int = 620,
    all_layers: bool = False,
    force_ansi: bool = False,
    max_frames: int = 0,
) -> None:
    """Full-screen zero-flicker DECSET 2026 World & Scene Inspector (2-zone Kitty/ANSI + Big Cinema)."""
    import select
    import shutil
    import termios
    import tty

    from gintools.cli_viewer import _emit_ansi_halfblock, _emit_kitty_rgb, _kitty_delete_image, _supports_kitty

    src_p = Path(glb_path).expanduser().resolve()
    audit = audit_world_glb(src_p)
    scene = load_glb_scene(src_p, max_tex_dim=512)
    world_meta = _load_sidecar(src_p.with_suffix(".world.json"))
    scene_meta = _load_sidecar(src_p.with_suffix(".scene.json"))
    if not scene_meta.get("actors"):
        scene_meta = {}
    elif not world_meta and scene_meta.get("world_glb"):
        world_meta = _load_sidecar(Path(scene_meta["world_glb"]).with_suffix(".world.json"))
    if scene_meta and not all_layers:
        scene.prims = _clean_actor_prims_only(scene.prims)

    w_center = None
    f0 = None
    close_h = None
    if scene_meta:
        wmin = scene_meta.get("world_bounds_min") or [float(scene.bbox_min[0]), 0.0, float(scene.bbox_min[2])]
        wmax = scene_meta.get("world_bounds_max") or [float(scene.bbox_max[0]), float(scene.height), float(scene.bbox_max[2])]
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
        close_h = max(1.85, ah * 1.38, spread * 1.18)

    cam_presets: list[tuple[str, float, float, float, tuple[float, float, float] | None, float | None]] = [
        ("Aerial 3/4", 32.0, 32.0, 0.92, w_center, None),
        ("Top Overview", 24.0, 58.0, 0.96, w_center, None),
    ]
    if f0 is not None and close_h is not None:
        cam_presets.extend([
            ("Cast Close", 14.0, 9.0, 1.02, f0, close_h),
            ("Courtyard", -18.0, 22.0, 1.0, f0, max(10.5, close_h * 3.0)),
        ])
    cam_presets.append(("Low Horizon", 25.0, 14.0, 1.05, w_center, None))
    cam_labels = [c[0] for c in cam_presets]

    view_modes = ("textured", "clay", "wire", "walkmap", "elevation")
    v_idx = 0
    m_idx = 0
    yaw, pitch, zoom = cam_presets[0][1], cam_presets[0][2], cam_presets[0][3]
    playing = bool(scene.clips)
    spin = False
    big_view = False
    clip_idx = 0
    if scene.clips:
        for i, c in enumerate(scene.clips):
            if "walk" in c.name.lower():
                clip_idx = i
                break
    anim_t = 0.0
    status = ""
    use_kitty = (not force_ansi) and _supports_kitty()
    is_tty = sys.stdin.isatty() and max_frames == 0
    gpu = try_create_gpu_renderer(scene, width=width, height=height)
    backend = "GPU EGL" if gpu is not None else "CPU"
    walk_img = render_walkability_map(scene, world_meta, scene_meta, width=width, height=height)
    elev_img = render_elevation_map(scene, world_meta, scene_meta, width=width, height=height)

    fd = sys.stdin.fileno() if is_tty else -1
    old_tty = termios.tcgetattr(fd) if is_tty else None
    last_ts = time.perf_counter()
    last_panel_blob = ""
    last_frame_sig: tuple[Any, ...] | None = None
    frames = 0
    try:
        if is_tty:
            tty.setcbreak(fd)
            sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")
            sys.stdout.flush()
        while True:
            now = time.perf_counter()
            dt = min(0.1, now - last_ts)
            last_ts = now
            dirty = False

            if is_tty:
                rlist, _, _ = select.select([fd], [], [], 0.0)
                if rlist:
                    dirty = True
                    status = ""
                    raw_ch = os.read(fd, 8).decode("utf-8", errors="ignore")
                    if raw_ch in ("q", "Q", "\x1b"):
                        break
                    elif raw_ch in ("b", "B"):
                        big_view = not big_view
                        last_panel_blob = ""
                        sys.stdout.write("\x1b[2J")
                        status = f"\x1b[32mBig Cinema: {'ON' if big_view else 'OFF'}\x1b[0m"
                    elif raw_ch in ("v", "V"):
                        v_idx = (v_idx + 1) % len(cam_presets)
                        yaw, pitch, zoom = cam_presets[v_idx][1], cam_presets[v_idx][2], cam_presets[v_idx][3]
                    elif raw_ch in ("m", "M"):
                        m_idx = (m_idx + 1) % len(view_modes)
                    elif raw_ch in ("a", "A", "\x1b[D"):
                        yaw = (yaw - 12.0) % 360.0
                    elif raw_ch in ("d", "D", "\x1b[C"):
                        yaw = (yaw + 12.0) % 360.0
                    elif raw_ch in ("w", "W", "\x1b[A"):
                        pitch = min(75.0, pitch + 6.0)
                    elif raw_ch in ("s", "S", "\x1b[B"):
                        pitch = max(4.0, pitch - 6.0)
                    elif raw_ch in ("+", "="):
                        zoom = min(3.5, zoom + 0.14)
                    elif raw_ch in ("-", "_"):
                        zoom = max(0.45, zoom - 0.14)
                    elif raw_ch == " ":
                        playing = not playing
                    elif raw_ch in ("\t", "n", "N") and scene.clips:
                        clip_idx = (clip_idx + 1) % len(scene.clips)
                        anim_t = 0.0
                    elif raw_ch in ("r", "R"):
                        spin = not spin
                    elif raw_ch == "0":
                        yaw, pitch, zoom = cam_presets[v_idx][1], cam_presets[v_idx][2], cam_presets[v_idx][3]
                    elif raw_ch in ("e", "E"):
                        qa_out = src_p.with_name(f"{src_p.stem}_qa.jpg")
                        inspect_world_glb(src_p, qa_out, mode="qa", all_layers=all_layers)
                        status = f"\x1b[32mSaved {qa_out.name}\x1b[0m"

            if playing and scene.clips:
                anim_t = (anim_t + dt) % max(0.01, scene.clips[clip_idx].duration)
            if spin:
                yaw = (yaw + dt * 24.0) % 360.0

            term_sz = shutil.get_terminal_size((120, 36))
            if big_view:
                vp_cols = max(48, term_sz.columns - 2)
                vp_rows = max(18, term_sz.lines - 2)
            else:
                vp_cols = max(44, min(int(term_sz.columns * 0.66), term_sz.columns - 36))
                vp_rows = max(18, term_sz.lines - 1)
            panel_col = vp_cols + 3
            panel_w = max(30, term_sz.columns - panel_col)

            preset_lbl, _, _, _, t_xyz, f_h = cam_presets[v_idx]
            cur_mode = view_modes[m_idx]
            frame_sig = (
                round(yaw, 2), round(pitch, 2), round(zoom, 3),
                clip_idx, round(anim_t, 3), v_idx, m_idx,
                big_view, playing, spin, term_sz.columns, term_sz.lines, dirty, status,
            )
            if is_tty and not dirty and frame_sig == last_frame_sig:
                time.sleep(0.03)
                continue
            last_frame_sig = frame_sig

            if cur_mode == "walkmap":
                rgb = walk_img
            elif cur_mode == "elevation":
                rgb = elev_img
            else:
                if gpu is not None:
                    rgb = gpu.render(
                        width=width, height=height, yaw_deg=yaw, pitch_deg=pitch, zoom=zoom,
                        clip_idx=clip_idx, t_sec=anim_t, mode=cur_mode, bg_rgb=(15, 21, 30),
                        target_xyz=t_xyz, frame_height=f_h,
                    )
                else:
                    rgb = cpu_render_frame(
                        scene, width=width, height=height, yaw_deg=yaw, pitch_deg=pitch, zoom=zoom,
                        clip_idx=clip_idx, t_sec=anim_t, mode=cur_mode, bg_rgb=(15, 21, 30),
                        target_xyz=t_xyz, frame_height=f_h,
                    )

            if use_kitty:
                img_seq = _emit_kitty_rgb(
                    rgb,
                    image_id=88,
                    placement_id=1,
                    cols=vp_cols,
                    rows=vp_rows,
                    pos=(1, 1),
                    no_cursor_move=True,
                    raw_rgb=True,
                )
            else:
                img_seq = _emit_ansi_halfblock(rgb, cols=min(92, vp_cols), pos=(1, 1))

            panel_seq = ""
            if is_tty:
                clip_nm = scene.clips[clip_idx].name if scene.clips else "static"
                if big_view:
                    cur_panel = (
                        f"\x1b[{term_sz.lines};1H\x1b[2K\x1b[1;36m{src_p.name}\x1b[0m  "
                        f"walk=\x1b[92m{audit['walkable_pct']}%\x1b[0m  cam:{preset_lbl}  mode:{cur_mode}  "
                        f"{status}  \x1b[90m[b exit big · v cam · m mode/QA · a/d orbit · e save QA · q quit]\x1b[0m"
                    )
                else:
                    plines = _build_world_panel_lines(
                        audit, src_p.name, backend,
                        preset_lbl=preset_lbl, cam_presets=cam_labels,
                        cur_mode=cur_mode, view_modes=view_modes,
                        clip_nm=clip_nm, playing=playing, spin=spin,
                        status=status, width=panel_w, max_rows=vp_rows,
                    )
                    cur_panel = "".join(f"\x1b[{ri + 1};{panel_col}H\x1b[K{ln}" for ri, ln in enumerate(plines))
                if cur_panel != last_panel_blob:
                    panel_seq = cur_panel
                    last_panel_blob = cur_panel

            # Synchronized Output (DECSET 2026): atomic VSync swap -> ZERO flicker!
            if is_tty:
                sys.stdout.write("\x1b[?2026h" + img_seq + panel_seq + "\x1b[?2026l")
            else:
                sys.stdout.write(img_seq)
            sys.stdout.flush()
            frames += 1
            if max_frames > 0 and frames >= max_frames:
                break
            if is_tty:
                time.sleep(0.016)
    finally:
        if gpu is not None:
            gpu.close()
        if is_tty and old_tty is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
            if use_kitty:
                sys.stdout.write(_kitty_delete_image(88))
            sys.stdout.write("\x1b[?1049l\x1b[?25h\x1b[0m")
            sys.stdout.flush()


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect & audit a world or composed scene GLB using our in-house 3D engine.")
    ap.add_argument("glb", help="Path to world or composed scene .glb")
    ap.add_argument("--mode", default="showcase", choices=("showcase", "qa"), help="showcase = 4-view sheet; qa = walkability/contour heatmaps")
    ap.add_argument("--clip", default="walk", help="Preferred animation clip substring for composed casts")
    ap.add_argument("--out", default="/tmp/world_inspect.jpg", help="Output contact-sheet path (.jpg/.png)")
    ap.add_argument("--json-out", default="", help="Optional JSON report path")
    ap.add_argument("--ansi", action="store_true", help="Emit rendered sheet straight into the terminal")
    ap.add_argument("--all-layers", action="store_true", help="Render every stacked actor layer without filtering")
    ap.add_argument("--audit-only", action="store_true", help="Print JSON QA metrics only without rendering")
    ap.add_argument("--interactive", "-i", action="store_true", help="Open interactive terminal World Inspector")
    args = ap.parse_args(argv)

    if args.interactive:
        run_world_viewer(args.glb, all_layers=args.all_layers, force_ansi=args.ansi)
        return 0
    if args.audit_only:
        print(json.dumps(audit_world_glb(args.glb), indent=2))
        return 0

    rep = inspect_world_glb(args.glb, args.out, mode=args.mode, clip_name=args.clip, all_layers=args.all_layers)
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
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
