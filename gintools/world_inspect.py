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


def inspect_world_glb(
    glb_path: str | Path,
    out_image: str | Path,
    *,
    clip_name: str = "walk",
    all_layers: bool = False,
    panel_w: int = 480,
    panel_h: int = 340,
    max_tex_dim: int = 512,
) -> dict[str, Any]:
    """Render a dedicated 4-panel world or composed-scene sheet + QA telemetry strip."""
    t0 = time.perf_counter()
    src_p = Path(glb_path).expanduser().resolve()
    out_p = Path(out_image).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    audit = audit_world_glb(src_p)
    scene = load_glb_scene(src_p, max_tex_dim=max_tex_dim)

    scene_meta: dict[str, Any] | None = None
    side_p = src_p.with_suffix(".scene.json")
    if side_p.is_file():
        try:
            sm = json.loads(side_p.read_text(encoding="utf-8"))
            if isinstance(sm, dict) and sm.get("actors"):
                scene_meta = sm
        except Exception:
            scene_meta = None

    if scene_meta is not None:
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
        anim_lbl = "Overview"
        views = [
            ("Front 30°", 0.0, 30.0, 0.92, 0, 0.0, None, None),
            ("3/4 34°", 38.0, 34.0, 0.88, 0, 0.0, None, None),
            ("Back 30°", 180.0, 30.0, 0.92, 0, 0.0, None, None),
            ("Overview 54°", 28.0, 54.0, 0.96, 0, 0.0, None, None),
        ]

    gpu = try_create_gpu_renderer(scene, width=panel_w, height=panel_h)
    backend = "GPU EGL" if gpu is not None else "CPU"
    try:
        panels: list[tuple[str, np.ndarray]] = []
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
    hdr = (
        f"WORLD INSPECT ({backend})  ·  {src_p.name}  ·  {audit['biome']} {b[0]:.0f}x{b[1]:.0f}x{b[2]:.0f}m  ·  "
        f"walk={audit['walkable_pct']}%  ·  water={audit['water_pct']}%  ·  pad_std={audit['spawn_flat_std_m']}m"
        f"{clr_txt}{bldg_txt}  ·  {elapsed_ms}ms  ·  {grade}"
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
        "elapsed_ms": elapsed_ms,
        "visible_meshes": len(scene.prims),
        "clip": anim_lbl,
        "audit": audit,
    }


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect & audit a world or composed scene GLB using our in-house 3D engine.")
    ap.add_argument("glb", help="Path to world or composed scene .glb")
    ap.add_argument("--clip", default="walk", help="Preferred animation clip substring for composed casts")
    ap.add_argument("--out", default="/tmp/world_inspect.jpg", help="Output contact-sheet path (.jpg/.png)")
    ap.add_argument("--json-out", default="", help="Optional JSON report path")
    ap.add_argument("--ansi", action="store_true", help="Emit rendered sheet straight into the terminal")
    ap.add_argument("--all-layers", action="store_true", help="Render every stacked actor layer without filtering")
    ap.add_argument("--audit-only", action="store_true", help="Print JSON QA metrics only without rendering")
    args = ap.parse_args(argv)

    if args.audit_only:
        print(json.dumps(audit_world_glb(args.glb), indent=2))
        return 0

    rep = inspect_world_glb(args.glb, args.out, clip_name=args.clip, all_layers=args.all_layers)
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
