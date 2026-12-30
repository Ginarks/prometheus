"""Blender-Native Per-Layer Cloth Sculpting & Collision Modifier Engine (`gintools/cloth_mod.py`).

Lets agents and users shape, relax, clear, collide-drape, tuck, or mask ANY named garment
or hair mesh layer inside a modular `.glb` character — without destructively merging meshes
or hand-editing vertices:

Collision & clearance modifiers:
  - `relax`      : Laplacian/smooth cloth relax (`factor=0.55,iterations=6`)
  - `inflate`    : Normal-axis clearance offset in millimeters (`mm=4.0`)
  - `shrinkwrap` : `OUTSIDE_SURFACE` conform onto any named layer (`target=Body,mm=5.0`)
  - `tuck`       : Tuck inner layer vertices cleanly inside an outer shell (`target=RangerHood,margin=0.009`)
  - `drape`      : Real Blender `CLOTH` sim with `COLLISION` (`colliders=Body;cargo_pants,frames=16,pin_top=0.14`)
  - `mask_under` : Delete occluded faces on an inner layer (`target=Body,dist=0.018`) — prevents poke-through!

Programmatic cloth sculpting modifiers:
  - `folds`      : Multi-harmonic vertical gravity pleats (`amp=0.018,freq=6.0`)
  - `flare`      : A-line bell flare toward bottom hem (`amount=0.16`)
  - `cinch`      : Smooth waist/cuff pinch (`amount=0.12,height=0.55`)
  - `billow`     : Gentle mid-garment volume puff (`amount=0.012`)

Usage (CLI via Blender):
    blender --background --python gintools/cloth_mod.py -- \
        --in /tmp/heroine_new_v10.glb --layer RangerCape \
        --ops "folds:amp=0.018,freq=5;drape:colliders=Body+cargo_pants,frames=16" \
        --out /tmp/heroine_new_v11.glb
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

SUPPORTED_OPS: tuple[str, ...] = (
    "relax",
    "inflate",
    "shrinkwrap",
    "tuck",
    "drape",
    "mask_under",
    "transfer_weights",
    "folds",
    "flare",
    "cinch",
    "billow",
)


def parse_ops_spec(ops_spec: str) -> list[tuple[str, dict[str, str]]]:
    """Parse `'folds:amp=0.02,freq=6;drape:colliders=Body+cargo_pants,frames=16'` into structured ops."""
    out: list[tuple[str, dict[str, str]]] = []
    for raw in (ops_spec or "").split(";"):
        tok = raw.strip()
        if not tok:
            continue
        if ":" in tok:
            op_name, arg_str = tok.split(":", 1)
            op_name = op_name.strip().lower()
            params: dict[str, str] = {}
            for kv in arg_str.split(","):
                kv = kv.strip()
                if not kv:
                    continue
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    params[k.strip().lower()] = v.strip()
                else:
                    # Positional target shorthand (`shrinkwrap:Body`, `mask_under:Body`, `tuck:RangerHood`)
                    params.setdefault("target", kv)
        else:
            op_name = tok.lower()
            params = {}
        if op_name not in SUPPORTED_OPS:
            raise ValueError(f"Unsupported cloth_mod op '{op_name}'. Expected one of: {', '.join(SUPPORTED_OPS)}")
        out.append((op_name, params))
    return out


def run_cloth_mod(
    in_glb: str | Path,
    layer: str,
    ops_spec: str,
    out_glb: str | Path | None = None,
    *,
    alpha_mode: str = "BLEND",
    timeout: int = 120,
) -> dict[str, Any]:
    """Invoke headless Blender to run `cloth_mod` ops on `layer` inside `in_glb`."""
    from gintools.hair_card_atlas import patch_glb_hair_alpha_mask

    inp = Path(in_glb)
    if not inp.is_file():
        raise FileNotFoundError(f"Input GLB not found: {inp}")
    parsed = parse_ops_spec(ops_spec)
    if not parsed:
        raise ValueError("No cloth_mod operations specified")
    outp = Path(out_glb) if out_glb else inp
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found in PATH")

    tmp_out = outp.with_suffix(".clothmod_tmp.glb") if outp.resolve() == inp.resolve() else outp
    proc = subprocess.run(
        [
            blender_bin,
            "--background",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            "--in",
            str(inp),
            "--layer",
            layer,
            "--ops",
            ops_spec,
            "--out",
            str(tmp_out),
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0 or not tmp_out.is_file():
        raise RuntimeError(f"cloth_mod failed: {(proc.stderr or proc.stdout)[-400:]}")
    if tmp_out.resolve() != outp.resolve():
        tmp_out.replace(outp)
    patch_glb_hair_alpha_mask(outp, cutoff=0.14, alpha_mode=alpha_mode)
    summary_line = next((ln for ln in reversed(proc.stdout.splitlines()) if "CLOTH_MOD_OK" in ln), "")
    if summary_line:
        try:
            payload = json.loads(summary_line.split("CLOTH_MOD_OK", 1)[1].strip())
            payload["out_glb"] = str(outp)
            return payload
        except Exception:
            pass
    return {"ok": True, "out_glb": str(outp), "layer": layer, "ops": [op for op, _ in parsed]}


def _find_obj(meshes: list[Any], name: str) -> Any | None:
    low = name.strip().lower()
    exact = next((o for o in meshes if o.name.lower() == low), None)
    if exact is not None:
        return exact
    return next((o for o in meshes if low in o.name.lower()), None)


def _apply_sculpt_verts(obj: Any, fn: Any) -> int:
    import mathutils

    mw = obj.matrix_world
    mwi = mw.inverted()
    pts = [mw @ v.co for v in obj.data.vertices]
    if not pts:
        return 0
    z_lo = min(p.z for p in pts)
    z_hi = max(p.z for p in pts)
    dz = max(1e-4, z_hi - z_lo)
    cx = sum(p.x for p in pts) / len(pts)
    cy = sum(p.y for p in pts) / len(pts)
    changed = 0
    for v, pw in zip(obj.data.vertices, pts):
        vt = (pw.z - z_lo) / dz  # 0 = hem, 1 = top
        npw = fn(pw, vt, cx, cy, z_lo, z_hi)
        if (npw - pw).length > 1e-6:
            v.co = mwi @ npw
            changed += 1
    obj.data.update()
    return changed


def _run_tuck(inner_obj: Any, outer_obj: Any, margin: float = 0.009) -> int:
    """Pull any `inner_obj` vertex that pokes outside `outer_obj`'s radial hull smoothly inside."""
    import mathutils

    o_mw = outer_obj.matrix_world
    o_pts = [o_mw @ v.co for v in outer_obj.data.vertices]
    if len(o_pts) < 8:
        return 0
    z_lo = min(p.z for p in o_pts)
    z_hi = max(p.z for p in o_pts)
    cx = sum(p.x for p in o_pts) / len(o_pts)
    cy = sum(p.y for p in o_pts) / len(o_pts)
    n_z, n_th = 16, 24
    # Build (z_bin, theta_bin) radial envelope from outer shell
    r_env = [[0.0 for _ in range(n_th)] for _ in range(n_z)]
    for p in o_pts:
        zi = min(n_z - 1, max(0, int((p.z - z_lo) / max(1e-5, z_hi - z_lo) * n_z)))
        ang = math.atan2(p.y - cy, p.x - cx)
        ti = int(((ang + math.pi) / (2.0 * math.pi)) * n_th) % n_th
        r = math.hypot(p.x - cx, p.y - cy)
        if r > r_env[zi][ti]:
            r_env[zi][ti] = r

    mw = inner_obj.matrix_world
    mwi = mw.inverted()
    tucked = 0
    for v in inner_obj.data.vertices:
        pw = mw @ v.co
        if pw.z < z_lo + 0.008 or pw.z > z_hi + 0.005:
            continue
        zi = min(n_z - 1, max(0, int((pw.z - z_lo) / max(1e-5, z_hi - z_lo) * n_z)))
        ang = math.atan2(pw.y - cy, pw.x - cx)
        ti = int(((ang + math.pi) / (2.0 * math.pi)) * n_th) % n_th
        r_max = r_env[zi][ti]
        if r_max <= 0.01:
            continue
        r_allow = max(0.012, r_max - margin)
        r_cur = math.hypot(pw.x - cx, pw.y - cy)
        if r_cur > r_allow:
            sc = (r_allow * 0.94) / r_cur
            v.co = mwi @ mathutils.Vector((cx + (pw.x - cx) * sc, cy + (pw.y - cy) * sc, pw.z))
            tucked += 1
    inner_obj.data.update()
    return tucked


def _run_mask_under(garment_obj: Any, target_obj: Any, dist: float = 0.018) -> int:
    """Delete occluded `target_obj` faces strictly underneath opaque `garment_obj` (game-engine trick!)."""
    import bmesh
    import mathutils
    from mathutils.bvhtree import BVHTree

    g_mw = garment_obj.matrix_world
    g_pts = [g_mw @ v.co for v in garment_obj.data.vertices]
    if not g_pts:
        return 0
    z_lo = min(p.z for p in g_pts) + 0.012
    z_hi = max(p.z for p in g_pts) - 0.012
    x_lo = min(p.x for p in g_pts) + 0.008
    x_hi = max(p.x for p in g_pts) - 0.008

    # Build BVH tree of garment in world space for fast exact proximity tests
    g_bm = bmesh.new()
    g_bm.from_mesh(garment_obj.data)
    g_bm.transform(g_mw)
    bvh = BVHTree.FromBMesh(g_bm)
    g_bm.free()

    t_mw = target_obj.matrix_world
    bm = bmesh.new()
    bm.from_mesh(target_obj.data)
    bm.faces.ensure_lookup_table()
    to_del = []
    for f in bm.faces:
        c = t_mw @ f.calc_center_median()
        if not (z_lo <= c.z <= z_hi and x_lo <= c.x <= x_hi):
            continue
        loc, _, _, d = bvh.find_nearest(c, dist)
        if loc is not None and d is not None and d <= dist:
            to_del.append(f)
    n_del = len(to_del)
    if n_del > 0 and n_del < len(bm.faces) - 8:
        bmesh.ops.delete(bm, geom=to_del, context="FACES")
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
        bm.to_mesh(target_obj.data)
        target_obj.data.update()
    bm.free()
    return n_del


def _run_drape(bpy: Any, obj: Any, colliders: list[Any], frames: int = 16, pin_top: float = 0.14) -> dict[str, Any]:
    """Run real headless Blender `CLOTH` simulation pinned along upper rim against `COLLISION` bodies."""
    pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    z_lo = min(p.z for p in pts)
    z_hi = max(p.z for p in pts)
    dz = max(1e-4, z_hi - z_lo)
    pin_z = z_hi - max(0.02, min(0.50, pin_top)) * dz

    vg = obj.vertex_groups.get("ClothPin") or obj.vertex_groups.new(name="ClothPin")
    pinned = 0
    for v, p in zip(obj.data.vertices, pts):
        if p.z >= pin_z:
            vg.add([v.index], 1.0, "REPLACE")
            pinned += 1

    # Add temporary Collision modifiers to colliders
    added_col = []
    for col_o in colliders:
        cm = col_o.modifiers.new("TmpClothCol", "COLLISION")
        col_o.collision.thickness_outer = 0.008
        col_o.collision.thickness_inner = 0.004
        col_o.collision.damping = 0.55
        added_col.append((col_o, cm))

    cl = obj.modifiers.new("TmpClothSim", "CLOTH")
    cl.settings.quality = 6
    cl.settings.mass = 0.35
    cl.settings.tension_stiffness = 18.0
    cl.settings.compression_stiffness = 12.0
    cl.settings.bending_stiffness = 1.2
    cl.settings.air_damping = 1.8
    cl.settings.vertex_group_mass = vg.name
    cl.collision_settings.use_collision = True
    cl.collision_settings.distance_min = 0.008
    cl.collision_settings.use_self_collision = False
    cl.point_cache.frame_start = 1
    cl.point_cache.frame_end = max(2, int(frames))

    sc = bpy.context.scene
    sc.frame_start = 1
    sc.frame_end = max(2, int(frames))
    for fr in range(1, sc.frame_end + 1):
        sc.frame_set(fr)

    # Bake evaluated draped geometry back onto `obj` cleanly!
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=cl.name)

    for col_o, cm in added_col:
        col_o.modifiers.remove(cm)
    sc.frame_set(1)
    return {"frames": sc.frame_end, "pinned_verts": pinned, "colliders": [c.name for c in colliders]}


def _run_in_blender() -> int:
    import bpy
    import mathutils

    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--layer", required=True)
    p.add_argument("--ops", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    ops = parse_ops_spec(args.ops)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=args.inp)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    obj = _find_obj(meshes, args.layer)
    if obj is None:
        raise RuntimeError(f"Layer '{args.layer}' not found; available: {[m.name for m in meshes]}")

    # Ensure clean world scale/rotation before modifying
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    log: list[dict[str, Any]] = []
    for op_name, params in ops:
        if op_name == "relax":
            sm = obj.modifiers.new("Relax", "SMOOTH")
            sm.factor = float(params.get("factor", 0.55))
            sm.iterations = int(params.get("iterations", 6))
            bpy.ops.object.modifier_apply(modifier=sm.name)
            log.append({"op": op_name, "factor": sm.factor, "iterations": sm.iterations})
        elif op_name == "inflate":
            mm = float(params.get("mm", 4.0))
            dm = obj.modifiers.new("Inflate", "DISPLACE")
            dm.strength = mm * 0.001
            dm.mid_level = 0.0
            bpy.ops.object.modifier_apply(modifier=dm.name)
            log.append({"op": op_name, "mm": mm})
        elif op_name == "shrinkwrap":
            tgt = _find_obj(meshes, params.get("target", "Body"))
            if tgt is None:
                log.append({"op": op_name, "skipped": "target not found"})
                continue
            mm = float(params.get("mm", 5.0))
            sw = obj.modifiers.new("Wrap", "SHRINKWRAP")
            sw.target = tgt
            sw.wrap_method = "NEAREST_SURFACEPOINT"
            sw.wrap_mode = "OUTSIDE_SURFACE"
            sw.offset = mm * 0.001
            bpy.ops.object.modifier_apply(modifier=sw.name)
            log.append({"op": op_name, "target": tgt.name, "mm": mm})
        elif op_name == "tuck":
            tgt = _find_obj(meshes, params.get("target", "RangerHood"))
            if tgt is None:
                log.append({"op": op_name, "skipped": "target not found"})
                continue
            margin = float(params.get("margin", 0.009))
            n = _run_tuck(obj, tgt, margin=margin)
            log.append({"op": op_name, "target": tgt.name, "tucked_verts": n})
        elif op_name == "mask_under":
            tgt = _find_obj(meshes, params.get("target", "Body"))
            if tgt is None:
                log.append({"op": op_name, "skipped": "target not found"})
                continue
            dist = float(params.get("dist", 0.018))
            n_del = _run_mask_under(obj, tgt, dist=dist)
            log.append({"op": op_name, "target": tgt.name, "deleted_faces": n_del})
        elif op_name == "transfer_weights":
            tgt = _find_obj(meshes, params.get("target", "Body"))
            arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
            if tgt is None or arm is None:
                log.append({"op": op_name, "skipped": "target body or armature not found"})
                continue
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            dt = obj.modifiers.new("AutoWeightTransfer", "DATA_TRANSFER")
            dt.object = tgt
            dt.use_vert_data = True
            dt.data_types_verts = {"VGROUP"}
            dt.vert_mapping = "NEAREST_FACE_INTERPOLATED"
            bpy.ops.object.datalayout_transfer(modifier=dt.name)
            bpy.ops.object.modifier_apply(modifier=dt.name)
            obj.select_set(True)
            arm.select_set(True)
            bpy.context.view_layer.objects.active = arm
            bpy.ops.object.parent_set(type="ARMATURE_EMPTY")
            if not any(m.type == "ARMATURE" for m in obj.modifiers):
                am = obj.modifiers.new("Armature", "ARMATURE")
                am.object = arm
            log.append({"op": op_name, "target": tgt.name, "armature": arm.name})
        elif op_name == "folds":
            amp = float(params.get("amp", 0.016))
            freq = float(params.get("freq", 6.0))
            n = _apply_sculpt_verts(
                obj,
                lambda pw, vt, cx, cy, z0, z1: mathutils.Vector((
                    pw.x,
                    pw.y + amp * ((1.0 - vt) ** 0.78) * math.sin(freq * math.pi * (pw.x / 0.28 + 0.5)),
                    pw.z,
                )),
            )
            log.append({"op": op_name, "amp": amp, "freq": freq, "verts": n})
        elif op_name == "flare":
            amt = float(params.get("amount", 0.16))
            n = _apply_sculpt_verts(
                obj,
                lambda pw, vt, cx, cy, z0, z1: mathutils.Vector((
                    cx + (pw.x - cx) * (1.0 + amt * ((1.0 - vt) ** 1.15)),
                    cy + (pw.y - cy) * (1.0 + 0.65 * amt * ((1.0 - vt) ** 1.15)),
                    pw.z,
                )),
            )
            log.append({"op": op_name, "amount": amt, "verts": n})
        elif op_name == "cinch":
            amt = float(params.get("amount", 0.12))
            h = float(params.get("height", 0.55))
            n = _apply_sculpt_verts(
                obj,
                lambda pw, vt, cx, cy, z0, z1: mathutils.Vector((
                    cx + (pw.x - cx) * (1.0 - amt * math.exp(-(((vt - h) / 0.20) ** 2))),
                    cy + (pw.y - cy) * (1.0 - amt * math.exp(-(((vt - h) / 0.20) ** 2))),
                    pw.z,
                )),
            )
            log.append({"op": op_name, "amount": amt, "height": h, "verts": n})
        elif op_name == "billow":
            amt = float(params.get("amount", 0.012))
            n = _apply_sculpt_verts(
                obj,
                lambda pw, vt, cx, cy, z0, z1: mathutils.Vector((
                    cx + (pw.x - cx) + amt * math.sin(math.pi * vt) * ((pw.x - cx) / max(0.05, math.hypot(pw.x - cx, pw.y - cy))),
                    cy + (pw.y - cy) + amt * math.sin(math.pi * vt) * ((pw.y - cy) / max(0.05, math.hypot(pw.x - cx, pw.y - cy))),
                    pw.z,
                )),
            )
            log.append({"op": op_name, "amount": amt, "verts": n})
        elif op_name == "drape":
            col_names = [c.strip() for c in params.get("colliders", "Body").replace("+", ";").split(";") if c.strip()]
            col_objs = [o for o in (_find_obj(meshes, nm) for nm in col_names) if o is not None and o != obj]
            info = _run_drape(
                bpy,
                obj,
                col_objs,
                frames=int(params.get("frames", 16)),
                pin_top=float(params.get("pin_top", 0.14)),
            )
            log.append({"op": op_name, **info})

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.shade_smooth()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_p),
        export_format="GLB",
        export_yup=True,
        export_apply=True,
    )
    print("CLOTH_MOD_OK", json.dumps({"ok": True, "layer": obj.name, "ops": log}))
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_in_blender())
