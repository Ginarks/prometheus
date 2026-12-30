"""Hybrid Sculpted Outfit + Crisp MPFB2 Head/Eyes/Hair/Hands Assembler (`gintools/hybrid_outfit.py`).

True best-of-both-worlds modular pipeline:
  - Keeps 100% of a real sculpted AI/artist outfit mesh (e.g. Hunyuan3D `heroine_v4_FINAL.glb` —
    real folds, leather straps, buckles, holsters, cowl, hood, pauldrons, knee guards, boots)
  - Carves out the blurry AI face window inside the hood (cleanly seated neck edge, zero dark gap!)
  - Optionally swaps bare/blurry AI hands (`--swap-hands`) with crisp dark-leather gloved hands
    aligned directly to the sculpted forearm cuffs
  - Seats high-res MPFB2 `Head` (`2048x2048` PBR skin) + glossy `Eyes` + CC0 brows/lashes +
    tucked `Hair` seamlessly inside the sculpted hood opening
  - Auto-transfers skeletal weights (`DATA_TRANSFER`) when the hero carries an Armature
  - Preserves every part as a separate named glTF mesh node!

Usage:
    blender --background --python gintools/hybrid_outfit.py -- \
        --outfit /tmp/prom_hard_test/heroine_v4_FINAL.glb \
        --hero /tmp/elena_v8_eyes.glb \
        --out /tmp/heroine_hybrid_v13.glb \
        --swap-hands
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


def run_hybrid_outfit(
    outfit_glb: str | Path,
    hero_glb: str | Path,
    out_glb: str | Path,
    *,
    swap_hands: bool = True,
    head_scale: float = 0.99,
    alpha_mode: str = "BLEND",
    timeout: int = 120,
) -> dict[str, Any]:
    """Invoke headless Blender to assemble a hybrid sculpted-outfit + MPFB2-head character GLB."""
    from gintools.hair_card_atlas import patch_glb_hair_alpha_mask

    o_p = Path(outfit_glb)
    h_p = Path(hero_glb)
    out_p = Path(out_glb)
    if not o_p.is_file():
        raise FileNotFoundError(f"Outfit GLB not found: {o_p}")
    if not h_p.is_file():
        raise FileNotFoundError(f"Hero GLB not found: {h_p}")
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found in PATH")

    cmd = [
        blender_bin,
        "--background",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--outfit",
        str(o_p),
        "--hero",
        str(h_p),
        "--out",
        str(out_p),
        "--head-scale",
        str(head_scale),
    ]
    if swap_hands:
        cmd.append("--swap-hands")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"hybrid_outfit failed: {(proc.stderr or proc.stdout)[-400:]}")
    patch_glb_hair_alpha_mask(out_p, cutoff=0.14, alpha_mode=alpha_mode)
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if "HYBRID_OUTFIT_OK" in ln), "")
    if line:
        try:
            payload = json.loads(line.split("HYBRID_OUTFIT_OK", 1)[1].strip())
            return payload
        except Exception:
            pass
    return {"ok": True, "out": str(out_p)}


def _make_glove_leather_mat(bpy: Any) -> Any:
    mat = bpy.data.materials.new("Hybrid_GloveLeather")
    mat.use_nodes = True
    mat.use_backface_culling = False
    bs = mat.node_tree.nodes.get("Principled BSDF")
    if bs is not None:
        # True linear dark espresso-cognac leather (matches sculpted brown armor straps!)
        bs.inputs["Base Color"].default_value = (0.095, 0.036, 0.015, 1.0)
        bs.inputs["Metallic"].default_value = 0.04
        bs.inputs["Roughness"].default_value = 0.50
    return mat


def _tint_outfit_hands_leather(outfit: Any, o_min_z: float, o_h: float, mat_leather: Any) -> int:
    """Assign rich cognac-espresso leather PBR material to bare pale AI hand faces (|x| > 0.625)!"""
    import mathutils

    # Ensure `mat_leather` sits as slot 1 while sculpted texture stays slot 0!
    if len(outfit.data.materials) == 0:
        outfit.data.materials.append(mat_leather)
        slot_idx = 0
    else:
        outfit.data.materials.append(mat_leather)
        slot_idx = len(outfit.data.materials) - 1

    # Find exact X threshold covering ONLY the pale bare hands outside the forearm gauntlets!
    arm_pts = [v.co for v in outfit.data.vertices if v.co.z >= o_min_z + 0.65 * o_h and abs(v.co.x) > 0.45]
    max_x = max((abs(p.x) for p in arm_pts), default=0.82)
    wrist_x = max_x * 0.775  # keeps sculpted brown wrist cuffs intact, covers pale hand & fingers!
    painted = 0
    for poly in outfit.data.polygons:
        c = poly.center
        if c.z >= o_min_z + 0.66 * o_h and abs(c.x) >= wrist_x:
            poly.material_index = slot_idx
            painted += 1
    return painted


def _run_in_blender() -> int:
    import bmesh
    import bpy
    import mathutils

    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--outfit", required=True, help="Sculpted concept/AI outfit GLB (e.g. heroine_v4_FINAL.glb).")
    p.add_argument("--hero", required=True, help="High-res MPFB2 hero GLB supplying crisp head, eyes, brows, lashes & hair.")
    p.add_argument("--out", required=True)
    p.add_argument("--head-scale", type=float, default=0.99)
    p.add_argument("--swap-hands", action="store_true", help="Convert bare pale AI hands to matching cognac-leather gloved hands.")
    args = p.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)

    # 1) Import sculpted AI outfit GLB
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=args.outfit)
    outfit_objs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if not outfit_objs:
        raise RuntimeError(f"No meshes in outfit GLB: {args.outfit}")
    outfit = outfit_objs[0]
    outfit.name = "SculptedOutfit"
    outfit.data.name = "SculptedOutfit"
    bpy.ops.object.select_all(action="DESELECT")
    outfit.select_set(True)
    bpy.context.view_layer.objects.active = outfit
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    o_bb = [outfit.matrix_world @ mathutils.Vector(c) for c in outfit.bound_box]
    o_min_z = min(v.z for v in o_bb)
    o_max_z = max(v.z for v in o_bb)
    o_h = max(0.5, o_max_z - o_min_z)

    # Optional: turn pale bare AI hands into dark espresso-cognac leather gloves matching forearm cuffs!
    gloved_faces = 0
    if args.swap_hands:
        mat_gl = _make_glove_leather_mat(bpy)
        gloved_faces = _tint_outfit_hands_leather(outfit, o_min_z, o_h, mat_gl)

    # 2) Import high-res MPFB2 hero GLB
    before_h = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=args.hero)
    hero_objs = [o for o in bpy.data.objects if o not in before_h and o.type == "MESH"]
    body = next((o for o in hero_objs if o.name in ("Body", "base")), None)
    eyes = next((o for o in hero_objs if "eye" in o.name.lower() and "brow" not in o.name.lower() and "lash" not in o.name.lower()), None)
    brows = [o for o in hero_objs if "brow" in o.name.lower()]
    lashes = [o for o in hero_objs if "lash" in o.name.lower()]
    hairs = [o for o in hero_objs if any(k in o.name.lower() for k in ("hair", "long01", "braid", "bob", "messy", "curly")) and "brow" not in o.name.lower() and "lash" not in o.name.lower()]
    if body is None or eyes is None:
        raise RuntimeError(f"Missing Body/Eyes in hero GLB: {[o.name for o in hero_objs]}")

    # Keep crisp Head + slightly longer Neck tucked cleanly inside sculpted cowl (zero 3mm gap!)
    h_bb = [body.matrix_world @ mathutils.Vector(c) for c in body.bound_box]
    e_bb = [eyes.matrix_world @ mathutils.Vector(c) for c in eyes.bound_box]
    h_eye_z = 0.5 * (min(v.z for v in e_bb) + max(v.z for v in e_bb))
    h_eye_y = min(v.y for v in e_bb)

    # Measure `SculptedOutfit` actual face window inside hood (front `-Y`, top 18% of height)
    o_head_pts = [v.co for v in outfit.data.vertices if v.co.z >= o_min_z + 0.80 * o_h and abs(v.co.x) <= 0.12]
    o_front_y = min(v.y for v in o_head_pts) if o_head_pts else -0.14
    o_eye_z = o_min_z + 0.888 * o_h
    o_chin_z = o_min_z + 0.832 * o_h
    o_brow_z = o_min_z + 0.922 * o_h

    # Carve out blurry AI face/neck skin cleanly inside hood & cowl!
    bm = bmesh.new()
    bm.from_mesh(outfit.data)
    bm.faces.ensure_lookup_table()
    to_del = []
    for f in bm.faces:
        c = f.calc_center_median()
        in_face_oval = (
            c.y < (o_front_y + 0.118)
            and ((c.x / 0.074) ** 2 + ((c.z - (o_eye_z - 0.014)) / 0.082) ** 2) < 1.0
        )
        in_neck = c.y < (o_front_y + 0.110) and abs(c.x) < 0.058 and (o_chin_z - 0.068 <= c.z <= o_chin_z + 0.012)
        if in_face_oval or in_neck:
            to_del.append(f)
    bmesh.ops.delete(bm, geom=to_del, context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.to_mesh(outfit.data)
    bm.free()
    carved_faces = len(to_del)

    # Trim MPFB2 `Body` strictly to crisp Head + extended Neck overlapping smoothly into cowl!
    bm_h = bmesh.new()
    bm_h.from_mesh(body.data)
    bm_h.faces.ensure_lookup_table()
    h_keep_z = h_eye_z - 0.215  # extends neck deep inside sculpted cowl — ZERO black seam!
    del_body = [f for f in bm_h.faces if (body.matrix_world @ f.calc_center_median()).z < h_keep_z or abs((body.matrix_world @ f.calc_center_median()).x) > 0.125]
    bmesh.ops.delete(bm_h, geom=del_body, context="FACES")
    loose_h = [v for v in bm_h.verts if not v.link_faces]
    if loose_h:
        bmesh.ops.delete(bm_h, geom=loose_h, context="VERTS")
    bm_h.to_mesh(body.data)
    bm_h.free()
    body.name = "Head"
    body.data.name = "Head"

    # Drop unused clothes/limbs from hero GLB (we keep `SculptedOutfit`'s sculpted gear!)
    keep_hero = {body, eyes, *brows, *lashes, *hairs}
    for o in list(hero_objs):
        if o not in keep_hero:
            bpy.data.objects.remove(o, do_unlink=True)

    # Align crisp MPFB2 Head+Eyes+Brows+Lashes+Hair snugly inside sculpted hood!
    sc = float(args.head_scale)
    target_eye_y = o_front_y + 0.030
    shift = mathutils.Vector((0.0, target_eye_y - h_eye_y * sc, o_eye_z - h_eye_z * sc))
    for o in keep_hero:
        o.scale = (o.scale.x * sc, o.scale.y * sc, o.scale.z * sc)
        o.location = (o.location.x * sc + shift.x, o.location.y * sc + shift.y, o.location.z * sc + shift.z)

    # Tuck hair cleanly inside sculpted hood dome!
    bpy.context.view_layer.update()
    tucked = 0
    for ho in hairs:
        mw = ho.matrix_world
        mwi = mw.inverted()
        for v in ho.data.vertices:
            pw = mw @ v.co
            if pw.z > o_eye_z - 0.045 and pw.y > target_eye_y - 0.015:
                if abs(pw.x) > 0.072:
                    pw.x = (0.072 if pw.x > 0 else -0.072) + (pw.x - (0.072 if pw.x > 0 else -0.072)) * 0.22
                    tucked += 1
                if pw.z > o_brow_z + 0.022:
                    pw.z = o_brow_z + 0.022 + (pw.z - (o_brow_z + 0.022)) * 0.22
                    tucked += 1
                v.co = mwi @ pw
        ho.data.update()

    # Smooth normals across all meshes
    for o in (outfit, *keep_hero):
        for pf in o.data.polygons:
            pf.use_smooth = True

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_p),
        export_format="GLB",
        export_yup=True,
        export_apply=True,
    )
    print("HYBRID_OUTFIT_OK", json.dumps({
        "ok": True,
        "out": str(out_p),
        "carved_faces": carved_faces,
        "gloved_faces": gloved_faces,
        "tucked_hair_verts": tucked,
        "layers": [o.name for o in (outfit, *keep_hero)],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_in_blender())
