"""Hybrid Sculpted Outfit + Crisp MPFB2 Head/Eyes/Hair/Hands + Pure-LBS Auto-Rig Assembler (`gintools/hybrid_outfit.py`).

Combines the best proven open-source patterns from our 3D research:
  - AI/artist sculpted mesh (`gen_3d` / Hunyuan3D / TRELLIS.2) = clothes, armor, cloak, boots, straps
  - MPFB2 + CC0 = high-res `2048x2048` PBR head, eyes, brows, lashes, tucked hair & skeleton
  - `aigengame/BYORig` (MIT) Pure-LBS `KDTree` weight sync (`<= 4` normalized bone influences,
    `use_deform_preserve_volume=False`) for 1:1 Godot/Unity/Unreal/Three.js deformation parity!

Usage:
    blender --background --python gintools/hybrid_outfit.py -- \
        --outfit /tmp/prom_hard_test/heroine_v4_FINAL.glb \
        --hero /tmp/elena_v8_eyes.glb \
        --rig-from /tmp/elena_rigged_base.glb \
        --out /tmp/hybrid_v14_rigged.glb \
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
    rig_from_glb: str | Path | None = None,
    swap_hands: bool = True,
    head_scale: float = 0.99,
    alpha_mode: str = "BLEND",
    timeout: int = 120,
) -> dict[str, Any]:
    """Invoke headless Blender to assemble a modular (and optionally rigged!) hybrid character GLB."""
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
    if rig_from_glb:
        cmd.extend(["--rig-from", str(rig_from_glb)])
    if swap_hands:
        cmd.append("--swap-hands")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"hybrid_outfit failed: {(proc.stderr or proc.stdout)[-400:]}")
    patch_glb_hair_alpha_mask(out_p, cutoff=0.14, alpha_mode=alpha_mode)
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if "HYBRID_OUTFIT_OK" in ln), "")
    if line:
        try:
            return json.loads(line.split("HYBRID_OUTFIT_OK", 1)[1].strip())
        except Exception:
            pass
    return {"ok": True, "out": str(out_p)}


def _make_glove_leather_mat(bpy: Any) -> Any:
    mat = bpy.data.materials.new("Hybrid_GloveLeather")
    mat.use_nodes = True
    mat.use_backface_culling = False
    bs = mat.node_tree.nodes.get("Principled BSDF")
    if bs is not None:
        bs.inputs["Base Color"].default_value = (0.095, 0.036, 0.015, 1.0)
        bs.inputs["Metallic"].default_value = 0.04
        bs.inputs["Roughness"].default_value = 0.50
    return mat


def _tint_outfit_hands_leather(outfit: Any, o_min_z: float, o_h: float, mat_leather: Any) -> int:
    """Assign rich cognac-espresso leather PBR material to bare pale AI hand faces outside wrist cuffs."""
    outfit.data.materials.append(mat_leather)
    slot_idx = len(outfit.data.materials) - 1
    arm_pts = [v.co for v in outfit.data.vertices if v.co.z >= o_min_z + 0.65 * o_h and abs(v.co.x) > 0.45]
    max_x = max((abs(p.x) for p in arm_pts), default=0.82)
    wrist_x = max_x * 0.775
    painted = 0
    for poly in outfit.data.polygons:
        c = poly.center
        if c.z >= o_min_z + 0.66 * o_h and abs(c.x) >= wrist_x:
            poly.material_index = slot_idx
            painted += 1
    return painted


def _sync_weights_kdtree(bpy: Any, target_obj: Any, source_obj: Any, armature_obj: Any, *, max_influences: int = 4, rigid_bone: str = "") -> int:
    """Pure-LBS KDTree weight sync (`BYORig` MIT pattern): <= 4 normalized influences + Preserve Volume OFF."""
    from mathutils.kdtree import KDTree

    bpy.context.view_layer.update()
    # Rigid head attachments (Eyes, Brows, Lashes) lock cleanly 100% to `head` bone so eyes never warp!
    if rigid_bone:
        target_obj.vertex_groups.clear()
        bone_name = next((b.name for b in armature_obj.data.bones if b.name.lower() == rigid_bone.lower()), "")
        if not bone_name:
            bone_name = next((b.name for b in armature_obj.data.bones if "head" in b.name.lower()), "")
        if bone_name:
            vg = target_obj.vertex_groups.new(name=bone_name)
            vg.add(list(range(len(target_obj.data.vertices))), 1.0, "REPLACE")
        target_obj.parent = armature_obj
        am = target_obj.modifiers.get("Armature") or target_obj.modifiers.new("Armature", "ARMATURE")
        am.object = armature_obj
        am.use_deform_preserve_volume = False
        return len(target_obj.data.vertices)

    s_mw = source_obj.matrix_world
    s_verts = source_obj.data.vertices
    kd = KDTree(len(s_verts))
    for i, v in enumerate(s_verts):
        kd.insert(s_mw @ v.co, i)
    kd.balance()

    src_names = {g.index: g.name for g in source_obj.vertex_groups}
    target_obj.vertex_groups.clear()
    tgt_groups: dict[str, Any] = {}

    t_mw = target_obj.matrix_world
    bound = 0
    for tv in target_obj.data.vertices:
        pw = t_mw @ tv.co
        # Smooth inverse-distance blend across 3 nearest donor vertices (zero stepped joint seams!)
        hits = kd.find_n(pw, 3)
        acc: dict[str, float] = {}
        for _, si, dist in hits:
            w_src = 1.0 / max(1e-4, dist + 0.002)
            for g in s_verts[si].groups:
                gn = src_names.get(g.group)
                if gn and g.weight > 1e-4:
                    acc[gn] = acc.get(gn, 0.0) + float(g.weight) * w_src
        if not acc:
            continue
        top = sorted(acc.items(), key=lambda kv: kv[1], reverse=True)[:max_influences]
        tot = sum(w for _, w in top) or 1.0
        for gn, w in top:
            vg = tgt_groups.get(gn)
            if vg is None:
                vg = target_obj.vertex_groups.new(name=gn)
                tgt_groups[gn] = vg
            vg.add([tv.index], w / tot, "REPLACE")
        bound += 1

    target_obj.parent = armature_obj
    am = target_obj.modifiers.get("Armature") or target_obj.modifiers.new("Armature", "ARMATURE")
    am.object = armature_obj
    am.use_deform_preserve_volume = False
    return bound


def _detect_hood(outfit: Any, o_min_z: float, o_h: float) -> bool:
    """Detect whether sculpted outfit wears a hood/helmet over the head crown & sides."""
    crown_pts = [v.co for v in outfit.data.vertices if v.co.z >= o_min_z + 0.90 * o_h and abs(v.co.x) <= 0.14]
    if not crown_pts:
        return False
    # Hooded characters have wider/deeper outer mass enveloping the crown (`y > 0.02` & `|x| > 0.085`)
    wide_crown = sum(1 for p in crown_pts if abs(p.x) > 0.085 or p.y > 0.04)
    return wide_crown >= 80


def _run_in_blender() -> int:
    import bmesh
    import bpy
    import mathutils

    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--outfit", required=True)
    p.add_argument("--hero", required=True)
    p.add_argument("--rig-from", default="", help="Optional rigged MPFB2 GLB donating 53-bone game_engine skeleton + Pure-LBS weights.")
    p.add_argument("--out", required=True)
    p.add_argument("--head-scale", type=float, default=0.99)
    p.add_argument("--swap-hands", action="store_true")
    args = p.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)

    # 1) Import sculpted AI/artist outfit GLB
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
    has_hood = _detect_hood(outfit, o_min_z, o_h)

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

    e_bb = [eyes.matrix_world @ mathutils.Vector(c) for c in eyes.bound_box]
    h_eye_z = 0.5 * (min(v.z for v in e_bb) + max(v.z for v in e_bb))
    h_eye_y = min(v.y for v in e_bb)

    o_head_pts = [v.co for v in outfit.data.vertices if v.co.z >= o_min_z + 0.80 * o_h and abs(v.co.x) <= 0.12]
    o_front_y = min(v.y for v in o_head_pts) if o_head_pts else -0.14
    o_eye_z = o_min_z + 0.888 * o_h
    o_chin_z = o_min_z + 0.832 * o_h
    o_brow_z = o_min_z + 0.922 * o_h

    # Carve blurry AI face oval (tighter when hooded, full head cavity when unhooded!)
    bm = bmesh.new()
    bm.from_mesh(outfit.data)
    bm.faces.ensure_lookup_table()
    to_del = []
    for f in bm.faces:
        c = f.calc_center_median()
        if has_hood:
            in_face = c.y < (o_front_y + 0.118) and ((c.x / 0.074) ** 2 + ((c.z - (o_eye_z - 0.014)) / 0.082) ** 2) < 1.0
            in_neck = c.y < (o_front_y + 0.110) and abs(c.x) < 0.058 and (o_chin_z - 0.068 <= c.z <= o_chin_z + 0.012)
        else:
            in_face = c.z >= (o_chin_z - 0.018) and abs(c.x) < 0.16
            in_neck = False
        if in_face or in_neck:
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
    h_keep_z = h_eye_z - 0.215
    del_body = [f for f in bm_h.faces if (body.matrix_world @ f.calc_center_median()).z < h_keep_z or abs((body.matrix_world @ f.calc_center_median()).x) > 0.125]
    bmesh.ops.delete(bm_h, geom=del_body, context="FACES")
    loose_h = [v for v in bm_h.verts if not v.link_faces]
    if loose_h:
        bmesh.ops.delete(bm_h, geom=loose_h, context="VERTS")
    bm_h.to_mesh(body.data)
    bm_h.free()
    body.name = "Head"
    body.data.name = "Head"

    keep_hero = {body, eyes, *brows, *lashes, *hairs}
    for o in list(hero_objs):
        if o not in keep_hero:
            bpy.data.objects.remove(o, do_unlink=True)

    # Align crisp MPFB2 Head+Eyes+Brows+Lashes+Hair snugly inside sculpted hood/collar!
    sc = float(args.head_scale)
    target_eye_y = o_front_y + (0.030 if has_hood else 0.018)
    shift = mathutils.Vector((0.0, target_eye_y - h_eye_y * sc, o_eye_z - h_eye_z * sc))
    for o in keep_hero:
        o.scale = (o.scale.x * sc, o.scale.y * sc, o.scale.z * sc)
        o.location = (o.location.x * sc + shift.x, o.location.y * sc + shift.y, o.location.z * sc + shift.z)

    bpy.context.view_layer.update()
    tucked = 0
    if has_hood:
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

    # Optional Pure-LBS Rigging & KDTree Weight Sync (`--rig-from <rigged_mpfb.glb>`)!
    arm_out = None
    rig_bones = 0
    weight_counts: dict[str, int] = {}
    if args.rig_from and Path(args.rig_from).is_file():
        before_r = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=args.rig_from)
        rig_objs = [o for o in bpy.data.objects if o not in before_r]
        arm_out = next((o for o in rig_objs if o.type == "ARMATURE"), None)
        donor = next((o for o in rig_objs if o.type == "MESH" and ("base" in o.name.lower() or "body" in o.name.lower()) and len(o.vertex_groups) > 0), None)
        if arm_out is not None and donor is not None:
            # Align donor rig vertically to match `SculptedOutfit`'s real ground-to-crown height!
            d_bb = [donor.matrix_world @ mathutils.Vector(c) for c in donor.bound_box]
            d_min_z = min(v.z for v in d_bb)
            d_h = max(0.5, max(v.z for v in d_bb) - d_min_z)
            r_sc = o_h / d_h
            arm_out.scale = (arm_out.scale.x * r_sc, arm_out.scale.y * r_sc, arm_out.scale.z * r_sc)
            arm_out.location = (arm_out.location.x, arm_out.location.y, arm_out.location.z + (o_min_z - d_min_z * r_sc))
            bpy.context.view_layer.update()

            # Apply transform cleanly onto kept static meshes before binding to armature
            for o in (outfit, *keep_hero):
                bpy.ops.object.select_all(action="DESELECT")
                o.select_set(True)
                bpy.context.view_layer.objects.active = o
                bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

            # Weight-sync every layer cleanly (`<= 4` normalized Pure-LBS influences!)
            weight_counts[outfit.name] = _sync_weights_kdtree(bpy, outfit, donor, arm_out, max_influences=4)
            weight_counts[body.name] = _sync_weights_kdtree(bpy, body, donor, arm_out, max_influences=4)
            for rigid_o in (eyes, *brows, *lashes):
                weight_counts[rigid_o.name] = _sync_weights_kdtree(bpy, rigid_o, donor, arm_out, rigid_bone="head")
            for ho in hairs:
                weight_counts[ho.name] = _sync_weights_kdtree(bpy, ho, donor, arm_out, max_influences=4)

            rig_bones = len(arm_out.data.bones)
            # Remove all temporary donor meshes (keep only the clean aligned Armature!)
            for ro in rig_objs:
                if ro != arm_out:
                    bpy.data.objects.remove(ro, do_unlink=True)

    for o in (outfit, *keep_hero):
        for pf in o.data.polygons:
            pf.use_smooth = True

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_p),
        export_format="GLB",
        export_yup=True,
        export_apply=(arm_out is None),
        export_skins=(arm_out is not None),
    )
    print("HYBRID_OUTFIT_OK", json.dumps({
        "ok": True,
        "out": str(out_p),
        "has_hood": has_hood,
        "carved_faces": carved_faces,
        "gloved_faces": gloved_faces,
        "tucked_hair_verts": tucked,
        "rig_bones": rig_bones,
        "weight_counts": weight_counts,
        "layers": [o.name for o in (outfit, *keep_hero)],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_in_blender())
