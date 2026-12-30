"""Hybrid Sculpted Outfit + Crisp MPFB2 Head/Eyes/Hair Assembler (`gintools/hybrid_outfit.py`).

Combines the best of both worlds:
  - Keeps 100% of a sculpted AI/artist outfit mesh (e.g. Hunyuan3D `heroine_v4_FINAL.glb` — real
    wrinkles, layered leather straps, buckles, holsters, sculpted hood, cloak & boots)
  - Carves out the blurry AI face window inside the hood
  - Seats a crisp, high-res MPFB2 head (`2048x2048` PBR skin + emerald/hazel Eyes + CC0 brows +
    CC0 lashes + sculpted hair) seamlessly inside the sculpted hood opening!
  - Preserves every part as its own separate named glTF mesh node (`SculptedOutfit`, `Head`,
    `Eyes`, `Brows`, `Lashes`, `Hair`).

Usage:
    blender --background --python gintools/hybrid_outfit.py -- \
        --outfit /tmp/prom_hard_test/heroine_v4_FINAL.glb \
        --hero /tmp/elena_v8_eyes.glb \
        --out /tmp/heroine_hybrid_v12.glb
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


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
    bpy.ops.object.select_all(action="DESELECT")
    outfit.select_set(True)
    bpy.context.view_layer.objects.active = outfit
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    o_bb = [outfit.matrix_world @ mathutils.Vector(c) for c in outfit.bound_box]
    o_min_z = min(v.z for v in o_bb)
    o_max_z = max(v.z for v in o_bb)
    o_h = max(0.5, o_max_z - o_min_z)

    # 2) Import high-res MPFB2 hero GLB
    before_h = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=args.hero)
    hero_objs = [o for o in bpy.data.objects if o not in before_h and o.type == "MESH"]
    body = next((o for o in hero_objs if o.name in ("Body", "base")), None)
    eyes = next((o for o in hero_objs if "eye" in o.name.lower() and "brow" not in o.name.lower() and "lash" not in o.name.lower()), None)
    brows = [o for o in hero_objs if "brow" in o.name.lower()]
    lashes = [o for o in hero_objs if "lash" in o.name.lower()]
    hairs = [o for o in hero_objs if any(k in o.name.lower() for k in ("hair", "long01", "braid", "bob", "messy")) and "brow" not in o.name.lower() and "lash" not in o.name.lower()]
    if body is None or eyes is None:
        raise RuntimeError(f"Missing Body/Eyes in hero GLB: {[o.name for o in hero_objs]}")

    # Keep ONLY head+neck+upper-chest-tuck on MPFB2 `Body` so zero torso/limb pokes out of sculpted outfit!
    h_bb = [body.matrix_world @ mathutils.Vector(c) for c in body.bound_box]
    h_max_z = max(v.z for v in h_bb)
    e_bb = [eyes.matrix_world @ mathutils.Vector(c) for c in eyes.bound_box]
    h_eye_z = 0.5 * (min(v.z for v in e_bb) + max(v.z for v in e_bb))
    h_eye_y = min(v.y for v in e_bb)
    h_head_h = max(0.18, h_max_z - (h_eye_z - 0.11))

    # Measure `SculptedOutfit` actual face/eye window inside the hood (front `-Y`, top 18% of height)!
    o_head_pts = [v.co for v in outfit.data.vertices if v.co.z >= o_min_z + 0.80 * o_h and abs(v.co.x) <= 0.12]
    o_front_y = min(v.y for v in o_head_pts) if o_head_pts else -0.14
    o_eye_z = o_min_z + 0.888 * o_h  # exact eye line inside v4's hood!
    o_chin_z = o_min_z + 0.832 * o_h
    o_brow_z = o_min_z + 0.922 * o_h

    # Carve out ONLY the blurry AI face/head skin inside the front hood opening!
    # Keep 100% of the sculpted hood rim, cowl, cape, shoulders, armor, straps, holsters & boots!
    bm = bmesh.new()
    bm.from_mesh(outfit.data)
    bm.faces.ensure_lookup_table()
    to_del = []
    for f in bm.faces:
        c = f.calc_center_median()
        # Face cavity sits in front (`c.y < o_front_y + 0.115`), narrow (`|x| < 0.088`), chin..brow!
        # Extra check: ignore outer hood arch vertices with higher Z or wider X!
        in_face_oval = (
            c.y < (o_front_y + 0.112)
            and (
                (c.x / 0.072) ** 2 + ((c.z - (o_eye_z - 0.012)) / 0.078) ** 2
            ) < 1.0
        )
        # Also remove neck skin right under chin inside the cowl!
        in_neck = c.y < (o_front_y + 0.105) and abs(c.x) < 0.056 and (o_chin_z - 0.055 <= c.z <= o_chin_z + 0.01)
        if in_face_oval or in_neck:
            to_del.append(f)
    bmesh.ops.delete(bm, geom=to_del, context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.to_mesh(outfit.data)
    bm.free()
    carved_faces = len(to_del)

    # Delete lower body/arms/legs from MPFB2 `Body` so only crisp Head+Neck remains!
    bm_h = bmesh.new()
    bm_h.from_mesh(body.data)
    bm_h.faces.ensure_lookup_table()
    h_keep_z = h_eye_z - 0.155
    del_body = [f for f in bm_h.faces if (body.matrix_world @ f.calc_center_median()).z < h_keep_z or abs((body.matrix_world @ f.calc_center_median()).x) > 0.12]
    bmesh.ops.delete(bm_h, geom=del_body, context="FACES")
    loose_h = [v for v in bm_h.verts if not v.link_faces]
    if loose_h:
        bmesh.ops.delete(bm_h, geom=loose_h, context="VERTS")
    bm_h.to_mesh(body.data)
    bm_h.free()
    body.name = "Head"

    # Drop unused pants/boots/gloves/dagger from hero GLB (we keep SculptedOutfit's sculpted gear!)
    keep_hero = {body, eyes, *brows, *lashes, *hairs}
    for o in list(hero_objs):
        if o not in keep_hero:
            bpy.data.objects.remove(o, do_unlink=True)

    # Scale & seat crisp MPFB2 Head+Eyes+Brows+Lashes+Hair snugly right inside `SculptedOutfit`'s hood opening!
    target_scale = 0.99  # natural proportional head match inside v4's hood!
    target_eye_y = o_front_y + 0.032
    shift = mathutils.Vector((
        0.0,
        target_eye_y - h_eye_y * target_scale,
        o_eye_z - h_eye_z * target_scale,
    ))
    for o in keep_hero:
        o.scale = (o.scale.x * target_scale, o.scale.y * target_scale, o.scale.z * target_scale)
        o.location = (o.location.x * target_scale + shift.x, o.location.y * target_scale + shift.y, o.location.z * target_scale + shift.z)

    # Tuck `Hair` gently backward/inward behind the sculpted hood lip so zero strands clip through hood sides!
    bpy.context.view_layer.update()
    tucked = 0
    for ho in hairs:
        mw = ho.matrix_world
        mwi = mw.inverted()
        for v in ho.data.vertices:
            pw = mw @ v.co
            if pw.z > o_eye_z - 0.045 and pw.y > target_eye_y - 0.015:
                # Gently compress crown/sides cleanly inside v4's sculpted hood dome
                if abs(pw.x) > 0.072:
                    pw.x = (0.072 if pw.x > 0 else -0.072) + (pw.x - (0.072 if pw.x > 0 else -0.072)) * 0.25
                    tucked += 1
                if pw.z > o_brow_z + 0.025:
                    pw.z = o_brow_z + 0.025 + (pw.z - (o_brow_z + 0.025)) * 0.25
                    tucked += 1
                v.co = mwi @ pw
        ho.data.update()

    # Smooth normals cleanly across all meshes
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
    print("HYBRID_OUTFIT_OK", {
        "out": str(out_p),
        "carved_faces": carved_faces,
        "tucked_hair_verts": tucked,
        "o_eye_z": round(o_eye_z, 3),
        "o_front_y": round(o_front_y, 3),
        "layers": [o.name for o in (outfit, *keep_hero)],
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_in_blender())
