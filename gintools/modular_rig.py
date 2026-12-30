"""Clean Modular Layered Character Auto-Rigger (`gintools/modular_rig.py`).

Takes ANY clean multi-layer modular character GLB (e.g. `arch_ranger.glb`, `arch_rogue.glb`,
`arch_paladin.glb`, or a `mesh_wrap`-sculpted base dressed in separate layers!) + a 53-bone
rigged MPFB2 donor GLB, and binds every layer cleanly by semantic slot:
  - `Body` → full 53-bone Pure-LBS weights w/ rigid skull lock above jawline (zero face squash!)
  - `Eyes`, `eyebrows`, `eyelashes`, `*Hood*` → 100% rigid `head` bone lock
  - Hair (`o4saken_long01`, `braid`, `bob`, etc.) → smooth head/neck/spine_03 anatomical drape
  - Modular garments & armor (`pants`, `boots`, `gloves`, `cuirass`, `belt`, `pouches`, `bracers`,
    `cowl`) → `KDTree` Pure-LBS weight transfer from `Body` (`<= 4` normalized influences!)
  - Separate cape (`RangerCape`, `*cape*`, `*cloak*`) → real **4-bone articulated physics chain**
    (`cape_01 -> cape_02 -> cape_03 -> cape_04`, parented to `spine_03`) with smooth pin cascade!
  - Preserves ALL PBR textures, exact `matrix_parent_inverse` on every single mesh, and strips
    stray Blender `Icosphere` helper meshes.

Usage:
    blender --background --python gintools/modular_rig.py -- \\
        --in /tmp/arch_ranger.glb \\
        --rig-from /tmp/elena_rigged_base.glb \\
        --out /tmp/mod_ranger_rigged.glb \\
        --cape-bones 4
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def run_modular_rig(
    in_glb: str | Path,
    rig_from_glb: str | Path,
    out_glb: str | Path,
    *,
    cape_bones: int = 4,
    pin_top: float = 0.12,
    alpha_mode: str = "BLEND",
    timeout: int = 180,
) -> dict[str, Any]:
    """Bind every separate layer inside a modular character GLB cleanly onto a 53-bone + cape skeleton."""
    from gintools.hair_card_atlas import patch_glb_hair_alpha_mask

    in_p = Path(in_glb)
    rig_p = Path(rig_from_glb)
    out_p = Path(out_glb)
    if not in_p.is_file():
        raise FileNotFoundError(f"Modular GLB not found: {in_p}")
    if not rig_p.is_file():
        raise FileNotFoundError(f"Donor rigged GLB not found: {rig_p}")
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found in PATH")

    cmd = [
        blender_bin,
        "--background",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--in",
        str(in_p),
        "--rig-from",
        str(rig_p),
        "--out",
        str(out_p),
        "--cape-bones",
        str(max(2, min(8, int(cape_bones)))),
        "--pin-top",
        str(pin_top),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"modular_rig failed: {(proc.stderr or proc.stdout)[-400:]}")
    patch_glb_hair_alpha_mask(out_p, cutoff=0.14, alpha_mode=alpha_mode)
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if "MODULAR_RIG_OK" in ln), "")
    if line:
        try:
            return json.loads(line.split("MODULAR_RIG_OK", 1)[1].strip())
        except Exception:
            pass
    return {"ok": True, "out": str(out_p)}


def _sync_weights_kdtree(
    target_obj: Any,
    source_obj: Any,
    arm: Any,
    *,
    max_influences: int = 4,
    rigid_bone: str = "",
) -> int:
    from mathutils.kdtree import KDTree

    valid_bones = {b.name for b in arm.data.bones}
    if rigid_bone:
        target_obj.vertex_groups.clear()
        bn = next((b.name for b in arm.data.bones if b.name.lower() == rigid_bone.lower()), "head")
        vg = target_obj.vertex_groups.new(name=bn)
        vg.add(list(range(len(target_obj.data.vertices))), 1.0, "REPLACE")
        target_obj.parent = arm
        target_obj.matrix_parent_inverse = arm.matrix_world.inverted()
        am = target_obj.modifiers.get("Armature") or target_obj.modifiers.new("Armature", "ARMATURE")
        am.object = arm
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
    for tv in target_obj.data.vertices:
        hits = kd.find_n(t_mw @ tv.co, 4)
        acc: dict[str, float] = {}
        for _, si, dist in hits:
            inv_d = 1.0 / (dist + 1e-4)
            for g in s_verts[si].groups:
                gn = src_names.get(g.group, "")
                if gn in valid_bones and not gn.startswith("cape_"):
                    acc[gn] = acc.get(gn, 0.0) + float(g.weight) * inv_d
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

    target_obj.parent = arm
    target_obj.matrix_parent_inverse = arm.matrix_world.inverted()
    am = target_obj.modifiers.get("Armature") or target_obj.modifiers.new("Armature", "ARMATURE")
    am.object = arm
    am.use_deform_preserve_volume = False
    return len(target_obj.data.vertices)


def _apply_rigid_skull_clamp(body_obj: Any, arm: Any, z_jaw: float, z_neck_lo: float) -> int:
    """Lock vertices above jawline 100% rigidly to `head` so facial features NEVER squash during head turns."""
    valid_bones = {b.name for b in arm.data.bones}
    head_b = next((b.name for b in arm.data.bones if b.name.lower() == "head"), "head")
    neck_b = next((b.name for b in arm.data.bones if "neck" in b.name.lower()), head_b)
    if head_b not in valid_bones:
        return 0
    vg_map = {g.name: g for g in body_obj.vertex_groups}
    id2n = {g.index: g.name for g in body_obj.vertex_groups}
    mw = body_obj.matrix_world
    span = max(0.03, z_jaw - z_neck_lo)
    locked = 0
    for v in body_obj.data.vertices:
        z = (mw @ v.co).z
        if z < z_neck_lo:
            continue
        for g in list(v.groups):
            vg_map[id2n[g.group]].remove([v.index])
        if z >= z_jaw:
            vg = vg_map.get(head_b) or body_obj.vertex_groups.new(name=head_b)
            vg_map[head_b] = vg
            vg.add([v.index], 1.0, "REPLACE")
            locked += 1
        else:
            t = (z - z_neck_lo) / span
            s = t * t * (3.0 - 2.0 * t)
            for bn, w in ((head_b, s), (neck_b, 1.0 - s)):
                if w < 1e-4:
                    continue
                vg = vg_map.get(bn) or body_obj.vertex_groups.new(name=bn)
                vg_map[bn] = vg
                vg.add([v.index], w, "REPLACE")
    return locked


def _apply_hair_drape_weights(hair_obj: Any, arm: Any, z_jaw: float, z_neck_lo: float) -> int:
    valid_bones = {b.name for b in arm.data.bones}
    head_b = next((b.name for b in arm.data.bones if b.name.lower() == "head"), "head")
    neck_b = next((b.name for b in arm.data.bones if "neck" in b.name.lower()), head_b)
    s3 = next((b.name for b in arm.data.bones if b.name.lower() == "spine_03"), neck_b)
    hair_obj.vertex_groups.clear()
    vg_map: dict[str, Any] = {}
    mw = hair_obj.matrix_world
    span = max(0.04, z_jaw - z_neck_lo)
    for v in hair_obj.data.vertices:
        z = (mw @ v.co).z
        if z >= z_jaw:
            ws = [(head_b, 1.0)]
        elif z >= z_neck_lo:
            t = (z - z_neck_lo) / span
            s = t * t * (3.0 - 2.0 * t)
            ws = [(head_b, 0.35 + 0.65 * s), (neck_b, 0.45 * (1.0 - s)), (s3, 0.20 * (1.0 - s))]
        else:
            below = min(1.0, (z_neck_lo - z) / 0.14)
            ws = [(neck_b, 1.0 - below), (s3, below)]
        tot = sum(w for b, w in ws if b in valid_bones) or 1.0
        for bn, w in ws:
            if bn not in valid_bones or w < 1e-4:
                continue
            vg = vg_map.get(bn) or hair_obj.vertex_groups.new(name=bn)
            vg_map[bn] = vg
            vg.add([v.index], w / tot, "REPLACE")
    hair_obj.parent = arm
    hair_obj.matrix_parent_inverse = arm.matrix_world.inverted()
    am = hair_obj.modifiers.get("Armature") or hair_obj.modifiers.new("Armature", "ARMATURE")
    am.object = arm
    am.use_deform_preserve_volume = False
    return len(hair_obj.data.vertices)


def _rig_cape_chain(bpy: Any, cape_obj: Any, arm: Any, n_bones: int, pin_top: float) -> list[str]:
    from mathutils import Vector

    inv_arm = arm.matrix_world.inverted()
    pts_l = [inv_arm @ (cape_obj.matrix_world @ v.co) for v in cape_obj.data.vertices]
    z_top = max(p.z for p in pts_l)
    z_bot = min(p.z for p in pts_l)
    h = max(0.20, z_top - z_bot)
    z_knots = [z_top - h * (i / n_bones) for i in range(n_bones + 1)]
    knots: list[Vector] = []
    for zk in z_knots:
        band = [p for p in pts_l if abs(p.z - zk) <= max(0.06, 0.08 * h)]
        if band:
            knots.append(Vector((sum(p.x for p in band) / len(band), sum(p.y for p in band) / len(band), zk)))
        else:
            knots.append(Vector((0.0, knots[-1].y if knots else 0.14, zk)))

    parent_name = next((b.name for b in arm.data.bones if b.name.lower() == "spine_03"), arm.data.bones[0].name)
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for eb in list(arm.data.edit_bones):
        if eb.name.startswith("cape_"):
            arm.data.edit_bones.remove(eb)
    prev = arm.data.edit_bones[parent_name]
    cape_names: list[str] = []
    for i in range(n_bones):
        bn = f"cape_{i + 1:02d}"
        eb = arm.data.edit_bones.new(bn)
        eb.head = knots[i]
        eb.tail = knots[i + 1]
        eb.parent = prev
        eb.use_connect = (i > 0)
        prev = eb
        cape_names.append(bn)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    cape_obj.vertex_groups.clear()
    vg_p = cape_obj.vertex_groups.new(name=parent_name)
    vg_c = [cape_obj.vertex_groups.new(name=bn) for bn in cape_names]
    chain_knots = [pin_top + (1.0 - pin_top) * (i / max(1, n_bones - 1)) for i in range(n_bones)]
    for vi, p in enumerate(pts_l):
        t = max(0.0, min(1.0, (z_top - p.z) / h))
        if t <= pin_top:
            vg_p.add([vi], 1.0, "REPLACE")
        elif t <= chain_knots[0] + 1e-6:
            u = (t - pin_top) / max(1e-5, chain_knots[0] - pin_top)
            s = u * u * (3.0 - 2.0 * u)
            vg_p.add([vi], 1.0 - s, "REPLACE")
            vg_c[0].add([vi], s, "REPLACE")
        else:
            placed = False
            for i in range(n_bones - 1):
                if t <= chain_knots[i + 1] + 1e-6:
                    u = (t - chain_knots[i]) / max(1e-5, chain_knots[i + 1] - chain_knots[i])
                    s = u * u * (3.0 - 2.0 * u)
                    vg_c[i].add([vi], 1.0 - s, "REPLACE")
                    vg_c[i + 1].add([vi], s, "REPLACE")
                    placed = True
                    break
            if not placed:
                vg_c[-1].add([vi], 1.0, "REPLACE")

    cape_obj.parent = arm
    cape_obj.matrix_parent_inverse = arm.matrix_world.inverted()
    for m in list(cape_obj.modifiers):
        if m.type == "ARMATURE":
            cape_obj.modifiers.remove(m)
    am = cape_obj.modifiers.new("Armature", "ARMATURE")
    am.object = arm
    am.use_deform_preserve_volume = False
    return cape_names


def _rig_hair_chain(bpy: Any, hair_obj: Any, arm: Any, z_neck_lo: float, n_bones: int = 3) -> list[str]:
    """Attach a secondary-motion bone chain (`hair_back_01..03`, parented to `head`) onto long trailing back hair!"""
    from mathutils import Vector

    inv_arm = arm.matrix_world.inverted()
    pts_l = [inv_arm @ (hair_obj.matrix_world @ v.co) for v in hair_obj.data.vertices]
    # Only attach when hair genuinely hangs below the jawline/neck
    tail_pts = [p for p in pts_l if p.z <= z_neck_lo + 0.06 and p.y > -0.01]
    if len(tail_pts) < 60:
        return []
    z_top = max(p.z for p in tail_pts)
    z_bot = min(p.z for p in tail_pts)
    h = z_top - z_bot
    if h < 0.14:
        return []
    knots: list[Vector] = []
    for i in range(n_bones + 1):
        zk = z_top - h * (i / n_bones)
        band = [p for p in tail_pts if abs(p.z - zk) <= max(0.035, 0.12 * h)]
        if band:
            knots.append(Vector((sum(p.x for p in band) / len(band), sum(p.y for p in band) / len(band), zk)))
        else:
            knots.append(Vector((0.0, knots[-1].y if knots else 0.09, zk)))

    head_name = next((b.name for b in arm.data.bones if b.name.lower() == "head"), arm.data.bones[0].name)
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for eb in list(arm.data.edit_bones):
        if eb.name.startswith("hair_back_"):
            arm.data.edit_bones.remove(eb)
    prev = arm.data.edit_bones[head_name]
    names: list[str] = []
    for i in range(n_bones):
        bn = f"hair_back_{i + 1:02d}"
        eb = arm.data.edit_bones.new(bn)
        eb.head = knots[i]
        eb.tail = knots[i + 1]
        eb.parent = prev
        eb.use_connect = (i > 0)
        prev = eb
        names.append(bn)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    # Smooth blend trailing back hair from `head` (top) -> `hair_back_01..03` (tips)!
    vg_map = {g.name: g for g in hair_obj.vertex_groups}
    id2n = {g.index: g.name for g in hair_obj.vertex_groups}
    vg_h = [vg_map.get(bn) or hair_obj.vertex_groups.new(name=bn) for bn in names]
    vg_head = vg_map.get(head_name) or hair_obj.vertex_groups.new(name=head_name)
    for vi, p in enumerate(pts_l):
        if p.z > z_top or p.y <= -0.01:
            continue
        t = max(0.0, min(1.0, (z_top - p.z) / h))
        if t < 0.12:
            continue
        for g in list(hair_obj.data.vertices[vi].groups):
            vg_map[id2n[g.group]].remove([vi])
        if t < 0.35:
            u = (t - 0.12) / 0.23
            s = u * u * (3.0 - 2.0 * u)
            vg_head.add([vi], 1.0 - s, "REPLACE")
            vg_h[0].add([vi], s, "REPLACE")
        else:
            pos = (t - 0.35) / 0.65 * (n_bones - 1)
            i0 = min(n_bones - 2, int(pos))
            u = pos - i0
            s = u * u * (3.0 - 2.0 * u)
            vg_h[i0].add([vi], 1.0 - s, "REPLACE")
            vg_h[i0 + 1].add([vi], s, "REPLACE")
    return names


def _main() -> None:
    import bpy
    from mathutils import Vector

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--rig-from", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cape-bones", type=int, default=4)
    ap.add_argument("--pin-top", type=float, default=0.12)
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.inp))
    src_meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.name != "Icosphere"]
    # Remove any old stray armature / Icosphere
    for o in list(bpy.data.objects):
        if o.type != "MESH" or o.name == "Icosphere":
            bpy.data.objects.remove(o, do_unlink=True)

    body = next((o for o in src_meshes if o.name.lower() in ("body", "base")), None)
    if body is None:
        body = next((o for o in src_meshes if o.name.lower().startswith(("body_", "base_"))), None)
    if body is None:
        raise RuntimeError(f"No Body mesh found in {args.inp}: {[o.name for o in src_meshes]}")

    # Ground-align modular character cleanly to Z=0.0 using ALL meshes (never just boot-cropped `Body`!)
    bpy.context.view_layer.update()
    all_pts = [o.matrix_world @ Vector(c) for o in src_meshes for c in o.bound_box]
    char_min_z = min(p.z for p in all_pts)
    for o in src_meshes:
        o.location.z -= char_min_z
    bpy.context.view_layer.update()
    b_bb = [body.matrix_world @ Vector(c) for c in body.bound_box]
    body_max_z = max(p.z for p in b_bb)
    # Full floor-to-crown height (sole of boots Z=0 -> top of skull, unaffected by deleted feet under boots or tall hoods!)
    char_h = max(0.5, body_max_z)

    # Import 53-bone donor rig + complete uncut weighted MPFB2 mesh
    before_r = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(args.rig_from))
    rig_objs = [o for o in bpy.data.objects if o not in before_r]
    arm = next((o for o in rig_objs if o.type == "ARMATURE"), None)
    donor = next((o for o in rig_objs if o.type == "MESH" and ("base" in o.name.lower() or "body" in o.name.lower()) and len(o.vertex_groups) > 0), None)
    if donor is None:
        weighted = [o for o in rig_objs if o.type == "MESH" and o.name != "Icosphere" and len(o.vertex_groups) > 0]
        if weighted:
            donor = max(weighted, key=lambda o: len(o.data.vertices))
    if arm is None or donor is None:
        raise RuntimeError(f"Donor GLB missing armature or weighted body: {args.rig_from}")

    # Align donor rig 1:1 from true ground (Z=0.0) to crown (`body_max_z`)!
    d_bb = [donor.matrix_world @ Vector(c) for c in donor.bound_box]
    d_min_z = min(p.z for p in d_bb)
    d_max_z = max(p.z for p in d_bb)
    d_h = max(0.5, d_max_z - d_min_z)
    r_sc = char_h / d_h
    arm.scale = (arm.scale.x * r_sc, arm.scale.y * r_sc, arm.scale.z * r_sc)
    arm.location.z += (-d_min_z * r_sc)
    bpy.context.view_layer.update()

    # Bind Body first (clean quad MPFB2 mesh + rigid skull clamp!)
    z_jaw = 0.855 * char_h
    z_neck_lo = 0.805 * char_h
    _sync_weights_kdtree(body, donor, arm, max_influences=4)
    skull_locked = _apply_rigid_skull_clamp(body, arm, z_jaw=z_jaw, z_neck_lo=z_neck_lo)

    # Auto-hide occluded `Body` faces safely inside pants/boots so zero skin pokes through in motion!
    import bmesh
    from mathutils.kdtree import KDTree as _KDT

    occl_objs = [o for o in src_meshes if any(k in o.name.lower() for k in ("pants", "trouser", "jeans", "boots"))]
    masked_body_faces = 0
    if occl_objs and not body.data.shape_keys:
        occ_pts = [o.matrix_world @ v.co for o in occl_objs for v in o.data.vertices]
        occ_kd = _KDT(len(occ_pts))
        for i, p in enumerate(occ_pts):
            occ_kd.insert(p, i)
        occ_kd.balance()
        # Mask legs/hips strictly below waist (keep neckline/chest/head/hands 100% intact!)
        z_waist = 0.56 * char_h
        z_ankle = 0.05 * char_h
        bm_b = bmesh.new()
        bm_b.from_mesh(body.data)
        bm_b.faces.ensure_lookup_table()
        b_mw = body.matrix_world
        del_bf = []
        for f in bm_b.faces:
            c = b_mw @ f.calc_center_median()
            if z_ankle <= c.z <= z_waist:
                _, _, dist = occ_kd.find(c)
                if dist < 0.040:
                    del_bf.append(f)
        if del_bf:
            bmesh.ops.delete(bm_b, geom=del_bf, context="FACES")
            loose_b = [v for v in bm_b.verts if not v.link_faces]
            if loose_b:
                bmesh.ops.delete(bm_b, geom=loose_b, context="VERTS")
            bm_b.to_mesh(body.data)
            masked_body_faces = len(del_bf)
        bm_b.free()

    # Bind every separate modular layer by semantic slot directly from COMPLETE uncut `donor`!
    # (Using `donor` instead of boot-cropped `Body` gives exact foot/shin/glove/finger/torso weights!)
    cape_bones_added: list[str] = []
    hair_bones_added: list[str] = []
    slot_map: dict[str, str] = {"Body": "base_rig+skull_lock"}
    for obj in src_meshes:
        if obj == body:
            continue
        low = obj.name.lower()
        if any(k in low for k in ("eye", "brow", "lash", "hood", "helmet", "crown")):
            if "hair" not in low and "long01" not in low:
                _sync_weights_kdtree(obj, donor, arm, rigid_bone="head")
                slot_map[obj.name] = "rigid_head"
                continue
        if any(k in low for k in ("cape", "cloak", "mantle")):
            cape_bones_added = _rig_cape_chain(bpy, obj, arm, n_bones=args.cape_bones, pin_top=args.pin_top)
            slot_map[obj.name] = f"cape_chain({len(cape_bones_added)})"
            continue
        if any(k in low for k in ("hair", "long01", "braid", "bob", "messy", "curly")):
            _apply_hair_drape_weights(obj, arm, z_jaw=z_jaw - 0.01, z_neck_lo=z_neck_lo - 0.02)
            hb = _rig_hair_chain(bpy, obj, arm, z_neck_lo=z_neck_lo - 0.02, n_bones=3)
            if hb:
                hair_bones_added = hb
                slot_map[obj.name] = f"hair_chain({len(hb)})"
            else:
                slot_map[obj.name] = "hair_drape"
            continue
        # Modular garments & armor: Pure-LBS KDTree transfer straight from COMPLETE uncut `donor`!
        _sync_weights_kdtree(obj, donor, arm, max_influences=4)
        slot_map[obj.name] = "kdtree_from_donor"

    # Drop donor helper meshes
    for ro in rig_objs:
        if ro != arm:
            bpy.data.objects.remove(ro, do_unlink=True)
    for o in list(bpy.data.objects):
        if o.type == "MESH" and o.name == "Icosphere":
            bpy.data.objects.remove(o, do_unlink=True)

    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    for o in src_meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = arm

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_p),
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_skins=True,
        export_morph=True,
        export_morph_normal=True,
        export_yup=True,
        export_materials="EXPORT",
    )
    print(
        "MODULAR_RIG_OK "
        + json.dumps(
            {
                "ok": True,
                "out": str(out_p),
                "layers": len(src_meshes),
                "total_bones": len(arm.data.bones),
                "skull_locked_verts": skull_locked,
                "masked_body_faces": masked_body_faces,
                "cape_bones": cape_bones_added,
                "hair_bones": hair_bones_added,
                "slots": slot_map,
            }
        )
    )


if __name__ == "__main__":
    _main()
