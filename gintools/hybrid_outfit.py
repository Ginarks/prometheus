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
        target_obj.matrix_parent_inverse = armature_obj.matrix_world.inverted()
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
    target_obj.matrix_parent_inverse = armature_obj.matrix_world.inverted()
    am = target_obj.modifiers.get("Armature") or target_obj.modifiers.new("Armature", "ARMATURE")
    am.object = armature_obj
    am.use_deform_preserve_volume = False
    return bound


def _set_vweights(v_idx: int, weights: dict[str, float], tgt_groups: dict[str, Any], target_obj: Any, valid_bones: set[str]) -> None:
    """Assign normalized bone weights (filtered to real armature bones, max 4 influences)."""
    clean = [(k, float(w)) for k, w in weights.items() if k in valid_bones and w > 1e-4]
    if not clean:
        return
    clean.sort(key=lambda kv: kv[1], reverse=True)
    clean = clean[:4]
    tot = sum(w for _, w in clean) or 1.0
    for gn, w in clean:
        vg = tgt_groups.get(gn)
        if vg is None:
            vg = target_obj.vertex_groups.get(gn) or target_obj.vertex_groups.new(name=gn)
            tgt_groups[gn] = vg
        vg.add([v_idx], w / tot, "REPLACE")


def _retarget_arms_and_swap_hands(
    bpy: Any,
    bmesh: Any,
    outfit: Any,
    donor: Any,
    arm_out: Any,
    o_min_z: float,
    o_h: float,
    mat_leather: Any,
) -> tuple[Any | None, dict[str, Any]]:
    """Straighten MPFB2 arm/hand/finger bones into T-pose matching `SculptedOutfit` + swap in real articulated gloved hands!"""
    import mathutils

    bpy.context.view_layer.update()
    # 1) Measure T-pose wrist cuff centers on both sides of `SculptedOutfit`
    arm_pts = [outfit.matrix_world @ v.co for v in outfit.data.vertices if (outfit.matrix_world @ v.co).z >= o_min_z + 0.65 * o_h and abs((outfit.matrix_world @ v.co).x) > 0.45]
    max_x = max((abs(p.x) for p in arm_pts), default=0.82)
    wrist_x_cut = max_x * 0.742  # slightly inboard so MPFB2 wrist tucks seamlessly inside leather cuff

    wrists: dict[str, mathutils.Vector] = {}
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        band = [p for p in arm_pts if (wrist_x_cut - 0.035) <= sgn * p.x <= (wrist_x_cut + 0.025)]
        if band:
            wrists[side] = sum(band, mathutils.Vector((0.0, 0.0, 0.0))) / len(band)
        else:
            wrists[side] = mathutils.Vector((sgn * wrist_x_cut, 0.0, o_min_z + 0.78 * o_h))

    # 2) Compute & apply Pose-Mode arm chain alignment straight onto T-pose wrist cuffs!
    bpy.ops.object.select_all(action="DESELECT")
    arm_out.select_set(True)
    bpy.context.view_layer.objects.active = arm_out
    bpy.ops.object.mode_set(mode="POSE")
    for pb in arm_out.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    # Record rest-pose shoulder -> wrist reach to match outfit scale seamlessly
    hand_scales: dict[str, float] = {}
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        ua = arm_out.pose.bones.get(f"upperarm_{side}")
        la = arm_out.pose.bones.get(f"lowerarm_{side}")
        hb = arm_out.pose.bones.get(f"hand_{side}")
        if not (ua and la and hb):
            continue
        sh_w = arm_out.matrix_world @ ua.head
        tgt_w = wrists[side]
        # Aim upperarm straight from shoulder toward wrist cuff (horizontal T-pose!)
        t_dir = (tgt_w - sh_w).normalized()
        cur_u_dir = ((arm_out.matrix_world @ ua.tail) - sh_w).normalized()
        q_u_w = cur_u_dir.rotation_difference(t_dir)
        arm_m = arm_out.matrix_world.to_3x3().normalized()
        # Apply world delta cleanly via pose bone matrix
        ua_m = ua.matrix.copy()
        new_ua_rot = (arm_m.inverted() @ q_u_w.to_matrix() @ arm_m) @ ua_m.to_3x3()
        ua.matrix = mathutils.Matrix.LocRotScale(ua_m.translation, new_ua_rot.to_quaternion(), ua.scale)
        bpy.context.view_layer.update()

        # Aim lowerarm straight from elbow to wrist cuff
        el_w = arm_out.matrix_world @ la.head
        la_dir = ((arm_out.matrix_world @ la.tail) - el_w).normalized()
        la_tgt = (tgt_w - el_w).normalized()
        q_l_w = la_dir.rotation_difference(la_tgt)
        la_m = la.matrix.copy()
        new_la_rot = (arm_m.inverted() @ q_l_w.to_matrix() @ arm_m) @ la_m.to_3x3()
        la.matrix = mathutils.Matrix.LocRotScale(la_m.translation, new_la_rot.to_quaternion(), la.scale)
        bpy.context.view_layer.update()

        # Orient hand straight outward along ±X with palm facing DOWN (-Z)!
        h_head_w = arm_out.matrix_world @ hb.head
        m1 = arm_out.pose.bones.get(f"middle_01_{side}")
        i1 = arm_out.pose.bones.get(f"index_01_{side}")
        p1 = arm_out.pose.bones.get(f"pinky_01_{side}")
        if m1 and i1 and p1:
            fwd_cur = ((arm_out.matrix_world @ m1.head) - h_head_w).normalized()
            fwd_tgt = mathutils.Vector((sgn, 0.0, 0.0))
            q_h1 = fwd_cur.rotation_difference(fwd_tgt)
            hb_m = hb.matrix.copy()
            new_h_rot = (arm_m.inverted() @ q_h1.to_matrix() @ arm_m) @ hb_m.to_3x3()
            hb.matrix = mathutils.Matrix.LocRotScale(hb_m.translation, new_h_rot.to_quaternion(), hb.scale)
            bpy.context.view_layer.update()

            # Roll hand around ±X so knuckles/palm are flat horizontal (index forward -Y, palm down -Z!)
            ip_vec = ((arm_out.matrix_world @ i1.head) - (arm_out.matrix_world @ p1.head))
            ip_yz = mathutils.Vector((0.0, ip_vec.y, ip_vec.z))
            if ip_yz.length > 1e-4:
                ip_yz.normalize()
                q_h2 = ip_yz.rotation_difference(mathutils.Vector((0.0, -1.0, 0.0)))
                hb_m = hb.matrix.copy()
                new_h_rot = (arm_m.inverted() @ q_h2.to_matrix() @ arm_m) @ hb_m.to_3x3()
                hb.matrix = mathutils.Matrix.LocRotScale(hb_m.translation, new_h_rot.to_quaternion(), hb.scale)
                bpy.context.view_layer.update()

        # Exact wrist-length ratio so donor's forearm reaches outfit's cuff seamlessly
        d_arm_len = max(0.25, ((arm_out.matrix_world @ hb.head) - sh_w).length)
        o_arm_len = max(0.25, (tgt_w - sh_w).length)
        hand_scales[side] = round(o_arm_len / d_arm_len, 4)

    bpy.ops.object.mode_set(mode="OBJECT")

    # 3) Extract real articulated quad MPFB2 hands (preserving ALL 16 bone weights per hand!)
    hand_bones: set[str] = set()
    for side in ("l", "r"):
        hand_bones.add(f"hand_{side}")
        for fn in ("index", "middle", "ring", "pinky", "thumb"):
            for seg in ("01", "02", "03"):
                hand_bones.add(f"{fn}_{seg}_{side}")

    # Evaluate donor mesh in posed T-pose BEFORE resetting/baking armature!
    bpy.context.view_layer.update()
    dup = donor.copy()
    dup.data = donor.data.copy()
    bpy.context.scene.collection.objects.link(dup)
    # Apply donor's posed armature modifier into dup's mesh vertices
    deps = bpy.context.evaluated_depsgraph_get()
    # Ensure dup uses the posed `arm_out`
    for m in list(dup.modifiers):
        if m.type == "ARMATURE":
            m.object = arm_out
    bpy.context.view_layer.update()
    eval_dup = dup.evaluated_get(deps)
    eval_mesh = bpy.data.meshes.new_from_object(eval_dup)
    dup.data = eval_mesh
    dup.modifiers.clear()
    dup.parent = None
    dup.matrix_world = donor.matrix_world.copy()
    bpy.ops.object.select_all(action="DESELECT")
    dup.select_set(True)
    bpy.context.view_layer.objects.active = dup
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Restore exact vertex groups from `donor` onto `dup` (same vertex order!)
    id_to_name = {g.index: g.name for g in donor.vertex_groups}
    hand_vids: set[int] = set()
    for v in donor.data.vertices:
        w_hand = sum(g.weight for g in v.groups if id_to_name.get(g.group) in hand_bones)
        w_fore = sum(g.weight for g in v.groups if id_to_name.get(g.group) in ("lowerarm_l", "lowerarm_r"))
        if w_hand > 0.18 or (w_hand > 0.02 and w_fore > 0.05):
            hand_vids.add(v.index)

    bm_g = bmesh.new()
    bm_g.from_mesh(dup.data)
    orig_layer = bm_g.verts.layers.int.new("orig_idx")
    bm_g.verts.ensure_lookup_table()
    bm_g.faces.ensure_lookup_table()
    for v in bm_g.verts:
        v[orig_layer] = v.index
    del_v = [v for v in bm_g.verts if v.index not in hand_vids]
    bmesh.ops.delete(bm_g, geom=del_v, context="VERTS")
    kept_orig = [v[orig_layer] for v in bm_g.verts]
    bm_g.to_mesh(dup.data)
    bm_g.free()

    # Copy exact 16-bone weights onto the kept quad hand vertices!
    dup.vertex_groups.clear()
    vg_map: dict[str, Any] = {}
    for new_i, old_i in enumerate(kept_orig):
        ov = donor.data.vertices[old_i]
        for g in ov.groups:
            bn = id_to_name.get(g.group, "")
            if bn not in hand_bones and bn not in ("lowerarm_l", "lowerarm_r"):
                continue
            if bn not in vg_map:
                vg_map[bn] = dup.vertex_groups.new(name=bn)
            vg_map[bn].add([new_i], float(g.weight), "REPLACE")

    # Bake posed T-pose arm chain as the new Rest Pose of `arm_out` (so bone rest == T-pose!).
    # Wait: compute hand cuff snap shift right after baking rest pose so hand sits flush inside cuff!
    bpy.ops.object.select_all(action="DESELECT")
    arm_out.select_set(True)
    bpy.context.view_layer.objects.active = arm_out
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    # Shift each side's hand + arm-tip bones cleanly to land RIGHT inside `SculptedOutfit`'s leather wrist cuff!
    shifts: dict[str, mathutils.Vector] = {}
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        hb = arm_out.data.bones.get(f"hand_{side}")
        if not hb:
            continue
        cur_w = arm_out.matrix_world @ hb.head_local
        d = wrists[side] - cur_w
        shifts[side] = d
    # 1) Slide `hand` + all 15 child finger bones cleanly to match `SculptedOutfit`'s leather wrist cuffs!
    arm_inv3 = arm_out.matrix_world.to_3x3().inverted()
    bpy.ops.object.select_all(action="DESELECT")
    arm_out.select_set(True)
    bpy.context.view_layer.objects.active = arm_out
    bpy.ops.object.mode_set(mode="EDIT")
    for side in ("l", "r"):
        if side not in shifts:
            continue
        d_local = arm_inv3 @ shifts[side]
        la_eb = arm_out.data.edit_bones.get(f"lowerarm_{side}")
        if la_eb:
            la_eb.tail += d_local
        for bn in arm_out.data.edit_bones:
            if bn.name == f"hand_{side}" or (bn.name.endswith(f"_{side}") and any(fn in bn.name for fn in ("index", "middle", "ring", "pinky", "thumb"))):
                bn.head += d_local
                bn.tail += d_local
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    # 2) Convert `GlovedHands` cleanly into `arm_out`'s local bone frame and snap wrist edge flush inside cuff!
    hand_id2n = {g.index: g.name for g in dup.vertex_groups}
    dup.data.transform(arm_out.matrix_world.inverted() @ dup.matrix_world)
    dup.data.update()
    for side in ("l", "r"):
        hb_b = arm_out.data.bones.get(f"hand_{side}")
        if hb_b is None:
            continue
        w_pts = [
            v.co.copy() for v in dup.data.vertices
            if any(hand_id2n.get(g.group) == f"hand_{side}" and g.weight >= 0.45 for g in v.groups)
        ]
        if w_pts:
            v_ctr = sum(w_pts, mathutils.Vector((0.0, 0.0, 0.0))) / len(w_pts)
            sgn = 1.0 if side == "l" else -1.0
            # Place palm center right on `hand_{side}.head_local + 0.044m` (tucking wrist cuff 1.2cm cleanly inside sleeve!)
            v_wrist = v_ctr - mathutils.Vector((sgn * 0.044, 0.0, 0.0))
            target_l = hb_b.head_local - mathutils.Vector((sgn * 0.012, 0.0, 0.0))
            v_shift = target_l - v_wrist
        else:
            v_shift = mathutils.Vector((0.0, 0.0, 0.0))
        for v in dup.data.vertices:
            if (v.co.x >= 0) == (side == "l"):
                v.co += v_shift
    dup.data.update()

    # Assign rich cognac-espresso leather PBR material to real articulated gloved hands!
    dup.data.materials.clear()
    dup.data.materials.append(mat_leather)
    dup.name = "GlovedHands"
    dup.data.name = "GlovedHands"
    for pf in dup.data.polygons:
        pf.use_smooth = True
    dup.parent = arm_out
    dup.matrix_parent_inverse = mathutils.Matrix.Identity(4)
    dup.matrix_basis = mathutils.Matrix.Identity(4)
    am = dup.modifiers.new("Armature", "ARMATURE")
    am.object = arm_out
    am.use_deform_preserve_volume = False

    # 4) Delete flat unrigged AI hands from `SculptedOutfit` cleanly inside wrist cuffs!
    bm_o = bmesh.new()
    bm_o.from_mesh(outfit.data)
    bm_o.faces.ensure_lookup_table()
    mw_o = outfit.matrix_world
    del_hands = [
        f for f in bm_o.faces
        if (mw_o @ f.calc_center_median()).z >= o_min_z + 0.65 * o_h
        and abs((mw_o @ f.calc_center_median()).x) >= (wrist_x_cut + 0.015)
    ]
    bmesh.ops.delete(bm_o, geom=del_hands, context="FACES")
    loose = [v for v in bm_o.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm_o, geom=loose, context="VERTS")
    bm_o.to_mesh(outfit.data)
    bm_o.free()

    return dup, {
        "wrist_x_cut": round(wrist_x_cut, 4),
        "deleted_ai_hand_faces": len(del_hands),
        "gloved_hand_verts": len(dup.data.vertices),
        "hand_scales": hand_scales,
        "cuff_shifts": {s: [round(x, 3) for x in v] for s, v in shifts.items()},
    }


def _apply_anatomical_head_weights(target_obj: Any, armature_obj: Any, z_jaw: float, z_neck_lo: float, *, hair_mode: bool = False) -> int:
    """Rigid skull weighting: ZERO face squashing or hair shearing during extreme neck/head turns!"""
    valid_bones = {b.name for b in armature_obj.data.bones}
    head_b = next((b.name for b in armature_obj.data.bones if b.name.lower() == "head"), "head")
    neck_b = next((b.name for b in armature_obj.data.bones if "neck" in b.name.lower()), head_b)
    spine_b = next((b.name for b in armature_obj.data.bones if b.name.lower() == "spine_03"), neck_b)

    target_obj.vertex_groups.clear()
    tgt_groups: dict[str, Any] = {}
    mw = target_obj.matrix_world
    span = max(0.03, z_jaw - z_neck_lo)
    for v in target_obj.data.vertices:
        z = (mw @ v.co).z
        if z >= z_jaw:
            _set_vweights(v.index, {head_b: 1.0}, tgt_groups, target_obj, valid_bones)
        elif z >= z_neck_lo:
            t = (z - z_neck_lo) / span  # 0 at lower neck -> 1 at jaw
            # Smoothstep keeps upper neck organic while keeping chin/jaw completely crisp!
            s = t * t * (3.0 - 2.0 * t)
            if hair_mode:
                _set_vweights(v.index, {head_b: 0.35 + 0.65 * s, neck_b: 0.45 * (1.0 - s), spine_b: 0.20 * (1.0 - s)}, tgt_groups, target_obj, valid_bones)
            else:
                _set_vweights(v.index, {head_b: s, neck_b: 1.0 - s}, tgt_groups, target_obj, valid_bones)
        else:
            below = min(1.0, (z_neck_lo - z) / (0.12 if hair_mode else 0.08))
            _set_vweights(v.index, {neck_b: 1.0 - below, spine_b: below}, tgt_groups, target_obj, valid_bones)

    target_obj.parent = armature_obj
    target_obj.matrix_parent_inverse = armature_obj.matrix_world.inverted()
    am = target_obj.modifiers.get("Armature") or target_obj.modifiers.new("Armature", "ARMATURE")
    am.object = armature_obj
    am.use_deform_preserve_volume = False
    return len(target_obj.data.vertices)


def _apply_outfit_slot_masks(
    outfit_obj: Any,
    armature_obj: Any,
    o_min_z: float,
    o_h: float,
    z_chin: float,
    y_front: float,
    has_hood: bool,
) -> dict[str, int]:
    """Slot-aware bone masking on fused `SculptedOutfit` so hood turns with head & arms never pull the cape!"""
    valid_bones = {b.name for b in armature_obj.data.bones}
    head_b = next((b.name for b in armature_obj.data.bones if b.name.lower() == "head"), "head")
    neck_b = next((b.name for b in armature_obj.data.bones if "neck" in b.name.lower()), head_b)
    s3 = next((b.name for b in armature_obj.data.bones if b.name.lower() == "spine_03"), neck_b)
    s2 = next((b.name for b in armature_obj.data.bones if b.name.lower() == "spine_02"), s3)
    s1 = next((b.name for b in armature_obj.data.bones if b.name.lower() == "spine_01"), s2)
    pel = next((b.name for b in armature_obj.data.bones if b.name.lower() == "pelvis"), s1)
    forbidden_cape = {n for n in valid_bones if any(k in n.lower() for k in ("arm", "hand", "index", "middle", "pinky", "ring", "thumb", "thigh", "calf", "foot", "ball"))}

    vg_map = {g.name: g for g in outfit_obj.vertex_groups}
    id_to_name = {g.index: g.name for g in outfit_obj.vertex_groups}
    mw = outfit_obj.matrix_world
    z_sh = o_min_z + 0.785 * o_h
    z_waist = o_min_z + 0.57 * o_h
    counts = {"hood_locked": 0, "cowl_blended": 0, "cape_pinned": 0}

    for v in outfit_obj.data.vertices:
        pw = mw @ v.co
        # 1) Hood dome locks rigidly to `head` so turning head turns hood cleanly with face!
        if has_hood and pw.z >= z_chin + 0.010 and abs(pw.x) <= 0.165:
            for g in list(v.groups):
                vg_map[id_to_name[g.group]].remove([v.index])
            _set_vweights(v.index, {head_b: 1.0}, vg_map, outfit_obj, valid_bones)
            counts["hood_locked"] += 1
        # 2) Collar / cowl transition smoothly blends `head -> neck -> spine_03` (narrowed to keep pauldrons steady!)
        elif has_hood and (z_chin - 0.062 <= pw.z < z_chin + 0.010) and abs(pw.x) <= 0.112:
            t = (pw.z - (z_chin - 0.068)) / 0.078
            s = t * t * (3.0 - 2.0 * t)
            for g in list(v.groups):
                vg_map[id_to_name[g.group]].remove([v.index])
            _set_vweights(v.index, {head_b: s, neck_b: 0.55 * (1.0 - s), s3: 0.45 * (1.0 - s)}, vg_map, outfit_obj, valid_bones)
            counts["cowl_blended"] += 1
        # 3) Rear hanging cape ignores arms/legs completely so dropping arms NEVER pulls the cape!
        elif pw.y > 0.075 and pw.z < z_sh and pw.z > o_min_z + 0.14 * o_h and abs(pw.x) <= 0.28:
            kept = {
                id_to_name[g.group]: float(g.weight)
                for g in v.groups
                if id_to_name[g.group] not in forbidden_cape and g.weight > 1e-4
            }
            for g in list(v.groups):
                vg_map[id_to_name[g.group]].remove([v.index])
            if kept:
                _set_vweights(v.index, kept, vg_map, outfit_obj, valid_bones)
            else:
                if pw.z >= z_waist + 0.12:
                    _set_vweights(v.index, {s3: 0.75, s2: 0.25}, vg_map, outfit_obj, valid_bones)
                elif pw.z >= z_waist - 0.05:
                    _set_vweights(v.index, {s2: 0.60, s1: 0.40}, vg_map, outfit_obj, valid_bones)
                else:
                    _set_vweights(v.index, {s1: 0.45, pel: 0.55}, vg_map, outfit_obj, valid_bones)
            counts["cape_pinned"] += 1
    return counts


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
    if args.swap_hands and not (args.rig_from and Path(args.rig_from).is_file()):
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
            # ZERO face squashing: rigid skull weighting above jawline + smooth neck ramp below!
            # ZERO cape pull / hood kink: slot-aware bone masks lock hood to `head` & pin cape off arms!
            hand_swap_info: dict[str, Any] = {}
            if args.swap_hands:
                gloved_obj, hand_swap_info = _retarget_arms_and_swap_hands(
                    bpy, bmesh, outfit, donor, arm_out, o_min_z, o_h, _make_glove_leather_mat(bpy)
                )
                if gloved_obj is not None:
                    keep_hero.add(gloved_obj)
                    gloved_faces = len(gloved_obj.data.polygons)
                    weight_counts[gloved_obj.name] = len(gloved_obj.data.vertices)
            weight_counts[outfit.name] = _sync_weights_kdtree(bpy, outfit, donor, arm_out, max_influences=4)
            slot_counts = _apply_outfit_slot_masks(outfit, arm_out, o_min_z, o_h, o_chin_z, o_front_y, has_hood)
            weight_counts[body.name] = _apply_anatomical_head_weights(body, arm_out, z_jaw=o_chin_z - 0.004, z_neck_lo=o_chin_z - 0.072, hair_mode=False)
            for rigid_o in (eyes, *brows, *lashes):
                weight_counts[rigid_o.name] = _sync_weights_kdtree(bpy, rigid_o, donor, arm_out, rigid_bone="head")
            for ho in hairs:
                weight_counts[ho.name] = _apply_anatomical_head_weights(ho, arm_out, z_jaw=o_chin_z - 0.015, z_neck_lo=o_chin_z - 0.095, hair_mode=True)

            rig_bones = len(arm_out.data.bones)
            # Remove all temporary donor meshes (keep only the clean aligned Armature!)
            for ro in rig_objs:
                if ro != arm_out:
                    bpy.data.objects.remove(ro, do_unlink=True)
        else:
            slot_counts = {}
    else:
        slot_counts = {}

    for o in list(bpy.data.objects):
        if o.type == "MESH" and o.name == "Icosphere" and len(o.data.vertices) <= 42:
            bpy.data.objects.remove(o, do_unlink=True)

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
        "hand_swap": hand_swap_info if arm_out is not None else {},
        "tucked_hair_verts": tucked,
        "rig_bones": rig_bones,
        "slot_counts": slot_counts,
        "weight_counts": weight_counts,
        "layers": [o.name for o in (outfit, *keep_hero)],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_in_blender())
