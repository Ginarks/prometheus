"""Rigid Single-Bone Asset Attachment Tool (`gintools/rigid_attach.py`).

Implements the `lochara` / AAA game-engine socket-attachment pattern:
  - Attach any standalone rigid prop/armor part (`.glb`, `.gltf`, `.obj`, `.stl`) — e.g.
    swords, daggers, hammers, shields, helmets, pauldrons, crowns, masks, holsters, wings —
    to a single named bone on a rigged character GLB.
  - Locks **100% of the part's vertices to that one bone** (weight = `1.0`, zero skin-weight
    mush, zero joint squash!), while keeping Blender's `Armature` modifier active and Pure-LBS
    (`use_deform_preserve_volume = False`).
  - Supports automatic sibling texture discovery for CC0 `.obj` assets (`.mhmat` diffuse/normal
    references or common texture names in the same folder).
  - Supports alignment modes (`auto`, `center`, `base`, `grip`, `origin`) plus `scale`,
    `offset=x,y,z`, `rot=rx,ry,rz` (degrees), and `name=<mesh_name>`.

Usage:
    blender --background --python gintools/rigid_attach.py -- \\
        --hero /tmp/hybrid_v15_rigged.glb \\
        --bone hand_r \\
        --part assets/library/packs/equipment01/clothes/joepal_crude_sword/crudesword.obj \\
        --out /tmp/hero_armed.glb \\
        --align grip --scale 1.0 --rot 90,0,0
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

# Friendly shorthand aliases -> 53-bone MPFB2 `game_engine` skeleton bone names.
BONE_ALIASES: dict[str, str] = {
    "r_hand": "hand_r",
    "right_hand": "hand_r",
    "l_hand": "hand_l",
    "left_hand": "hand_l",
    "helmet": "head",
    "hat": "head",
    "crown": "head",
    "mask": "head",
    "back": "spine_03",
    "chest": "spine_03",
    "torso": "spine_02",
    "waist": "pelvis",
    "hip": "pelvis",
    "hips": "pelvis",
    "shoulder_l": "upperarm_l",
    "pauldron_l": "upperarm_l",
    "shoulder_r": "upperarm_r",
    "pauldron_r": "upperarm_r",
    "forearm_l": "lowerarm_l",
    "shield": "lowerarm_l",
    "forearm_r": "lowerarm_r",
    "neck": "neck_01",
    "hip_l": "thigh_l",
    "hip_r": "thigh_r",
    "boot_l": "foot_l",
    "boot_r": "foot_r",
}


def resolve_bone_name(bone: str, available: list[str] | None = None) -> str:
    """Resolve friendly bone alias case-insensitively against available skeleton bones."""
    raw = (bone or "").strip()
    mapped = BONE_ALIASES.get(raw.lower(), raw)
    if not available:
        return mapped
    by_low = {b.lower(): b for b in available}
    return by_low.get(mapped.lower()) or by_low.get(raw.lower()) or mapped


def run_rigid_attach(
    hero_glb: str | Path,
    bone: str,
    part_path: str | Path,
    out_glb: str | Path,
    *,
    scale: float = 1.0,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    align: str = "auto",
    part_name: str = "",
    preserve_world: bool = False,
    alpha_mode: str = "BLEND",
    timeout: int = 120,
) -> dict[str, Any]:
    """Invoke headless Blender to attach a rigid 3D part 100% onto a single skeleton bone."""
    from gintools.hair_card_atlas import patch_glb_hair_alpha_mask

    h_p = Path(hero_glb)
    p_p = Path(part_path)
    out_p = Path(out_glb)
    if not h_p.is_file():
        raise FileNotFoundError(f"Hero GLB not found: {h_p}")
    if not p_p.is_file():
        raise FileNotFoundError(f"Part mesh not found: {p_p}")
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found in PATH")

    cmd = [
        blender_bin,
        "--background",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--hero",
        str(h_p),
        "--bone",
        resolve_bone_name(bone),
        "--part",
        str(p_p),
        "--out",
        str(out_p),
        "--scale",
        str(scale),
        "--offset",
        f"{offset[0]},{offset[1]},{offset[2]}",
        "--rot",
        f"{rot_deg[0]},{rot_deg[1]},{rot_deg[2]}",
        "--align",
        str(align),
    ]
    if part_name:
        cmd.extend(["--name", part_name])
    if preserve_world:
        cmd.append("--preserve-world")

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"rigid_attach failed: {(proc.stderr or proc.stdout)[-400:]}")
    patch_glb_hair_alpha_mask(out_p, cutoff=0.14, alpha_mode=alpha_mode)
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if "RIGID_ATTACH_OK" in ln), "")
    if line:
        try:
            return json.loads(line.split("RIGID_ATTACH_OK", 1)[1].strip())
        except Exception:
            pass
    return {"ok": True, "out": str(out_p)}


def _parse_vec3(s: str) -> tuple[float, float, float]:
    vals = [float(x.strip()) for x in (s or "0,0,0").split(",") if x.strip()]
    while len(vals) < 3:
        vals.append(0.0)
    return (vals[0], vals[1], vals[2])


def _find_obj_textures(obj_path: Path) -> tuple[Path | None, Path | None]:
    """Discover diffuse/normal textures for a CC0 `.obj` via sibling `.mhmat` or filenames."""
    folder = obj_path.parent
    diffuse: Path | None = None
    normal: Path | None = None
    for mh in sorted(folder.glob("*.mhmat")):
        for line in mh.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) < 2:
                continue
            k, v = parts[0].lower(), parts[1].strip()
            cand = folder / v
            if k == "diffusetexture" and cand.is_file() and diffuse is None:
                diffuse = cand
            elif k == "normalmaptexture" and cand.is_file() and normal is None:
                normal = cand
    imgs = sorted([p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")])
    for p in imgs:
        low = p.name.lower()
        if any(tok in low for tok in ("normal", "noraml", "_n.", "_nrm")):
            if normal is None:
                normal = p
        elif any(tok in low for tok in ("diffuse", "albedo", "color", "base")) or diffuse is None:
            if diffuse is None and "thumb" not in low:
                diffuse = p
    return diffuse, normal


def _blender_apply_obj_pbr(bpy: Any, mesh_obj: Any, obj_path: Path, mat_label: str) -> bool:
    """Attach discovered `.mhmat`/sibling PBR textures to an imported `.obj` mesh."""
    diffuse, normal = _find_obj_textures(obj_path)
    if diffuse is None and normal is None:
        return False
    mat = bpy.data.materials.new(f"Rigid_{mat_label}")
    mat.use_nodes = True
    mat.use_backface_culling = False
    nt = mat.node_tree
    bs = nt.nodes.get("Principled BSDF")
    if bs is None:
        return False
    if diffuse is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(diffuse))
        tex.image.colorspace_settings.name = "sRGB"
        nt.links.new(tex.outputs["Color"], bs.inputs["Base Color"])
    if normal is not None:
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.image = bpy.data.images.load(str(normal))
        ntex.image.colorspace_settings.name = "Non-Color"
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 0.85
        nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bs.inputs["Normal"])
    bs.inputs["Roughness"].default_value = 0.42
    bs.inputs["Metallic"].default_value = 0.45 if any(w in mat_label.lower() for w in ("sword", "dagger", "helmet", "casco", "armor", "shield", "hammer")) else 0.08
    if not mesh_obj.data.materials:
        mesh_obj.data.materials.append(mat)
    else:
        for i in range(len(mesh_obj.data.materials)):
            mesh_obj.data.materials[i] = mat
    return True


def _import_part_object(bpy: Any, part_path: Path, label: str) -> Any:
    before = set(bpy.data.objects)
    ext = part_path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(part_path))
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(part_path))
        else:
            bpy.ops.import_scene.obj(filepath=str(part_path))
    elif ext == ".stl":
        if hasattr(bpy.ops.wm, "stl_import"):
            bpy.ops.wm.stl_import(filepath=str(part_path))
        else:
            bpy.ops.import_mesh.stl(filepath=str(part_path))
    else:
        raise RuntimeError(f"Unsupported part format: {ext}")

    added_meshes = [o for o in bpy.data.objects if o not in before and o.type == "MESH" and o.name != "Icosphere"]
    # Remove any stray imported armatures/empties
    for o in list(bpy.data.objects):
        if o not in before and o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    if not added_meshes:
        raise RuntimeError(f"No mesh found in part: {part_path}")

    bpy.ops.object.select_all(action="DESELECT")
    for o in added_meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = added_meshes[0]
    if len(added_meshes) > 1:
        bpy.ops.object.join()
    part_obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    part_obj.name = label
    if ext == ".obj":
        # Check if existing materials already have image textures; otherwise attach discovered sibling maps
        has_tex = any(
            m and m.use_nodes and any(n.type == "TEX_IMAGE" and n.image for n in m.node_tree.nodes)
            for m in part_obj.data.materials
        )
        if not has_tex:
            _blender_apply_obj_pbr(bpy, part_obj, part_path, label)
    return part_obj


def _main() -> None:
    import bpy
    from mathutils import Euler, Matrix, Vector

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--hero", required=True)
    ap.add_argument("--bone", required=True)
    ap.add_argument("--part", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--offset", default="0,0,0")
    ap.add_argument("--rot", default="0,0,0")
    ap.add_argument("--align", default="auto", choices=["auto", "center", "base", "grip", "origin"])
    ap.add_argument("--name", default="")
    ap.add_argument("--preserve-world", action="store_true")
    args = ap.parse_args(argv)

    offset = _parse_vec3(args.offset)
    rot_deg = _parse_vec3(args.rot)
    part_path = Path(args.part)
    label = args.name or f"Attached_{part_path.stem}"

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.hero))

    # Drop Blender's stray bone-shape helper mesh if present from prior export
    for o in list(bpy.data.objects):
        if o.type == "MESH" and o.name == "Icosphere" and len(o.data.vertices) <= 42:
            bpy.data.objects.remove(o, do_unlink=True)

    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not arms:
        raise RuntimeError(f"Hero GLB has no armature/skeleton: {args.hero}")
    arm = arms[0]
    bone_names = [b.name for b in arm.data.bones]
    target_bone = resolve_bone_name(args.bone, bone_names)
    if target_bone not in arm.data.bones:
        raise RuntimeError(f"Bone '{args.bone}' not found in armature (sample: {bone_names[:12]})")

    part_obj = _import_part_object(bpy, part_path, label)
    bpy.context.view_layer.update()

    # Compute smart surface-aware anchor so weapons/helmets fit BOTH standard A-pose AND hybrid T-pose meshes!
    bone_obj = arm.data.bones[target_bone]
    bone_head_w = arm.matrix_world @ bone_obj.head_local
    bone_tail_w = arm.matrix_world @ bone_obj.tail_local
    bone_mid_w = (bone_head_w + bone_tail_w) * 0.5
    bind_bone = target_bone
    anchor_override: Vector | None = None

    if target_bone.lower() in ("hand_r", "hand_l") and not args.preserve_world:
        from collections import Counter

        body_meshes = [
            o for o in bpy.data.objects
            if o.type == "MESH" and o.name != part_obj.name and o.name != "Icosphere" and len(o.data.vertices) > 500
        ]
        # 1) Prefer real vertices actually weighted to `hand_r`/`hand_l`
        w_pts: list[Vector] = []
        for bm in body_meshes:
            vg_b = bm.vertex_groups.get(target_bone)
            if vg_b is None:
                continue
            gi = vg_b.index
            for v in bm.data.vertices:
                if any(g.group == gi and g.weight >= 0.35 for g in v.groups):
                    w_pts.append(bm.matrix_world @ v.co)
        if w_pts:
            # Compute exact curled-fist palm grip center when finger bones exist (`middle_01_*` -> palm!)
            side_sfx = target_bone.lower()[-2:]  # `_r` or `_l`
            m1_b = arm.data.bones.get(f"middle_01{side_sfx}")
            h_b = arm.data.bones.get(target_bone)
            if m1_b is not None and h_b is not None:
                h_pos = arm.matrix_world @ h_b.head_local
                m_pos = arm.matrix_world @ m1_b.head_local
                # Center handle right inside the hollow of the 4 curled fingers (`palm` side `-0.028m Z`)!
                anchor_override = h_pos.lerp(m_pos, 0.88) + Vector((0.0, 0.0, -0.028))
            else:
                anchor_override = sum(w_pts, Vector((0.0, 0.0, 0.0))) / len(w_pts)
        else:
            # 2) Hybrid T-pose fallback: find actual lateral gloved hand extremity & its driving bone!
            sign = -1.0 if target_bone.lower() == "hand_r" else 1.0
            cand_objs = [o for o in body_meshes if any(k in o.name.lower() for k in ("outfit", "body"))] or body_meshes
            # Pick mesh with widest lateral reach above hip height
            best_pts: list[tuple[Vector, Any, Any]] = []
            for bm in cand_objs:
                z_vals = [(bm.matrix_world @ v.co).z for v in bm.data.vertices]
                if not z_vals:
                    continue
                z_lo, z_hi = min(z_vals), max(z_vals)
                z_cut = z_lo + 0.62 * (z_hi - z_lo)
                side_verts = [
                    (bm.matrix_world @ v.co, bm, v)
                    for v in bm.data.vertices
                    if (bm.matrix_world @ v.co).z >= z_cut and sign * (bm.matrix_world @ v.co).x > 0.45
                ]
                if side_verts:
                    max_reach = max(sign * p.x for p, _, _ in side_verts)
                    palm_band = [
                        item for item in side_verts
                        if (max_reach - 0.14) <= sign * item[0].x <= (max_reach - 0.05)
                    ]
                    if len(palm_band) > len(best_pts):
                        best_pts = palm_band
            if best_pts:
                anchor_override = sum((p for p, _, _ in best_pts), Vector((0.0, 0.0, 0.0))) / len(best_pts)
                dom = Counter()
                for _, bm, v in best_pts:
                    if v.groups:
                        vnames = {g.index: g.name for g in bm.vertex_groups}
                        top = max(v.groups, key=lambda g: g.weight)
                        bn = vnames.get(top.group)
                        if bn in arm.data.bones:
                            dom[bn] += 1
                if dom:
                    bind_bone = dom.most_common(1)[0][0]

    if not args.preserve_world:
        pts_local = [v.co.copy() for v in part_obj.data.vertices]
        xs = [p.x for p in pts_local]
        ys = [p.y for p in pts_local]
        zs = [p.z for p in pts_local]
        cx, cy, cz = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.5 * (min(zs) + max(zs))
        dim_x, dim_y, dim_z = max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)
        max_dim = max(dim_x, dim_y, dim_z, 1e-6)

        # Auto-detect MakeHuman decimeter `.obj` scale (>2.5 units tall for a weapon/helmet)
        auto_scale = 1.0
        if part_path.suffix.lower() == ".obj" and max_dim > 2.2:
            auto_scale = 0.10
        eff_scale = float(args.scale) * auto_scale

        mode = args.align
        if mode == "auto":
            if "head" in target_bone.lower():
                mode = "center"
            elif "hand" in target_bone.lower():
                mode = "grip"
            else:
                mode = "center"

        if mode == "grip":
            # PCA principal-axis grip alignment: works cleanly even for diagonal MakeHuman `.obj` weapons!
            import numpy as _np

            arr = _np.array([[p.x, p.y, p.z] for p in pts_local], dtype=_np.float64)
            mean_p = arr.mean(axis=0)
            cov = _np.cov((arr - mean_p).T)
            eigvals, eigvecs = _np.linalg.eigh(cov)
            u_long = eigvecs[:, int(_np.argmax(eigvals))]
            u_long /= _np.linalg.norm(u_long) + 1e-12
            proj = (arr - mean_p) @ u_long
            p_lo, p_hi = float(proj.min()), float(proj.max())
            p_len = max(1e-6, p_hi - p_lo)
            # Pick handle/pommel end robustly: a sword TIP tapers sharply at the outermost 12%,
            # while the guard/handle end stays noticeably wider at 12%-28% from the end!
            def _mean_rad(b_pts):
                if len(b_pts) < 3:
                    return 0.0
                rel = b_pts - b_pts.mean(axis=0)
                perp = rel - (rel @ u_long)[:, None] * u_long[None, :]
                return float(_np.linalg.norm(perp, axis=1).mean())
            lo_tip = arr[proj <= p_lo + 0.10 * p_len]
            hi_tip = arr[proj >= p_hi - 0.10 * p_len]
            lo_guard = arr[(proj >= p_lo + 0.10 * p_len) & (proj <= p_lo + 0.30 * p_len)]
            hi_guard = arr[(proj >= p_hi - 0.30 * p_len) & (proj <= p_hi - 0.10 * p_len)]
            lo_score = _mean_rad(lo_guard) / max(_mean_rad(lo_tip), 1e-4)
            hi_score = _mean_rad(hi_guard) / max(_mean_rad(hi_tip), 1e-4)
            if _mean_rad(hi_guard) > _mean_rad(lo_guard) * 1.08 or (abs(_mean_rad(hi_guard) - _mean_rad(lo_guard)) < 0.05 and hi_score > lo_score):
                # High end is the crossguard/handle -> flip so `u_long` runs handle -> blade tip!
                u_long = -u_long
                proj = -proj
                p_lo, p_hi = float(proj.min()), float(proj.max())
            # Grip center = red-leather handle notch squarely between pommel and crossguard (4%..13% from pommel)!
            grip_band = arr[(proj >= p_lo + 0.04 * p_len) & (proj <= p_lo + 0.13 * p_len)]
            pivot_np = grip_band.mean(axis=0) if len(grip_band) >= 3 else (mean_p + u_long * (p_lo + 0.09 * p_len))
            pivot = Vector((float(pivot_np[0]), float(pivot_np[1]), float(pivot_np[2])))
            anchor = anchor_override if anchor_override is not None else bone_mid_w

            # Align weapon's true blade axis straight forward through her clenched fist!
            tgt_axis = Vector((0.0, -1.0, 0.0))
            side_sfx = target_bone.lower()[-2:]
            i1_b = arm.data.bones.get(f"index_01{side_sfx}")
            p1_b = arm.data.bones.get(f"pinky_01{side_sfx}")
            if i1_b is not None and p1_b is not None:
                tgt_axis = ((arm.matrix_world @ i1_b.head_local) - (arm.matrix_world @ p1_b.head_local)).normalized()
            q_align = Vector((float(u_long[0]), float(u_long[1]), float(u_long[2]))).rotation_difference(tgt_axis)
            align_mat = q_align.to_matrix().to_4x4()
            rot_mat = Euler((math.radians(rot_deg[0]), math.radians(rot_deg[1]), math.radians(rot_deg[2])), "XYZ").to_matrix().to_4x4() @ align_mat
            mat = (
                Matrix.Translation(anchor + Vector(offset))
                @ rot_mat
                @ Matrix.Scale(eff_scale, 4)
                @ Matrix.Translation(-pivot)
            )
            part_obj.matrix_world = mat
        else:
            if mode == "base":
                pivot = Vector((cx, cy, min(zs)))
                anchor = anchor_override if anchor_override is not None else bone_head_w
            elif mode == "center":
                pivot = Vector((cx, cy, cz))
                anchor = anchor_override if anchor_override is not None else (
                    bone_mid_w if "head" not in target_bone.lower() else bone_head_w + Vector((0.0, 0.0, 0.095))
                )
            else:
                pivot = Vector((0.0, 0.0, 0.0))
                anchor = anchor_override if anchor_override is not None else bone_head_w

            rot_mat = Euler((math.radians(rot_deg[0]), math.radians(rot_deg[1]), math.radians(rot_deg[2])), "XYZ").to_matrix().to_4x4()
            mat = (
                Matrix.Translation(anchor + Vector(offset))
                @ rot_mat
                @ Matrix.Scale(eff_scale, 4)
                @ Matrix.Translation(-pivot)
            )
            part_obj.matrix_world = mat
    else:
        eff_scale = float(args.scale)

    # Bake world transform into mesh vertices aligned with armature's world matrix so skinning is exact!
    bpy.context.view_layer.update()
    inv_arm = arm.matrix_world.inverted()
    local_to_arm = inv_arm @ part_obj.matrix_world
    part_obj.data.transform(local_to_arm)
    part_obj.matrix_world = arm.matrix_world.copy()
    part_obj.data.update()

    # Replace vertex groups with a single 100%-locked rigid bone weight (zero joint mush!)
    part_obj.vertex_groups.clear()
    vg = part_obj.vertex_groups.new(name=bind_bone)
    all_idx = list(range(len(part_obj.data.vertices)))
    vg.add(all_idx, 1.0, "REPLACE")

    # Parent to armature + Pure-LBS Armature modifier (preserve exact world-to-armature alignment!)
    part_obj.parent = arm
    part_obj.matrix_parent_inverse = arm.matrix_world.inverted()
    for m in list(part_obj.modifiers):
        if m.type == "ARMATURE":
            part_obj.modifiers.remove(m)
    mod = part_obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    mod.use_deform_preserve_volume = False

    # Select armature + all real meshes and export cleanly
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    exported_meshes = []
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name != "Icosphere":
            o.select_set(True)
            exported_meshes.append(o.name)
    bpy.context.view_layer.objects.active = arm

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_p),
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_skins=True,
        export_animations=True,
        export_yup=True,
        export_materials="EXPORT",
    )
    print(
        "RIGID_ATTACH_OK "
        + json.dumps(
            {
                "ok": True,
                "out": str(out_p),
                "bone": target_bone,
                "bound_bone": bind_bone,
                "palm_snapped": anchor_override is not None,
                "part_name": part_obj.name,
                "part_verts": len(all_idx),
                "part_faces": len(part_obj.data.polygons),
                "effective_scale": round(eff_scale, 4),
                "align": args.align,
                "preserve_world": bool(args.preserve_world),
                "meshes": exported_meshes,
            }
        )
    )


if __name__ == "__main__":
    _main()
