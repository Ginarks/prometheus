"""Studio-grade parametric humanoid pipeline: MPFB2 (MakeHuman for Blender) + hy3dpaint + rig-preserving GLB.

Solves the fundamental failure mode of raw voxel/SDF Image->3D models on bare humanoids
(fused fingers, pinched faces, broken necks, non-animatable triangle soup) by:
  1. Generating a clean, all-quad, 53-bone rigged MPFB2 human base mesh (0 GB VRAM, <1s)
     sized from natural prompt descriptors (gender, proportions, build, age, pose).
  2. Painting AI likeness & PBR maps (albedo/metallic/roughness) directly onto MPFB2's
     anatomical UV layout via `hunyuan3d_cli.py --mesh ... --keep-uv --face-focus --hand-focus`
     (skipping the slow `hy3dshape` SDF stage completely).
  3. Re-attaching the painted PBR maps directly onto the original all-quad rigged `.blend`
     (with optional Hunyuan3D-sculpted hair/armor/weapon attachments parented to skeleton bones)
     and exporting a game-ready, animatable `.glb`.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any


def infer_mpfb_macros(prompt: str) -> dict[str, Any]:
    """Infer MPFB2 macro slider values from natural-language character prompt cues."""
    low = (prompt or "").lower()
    macro: dict[str, Any] = {
        "gender": 0.5,
        "age": 0.45,
        "muscle": 0.48,
        "weight": 0.48,
        "proportions": 0.55,
        "height": 0.55,
        "cupsize": 0.55,
        "firmness": 0.65,
    }
    if re.search(r"\b(?:woman|female|girl|lady|heroine|goddess|witch|queen|elf\s+woman|princess|sorceress)\b", low):
        macro["gender"] = 0.0
        macro["proportions"] = 0.64
        macro["cupsize"] = 0.65
        macro["firmness"] = 0.72
        macro["muscle"] = 0.38
        macro["weight"] = 0.46
    elif re.search(r"\b(?:man|male|boy|king|knight|paladin|warrior|soldier|barbarian|wizard|samurai|ninja)\b", low):
        macro["gender"] = 1.0
        macro["muscle"] = 0.64
        macro["height"] = 0.65
        macro["proportions"] = 0.58

    if re.search(r"\b(?:curvy|voluptuous|hourglass|busty)\b", low):
        macro["cupsize"] = 0.80
        macro["weight"] = 0.56
        macro["proportions"] = 0.72
    if re.search(r"\b(?:slim|slender|petite|lean|thin|elf)\b", low):
        macro["weight"] = 0.34
        macro["muscle"] = 0.36
    if re.search(r"\b(?:muscular|athletic|buff|heroic|strong|amazon)\b", low):
        macro["muscle"] = 0.78
        macro["proportions"] = 0.66
    if re.search(r"\b(?:heavy|stocky|broad|dwarf|plump)\b", low):
        macro["weight"] = 0.74
    if re.search(r"\b(?:tall|amazon|giant)\b", low):
        macro["height"] = 0.78
    elif re.search(r"\b(?:short|petite|dwarf|halfling)\b", low):
        macro["height"] = 0.25
    if re.search(r"\b(?:young|teen|youthful)\b", low):
        macro["age"] = 0.32
    elif re.search(r"\b(?:old|elder|ancient|aged|veteran)\b", low):
        macro["age"] = 0.78
    return macro


def mpfb_is_available(blender_bin: str | None = None) -> bool:
    """Return True if Blender is available and the official MPFB2 extension is installed."""
    eff_blender = blender_bin or shutil.which("blender")
    if not eff_blender:
        return False
    # Fast filesystem check first (standard Blender 4.2+/5.x extension path)
    cfg_root = Path.home() / ".config" / "blender"
    if cfg_root.is_dir():
        for cand in cfg_root.glob("*/extensions/*/mpfb/__init__.py"):
            if cand.is_file():
                return True
    try:
        proc = subprocess.run(
            [
                eff_blender,
                "-b",
                "--python-exit-code",
                "1",
                "--python-expr",
                "import bl_ext.blender_org.mpfb; print('MPFB_OK')",
            ],
            capture_output=True,
            text=True,
            timeout=25,
        )
        return proc.returncode == 0 and "MPFB_OK" in (proc.stdout or "")
    except Exception:
        return False


def install_mpfb_extension(blender_bin: str | None = None) -> tuple[bool, str]:
    """Install and enable the official MPFB2 extension via Blender's extension CLI."""
    eff_blender = blender_bin or shutil.which("blender")
    if not eff_blender:
        return False, "blender binary not found on PATH"
    try:
        p1 = subprocess.run(
            [eff_blender, "--online-mode", "--command", "extension", "sync"],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if p1.returncode != 0:
            err = (p1.stderr or p1.stdout or f"exit {p1.returncode}").strip()[-260:]
            return False, f"extension sync failed: {err}"
        p2 = subprocess.run(
            [eff_blender, "--online-mode", "--command", "extension", "install", "mpfb", "--enable"],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if p2.returncode != 0:
            err = (p2.stderr or p2.stdout or f"exit {p2.returncode}").strip()[-260:]
            return False, f"mpfb install failed: {err}"
        return True, "MPFB2 installed and enabled in Blender"
    except Exception as exc:
        return False, str(exc)


_BLENDER_MPFB_BASE_SCRIPT = r'''
import json
import math
import sys
from pathlib import Path
import bpy
from mathutils import Euler, Vector

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
out_blend = Path(argv[0])
out_obj = Path(argv[1])
cfg = json.loads(argv[2]) if len(argv) > 2 else {}
macro_in = dict(cfg.get("macro") or {})
pose = str(cfg.get("pose") or "a").strip().lower()
subdivide = max(0, min(2, int(cfg.get("subdivide", 1))))
add_rig = bool(cfg.get("rig", True))

from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.targetservice import TargetService

# Clear default cube/light/camera without --factory-startup so MPFB2 extension stays loaded.
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)

macro = TargetService.get_default_macro_info_dict()
for k, v in macro_in.items():
    if k in macro and isinstance(v, (int, float)):
        macro[k] = max(0.0, min(1.0, float(v)))

human = HumanService.create_human(
    mask_helpers=True,
    detailed_helpers=True,
    extra_vertex_groups=True,
    feet_on_ground=True,
    scale=0.1,
    macro_detail_dict=macro,
)
TargetService.bake_targets(human)

# Locate eye socket centers from MPFB2 helper vertex groups BEFORE stripping helpers.
eye_specs = []
for vg_name, eye_name in (("helper-l-eye", "Eye_L"), ("helper-r-eye", "Eye_R")):
    vg = human.vertex_groups.get(vg_name)
    if vg is None:
        continue
    idx = vg.index
    e_pts = [
        human.matrix_world @ v.co
        for v in human.data.vertices
        if any(g.group == idx and g.weight > 0.2 for g in v.groups)
    ]
    if len(e_pts) >= 4:
        bmin = Vector((min(p.x for p in e_pts), min(p.y for p in e_pts), min(p.z for p in e_pts)))
        bmax = Vector((max(p.x for p in e_pts), max(p.y for p in e_pts), max(p.z for p in e_pts)))
        ctr = (bmin + bmax) * 0.5
        rad = max(0.009, min(0.018, (bmax - bmin).length * 0.28))
        eye_specs.append((eye_name, ctr, rad))

# Add clean rigged 53-bone game_engine skeleton BEFORE stripping helper JointCubes so MPFB2 computes exact joint positions!
rig = None
if add_rig:
    rig = HumanService.add_builtin_rig(human, "game_engine", import_weights=True)

# Strip MPFB2 helper cages while preserving clean all-quad body topology + UVMap + all 53 bone vertex groups.
bpy.ops.object.select_all(action="DESELECT")
human.select_set(True)
bpy.context.view_layer.objects.active = human
if "Hide helpers" in human.modifiers:
    bpy.ops.object.modifier_apply(modifier="Hide helpers")

if subdivide > 0:
    sub = human.modifiers.new("SmoothQuad", "SUBSURF")
    sub.levels = subdivide
    sub.render_levels = subdivide
    # Move SUBSURF above Armature so Catmull-Clark subdivides rest mesh + bone weights cleanly.
    try:
        bpy.ops.object.modifier_move_to_index(modifier=sub.name, index=0)
    except Exception:
        pass
    bpy.ops.object.modifier_apply(modifier=sub.name)

bpy.ops.object.shade_smooth()

if add_rig and pose in ("t", "t-pose") and rig is not None:
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    for bname, sign in (("upperarm_l", 1.0), ("upperarm_r", -1.0)):
        pb = rig.pose.bones.get(bname)
        if pb is not None:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler((0.0, 0.0, sign * math.radians(46.0)), "XYZ")
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    human.select_set(True)
    bpy.context.view_layer.objects.active = human
    for mod in list(human.modifiers):
        if mod.type == "ARMATURE":
            bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_mod = human.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = rig

def _skin_rigid_to_bone(ob, rig_ob, bone_name: str) -> None:
    """Attach a rigid mesh (`Eye_L`, `Hair`, `Helmet`) cleanly to a skeleton bone with exact world transform."""
    if rig_ob is None or bone_name not in rig_ob.data.bones:
        return
    vg = ob.vertex_groups.get(bone_name) or ob.vertex_groups.new(name=bone_name)
    all_idx = [v.index for v in ob.data.vertices]
    if all_idx:
        vg.add(all_idx, 1.0, "REPLACE")
    ob.parent = rig_ob
    ob.matrix_parent_inverse = rig_ob.matrix_world.inverted()
    arm = ob.modifiers.new("Armature", "ARMATURE")
    arm.object = rig_ob


# Remove any MPFB2 bone-shape widget meshes (e.g. Icosphere) so they never pollute GLB exports.
# Note: MPFB2's body mesh already includes closed eyelid/eye geometry that hy3dpaint paints irises onto directly.
keep_obs = {human}
if rig is not None:
    keep_obs.add(rig)
for extra_ob in list(bpy.context.scene.objects):
    if extra_ob not in keep_obs:
        try:
            bpy.data.objects.remove(extra_ob, do_unlink=True)
        except Exception:
            pass

# Export clean triangulated OBJ of the body mesh ONLY (exact MPFB2 UVMap intact!) for hy3dpaint.
bpy.ops.object.select_all(action="DESELECT")
human.select_set(True)
bpy.context.view_layer.objects.active = human
bpy.ops.wm.obj_export(
    filepath=str(out_obj),
    export_selected_objects=True,
    export_triangulated_mesh=True,
    export_uv=True,
    export_materials=False,
    forward_axis="NEGATIVE_Z",
    up_axis="Y",
)

# Save full rigged all-quad scene to .blend for texture & attachment finalization.
out_blend.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
print(f"MPFB_BASE_OK verts={len(human.data.vertices)} polys={len(human.data.polygons)} rig={rig is not None}")
'''


_BLENDER_MPFB_FINALIZE_SCRIPT = r'''
import json
import sys
from pathlib import Path
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
base_blend = Path(argv[0])
maps_dir = Path(argv[1])
out_glb = Path(argv[2])
cfg = json.loads(argv[3]) if len(argv) > 3 else {}
hair_glb_raw = str(cfg.get("hair_glb") or "").strip()
attachments = list(cfg.get("attachments") or [])

bpy.ops.wm.open_mainfile(filepath=str(base_blend))
scene = bpy.context.scene
human = bpy.data.objects.get("Human") or next((o for o in scene.objects if o.type == "MESH" and not o.name.startswith("Eye_")), None)
if human is None:
    raise RuntimeError("Human base mesh not found in base.blend")
rig = next((o for o in scene.objects if o.type == "ARMATURE"), None)

def _find_map(stem: str):
    for ext in (".png", ".jpg"):
        p = maps_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return None

albedo_p = _find_map("albedo")
rough_p = _find_map("roughness")
metal_p = _find_map("metallic")
normal_p = _find_map("normal")

mat = bpy.data.materials.new(name="HumanPBR")
mat.use_nodes = True
nt = mat.node_tree
bsdf = nt.nodes.get("Principled BSDF")
if bsdf is not None:
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.28
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.54
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.08
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.015
    if albedo_p is not None:
        tex_a = nt.nodes.new("ShaderNodeTexImage")
        img_a = bpy.data.images.load(str(albedo_p))
        img_a.pack()
        tex_a.image = img_a
        nt.links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])
    if rough_p is not None:
        tex_r = nt.nodes.new("ShaderNodeTexImage")
        img_r = bpy.data.images.load(str(rough_p))
        img_r.colorspace_settings.name = "Non-Color"
        img_r.pack()
        tex_r.image = img_r
        nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])
    if metal_p is not None:
        tex_m = nt.nodes.new("ShaderNodeTexImage")
        img_m = bpy.data.images.load(str(metal_p))
        img_m.colorspace_settings.name = "Non-Color"
        img_m.pack()
        tex_m.image = img_m
        nt.links.new(tex_m.outputs["Color"], bsdf.inputs["Metallic"])
    if normal_p is not None and "Normal" in bsdf.inputs:
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        img_n = bpy.data.images.load(str(normal_p))
        img_n.colorspace_settings.name = "Non-Color"
        img_n.pack()
        tex_n.image = img_n
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 0.35
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

human.data.materials.clear()
human.data.materials.append(mat)

# Compute skull bounds on Human so hair/helmet attachments snap cleanly onto the head bone.
bpy.context.view_layer.update()
h_pts = [human.matrix_world @ v.co for v in human.data.vertices]
z_min = min(p.z for p in h_pts)
z_max = max(p.z for p in h_pts)
H = max(0.1, z_max - z_min)
head_pts = [p for p in h_pts if p.z >= z_max - 0.145 * H]
if head_pts:
    hx0, hx1 = min(p.x for p in head_pts), max(p.x for p in head_pts)
    hy0, hy1 = min(p.y for p in head_pts), max(p.y for p in head_pts)
    hz0, hz1 = min(p.z for p in head_pts), max(p.z for p in head_pts)
    head_ctr = Vector(((hx0 + hx1) * 0.5, (hy0 + hy1) * 0.5, (hz0 + hz1) * 0.5))
    head_w = max(0.12, hx1 - hx0)
    head_h = max(0.15, hz1 - hz0)
else:
    head_ctr = Vector((0.0, 0.0, z_max - 0.075 * H))
    head_w = 0.15 * H
    head_h = 0.14 * H

def _seg_point_dist(p, a, b):
    ab = b - a
    l2 = ab.length_squared
    if l2 < 1e-12:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / l2))
    return (p - (a + ab * t)).length

def _bind_layer(ob, rig):
    """True-layer skinning: distance-based two-bone weights so garment layers
    follow the body instead of receiving a rigid full-weight head bind."""
    if rig is None or not rig.data.bones:
        return False
    mw = ob.matrix_world.copy()
    inv = rig.matrix_world.inverted()
    bones = [(b.name, inv @ (rig.matrix_world @ b.head_local), inv @ (rig.matrix_world @ b.tail_local)) for b in rig.data.bones]
    vgroups = {}
    total = 0
    for v in ob.data.vertices:
        pl = inv @ (mw @ v.co)
        ranked = sorted((( _seg_point_dist(pl, h, t), name) for name, h, t in bones))[:2]
        d0, n0 = ranked[0]
        pairs = [(max(1e-4, d0) ** -4.0, n0)]
        if len(ranked) > 1:
            d1, n1 = ranked[1]
            if 1e-6 < d1 - d0 < 0.08:  # near-body vertices blend across adjacent bones
                pairs.append((max(1e-4, d1) ** -4.0, n1))
        wsum = sum(w for w, _ in pairs)
        for w, name in pairs:
            vg = vgroups.get(name)
            if vg is None:
                vg = vgroups[name] = ob.vertex_groups.new(name=name)
            vg.add([v.index], min(1.0, w / wsum), "REPLACE")
        total += 1
    if total == 0:
        return False
    ob.parent = rig
    ob.matrix_parent_inverse = rig.matrix_world.inverted()
    arm = ob.modifiers.new("Armature", "ARMATURE")
    arm.object = rig
    return True

def _attach_mesh(glb_path: Path, node_name: str, mode: str):
    if not glb_path.is_file():
        return None
    before = {o.name for o in scene.objects}
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    bpy.context.view_layer.update()
    added = [o for o in scene.objects if o.name not in before]
    meshes = [o for o in added if o.type == "MESH"]
    empties = [o for o in added if o.type != "MESH"]
    if not meshes:
        return
    bpy.ops.object.select_all(action="DESELECT")
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = node_name
    mw = ob.matrix_world.copy()
    ob.parent = None
    ob.matrix_world = mw
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for em in empties:
        try:
            bpy.data.objects.remove(em, do_unlink=True)
        except Exception:
            pass
    pts = [ob.matrix_world @ v.co for v in ob.data.vertices]
    if not pts:
        return
    pmin = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    pmax = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    pdim = pmax - pmin
    if mode in ("hair", "helmet", "hat"):
        # Align top-crown and skull width onto head_ctr, letting long hair drape naturally below crown.
        top_band = [p for p in pts if p.z >= pmax.z - 0.35 * max(1e-4, pdim.z)]
        tw = max(1e-4, max(p.x for p in top_band) - min(p.x for p in top_band)) if len(top_band) >= 8 else max(1e-4, pdim.x)
        target_w = head_w * (1.28 if mode == "hair" else 1.18)
        sc = max(0.05, min(20.0, target_w / tw))
        ob.scale = (sc, sc, sc)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        pts2 = [ob.matrix_world @ v.co for v in ob.data.vertices]
        pmin2 = Vector((min(p.x for p in pts2), min(p.y for p in pts2), min(p.z for p in pts2)))
        pmax2 = Vector((max(p.x for p in pts2), max(p.y for p in pts2), max(p.z for p in pts2)))
        cx2 = 0.5 * (pmin2.x + pmax2.x)
        cy2 = 0.5 * (pmin2.y + pmax2.y)
        # Crown sits slightly above skull top (z_max + 0.015*H) and shifted slightly back in +Y for hair drape.
        shift = Vector((head_ctr.x - cx2, head_ctr.y + (0.025 * H if mode == "hair" else 0.0) - cy2, (z_max + 0.018 * H) - pmax2.z))
        ob.location += shift
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        if rig is not None and "head" in rig.data.bones:
            vg = ob.vertex_groups.get("head") or ob.vertex_groups.new(name="head")
            all_idx = [v.index for v in ob.data.vertices]
            if all_idx:
                vg.add(all_idx, 1.0, "REPLACE")
            ob.parent = rig
            ob.matrix_parent_inverse = rig.matrix_world.inverted()
            arm = ob.modifiers.new("Armature", "ARMATURE")
            arm.object = rig

attached_obs = []
if hair_glb_raw:
    _attach_mesh(Path(hair_glb_raw), "Hair", "hair")
for idx, att in enumerate(attachments):
    _attach_mesh(Path(att["path"]), str(att.get("name") or f"Attachment_{idx}"), str(att.get("slot") or "hair"))

bpy.ops.object.select_all(action="DESELECT")
for o in scene.objects:
    if o.type in ("MESH", "ARMATURE") and not o.name.startswith("Icosphere"):
        o.select_set(True)
out_glb.parent.mkdir(parents=True, exist_ok=True)
ext = out_glb.suffix.lower()
bpy.ops.export_scene.gltf(
    filepath=str(out_glb),
    export_format="GLB" if ext != ".gltf" else "GLTF_SEPARATE",
    use_selection=True,
    export_materials="EXPORT",
    export_skins=True,
    export_yup=True,
)
print(f"MPFB_FINAL_OK polys={len(human.data.polygons)} rigged={rig is not None}")
'''


def build_mpfb_base(
    *,
    out_blend: Path,
    out_paint_obj: Path,
    prompt: str = "",
    pose: str = "a",
    subdivide: int = 1,
    rig: bool = True,
    blender_bin: str | None = None,
    timeout: int = 90,
) -> tuple[bool, str]:
    """Generate a clean all-quad rigged MPFB2 base (.blend + paint .obj) in headless Blender."""
    eff_blender = blender_bin or shutil.which("blender")
    if not eff_blender:
        return False, "blender binary not found on PATH"
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    out_paint_obj.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "macro": infer_mpfb_macros(prompt),
        "pose": (pose or "a").strip().lower(),
        "subdivide": int(subdivide),
        "rig": bool(rig),
    }
    tmp_script: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="gin_mpfb_base_",
            suffix=".py",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as tf:
            tf.write(_BLENDER_MPFB_BASE_SCRIPT)
            tmp_script = Path(tf.name)
        proc = subprocess.run(
            [
                eff_blender,
                "-b",
                "--python-exit-code",
                "1",
                "--python",
                str(tmp_script),
                "--",
                str(out_blend),
                str(out_paint_obj),
                json.dumps(payload),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except Exception as exc:
        return False, str(exc)
    finally:
        if tmp_script is not None:
            tmp_script.unlink(missing_ok=True)

    if proc.returncode != 0 or not out_blend.is_file() or not out_paint_obj.is_file():
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-320:]
        return False, err
    info = next((ln for ln in (proc.stdout or "").splitlines() if ln.startswith("MPFB_BASE_OK")), "MPFB_BASE_OK")
    return True, info


def detect_concept_pose(image_path: Path) -> str:
    """Detect whether a front humanoid concept image is in wide T-pose (`'t'`) or angled A-pose (`'a'`)."""
    try:
        from PIL import Image
        import numpy as np

        if not image_path.is_file():
            return "a"
        with Image.open(image_path) as im:
            small = im.convert("RGBA").resize((192, 192))
        arr = np.asarray(small, dtype=np.float32)
        alpha = arr[..., 3]
        if float(alpha.min()) < 220.0:
            fg = alpha > 32.0
        else:
            rgb = arr[..., :3]
            # Per-row left/right edge median handles vertical studio gradients cleanly.
            bg_row = np.median(np.concatenate([rgb[:, :5, :], rgb[:, -5:, :]], axis=1), axis=1, keepdims=True)
            fg = np.linalg.norm(rgb - bg_row, axis=-1) > 18.0

        ys, xs = np.where(fg)
        if len(ys) < 100:
            return "a"
        y0, y1 = int(ys.min()), int(ys.max())
        h = max(1, y1 - y0)

        def _band_span(f0: float, f1: float) -> float:
            r0, r1 = y0 + int(f0 * h), y0 + int(f1 * h)
            sub = fg[max(0, r0) : min(192, max(r0 + 1, r1)), :]
            cols = np.where(sub.any(axis=0))[0]
            return float(cols.max() - cols.min()) if len(cols) >= 2 else 0.0

        arm_high_span = _band_span(0.18, 0.34)
        waist_span = _band_span(0.42, 0.56)
        hip_span = _band_span(0.56, 0.72)
        if arm_high_span > 0.65 * h and arm_high_span > max(waist_span, hip_span, 1.0) * 1.65:
            return "t"
    except Exception:
        pass
    return "a"


def finalize_rigged_character(
    *,
    base_blend: Path,
    maps_dir: Path,
    out_glb: Path,
    hair_glb: Path | None = None,
    attachments: list[dict[str, str]] | None = None,
    polish_pbr: bool = True,
    blender_bin: str | None = None,
    timeout: int = 90,
) -> tuple[bool, str]:
    """Polish PBR maps, attach onto the rigged all-quad MPFB2 .blend, and export studio .glb."""
    eff_blender = blender_bin or shutil.which("blender")
    if not eff_blender:
        return False, "blender binary not found on PATH"
    if not base_blend.is_file():
        return False, f"base blend not found: {base_blend}"
    if polish_pbr and maps_dir.is_dir():
        try:
            from engine.pbr_polish import refine_human_pbr_maps

            refine_human_pbr_maps(maps_dir, is_mpfb_uv=True)
        except Exception:
            pass
    payload = {
        "hair_glb": str(hair_glb) if (hair_glb is not None and hair_glb.is_file()) else "",
        "attachments": list(attachments or []),
    }
    tmp_script: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="gin_mpfb_fin_",
            suffix=".py",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as tf:
            tf.write(_BLENDER_MPFB_FINALIZE_SCRIPT)
            tmp_script = Path(tf.name)
        proc = subprocess.run(
            [
                eff_blender,
                "-b",
                "--python-exit-code",
                "1",
                "--python",
                str(tmp_script),
                "--",
                str(base_blend),
                str(maps_dir),
                str(out_glb),
                json.dumps(payload),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except Exception as exc:
        return False, str(exc)
    finally:
        if tmp_script is not None:
            tmp_script.unlink(missing_ok=True)

    if proc.returncode != 0 or not out_glb.is_file():
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-320:]
        return False, err
    info = next((ln for ln in (proc.stdout or "").splitlines() if ln.startswith("MPFB_FINAL_OK")), "MPFB_FINAL_OK")
    return True, info
