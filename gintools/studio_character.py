"""Unified 1-Command Studio Character Pipeline (`gintools/studio_character.py`).

Links the entire native Prometheus 3D character stack into ONE clean CLI & Python API:
  1. Optional `--image <concept.png>` -> `scripts/hunyuan3d_cli.py --no-texture` reference mesh
  2. Uncropped artist-sculpted CC0 rig + wardrobe (`studio_female_base.py` / `studio_male_base.py`)
     with optional `--custom-ref <mesh.glb|obj>` encoded as the 27th live `custom_fit` morph (`0..1`)
  3. Quaternius UAL animation retargeting (`anim_retarget.py` -> 6 game-ready clips, 53/53 bones)
  4. Automated QA audit (`audit_character_glb` -> PASS/WARN/FAIL + JSON sidecar `<out>.studio.json`)
  5. Optional `--view` to open directly inside interactive WebGL Studio v5!

Examples:
  # Discover all genders, hairstyles, beards, outfits, presets & animation clips
  python3 -m gintools.studio_character --list-presets

  # Build animated male hero wrapped onto an external/Hunyuan3D mesh
  python3 -m gintools.studio_character --gender male --custom-ref /tmp/tri_m_heavy.glb \
      --custom-strength 0.9 --out /tmp/male_custom_anim.glb

  # Full Concept Image -> Hunyuan3D -> Female Studio Base -> UAL Anims -> Launch Studio
  python3 -m gintools.studio_character --gender female --image /path/to/concept.png \
      --out /tmp/heroine_anim.glb --view
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UAL_GLTF = REPO_ROOT / "assets" / "library" / "anims" / "quaternius_ual" / "glTF" / "AnimationLibrary_Godot_Standard.gltf"
DEFAULT_CLIPS = "Idle_Loop,Walk_Loop,Sprint_Loop,Jump_Start,Sword_Attack,Crouch_Fwd_Loop"


def list_studio_catalog() -> dict[str, Any]:
    """Return a machine-readable catalog of everything supported by the Studio pipeline."""
    from gintools.face_sliders import FACE_PRESETS, FACE_SLIDERS

    return {
        "genders": ("female", "male"),
        "default_clips": DEFAULT_CLIPS.split(","),
        "ual_source": str(DEFAULT_UAL_GLTF),
        "ual_available": DEFAULT_UAL_GLTF.is_file(),
        "hunyuan_cli": str(REPO_ROOT / "scripts" / "hunyuan3d_cli.py"),
        "face_sliders": list(FACE_SLIDERS),
        "face_presets": sorted(FACE_PRESETS.keys()),
        "female": {
            "builder": "gintools/studio_female_base.py",
            "hair_presets": ["Hair", "HairBob", "HairFrenchBraid", "HairDoubleBraid", "HairBun", "HairAnime"],
            "beard_presets": [],
            "outfits": ["naked", "lingerie", "bodysuit", "dress", "glam", "all"],
            "body_presets": ["default", "petite", "slim_flat", "athletic", "slim_curvy", "hourglass", "bombshell", "pear", "voluptuous", "tall_model"],
            "meshes": 22,
            "base_morphs": 26,
            "custom_ref_morphs": 27,
        },
        "male": {
            "builder": "gintools/studio_male_base.py",
            "hair_presets": ["Hair", "HairMessy", "HairSpiky", "HairLayered", "HairShaggy", "HairBun"],
            "beard_presets": ["BeardMustache", "BeardScruffy", "BeardGoatee", "BeardShort", "BeardViking"],
            "outfits": ["naked", "boxers", "compression", "casual", "rugged", "suit", "all"],
            "body_presets": ["default", "lean", "athletic", "swimmer", "v_taper", "hero", "muscular", "powerlifter", "brawler", "heavy", "tall"],
            "meshes": 26,
            "base_morphs": 26,
            "custom_ref_morphs": 27,
        },
    }


def _resolve_hunyuan_python() -> str:
    env_py = os.environ.get("GIN_HUNYUAN3D_PYTHON", "").strip()
    if env_py and Path(env_py).is_file():
        return env_py
    for cand in (
        Path.home() / ".venvs" / "hunyuan3d" / "bin" / "python",
        Path.home() / "Hunyuan3D-2.1" / ".venv" / "bin" / "python",
    ):
        if cand.is_file():
            return str(cand)
    return sys.executable


def _run_hunyuan_silhouette(image_path: Path, out_ref_glb: Path, *, steps: int = 24, timeout: int = 600) -> Path:
    cli = REPO_ROOT / "scripts" / "hunyuan3d_cli.py"
    if not cli.is_file():
        raise FileNotFoundError(f"hunyuan3d_cli.py not found at {cli}")
    py_bin = _resolve_hunyuan_python()
    cmd = [
        py_bin,
        str(cli),
        "--image",
        str(image_path),
        "--no-texture",
        "--steps",
        str(steps),
        "--out",
        str(out_ref_glb),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out_ref_glb.is_file():
        raise RuntimeError(f"Hunyuan3D silhouette generation failed: {(proc.stderr or proc.stdout)[-800:]}")
    return out_ref_glb


def build_studio_character(
    out_glb: str | Path,
    *,
    gender: str = "female",
    out_base_glb: str | Path | None = None,
    custom_ref: str | Path | None = None,
    custom_strength: float = 1.0,
    image_path: str | Path | None = None,
    hunyuan_steps: int = 24,
    animate: bool = True,
    clips: str = DEFAULT_CLIPS,
    anim_source: str | Path = DEFAULT_UAL_GLTF,
    audit: bool = True,
    subdiv: int = 1,
    timeout: int = 420,
) -> dict[str, Any]:
    """Run the full Studio character build pipeline and write a `.studio.json` sidecar manifest."""
    g = gender.strip().lower()
    if g not in ("female", "male"):
        raise ValueError(f"Unsupported gender: {gender!r} (expected 'female' or 'male')")
    if custom_ref and image_path:
        raise ValueError("Pass either custom_ref or image_path, not both")

    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found in PATH")

    out_p = Path(out_glb).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    base_p = Path(out_base_glb).expanduser().resolve() if out_base_glb else out_p.with_name(f"{out_p.stem}_base.glb")

    with tempfile.TemporaryDirectory(prefix=f"studio_{g}_") as td:
        td_p = Path(td)
        ref_path: Path | None = None
        ref_origin = "none"
        if image_path:
            img_p = Path(image_path).expanduser().resolve()
            if not img_p.is_file():
                raise FileNotFoundError(f"Concept image not found: {img_p}")
            ref_path = _run_hunyuan_silhouette(img_p, td_p / "hunyuan_ref.glb", steps=hunyuan_steps)
            ref_origin = f"hunyuan_image:{img_p.name}"
        elif custom_ref:
            ref_path = Path(custom_ref).expanduser().resolve()
            if not ref_path.is_file():
                raise FileNotFoundError(f"Custom reference mesh not found: {ref_path}")
            ref_origin = str(ref_path)

        builder_script = REPO_ROOT / "gintools" / ("studio_male_base.py" if g == "male" else "studio_female_base.py")
        build_out = td_p / "pre_anim.glb" if animate else out_p
        cmd_build = [
            blender_bin,
            "--background",
            "--python",
            str(builder_script),
            "--",
            "--out",
            str(build_out),
            "--out-base",
            str(base_p),
            "--subdiv",
            str(subdiv),
        ]
        if ref_path is not None:
            cmd_build.extend(["--custom-ref", str(ref_path), "--custom-strength", str(custom_strength)])
        proc_b = subprocess.run(cmd_build, capture_output=True, text=True, timeout=timeout)
        ok_tag = "STUDIO_MALE_OK" if g == "male" else "STUDIO_FEMALE_OK"
        if proc_b.returncode != 0 or not build_out.is_file():
            raise RuntimeError(f"{builder_script.name} failed: {(proc_b.stderr or proc_b.stdout)[-900:]}")
        build_info: dict[str, Any] = {}
        ok_line = next((ln for ln in reversed(proc_b.stdout.splitlines()) if ok_tag in ln), "")
        if ok_line:
            try:
                build_info = json.loads(ok_line.split(ok_tag, 1)[1].strip())
            except Exception:
                build_info = {}

        anim_info: dict[str, Any] | None = None
        if animate:
            src_p = Path(anim_source).expanduser().resolve()
            if not src_p.is_file():
                raise FileNotFoundError(f"Animation source not found: {src_p}")
            retarget_script = REPO_ROOT / "gintools" / "anim_retarget.py"
            cmd_anim = [
                blender_bin,
                "--background",
                "--python",
                str(retarget_script),
                "--",
                "--target",
                str(build_out),
                "--source",
                str(src_p),
                "--clips",
                clips,
                "--grip",
                "none",
                "--out",
                str(out_p),
            ]
            proc_a = subprocess.run(cmd_anim, capture_output=True, text=True, timeout=timeout)
            if proc_a.returncode != 0 or not out_p.is_file():
                raise RuntimeError(f"anim_retarget.py failed: {(proc_a.stderr or proc_a.stdout)[-900:]}")
            a_line = next((ln for ln in reversed(proc_a.stdout.splitlines()) if "RETARGET_ANIM_OK" in ln), "")
            if a_line:
                try:
                    anim_info = json.loads(a_line.split("RETARGET_ANIM_OK", 1)[1].strip())
                except Exception:
                    anim_info = {"ok": True}

    audit_summary: dict[str, Any] | None = None
    if audit:
        from gintools.character_qa import audit_character_glb

        rep = audit_character_glb(out_p)
        audit_summary = {
            "ok": rep.get("ok"),
            "grade": rep.get("grade"),
            "meshes": rep.get("meshes"),
            "joints": rep.get("joints"),
            "morph_targets": rep.get("morph_targets"),
            "animations": rep.get("animations"),
            "issues": rep.get("issues"),
            "warnings": rep.get("warnings"),
        }

    manifest: dict[str, Any] = {
        "ok": True,
        "gender": g,
        "out": str(out_p),
        "out_base": str(base_p),
        "custom_ref": ref_origin,
        "custom_strength": float(custom_strength) if ref_path else 0.0,
        "launch_cmd": f"~/.gintools/view {out_p} --web",
        "build": build_info,
        "animations": anim_info,
        "audit": audit_summary,
    }
    manifest_p = out_p.with_suffix(".studio.json")
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["manifest"] = str(manifest_p)
    return manifest


def list_attachable_assets() -> dict[str, list[dict[str, str]]]:
    """Scan installed CC0 equipment, helmets, hats & gloves ready to link onto characters."""
    packs_dir = REPO_ROOT / "assets" / "library" / "packs"
    out: dict[str, list[dict[str, str]]] = {}
    for pack in ("equipment01", "hats01", "hats02", "gloves01", "dress01", "shirts01", "pants01", "suits01", "shoes01"):
        pdir = packs_dir / pack
        if not pdir.is_dir():
            continue
        items = []
        for mp in sorted(pdir.rglob("*.mhclo")):
            items.append({"id": mp.stem, "path": str(mp)})
        if items:
            out[pack] = items
    return out


def export_mhclo_to_glb(
    mhclo_path: str | Path,
    out_glb: str | Path,
    *,
    gender: str = "male",
    timeout: int = 120,
) -> Path:
    """Convert any local `.mhclo` asset into a rigged, auto-fitted standalone `.glb` matching Studio base."""
    mp = Path(mhclo_path).expanduser().resolve()
    if not mp.is_file():
        raise FileNotFoundError(f"mhclo asset not found: {mp}")
    out_p = Path(out_glb).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found in PATH")
    is_male = gender.strip().lower() == "male"
    macro_py = (
        "{'gender': 1.0, 'age': 0.38, 'muscle': 0.56, 'weight': 0.48, 'proportions': 0.58, 'height': 0.58, 'cupsize': 0.0, 'firmness': 0.50}"
        if is_male
        else "{'gender': 0.0, 'age': 0.42, 'muscle': 0.42, 'weight': 0.46, 'proportions': 0.64, 'height': 0.50, 'cupsize': 0.48, 'firmness': 0.64}"
    )
    py_expr = f"""
import bpy
from pathlib import Path
import bl_ext.blender_org.mpfb as mpfb_mod
from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.targetservice import TargetService
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
m = TargetService.get_default_macro_info_dict()
m.update({macro_py})
h = HumanService.create_human(mask_helpers=False, detailed_helpers=True, extra_vertex_groups=True, feet_on_ground=True, scale=0.1, macro_detail_dict=m)
rig = HumanService.add_builtin_rig(h, 'game_engine', import_weights=True)
ao = HumanService.add_mhclo_asset({str(mp)!r}, h, asset_type='Clothes', subdiv_levels=0, material_type='GAMEENGINE', set_up_rigging=True, interpolate_weights=True)
if ao is None:
    raise RuntimeError('add_mhclo_asset returned None')
for mat in ao.data.materials:
    if mat and mat.use_nodes:
        nt = mat.node_tree
        bs = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bs and 'Alpha' in bs.inputs:
            a_in = bs.inputs['Alpha']
            if a_in.is_linked:
                src = a_in.links[0].from_socket
                nt.links.remove(a_in.links[0])
                gt = nt.nodes.new('ShaderNodeMath')
                gt.operation = 'GREATER_THAN'
                gt.inputs[1].default_value = 0.45
                nt.links.new(src, gt.inputs[0])
                nt.links.new(gt.outputs[0], a_in)
            else:
                a_in.default_value = 1.0
bpy.ops.object.select_all(action='DESELECT')
if rig is not None:
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
ao.select_set(True)
bpy.ops.export_scene.gltf(filepath={str(out_p)!r}, export_format='GLB', use_selection=True, export_skins=rig is not None, export_yup=True, export_materials='EXPORT')
print('MHCLO_EXPORT_OK ' + {str(out_p)!r})
"""
    proc = subprocess.run([blender_bin, "--background", "--python-expr", py_expr], capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"export_mhclo_to_glb failed: {(proc.stderr or proc.stdout)[-700:]}")
    return out_p


GARMENT_REGION_BONES: dict[str, tuple[str, ...]] = {
    "full": (),
    "torso": ("pelvis", "spine_01", "spine_02", "spine_03", "clavicle_l", "clavicle_r"),
    "jacket": ("pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r"),
    "pants": ("pelvis", "thigh_l", "thigh_r", "calf_l", "calf_r", "foot_l", "foot_r"),
    "dress": ("pelvis", "spine_01", "spine_02", "spine_03", "thigh_l", "thigh_r", "calf_l", "calf_r"),
    "arms": ("clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r", "hand_l", "hand_r"),
    "cape": ("spine_02", "spine_03", "neck_01", "clavicle_l", "clavicle_r", "pelvis", "thigh_l", "thigh_r"),
}


def fit_and_rig_glb_to_body(
    raw_mesh: str | Path,
    out_glb: str | Path,
    *,
    gender: str = "male",
    mode: str = "garment",
    region: str = "full",
    target_bone: str = "hand_r",
    clearance_m: float = 0.006,
    smooth_iters: int = 4,
    timeout: int = 180,
) -> Path:
    """Auto-scale, align, skin & rig ANY generated/external `.glb`/`.obj` onto the Studio 53-bone rig.

    - `mode="garment"`: fits to human torso/body height, pushes vertices outside bare skin via KDTree,
      transfers `game_engine` bone weights via Blender `DATA_TRANSFER` (`POLYINTERP_NEAREST`), optionally
      masks to an anatomical `region` (`full|torso|jacket|pants|dress|arms|cape`), then smooths, caps to
      4 influences, and normalizes weights for tear-free animation.
    - `mode="head"`: centers & scales onto skull bbox, weights 100% to `head` bone.
    - `mode="prop"`: scales to ~0.72m longest axis, places at `target_bone` (`hand_r`/`hand_l`/`spine_03`),
      weights 100% to that bone.
    """
    src_p = Path(raw_mesh).expanduser().resolve()
    if not src_p.is_file():
        raise FileNotFoundError(f"raw mesh not found: {src_p}")
    out_p = Path(out_glb).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found in PATH")
    m_mode = mode.strip().lower()
    if m_mode == "raw":
        shutil.copy2(src_p, out_p)
        return out_p
    m_region = region.strip().lower()
    if m_region not in GARMENT_REGION_BONES:
        raise ValueError(f"Unsupported region {region!r}; expected one of {sorted(GARMENT_REGION_BONES)}")
    allowed_bones = list(GARMENT_REGION_BONES[m_region])
    s_iters = max(0, min(16, int(smooth_iters)))
    is_male = gender.strip().lower() == "male"
    macro_py = (
        "{'gender': 1.0, 'age': 0.38, 'muscle': 0.56, 'weight': 0.48, 'proportions': 0.58, 'height': 0.58, 'cupsize': 0.0, 'firmness': 0.50}"
        if is_male
        else "{'gender': 0.0, 'age': 0.42, 'muscle': 0.42, 'weight': 0.46, 'proportions': 0.64, 'height': 0.50, 'cupsize': 0.48, 'firmness': 0.64}"
    )
    py_expr = f"""
import bpy
from mathutils import Vector
from mathutils.kdtree import KDTree
from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.targetservice import TargetService

bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
m = TargetService.get_default_macro_info_dict()
m.update({macro_py})
h = HumanService.create_human(mask_helpers=False, detailed_helpers=True, extra_vertex_groups=True, feet_on_ground=True, scale=0.1, macro_detail_dict=m)
rig = HumanService.add_builtin_rig(h, 'game_engine', import_weights=True)

# Strip MPFB2 helper cages so DATA_TRANSFER & clearance match bare skin!
bpy.ops.object.select_all(action='DESELECT')
h.select_set(True)
bpy.context.view_layer.objects.active = h
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='DESELECT')
for vg in h.vertex_groups:
    if vg.name.lower().startswith(('helper', 'joint-')):
        bpy.ops.object.vertex_group_set_active(group=vg.name)
        bpy.ops.object.vertex_group_select()
bpy.ops.mesh.delete(type='VERT')
bpy.ops.object.mode_set(mode='OBJECT')
bpy.context.view_layer.update()

# Import raw asset and join into a single mesh for clean fitting/rigging
before = set(bpy.data.objects)
fp = {str(src_p)!r}
if fp.lower().endswith(('.glb', '.gltf')):
    bpy.ops.import_scene.gltf(filepath=fp)
elif fp.lower().endswith('.obj'):
    bpy.ops.wm.obj_import(filepath=fp)
new_meshes = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
if not new_meshes:
    raise RuntimeError('No mesh found in imported asset')
bpy.ops.object.select_all(action='DESELECT')
for o in new_meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = new_meshes[0]
if len(new_meshes) > 1:
    bpy.ops.object.join()
ao = bpy.context.active_object
ao.parent = None
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

# Compute bare human & raw asset world bounds
h_pts = [h.matrix_world @ v.co for v in h.data.vertices]
hz_min = min(p.z for p in h_pts); hz_max = max(p.z for p in h_pts); h_span = max(0.5, hz_max - hz_min)
a_pts = [ao.matrix_world @ v.co for v in ao.data.vertices]
ax_min, ax_max = min(p.x for p in a_pts), max(p.x for p in a_pts)
ay_min, ay_max = min(p.y for p in a_pts), max(p.y for p in a_pts)
az_min, az_max = min(p.z for p in a_pts), max(p.z for p in a_pts)
a_sz = Vector((max(1e-4, ax_max - ax_min), max(1e-4, ay_max - ay_min), max(1e-4, az_max - az_min)))
a_ctr = Vector((0.5 * (ax_min + ax_max), 0.5 * (ay_min + ay_max), 0.5 * (az_min + az_max)))

mode = {m_mode!r}
region = {m_region!r}
allowed_bones = set({allowed_bones!r})
smooth_iters = {s_iters}
t_bone_name = {target_bone!r}

if mode == 'garment':
    # Choose smart vertical fit window from explicit region or aspect ratio!
    aspect_z = a_sz.z / max(a_sz.x, a_sz.y, 1e-4)
    if region in ('jacket', 'torso', 'arms'):
        tgt_z0, tgt_z1 = hz_min + 0.46 * h_span, hz_min + 0.86 * h_span
    elif region == 'pants':
        tgt_z0, tgt_z1 = hz_min + 0.04 * h_span, hz_min + 0.56 * h_span
    elif region == 'dress':
        tgt_z0, tgt_z1 = hz_min + 0.14 * h_span, hz_min + 0.84 * h_span
    elif region == 'cape':
        tgt_z0, tgt_z1 = hz_min + 0.22 * h_span, hz_min + 0.86 * h_span
    elif aspect_z > 1.35:
        tgt_z0, tgt_z1 = hz_min + 0.06 * h_span, hz_min + 0.86 * h_span
    else:
        tgt_z0, tgt_z1 = hz_min + 0.46 * h_span, hz_min + 0.86 * h_span
    tgt_h = tgt_z1 - tgt_z0
    sc = tgt_h / a_sz.z
    # Match torso width gently without distorting silhouette
    hx_torso = [abs(p.x) for p in h_pts if tgt_z0 < p.z < tgt_z1 and abs(p.x) < 0.30]
    t_w = (2.0 * max(hx_torso)) * 1.12 if hx_torso else 0.42
    sc_x = min(sc * 1.25, max(sc * 0.78, t_w / a_sz.x))
    hy_torso = [p.y for p in h_pts if tgt_z0 < p.z < tgt_z1 and abs(p.x) < 0.22]
    hy_ctr = 0.5 * (min(hy_torso) + max(hy_torso)) if hy_torso else 0.0
    for v in ao.data.vertices:
        p = ao.matrix_world @ v.co
        nx = (p.x - a_ctr.x) * sc_x
        ny = hy_ctr + (p.y - a_ctr.y) * sc
        nz = tgt_z0 + (p.z - az_min) * sc
        v.co = ao.matrix_world.inverted() @ Vector((nx, ny, nz))
    ao.data.update()
    # Outward KDTree clearance against bare skin so zero skin poke-through!
    kd = KDTree(len(h_pts))
    h_nrms = [(h.matrix_world.to_3x3() @ v.normal).normalized() for v in h.data.vertices]
    for i, p in enumerate(h_pts):
        kd.insert(p, i)
    kd.balance()
    mw = ao.matrix_world; mwi = mw.inverted(); cl = {float(clearance_m)}
    for v in ao.data.vertices:
        wp = mw @ v.co
        _co, ih, dh = kd.find(wp)
        if dh < 0.045:
            bn = h_nrms[ih]
            sd = (wp - h_pts[ih]).dot(bn)
            if -0.04 < sd < cl:
                v.co = mwi @ (wp + bn * (cl - sd))
    ao.data.update()
    # Transfer game_engine bone weights from bare human, optionally masked to an anatomical region!
    ao.parent = rig
    ao.matrix_parent_inverse = rig.matrix_world.inverted()
    dt = ao.modifiers.new('DT_Weights', 'DATA_TRANSFER')
    dt.object = h
    dt.use_vert_data = True
    dt.data_types_verts = {{'VGROUP_WEIGHTS'}}
    dt.vert_mapping = 'POLYINTERP_NEAREST'
    bpy.ops.object.select_all(action='DESELECT')
    ao.select_set(True)
    bpy.context.view_layer.objects.active = ao
    bpy.ops.object.datalayout_transfer(modifier=dt.name)
    bpy.ops.object.modifier_apply(modifier=dt.name)
    # Strip disallowed vertex groups when masking to a garment region (prevents thigh/arm/foot tearing!)
    if allowed_bones:
        for vg in list(ao.vertex_groups):
            if vg.name.lower() not in allowed_bones:
                ao.vertex_groups.remove(vg)
        # Ensure zero vertices are left unweighted after masking (assign to nearest allowed bone!)
        allowed_objs = [(b.name, rig.matrix_world @ b.head_local) for b in rig.data.bones if b.name.lower() in allowed_bones]
        if allowed_objs:
            for b_nm, _ in allowed_objs:
                if b_nm not in ao.vertex_groups:
                    ao.vertex_groups.new(name=b_nm)
            keep_idx = {{vg.index for vg in ao.vertex_groups}}
            mw_ao = ao.matrix_world
            for v in ao.data.vertices:
                w_sum = sum(g.weight for g in v.groups if g.group in keep_idx)
                if w_sum < 1e-4:
                    wp = mw_ao @ v.co
                    best_bn = min(allowed_objs, key=lambda pair: (wp - pair[1]).length)[0]
                    ao.vertex_groups[best_bn].add([v.index], 1.0, 'REPLACE')
    # Smooth, cap to 4 influences/vertex (glTF standard), and normalize cleanly!
    if ao.vertex_groups:
        bpy.ops.object.select_all(action='DESELECT')
        ao.select_set(True)
        bpy.context.view_layer.objects.active = ao
        bpy.ops.object.mode_set(mode='WEIGHT_PAINT')
        if smooth_iters > 0:
            bpy.ops.object.vertex_group_smooth(group_select_mode='ALL', factor=0.5, repeat=smooth_iters)
        bpy.ops.object.vertex_group_limit_total(group_select_mode='ALL', limit=4)
        bpy.ops.object.vertex_group_normalize_all(group_select_mode='ALL', lock_active=False)
        bpy.ops.object.mode_set(mode='OBJECT')
    amod = ao.modifiers.new('Armature', 'ARMATURE')
    amod.object = rig
elif mode == 'head':
    hd_b = next((b for b in rig.data.bones if 'head' in b.name.lower()), None)
    hc = (rig.matrix_world @ hd_b.head_local) if hd_b else Vector((0.0, 0.0, hz_min + 0.88 * h_span))
    sc = (0.155 * h_span) / max(a_sz.z, 1e-4)
    for v in ao.data.vertices:
        p = ao.matrix_world @ v.co
        v.co = ao.matrix_world.inverted() @ Vector((hc.x + (p.x - a_ctr.x) * sc, hc.y + (p.y - a_ctr.y) * sc, hc.z + 0.02 + (p.z - az_min) * sc))
    ao.data.update()
    ao.parent = rig
    ao.matrix_parent_inverse = rig.matrix_world.inverted()
    vg = ao.vertex_groups.new(name=hd_b.name if hd_b else 'head')
    vg.add(list(range(len(ao.data.vertices))), 1.0, 'REPLACE')
    ao.modifiers.new('Armature', 'ARMATURE').object = rig
else:
    # Prop (weapon/shield/back gear): normalize to 0.72m and bind rigidly to target bone!
    bn = next((b for b in rig.data.bones if t_bone_name.lower() in b.name.lower()), None)
    bc = (rig.matrix_world @ bn.head_local) if bn else Vector((0.0, 0.0, hz_min + 0.55 * h_span))
    sc = 0.72 / max(a_sz.x, a_sz.y, a_sz.z, 1e-4)
    for v in ao.data.vertices:
        p = ao.matrix_world @ v.co
        v.co = ao.matrix_world.inverted() @ Vector((bc.x + (p.x - a_ctr.x) * sc, bc.y + (p.y - a_ctr.y) * sc, bc.z + (p.z - az_min) * sc))
    ao.data.update()
    ao.parent = rig
    ao.matrix_parent_inverse = rig.matrix_world.inverted()
    if bn:
        vg = ao.vertex_groups.new(name=bn.name)
        vg.add(list(range(len(ao.data.vertices))), 1.0, 'REPLACE')
    ao.modifiers.new('Armature', 'ARMATURE').object = rig

for pf in ao.data.polygons:
    pf.use_smooth = True

bpy.ops.object.select_all(action='DESELECT')
rig.select_set(True)
ao.select_set(True)
bpy.context.view_layer.objects.active = rig
bpy.ops.export_scene.gltf(filepath={str(out_p)!r}, export_format='GLB', use_selection=True, export_skins=True, export_yup=True, export_materials='EXPORT')
print('FIT_RIG_OK ' + {str(out_p)!r})
"""
    proc = subprocess.run([blender_bin, "--background", "--python-expr", py_expr], capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"fit_and_rig_glb_to_body failed: {(proc.stderr or proc.stdout)[-800:]}")
    return out_p


def _attach_external_props(glb_in: Path, glb_out: Path, attachments: list[str], *, blender_bin: str, timeout: int = 180) -> list[dict[str, Any]]:
    """Attach external `.glb`/`.obj` props directly onto named rig bones (e.g. `sword.glb:hand_r:1.0`)."""
    specs = []
    for raw in attachments:
        parts = raw.split(":")
        prop_p = Path(parts[0]).expanduser().resolve()
        if not prop_p.is_file():
            raise FileNotFoundError(f"Attachment mesh not found: {prop_p}")
        bone = parts[1] if len(parts) > 1 and parts[1] else "hand_r"
        scale = float(parts[2]) if len(parts) > 2 and parts[2] else 1.0
        specs.append({"path": str(prop_p), "bone": bone, "scale": scale})
    if not specs:
        return []
    py_expr = f"""
import bpy, json
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath={str(glb_in)!r})
rig = next((o for o in bpy.data.objects if o.type == 'ARMATURE'), None)
specs = {json.dumps(specs)}
attached = []
for sp in specs:
    before = set(bpy.data.objects)
    fp = sp['path']
    if fp.lower().endswith(('.glb', '.gltf')):
        bpy.ops.import_scene.gltf(filepath=fp)
    elif fp.lower().endswith('.obj'):
        bpy.ops.wm.obj_import(filepath=fp)
    new_objs = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
    bone = next((b for b in (rig.data.bones if rig else []) if sp['bone'].lower() in b.name.lower()), None)
    for o in new_objs:
        s = float(sp['scale'])
        o.scale = (o.scale.x * s, o.scale.y * s, o.scale.z * s)
        if rig and bone:
            o.parent = rig
            o.parent_type = 'BONE'
            o.parent_bone = bone.name
            o.location = (0.0, 0.0, 0.0)
        attached.append({{'mesh': o.name, 'bone': bone.name if bone else 'root', 'scale': s}})
bpy.ops.export_scene.gltf(filepath={str(glb_out)!r}, export_format='GLB', export_yup=True, export_skins=True, export_morph=True, export_morph_normal=True)
print('ATTACH_PROPS_OK ' + json.dumps(attached))
"""
    proc = subprocess.run([blender_bin, "--background", "--python-expr", py_expr], capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not glb_out.is_file():
        raise RuntimeError(f"Asset attach failed: {(proc.stderr or proc.stdout)[-700:]}")
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if "ATTACH_PROPS_OK" in ln), "")
    if line:
        try:
            return json.loads(line.split("ATTACH_PROPS_OK", 1)[1].strip())
        except Exception:
            pass
    return specs


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified 1-command Prometheus Studio character builder")
    ap.add_argument("--list-presets", action="store_true", help="Print JSON catalog of genders, hair, beards, outfits, presets & clips")
    ap.add_argument("--list-assets", action="store_true", help="List all installed local CC0 weapons, helmets, hats, clothes & shoes")
    ap.add_argument("--gender", choices=("female", "male"), default="female")
    ap.add_argument("--out", default="", help="Output final GLB path")
    ap.add_argument("--out-base", default="", help="Optional output path for paired naked base GLB")
    ap.add_argument("--custom-ref", default="", help="Optional Hunyuan3D / external GLB or OBJ for 27th `custom_fit` morph")
    ap.add_argument("--custom-strength", type=float, default=1.0, help="Strength multiplier for --custom-ref (0..1.5)")
    ap.add_argument("--image", default="", help="Optional concept PNG -> auto-run Hunyuan3D (--no-texture) -> custom_fit morph")
    ap.add_argument("--hunyuan-steps", type=int, default=24)
    ap.add_argument("--attach", action="append", default=[], help="Attach external .glb/.obj prop as path:bone[:scale] (repeatable)")
    ap.add_argument("--no-anim", action="store_true", help="Skip Quaternius UAL animation retargeting")
    ap.add_argument("--clips", default=DEFAULT_CLIPS)
    ap.add_argument("--anim-source", default=str(DEFAULT_UAL_GLTF))
    ap.add_argument("--no-audit", action="store_true")
    ap.add_argument("--subdiv", type=int, choices=(0, 1, 2), default=1)
    ap.add_argument("--view", action="store_true", help="Launch interactive WebGL Studio v5 after building")
    args = ap.parse_args(argv)

    if args.list_presets:
        print(json.dumps(list_studio_catalog(), indent=2))
        return 0
    if args.list_assets:
        print(json.dumps(list_attachable_assets(), indent=2))
        return 0
    if not args.out:
        ap.error("--out is required unless --list-presets or --list-assets is passed")

    res = build_studio_character(
        args.out,
        gender=args.gender,
        out_base_glb=args.out_base or None,
        custom_ref=args.custom_ref or None,
        custom_strength=args.custom_strength,
        image_path=args.image or None,
        hunyuan_steps=args.hunyuan_steps,
        animate=not args.no_anim,
        clips=args.clips,
        anim_source=args.anim_source,
        audit=not args.no_audit,
        subdiv=args.subdiv,
    )
    if args.attach:
        blender_bin = shutil.which("blender") or "blender"
        out_p = Path(args.out).expanduser().resolve()
        with tempfile.TemporaryDirectory(prefix="studio_att_") as td:
            tmp_out = Path(td) / "with_props.glb"
            att_res = _attach_external_props(out_p, tmp_out, args.attach, blender_bin=blender_bin)
            shutil.move(str(tmp_out), str(out_p))
            res["attached"] = att_res
    print("STUDIO_CHARACTER_OK " + json.dumps(res))
    if args.view:
        from gintools.web_studio import serve_web_studio

        serve_web_studio(args.out, open_browser=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
