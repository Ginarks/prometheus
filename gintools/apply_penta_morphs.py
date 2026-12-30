"""Base-Agnostic 5-Axis BodySlide Morph Injector (`gintools/apply_penta_morphs.py`).

Takes **ANY** already-rigged, already-textured, already-dressed multi-layer character GLB
(e.g. native MPFB2 `assassin_v24.glb`, `mod_ranger_rigged.glb`, or any future hero!) and injects
all **5 pivot-locked volumetric body-axis Shape Keys / glTF `morphTargets`** (`slim`, `curvy`,
`heavy`, `athletic`, `stylized` for female; `slim`, `muscular`, `heavy`, `athletic`, `heroic`
for male) directly onto `Body` **AND every soft garment/armor/pants/boots/gloves layer** using
the exact same continuous C1-smooth 3D field from `gintools/penta_base.py`!

Why analytic field sync beats KDTree alone on boot-cropped MPFB2 heroes:
  - Occluded lower-leg faces are masked out inside `cargo_pants`/`leatherboots_2cm`, so KDTree
    would leave calves/boots behind. Evaluating `_deform_vertex(x, y, z, h)` directly on every
    garment vertex keeps body, corset, cuirass, belt, pants, knee guards & boots **100% locked
    together with zero skin poke-through** across all 5 axes!
  - Rigid props (`Attached_Sword`, `dagger`, `Eyes`, `eyebrows`, `eyelashes`, `RangerHood`,
    hair, brass hardware) stay crisp (zero warping!).
  - Preserves **ALL PBR textures (up to 3000px!), ALL `skins[]`, ALL `animations[]` NLA tracks,
    and ALL 5 glTF `morphTargets`**!

Usage:
    blender --background --python gintools/apply_penta_morphs.py -- \\
        --in /tmp/assassin_v24.glb \\
        --gender female \\
        --out /tmp/assassin_v25_morph.glb
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# Layers that should NEVER warp (weapons, face details, hood, hair, rigid buckles)
_RIGID_SKIP_HINTS = (
    "attached_",
    "sword",
    "dagger",
    "shield",
    "eye",
    "brow",
    "lash",
    "hood",
    "helmet",
    "crown",
    "hair",
    "long01",
    "braid",
    "bob",
    "messy",
    "curly",
)
# Small hardware props move rigidly with their anchor centroid (zero buckle squishing!)
_RIGID_SHIFT_HINTS = ("brass", "pouch", "buckle", "kneeguard")


def run_apply_penta_morphs(
    in_glb: str | Path,
    out_glb: str | Path,
    *,
    gender: str = "female",
    mode: str = "regions",
    alpha_mode: str = "BLEND",
    timeout: int = 180,
) -> dict[str, Any]:
    """Inject bipolar region morphs (default: 10 sliders `-1..+1`) or legacy 5 penta morphs across a rigged GLB."""
    from gintools.hair_card_atlas import patch_glb_hair_alpha_mask

    in_p = Path(in_glb)
    out_p = Path(out_glb)
    if not in_p.is_file():
        raise FileNotFoundError(f"Input GLB not found: {in_p}")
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
        "--gender",
        gender,
        "--mode",
        mode,
        "--out",
        str(out_p),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"apply_penta_morphs failed: {(proc.stderr or proc.stdout)[-500:]}")
    patch_glb_hair_alpha_mask(out_p, cutoff=0.14, alpha_mode=alpha_mode)
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if "APPLY_PENTA_MORPHS_OK" in ln), "")
    if line:
        try:
            return json.loads(line.split("APPLY_PENTA_MORPHS_OK", 1)[1].strip())
        except Exception:
            pass
    return {"ok": True, "out": str(out_p)}


def _main() -> None:
    import bpy
    from mathutils import Vector

    _repo = str(Path(__file__).resolve().parents[1])
    if _repo not in sys.path:
        sys.path.insert(0, _repo)
    from gintools.penta_base import PENTA_AXES, _deform_vertex
    from gintools.region_sliders import REGION_SLIDERS, region_delta

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--gender", choices=("female", "male"), required=True)
    ap.add_argument("--mode", choices=("regions", "penta"), default="regions")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.inp))
    for o in list(bpy.data.objects):
        if o.type == "MESH" and o.name == "Icosphere" and len(o.data.vertices) <= 42:
            bpy.data.objects.remove(o, do_unlink=True)

    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No meshes in {args.inp}")

    # Measure full floor-to-crown height across ALL non-weapon meshes (handles boot-cropped `Body`!)
    bpy.context.view_layer.update()
    body_ref = [o for o in meshes if not any(k in o.name.lower() for k in ("attached_", "sword", "dagger", "hood", "cape"))]
    pts = [o.matrix_world @ Vector(c) for o in (body_ref or meshes) for c in o.bound_box]
    z_min = min(p.z for p in pts)
    z_max = max(p.z for p in pts)
    h = max(0.5, z_max - z_min)
    # Character X centerline (keeps asymmetric MPFB2 arm/weapon offsets cleanly centered!)
    body_obj = next((o for o in meshes if o.name.lower() in ("body", "base") or o.name.lower().startswith(("body_", "base_"))), None)
    if body_obj is not None:
        b_pts = [body_obj.matrix_world @ v.co for v in body_obj.data.vertices if abs((body_obj.matrix_world @ v.co).x) < 0.25]
        x_center = sum(p.x for p in b_pts) / len(b_pts) if b_pts else 0.0
    else:
        x_center = 0.0

    # Keep animations safely in NLA tracks (rest pose evaluated for morph basis!)
    if arm and arm.animation_data:
        arm.animation_data.action = None
        for pb in arm.pose.bones:
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            pb.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    use_regions = args.mode == "regions"
    axes = REGION_SLIDERS if use_regions else PENTA_AXES[args.gender]
    morphed_report: dict[str, str] = {}

    # Extract exact skeleton bone anchors in normalized (x_center=0, z_min=0, X>=0) Blender Z-up space
    # so limbs expand radially around the real bones across ANY pose (MPFB2 wide A-pose, T-pose, CC0!)
    skeleton_anchors: dict[str, tuple[float, float, float]] | None = None
    if arm is not None:
        alias_map = {
            "upperarm_l": ("upperarm_l", "upper_arm.l", "leftarm", "arm.l"),
            "lowerarm_l": ("lowerarm_l", "forearm.l", "leftforearm", "lowerarm.l"),
            "hand_l": ("hand_l", "hand.l", "lefthand", "wrist.l"),
            "thigh_l": ("thigh_l", "thigh.l", "leftupleg", "upperleg.l"),
            "calf_l": ("calf_l", "shin.l", "leftleg", "lowerleg.l"),
            "foot_l": ("foot_l", "foot.l", "leftfoot", "ankle.l"),
        }
        bones_l = {b.name.lower(): b for b in arm.data.bones}
        amw = arm.matrix_world
        found: dict[str, tuple[float, float, float]] = {}
        for key, aliases in alias_map.items():
            for al in aliases:
                b = bones_l.get(al)
                if b is not None:
                    wp = amw @ b.head_local
                    found[key] = (abs(float(wp.x - x_center)), float(wp.y), float(wp.z - z_min))
                    break
        if len(found) == 6:
            skeleton_anchors = found

    def _eval_delta(px: float, py: float, pz: float, ax: str) -> tuple[float, float, float]:
        if use_regions:
            return region_delta(px, py, pz, h, region=ax, gender=args.gender, skeleton_anchors=skeleton_anchors)
        nx, ny, nz = _deform_vertex(px, py, pz, h, gender=args.gender, axis=ax)
        return nx - px, ny - py, nz - pz

    for obj in meshes:
        low = obj.name.lower()
        mw = obj.matrix_world.copy()
        mw_inv = mw.inverted()
        if obj.data.shape_keys:
            obj.shape_key_clear()
        obj.shape_key_add(name="Basis", from_mix=False)

        if any(k in low for k in _RIGID_SKIP_HINTS):
            for ax in axes:
                sk = obj.shape_key_add(name=ax, from_mix=False)
                sk.value = 0.0
                if use_regions:
                    sk.slider_min = -1.0
                    sk.slider_max = 1.0
            morphed_report[obj.name] = "rigid_identity"
            continue

        is_rigid_shift = any(k in low for k in _RIGID_SHIFT_HINTS)
        if is_rigid_shift:
            w_cen = sum((mw @ v.co for v in obj.data.vertices), Vector((0.0, 0.0, 0.0))) / max(1, len(obj.data.vertices))
            for ax in axes:
                sk = obj.shape_key_add(name=ax, from_mix=False)
                sk.value = 0.0
                if use_regions:
                    sk.slider_min = -1.0
                    sk.slider_max = 1.0
                ddx, ddy, ddz = _eval_delta(w_cen.x - x_center, w_cen.y, w_cen.z - z_min, ax)
                d_w = Vector((ddx, ddy, ddz))
                for i, v in enumerate(obj.data.vertices):
                    sk.data[i].co = mw_inv @ ((mw @ v.co) + d_w)
            morphed_report[obj.name] = "rigid_centroid_shift"
            continue

        is_cape = "cape" in low or "cloak" in low
        is_cowl = "cowl" in low
        for ax in axes:
            sk = obj.shape_key_add(name=ax, from_mix=False)
            sk.value = 0.0
            if use_regions:
                sk.slider_min = -1.0
                sk.slider_max = 1.0
            for i, v in enumerate(obj.data.vertices):
                wp = mw @ v.co
                ddx, ddy, ddz = _eval_delta(wp.x - x_center, wp.y, wp.z - z_min, ax)
                if is_cape:
                    dy = ddy * 1.15
                    dx = ddx * 0.55
                    if wp.y > 0.0:
                        dy = max(0.0, dy)
                    sk.data[i].co = mw_inv @ Vector((wp.x + dx, wp.y + dy, wp.z))
                elif is_cowl and not use_regions:
                    d_xy = Vector((ddx, ddy, 0.0))
                    r_xy = Vector((wp.x - x_center, wp.y, 0.0))
                    if r_xy.length > 1e-4:
                        d_xy += r_xy.normalized() * 0.004
                    sk.data[i].co = mw_inv @ Vector((wp.x + d_xy.x, wp.y + d_xy.y, wp.z + ddz))
                else:
                    sk.data[i].co = mw_inv @ Vector((wp.x + ddx, wp.y + ddy, wp.z + ddz))
        morphed_report[obj.name] = "field_synced"

    # Re-ensure smooth selection & export preserving skins + morphs + ALL NLA animation tracks!
    bpy.ops.object.select_all(action="DESELECT")
    if arm is not None:
        arm.select_set(True)
    for o in meshes:
        o.select_set(True)
    if arm is not None:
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
        export_animations=True,
        export_animation_mode="NLA_TRACKS",
        export_nla_strips=True,
        export_yup=True,
        export_materials="EXPORT",
    )
    print(
        "APPLY_PENTA_MORPHS_OK "
        + json.dumps(
            {
                "ok": True,
                "out": str(out_p),
                "gender": args.gender,
                "height_m": round(h, 3),
                "meshes": len(meshes),
                "shape_keys": list(axes),
                "skeleton_anchors_found": skeleton_anchors is not None,
                "report": morphed_report,
            }
        )
    )


if __name__ == "__main__":
    _main()
