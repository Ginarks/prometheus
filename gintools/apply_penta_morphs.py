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
    custom_ref: str | Path | None = None,
    fit_strength: float = 1.0,
    body_blend: float = 0.90,
    torso_detail: float = 0.0,
    face_blend: float = 0.0,
    include_face: bool = False,
    polish_garments: bool = False,
    save_base: str | Path | None = None,
    alpha_mode: str = "BLEND",
    timeout: int = 240,
) -> dict[str, Any]:
    """Inject bipolar region morphs (default: 10 sliders `-1..+1` w/ split Flat-to-G chest + bounce!)
    plus optional 11th Hunyuan `custom_fit` (`0..1`), optional 10 bipolar face sliders (`--include-face`),
    optional base-garment polish, and optional paired naked rigged base (`--save-base`) across any rigged GLB."""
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
    if custom_ref:
        cmd.extend(
            [
                "--custom-ref",
                str(custom_ref),
                "--fit-strength",
                str(fit_strength),
                "--body-blend",
                str(body_blend),
                "--torso-detail",
                str(torso_detail),
                "--face-blend",
                str(face_blend),
            ]
        )
    if include_face:
        cmd.append("--include-face")
    if polish_garments:
        cmd.append("--polish-garments")
    if save_base:
        cmd.extend(["--save-base", str(save_base)])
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
    import numpy as np
    from mathutils import Vector
    from mathutils.kdtree import KDTree

    _repo = str(Path(__file__).resolve().parents[1])
    if _repo not in sys.path:
        sys.path.insert(0, _repo)
    from gintools.face_sliders import FACE_SLIDERS, default_face_anchors, face_delta
    from gintools.penta_base import PENTA_AXES, _deform_vertex, compute_custom_fit_deltas_zup
    from gintools.region_sliders import (
        REGION_SLIDERS,
        SPLIT_CHEST_KEYS,
        chest_split_delta,
        detect_chest_anchors,
        region_delta,
    )

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--gender", choices=("female", "male"), required=True)
    ap.add_argument("--mode", choices=("regions", "penta"), default="regions")
    ap.add_argument("--custom-ref", default="", help="Optional Hunyuan/external GLB encoded as 11th `custom_fit` morph")
    ap.add_argument("--fit-strength", type=float, default=1.0)
    ap.add_argument("--body-blend", type=float, default=0.90)
    ap.add_argument("--torso-detail", type=float, default=0.0)
    ap.add_argument("--face-blend", type=float, default=0.0)
    ap.add_argument("--include-face", action="store_true", help="Also append 10 bipolar face sliders w/ eye/brow/lash sync")
    ap.add_argument("--polish-garments", action="store_true")
    ap.add_argument("--save-base", default="", help="Also export paired naked rigged base GLB for clothes swapping")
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

    # Optional base-garment polish pass (clears coarse cargo_pants ridges, cowl skin peek, tucked belt!)
    polished_layers: list[str] = []
    if args.polish_garments:
        for obj in meshes:
            low = obj.name.lower()
            if obj.data.shape_keys:
                obj.shape_key_clear()
            if "cargo_pants" in low and len(obj.data.vertices) < 1000:
                bpy.ops.object.select_all(action="DESELECT")
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                sub = obj.modifiers.new(name="PolishSubsurf", type="SUBSURF")
                sub.levels = 2
                sub.render_levels = 2
                # Keep Subsurf BEFORE Armature so bone weights & UVs interpolate smoothly!
                try:
                    bpy.ops.object.modifier_move_to_index(modifier=sub.name, index=0)
                except Exception:
                    pass
                bpy.ops.object.modifier_apply(modifier=sub.name)
                polished_layers.append(f"{obj.name}:subsurf2({len(obj.data.vertices)}v)")
            elif "cowl" in low:
                mw = obj.matrix_world.copy()
                mw_inv = mw.inverted()
                for v in obj.data.vertices:
                    wp = mw @ v.co
                    zn = wp.z - z_min
                    ax = abs(wp.x - x_center)
                    if zn > 1.40 and ax > 0.060:
                        r = Vector((wp.x - x_center, wp.y, max(0.0, zn - 1.41) * 0.6))
                        if r.length > 1e-4:
                            ramp = min(1.0, (zn - 1.40) / 0.05) * min(1.0, (ax - 0.060) / 0.04)
                            v.co = mw_inv @ (wp + r.normalized() * (0.011 * ramp))
                obj.data.update()
                polished_layers.append(f"{obj.name}:shoulder_clear")
            elif "rangerbelt" in low or low == "belt":
                mw = obj.matrix_world.copy()
                mw_inv = mw.inverted()
                for v in obj.data.vertices:
                    wp = mw @ v.co
                    if wp.y < -0.02:
                        r_xy = Vector((wp.x - x_center, wp.y, 0.0))
                        if r_xy.length > 1e-4:
                            front_w = min(1.0, (-wp.y - 0.02) / 0.06)
                            v.co = mw_inv @ (wp + r_xy.normalized() * (0.005 * front_w))
                obj.data.update()
                polished_layers.append(f"{obj.name}:belt_front_clear")
            elif "buckle" in low or "brass" in low:
                mw = obj.matrix_world.copy()
                mw_inv = mw.inverted()
                for v in obj.data.vertices:
                    wp = mw @ v.co
                    if wp.y < -0.02:
                        r_xy = Vector((wp.x - x_center, wp.y, 0.0))
                        if r_xy.length > 1e-4:
                            front_w = min(1.0, (-wp.y - 0.02) / 0.06)
                            v.co = mw_inv @ (wp + r_xy.normalized() * (0.006 * front_w))
                obj.data.update()
                polished_layers.append(f"{obj.name}:hardware_front_clear")
        bpy.context.view_layer.update()

    # Optional 11th native morph slot: `custom_fit` (Hunyuan / external silhouette wrap!)
    custom_info: dict[str, Any] | None = None
    body_cf_delta: Any = None
    body_kd: Any = None
    if args.custom_ref:
        ref_p = Path(args.custom_ref)
        if not ref_p.is_file():
            raise FileNotFoundError(f"Custom reference GLB not found: {ref_p}")
        target_body = body_obj if body_obj is not None else max(meshes, key=lambda o: len(o.data.vertices))
        bmw = target_body.matrix_world.copy()
        target_body.data.calc_loop_triangles()
        v_arr = np.array(
            [
                (
                    float((bmw @ v.co).x - x_center),
                    float((bmw @ v.co).y),
                    float((bmw @ v.co).z - z_min),
                )
                for v in target_body.data.vertices
            ],
            dtype=np.float64,
        )
        f_arr = np.array([tuple(tri.vertices) for tri in target_body.data.loop_triangles], dtype=np.int64)
        try:
            body_cf_delta, custom_info = compute_custom_fit_deltas_zup(
                v_arr,
                f_arr,
                ref_p,
                body_blend=args.body_blend,
                torso_detail_blend=args.torso_detail,
                face_blend=args.face_blend,
                fit_strength=args.fit_strength,
            )
        except ModuleNotFoundError:
            import tempfile

            py_bin = shutil.which("python3") or "python3"
            repo_str = str(Path(__file__).resolve().parents[1])
            with tempfile.TemporaryDirectory(prefix="apply_cf_") as td:
                in_npz = Path(td) / "body.npz"
                out_npy = Path(td) / "delta.npy"
                out_js = Path(td) / "info.json"
                np.savez(in_npz, V=v_arr, F=f_arr)
                helper = (
                    f"import json, sys, numpy as np; sys.path.insert(0, {repo_str!r}); "
                    "from gintools.penta_base import compute_custom_fit_deltas_zup; "
                    f"d = np.load({str(in_npz)!r}); "
                    f"delta, info = compute_custom_fit_deltas_zup(d['V'], d['F'], {str(ref_p)!r}, "
                    f"body_blend={args.body_blend!r}, torso_detail_blend={args.torso_detail!r}, "
                    f"face_blend={args.face_blend!r}, fit_strength={args.fit_strength!r}); "
                    f"np.save({str(out_npy)!r}, delta); open({str(out_js)!r}, 'w').write(json.dumps(info))"
                )
                sub = subprocess.run([py_bin, "-c", helper], capture_output=True, text=True, timeout=150)
                if sub.returncode != 0 or not out_npy.is_file():
                    raise RuntimeError(f"custom_fit delta compute failed: {(sub.stderr or sub.stdout)[-500:]}")
                body_cf_delta = np.load(out_npy)
                custom_info = json.loads(out_js.read_text())
        # Build KDTree in world space for smooth 4-NN IDW transfer onto soft garments
        body_kd = KDTree(len(target_body.data.vertices))
        for i, v in enumerate(target_body.data.vertices):
            body_kd.insert(bmw @ v.co, i)
        body_kd.balance()

    use_regions = args.mode == "regions"
    # Replace linear `chest` w/ sculpted anatomical split keys (`chest_flat`, `chest_full`, `chest_bounce`)
    if use_regions:
        axes = tuple(k for k in REGION_SLIDERS if k != "chest") + SPLIT_CHEST_KEYS
    else:
        axes = PENTA_AXES[args.gender]
    face_axes = FACE_SLIDERS if args.include_face else ()
    out_keys = list(axes) + (["custom_fit"] if body_cf_delta is not None else []) + list(face_axes)
    morphed_report: dict[str, str] = {}

    # Auto-detect exact bilateral breast apex & ribcage plane from Body for realistic Flat ↔ G-cup!
    chest_anchors: dict[str, float] | None = None
    if use_regions:
        b_ch = body_obj if body_obj is not None else max(meshes, key=lambda o: len(o.data.vertices))
        bmw_c = b_ch.matrix_world
        b_pts_c = [
            ((bmw_c @ v.co).x - x_center, (bmw_c @ v.co).y, (bmw_c @ v.co).z - z_min)
            for v in b_ch.data.vertices
        ]
        chest_anchors = detect_chest_anchors(b_pts_c, h=h)

    # Detect exact face/eye anchors from Eye meshes + head bounds (works on MPFB2 female & CC0 male!)
    face_anchors: dict[str, float] = default_face_anchors(z_max - z_min)
    if args.include_face:
        eye_objs = [o for o in meshes if "eye" in o.name.lower() and "brow" not in o.name.lower() and "lash" not in o.name.lower()]
        e_pts_l = []
        for eo in eye_objs:
            emw = eo.matrix_world
            for v in eo.data.vertices:
                wp = emw @ v.co
                if (wp.x - x_center) > 0.005:
                    e_pts_l.append((wp.x - x_center, wp.y, wp.z - z_min))
        if e_pts_l:
            face_anchors["eye_x"] = sum(p[0] for p in e_pts_l) / len(e_pts_l)
            face_anchors["eye_y"] = sum(p[1] for p in e_pts_l) / len(e_pts_l)
            face_anchors["eye_z"] = sum(p[2] for p in e_pts_l) / len(e_pts_l)
        b_ref = body_obj if body_obj is not None else max(meshes, key=lambda o: len(o.data.vertices))
        bmw_f = b_ref.matrix_world
        bzs = [(bmw_f @ v.co).z - z_min for v in b_ref.data.vertices]
        head_top = max(bzs) if bzs else h
        face_anchors["x_center"] = 0.0
        face_anchors["head_top_z"] = float(head_top)
        face_anchors["head_bot_z"] = float(head_top - 0.245)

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
            if ax in SPLIT_CHEST_KEYS:
                return chest_split_delta(px, py, pz, h, kind=ax, gender=args.gender, chest_anchors=chest_anchors)
            return region_delta(px, py, pz, h, region=ax, gender=args.gender, skeleton_anchors=skeleton_anchors)
        nx, ny, nz = _deform_vertex(px, py, pz, h, gender=args.gender, axis=ax)
        return nx - px, ny - py, nz - pz

    def _transfer_cf(wp: Any, is_glove: bool) -> Any:
        # Smooth 4-NN inverse-distance weighted transfer from Body custom_fit deltas
        hits = body_kd.find_n(wp, 4)
        wsum = 0.0
        dx = dy = dz = 0.0
        min_d = hits[0][2] if hits else 1.0
        for _co, idx, dist in hits:
            w = 1.0 / max(dist, 0.004) ** 2
            d = body_cf_delta[idx]
            dx += w * float(d[0])
            dy += w * float(d[1])
            dz += w * float(d[2])
            wsum += w
        if wsum <= 1e-8:
            return Vector((0.0, 0.0, 0.0))
        dx /= wsum
        dy /= wsum
        dz /= wsum
        # Soft fade if far away from cropped Body (boot soles, cape tips)
        fade = max(0.0, min(1.0, (0.14 - min_d) / 0.08))
        if is_glove:
            fade *= max(0.0, min(1.0, (0.38 - abs(wp.x - x_center)) / 0.08))
        return Vector((dx * fade, dy * fade, dz * fade))

    target_body_ref = body_obj if body_obj is not None else max(meshes, key=lambda o: len(o.data.vertices))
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
            if body_cf_delta is not None:
                sk_cf = obj.shape_key_add(name="custom_fit", from_mix=False)
                sk_cf.value = 0.0
                sk_cf.slider_min = 0.0
                sk_cf.slider_max = 1.0
            if face_axes:
                lkind = ""
                if "lash" in low:
                    lkind = "lash"
                elif "brow" in low:
                    lkind = "brow"
                elif "eye" in low:
                    lkind = "eye"
                for fx in face_axes:
                    sk_f = obj.shape_key_add(name=fx, from_mix=False)
                    sk_f.value = 0.0
                    sk_f.slider_min = -1.0
                    sk_f.slider_max = 1.0
                    if lkind:
                        for i, v in enumerate(obj.data.vertices):
                            wp = mw @ v.co
                            fdx, fdy, fdz = face_delta(wp.x - x_center, wp.y, wp.z - z_min, slider=fx, anchors=face_anchors, layer_kind=lkind)
                            sk_f.data[i].co = mw_inv @ Vector((wp.x + fdx, wp.y + fdy, wp.z + fdz))
            morphed_report[obj.name] = "rigid_identity"
            continue

        # Only shift compact hardware props rigidly by centroid; tall spanning sets (e.g. chest clasp
        # + belt buckle in one object!) must use per-vertex field sync so the buckle follows the waist!
        _zs_obj = [(mw @ v.co).z for v in obj.data.vertices]
        _z_span = (max(_zs_obj) - min(_zs_obj)) if _zs_obj else 0.0
        is_rigid_shift = any(k in low for k in _RIGID_SHIFT_HINTS) and _z_span < 0.14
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
            if body_cf_delta is not None:
                sk_cf = obj.shape_key_add(name="custom_fit", from_mix=False)
                sk_cf.value = 0.0
                sk_cf.slider_min = 0.0
                sk_cf.slider_max = 1.0
                d_cf = _transfer_cf(w_cen, False)
                for i, v in enumerate(obj.data.vertices):
                    sk_cf.data[i].co = mw_inv @ ((mw @ v.co) + d_cf)
            if face_axes:
                for fx in face_axes:
                    sk_f = obj.shape_key_add(name=fx, from_mix=False)
                    sk_f.value = 0.0
                    sk_f.slider_min = -1.0
                    sk_f.slider_max = 1.0
            morphed_report[obj.name] = "rigid_centroid_shift"
            continue

        is_cape = "cape" in low or "cloak" in low
        is_cowl = "cowl" in low
        is_belt = "rangerbelt" in low or low == "belt" or "buckle" in low or "brass" in low
        is_glove = "glove" in low or "gauntlet" in low
        for ax in axes:
            sk = obj.shape_key_add(name=ax, from_mix=False)
            sk.value = 0.0
            if use_regions:
                sk.slider_min = -1.0 if ax == "chest_bounce" else (0.0 if ax in SPLIT_CHEST_KEYS else -1.0)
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
                elif is_cowl:
                    d_xy = Vector((ddx, ddy, 0.0))
                    r_xy = Vector((wp.x - x_center, wp.y, 0.0))
                    if r_xy.length > 1e-4 and (not use_regions or ax in ("shoulders", "muscle", "build")):
                        d_xy += r_xy.normalized() * 0.0045
                    sk.data[i].co = mw_inv @ Vector((wp.x + d_xy.x, wp.y + d_xy.y, wp.z + ddz))
                elif is_belt and args.polish_garments and ax in ("waist", "build") and wp.y < -0.02:
                    r_xy = Vector((wp.x - x_center, wp.y, 0.0))
                    extra = r_xy.normalized() * 0.0065 if r_xy.length > 1e-4 else Vector((0.0, 0.0, 0.0))
                    sk.data[i].co = mw_inv @ Vector((wp.x + ddx + extra.x, wp.y + ddy + extra.y, wp.z + ddz))
                else:
                    sk.data[i].co = mw_inv @ Vector((wp.x + ddx, wp.y + ddy, wp.z + ddz))
        if body_cf_delta is not None:
            sk_cf = obj.shape_key_add(name="custom_fit", from_mix=False)
            sk_cf.value = 0.0
            sk_cf.slider_min = 0.0
            sk_cf.slider_max = 1.0
            if obj == target_body_ref:
                for i, v in enumerate(obj.data.vertices):
                    wp = mw @ v.co
                    d = body_cf_delta[i]
                    sk_cf.data[i].co = mw_inv @ Vector((wp.x + float(d[0]), wp.y + float(d[1]), wp.z + float(d[2])))
            else:
                for i, v in enumerate(obj.data.vertices):
                    wp = mw @ v.co
                    d_cf = _transfer_cf(wp, is_glove)
                    if is_cape:
                        d_cf = Vector((d_cf.x * 0.5, max(0.0, d_cf.y) if wp.y > 0 else d_cf.y, 0.0))
                    sk_cf.data[i].co = mw_inv @ (wp + d_cf)
        if face_axes:
            is_body_face = obj == target_body_ref
            for fx in face_axes:
                sk_f = obj.shape_key_add(name=fx, from_mix=False)
                sk_f.value = 0.0
                sk_f.slider_min = -1.0
                sk_f.slider_max = 1.0
                if is_body_face:
                    for i, v in enumerate(obj.data.vertices):
                        wp = mw @ v.co
                        fdx, fdy, fdz = face_delta(wp.x - x_center, wp.y, wp.z - z_min, slider=fx, anchors=face_anchors, layer_kind="body")
                        sk_f.data[i].co = mw_inv @ Vector((wp.x + fdx, wp.y + fdy, wp.z + fdz))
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

    # Optional paired naked rigged base layer (Body + eyes/brows/lashes + hair, ZERO clothes!)
    saved_base_path = ""
    if args.save_base:
        base_keep_hints = ("body", "base", "eye", "brow", "lash", "long01", "hair", "braid", "bob")
        base_objs = [
            o for o in meshes
            if any(k in o.name.lower() for k in base_keep_hints)
            and not any(bad in o.name.lower() for bad in ("hood", "cape", "cowl", "cuirass", "corset", "belt", "pant", "boot", "glove", "sword", "dagger", "strap"))
        ]
        if base_objs:
            bpy.ops.object.select_all(action="DESELECT")
            if arm is not None:
                arm.select_set(True)
            for o in base_objs:
                o.select_set(True)
            if arm is not None:
                bpy.context.view_layer.objects.active = arm
            bp = Path(args.save_base)
            bp.parent.mkdir(parents=True, exist_ok=True)
            bpy.ops.export_scene.gltf(
                filepath=str(bp),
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
            saved_base_path = str(bp)

    payload: dict[str, Any] = {
        "ok": True,
        "out": str(out_p),
        "gender": args.gender,
        "height_m": round(h, 3),
        "meshes": len(meshes),
        "shape_keys": out_keys,
        "skeleton_anchors_found": skeleton_anchors is not None,
        "chest_anchors": chest_anchors,
        "polished_layers": polished_layers,
        "saved_base": saved_base_path,
        "report": morphed_report,
    }
    if custom_info is not None:
        payload["custom_fit"] = custom_info
    print("APPLY_PENTA_MORPHS_OK " + json.dumps(payload))


if __name__ == "__main__":
    _main()
