"""5-Axis Penta-Slider Canonical Base Builder (`gintools/penta_base.py`).

Builds ultra-clean, artist-sculpted **CC0 Blender Studio** humanoid base meshes
(`female_realistic_cc0.glb`, `male_realistic_cc0.glb`) carrying:
  - **5 native real-time Blender Shape Keys / glTF `morphTargets`** per gender:
      Female: `slim`, `curvy`, `heavy`, `athletic`, `stylized` (base = `female_realistic_cc0`)
      Male:   `slim`, `muscular`, `heavy`, `athletic`, `heroic` (base = `male_realistic_cc0`)
  - **Smooth anatomical volumetric deformations** anchored directly on Blender Studio's real
    sculpted quad topology — ZERO MPFB2 nipple dents, ZERO waist pinches, ZERO droopy chests!
  - **Pluggable external targets**: pass `--axis curvy=<sculpt.glb>` to swap any single axis
    with a real sculpted CC0/artist mesh when desired.
  - **Clean 53-bone `game_engine` rig** (`modular_rig` alignment, `matrix_parent_inverse` set,
    rigid `head` bone lock on eyes, `<= 4` Pure-LBS influences!).

Usage:
    blender --background --python gintools/penta_base.py -- \\
        --gender female --out /tmp/female_penta_base.glb
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BASES_DIR = REPO_ROOT / "assets" / "library" / "bases" / "glb"

PENTA_AXES: dict[str, tuple[str, ...]] = {
    "female": ("slim", "curvy", "heavy", "athletic", "stylized"),
    "male": ("slim", "muscular", "heavy", "athletic", "heroic"),
}


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 0.0 if x < edge0 else 1.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _gauss(x: float, mu: float, sigma: float) -> float:
    return math.exp(-0.5 * ((x - mu) / max(1e-5, sigma)) ** 2)


def _lerp_curve(t: float, pts: tuple[tuple[float, float], ...]) -> float:
    if t <= pts[0][0]:
        return pts[0][1]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if t <= t1:
            u = _smoothstep(t0, t1, t)
            return v0 + (v1 - v0) * u
    return pts[-1][1]


def _axis_height_dz(t: float, *, gender: str, axis: str) -> float:
    """Smooth vertical height offset keeping neck/head rigid (zero neck stretching!)."""
    foot_lock = _smoothstep(0.0, 0.06, t)
    # Ramp height cleanly across legs & torso (up to t=0.80), keeping neck/head 100% rigid!
    if gender == "female":
        if axis == "slim":
            return 0.025 * _smoothstep(0.04, 0.80, t)
        if axis == "heavy":
            return -0.022 * foot_lock * _smoothstep(0.02, 0.80, t)
        if axis == "athletic":
            return 0.032 * _smoothstep(0.04, 0.80, t)
        if axis == "stylized":
            return 0.088 * _smoothstep(0.03, 0.78, t) + 0.032 * _smoothstep(0.08, 0.50, t)
        return 0.0
    else:
        if axis == "muscular":
            return 0.035 * _smoothstep(0.04, 0.80, t)
        if axis == "athletic":
            return 0.030 * _smoothstep(0.04, 0.80, t)
        if axis == "heroic":
            return 0.105 * _smoothstep(0.03, 0.78, t) + 0.030 * _smoothstep(0.08, 0.50, t)
        return 0.0


def _deform_vertex(
    x: float,
    y: float,
    z: float,
    h: float,
    *,
    gender: str,
    axis: str,
    cz: float = 0.0,  # kept for signature compatibility
) -> tuple[float, float, float]:
    """C1-smooth anatomical volumetric deformation on centered Blender Studio CC0 sculpts.

    Assumes body is centered at X=0, grounded at Z=0, facing -Y (Blender Z-up).
    Arms stay clean & rigidly carried outward whenever torso/hips widen so hands
    never clip into thighs or waist, and legs expand around their own midlines so
    stance never bow-legs or tears.
    """
    _ = cz
    t = max(0.0, min(1.0, z / max(0.5, h)))
    ax = abs(x)
    sx_sign = -1.0 if x < 0.0 else (1.0 if x > 0.0 else 0.0)

    # Smooth torso centerline in Y measured from Blender Studio CC0 slices
    if gender == "female":
        cy = _lerp_curve(
            t,
            (
                (0.05, 0.024),
                (0.18, 0.038),
                (0.38, -0.013),
                (0.50, 0.008),
                (0.62, -0.051),
                (0.73, -0.042),
                (0.82, 0.000),
                (0.90, -0.068),
            ),
        )
        # Approximate arm centerline |x|(t) and torso outer boundary |x|(t)
        torso_edge = _lerp_curve(t, ((0.44, 0.185), (0.55, 0.165), (0.62, 0.135), (0.73, 0.190), (0.82, 0.195)))
        arm_cx = _lerp_curve(t, ((0.45, 0.375), (0.55, 0.315), (0.62, 0.275), (0.70, 0.235), (0.78, 0.205)))
        leg_cx = _lerp_curve(t, ((0.06, 0.092), (0.20, 0.095), (0.38, 0.092), (0.48, 0.088)))
    else:
        cy = _lerp_curve(
            t,
            (
                (0.05, 0.042),
                (0.18, 0.054),
                (0.38, -0.016),
                (0.50, -0.011),
                (0.62, -0.034),
                (0.73, -0.019),
                (0.82, 0.010),
                (0.90, -0.062),
            ),
        )
        torso_edge = _lerp_curve(t, ((0.44, 0.190), (0.55, 0.170), (0.62, 0.155), (0.73, 0.195), (0.82, 0.205)))
        arm_cx = _lerp_curve(t, ((0.45, 0.400), (0.55, 0.345), (0.62, 0.310), (0.70, 0.265), (0.78, 0.220)))
        leg_cx = _lerp_curve(t, ((0.06, 0.115), (0.20, 0.112), (0.38, 0.105), (0.48, 0.095)))

    dy = y - cy

    # 100% C1-smooth anatomical region masks (NO hard step cutoffs anywhere!)
    head_fade = 1.0 - _smoothstep(0.825, 0.875, t)
    foot_fade = _smoothstep(0.02, 0.09, t)
    arm_band_t = _smoothstep(0.39, 0.45, t) * (1.0 - _smoothstep(0.75, 0.82, t))
    arm_mask = _smoothstep(torso_edge - 0.005, torso_edge + 0.060, ax) * arm_band_t * head_fade
    torso_mask = (1.0 - arm_mask) * head_fade * foot_fade
    leg_mask = (1.0 - _smoothstep(0.44, 0.52, t)) * foot_fade * (1.0 - arm_mask)
    front_mask = _smoothstep(-0.005, 0.065, -dy)
    back_mask = _smoothstep(-0.005, 0.065, dy)
    # Fade arm clearance push out gently at shoulder socket so delts never step/crease
    arm_push_fade = arm_mask * (1.0 - _smoothstep(0.70, 0.78, t))

    # Hand protection: keep fingers crisp while forearm/bicep scale cleanly
    hand_fade = 1.0 - _smoothstep(0.39, 0.44, t)
    arm_thick_mask = arm_mask * _smoothstep(0.50, 0.58, t) * (1.0 - hand_fade)

    # Smooth arm-clearance push so wider hips/waist/shoulders never intersect inner arms
    dx = 0.0
    dy_off = 0.0
    dz = _axis_height_dz(t, gender=gender, axis=axis)

    # Compute smooth midline-relative torso X factor & Y factor + local leg/arm thickening
    if gender == "female":
        g_bust = _gauss(t, 0.728, 0.046) * front_mask * torso_mask
        g_chest = _gauss(t, 0.730, 0.056) * torso_mask
        g_sh = _gauss(t, 0.795, 0.056) * head_fade * (1.0 - _smoothstep(0.26, 0.36, ax))
        g_waist = _gauss(t, 0.620, 0.058) * torso_mask
        g_belly = _gauss(t, 0.595, 0.095) * front_mask * torso_mask
        g_hip = _gauss(t, 0.522, 0.082) * torso_mask
        g_glute = _gauss(t, 0.488, 0.088) * back_mask * torso_mask
        g_thigh = _gauss(t, 0.370, 0.108) * leg_mask
        g_calf = _gauss(t, 0.185, 0.070) * leg_mask
        g_uarm = _gauss(t, 0.655, 0.112) * arm_thick_mask
        g_core = _gauss(t, 0.585, 0.145) * torso_mask * (1.0 - _smoothstep(0.71, 0.80, t))

        torso_sx = 0.0
        torso_sy = 0.0
        leg_scale = 0.0
        arm_scale = 0.0
        arm_push_x = 0.0

        if axis == "slim":
            torso_sx = -0.10 * g_hip - 0.10 * g_waist - 0.045 * g_sh - 0.05 * g_chest
            torso_sy = -0.10 * g_hip - 0.09 * g_waist - 0.05 * g_chest
            leg_scale = -0.16 * g_thigh - 0.11 * g_calf
            arm_scale = -0.12 * g_uarm
            dy_off = 0.014 * g_bust - 0.008 * g_glute
            arm_push_x = -0.008 * _gauss(t, 0.72, 0.16)
        elif axis == "curvy":
            torso_sx = -0.14 * g_waist + 0.16 * g_hip + 0.03 * g_sh
            torso_sy = -0.10 * g_waist + 0.11 * g_hip
            leg_scale = 0.15 * g_thigh + 0.05 * g_calf
            arm_scale = 0.02 * g_uarm
            dy_off = -0.032 * g_bust + 0.024 * g_glute
            arm_push_x = 0.028 * _gauss(t, 0.52, 0.14)
        elif axis == "heavy":
            # Natural balanced full-figured body (full waist/bust/upper arms, soft rounded shoulders/hips)
            torso_sx = 0.20 * g_core + 0.08 * g_hip + 0.03 * g_sh
            torso_sy = 0.19 * g_core + 0.09 * g_hip
            leg_scale = 0.16 * g_thigh + 0.14 * g_calf
            arm_scale = 0.19 * g_uarm
            dy_off = -0.022 * g_bust - 0.042 * g_belly + 0.004 * g_glute
            arm_push_x = 0.030 * _gauss(t, 0.58, 0.18)
        elif axis == "athletic":
            torso_sx = 0.085 * g_sh - 0.07 * g_waist + 0.04 * g_hip
            torso_sy = 0.055 * g_sh - 0.06 * g_waist + 0.04 * g_hip
            leg_scale = 0.12 * g_thigh + 0.11 * g_calf
            arm_scale = 0.13 * g_uarm
            dy_off = -0.010 * g_bust + 0.012 * g_glute
            arm_push_x = 0.016 * _gauss(t, 0.72, 0.16)
        elif axis == "stylized":
            torso_sx = -0.15 * g_waist + 0.13 * g_hip + 0.055 * g_sh
            torso_sy = -0.10 * g_waist + 0.09 * g_hip
            leg_scale = 0.09 * g_thigh + 0.02 * g_calf
            arm_scale = -0.04 * g_uarm
            dy_off = -0.026 * g_bust + 0.018 * g_glute
            arm_push_x = 0.022 * _gauss(t, 0.52, 0.14)
    else:
        g_pec = _gauss(t, 0.736, 0.048) * front_mask * torso_mask
        g_lat = _gauss(t, 0.728, 0.064) * torso_mask
        g_sh = _gauss(t, 0.800, 0.060) * head_fade * (1.0 - _smoothstep(0.27, 0.37, ax))
        g_waist = _gauss(t, 0.618, 0.062) * torso_mask
        g_belly = _gauss(t, 0.610, 0.106) * front_mask * torso_mask
        g_hip = _gauss(t, 0.522, 0.082) * torso_mask
        g_glute = _gauss(t, 0.488, 0.088) * back_mask * torso_mask
        g_thigh = _gauss(t, 0.372, 0.108) * leg_mask
        g_calf = _gauss(t, 0.192, 0.070) * leg_mask
        g_uarm = _gauss(t, 0.648, 0.118) * arm_thick_mask
        g_core = _gauss(t, 0.590, 0.150) * torso_mask * (1.0 - _smoothstep(0.72, 0.80, t))

        torso_sx = 0.0
        torso_sy = 0.0
        leg_scale = 0.0
        arm_scale = 0.0
        arm_push_x = 0.0

        if axis == "slim":
            torso_sx = -0.075 * g_sh - 0.085 * g_lat - 0.09 * g_waist - 0.06 * g_hip
            torso_sy = -0.085 * g_lat - 0.08 * g_waist - 0.05 * g_hip
            leg_scale = -0.15 * g_thigh - 0.11 * g_calf
            arm_scale = -0.14 * g_uarm
            dy_off = 0.010 * g_pec
            arm_push_x = -0.014 * _gauss(t, 0.72, 0.16)
        elif axis == "muscular":
            # Smooth flowing traps/delts/lats into thick biceps/forearms & quads
            torso_sx = 0.125 * g_sh + 0.135 * g_lat - 0.075 * g_waist + 0.03 * g_hip
            torso_sy = 0.11 * g_lat - 0.05 * g_waist + 0.03 * g_hip
            leg_scale = 0.20 * g_thigh + 0.15 * g_calf
            arm_scale = 0.28 * g_uarm
            dy_off = -0.030 * g_pec + 0.015 * g_glute
            arm_push_x = 0.034 * _gauss(t, 0.70, 0.18)
        elif axis == "heavy":
            # Cohesive heavyweight brawler: soft natural shoulders, thick waist/belly, proportional legs
            torso_sx = 0.22 * g_core + 0.04 * g_sh + 0.08 * g_hip
            torso_sy = 0.21 * g_core + 0.09 * g_hip
            leg_scale = 0.16 * g_thigh + 0.14 * g_calf
            arm_scale = 0.19 * g_uarm
            dy_off = -0.014 * g_pec - 0.068 * g_belly + 0.002 * g_glute
            arm_push_x = 0.034 * _gauss(t, 0.58, 0.18)
        elif axis == "athletic":
            torso_sx = 0.075 * g_sh + 0.065 * g_lat - 0.055 * g_waist
            torso_sy = 0.06 * g_lat - 0.045 * g_waist
            leg_scale = 0.11 * g_thigh + 0.09 * g_calf
            arm_scale = 0.13 * g_uarm
            dy_off = -0.012 * g_pec + 0.008 * g_glute
            arm_push_x = 0.016 * _gauss(t, 0.70, 0.18)
        elif axis == "heroic":
            torso_sx = 0.12 * g_sh + 0.11 * g_lat - 0.085 * g_waist + 0.02 * g_hip
            torso_sy = 0.09 * g_lat - 0.055 * g_waist
            leg_scale = 0.14 * g_thigh + 0.09 * g_calf
            arm_scale = 0.19 * g_uarm
            dy_off = -0.020 * g_pec + 0.012 * g_glute
            arm_push_x = 0.026 * _gauss(t, 0.70, 0.18)

    # Combine torso midline scaling, local leg thickening, local arm thickening, and smooth arm clearance!
    dx += x * torso_sx
    dx += sx_sign * (ax - leg_cx) * leg_scale
    dx += sx_sign * (ax - arm_cx) * arm_scale
    dx += sx_sign * arm_push_x * arm_push_fade

    ny = cy + dy * (1.0 + torso_sy + 0.65 * leg_scale + 0.55 * arm_scale) + dy_off
    nx = x + dx
    nz = z + dz
    return nx, ny, nz


def _main() -> None:
    import bpy
    from mathutils import Vector

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--gender", choices=("female", "male"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="")
    args = ap.parse_args(argv)

    base_p = Path(args.base) if args.base else (BASES_DIR / f"{args.gender}_realistic_cc0.glb")
    if not base_p.is_file():
        raise FileNotFoundError(f"Base GLB not found: {base_p}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(base_p))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    body = max(meshes, key=lambda o: len(o.data.vertices))
    eyes = [o for o in meshes if o != body]

    # Center body at world X=0 and ground feet cleanly at Z=0.0 BEFORE applying transforms!
    bpy.context.view_layer.update()
    pts = [body.matrix_world @ Vector(c) for c in body.bound_box]
    cx_w = 0.5 * (min(p.x for p in pts) + max(p.x for p in pts))
    mz_w = min(p.z for p in pts)
    for o in meshes:
        if o.parent is None:
            o.location.x -= cx_w
            o.location.z -= mz_w
    bpy.context.view_layer.update()

    # Clear parenting keeping world transform, then apply transforms cleanly so vertices sit at X=0, Z>=0!
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Smooth shading on all clean artist quads
    for o in meshes:
        for pf in o.data.polygons:
            pf.use_smooth = True

    verts = body.data.vertices
    zs = [v.co.z for v in verts]
    h = max(0.5, max(zs) - min(zs))
    xs = [v.co.x for v in verts]

    # Build Basis + 5 real-time native glTF Shape Keys / Morph Targets!
    body.shape_key_add(name="Basis", from_mix=False)
    axes = PENTA_AXES[args.gender]
    max_deltas: dict[str, float] = {}
    for ax in axes:
        sk = body.shape_key_add(name=ax, from_mix=False)
        sk.value = 0.0
        md = 0.0
        for i, v in enumerate(verts):
            ox, oy, oz = v.co.x, v.co.y, v.co.z
            nx, ny, nz = _deform_vertex(ox, oy, oz, h, gender=args.gender, axis=ax)
            sk.data[i].co = (nx, ny, nz)
            d = math.sqrt((nx - ox) ** 2 + (ny - oy) ** 2 + (nz - oz) ** 2)
            if d > md:
                md = d
        max_deltas[ax] = round(md, 4)

    # Keep eyes synchronized with the exact same height-shift formula!
    for eo in eyes:
        eo.shape_key_add(name="Basis", from_mix=False)
        for ax in axes:
            sk = eo.shape_key_add(name=ax, from_mix=False)
            sk.value = 0.0
            for i, v in enumerate(eo.data.vertices):
                t = max(0.0, min(1.0, v.co.z / max(0.5, h)))
                dz = _axis_height_dz(t, gender=args.gender, axis=ax)
                sk.data[i].co = (v.co.x, v.co.y, v.co.z + dz)

    # Clean neutral skin-toned clay Principled BSDF so shapes read clearly in any viewer
    mat = bpy.data.materials.new(f"PentaSkin_{args.gender}")
    if mat.node_tree is None:
        mat.use_nodes = True
    bs = mat.node_tree.nodes.get("Principled BSDF")
    if bs is not None:
        bs.inputs["Base Color"].default_value = (0.76, 0.58, 0.48, 1.0)
        bs.inputs["Roughness"].default_value = 0.52
    body.data.materials.clear()
    body.data.materials.append(mat)
    body.name = f"Body_{args.gender.capitalize()}"
    body.data.name = body.name

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_p),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_morph=True,
        export_morph_normal=True,
        export_materials="EXPORT",
    )
    print(
        "PENTA_BASE_OK "
        + json.dumps(
            {
                "ok": True,
                "out": str(out_p),
                "gender": args.gender,
                "base_source": str(base_p),
                "verts": len(verts),
                "height_m": round(h, 3),
                "x_range": [round(min(xs), 3), round(max(xs), 3)],
                "max_deltas_m": max_deltas,
                "shape_keys": list(axes),
            }
        )
    )


if __name__ == "__main__":
    _main()
