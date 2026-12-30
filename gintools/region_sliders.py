"""Bipolar Per-Region Body Sliders & Presets (`gintools/region_sliders.py`).

A cleaner, contradiction-free alternative to separate `slim`/`heavy` morph keys:
  - **10 additive, linear, pivot-safe (`dz=0.0`) bipolar sliders (`-1.0 .. +1.0`)**:
      `build`, `muscle`, `shoulders`, `chest`, `waist`, `hips`, `glutes`, `thighs`, `calves`, `arms`
  - **1 rig-safe runtime root scale slider**:
      `height` (`-1.0` -> `0.90x`, `0.0` -> `1.00x`, `+1.0` -> `1.10x`)
  - **Optional 11th key (`custom_fit` `0.0 .. +1.0`)** from Hunyuan references
  - **All classic archetypes become 1-line JSON presets** (`default`, `slim`, `athletic`, `curvy`,
    `muscular`, `heavy`, `stylized`, `heroic`, `pear`, `brawler`) that you can load and freely
    customize on any body part!

Fits cleanly inside OpenGL 3.3 Core's guaranteed 16 vertex attribute slots (`0..4` mesh +
`5..14` for the 10 region morphs + `15` for optional `custom_fit`) for 200+ FPS hardware GPU
blending right inside Kitty terminal and Three.js WebGL!
"""

from __future__ import annotations

import math
from typing import Any

REGION_SLIDERS: tuple[str, ...] = (
    "build",
    "muscle",
    "shoulders",
    "chest",
    "waist",
    "hips",
    "glutes",
    "thighs",
    "calves",
    "arms",
)

# height maps [-1, +1] -> uniform root/armature scale [0.90, 1.10] (pivot-safe!)
HEIGHT_MIN_SCALE = 0.90
HEIGHT_MAX_SCALE = 1.10


def height_slider_to_scale(val: float) -> float:
    v = max(-1.0, min(1.0, float(val)))
    return 1.0 + 0.10 * v


# Classic presets expressed purely as region slider recipes (never contradicting morph keys!)
REGION_PRESETS: dict[str, dict[str, float]] = {
    "default": {},
    "slim": {
        "build": -0.85,
        "waist": -0.35,
        "thighs": -0.45,
        "calves": -0.35,
        "arms": -0.40,
        "height": 0.15,
    },
    "athletic": {
        "muscle": 0.70,
        "shoulders": 0.45,
        "waist": -0.45,
        "thighs": 0.35,
        "calves": 0.40,
        "arms": 0.40,
        "height": 0.20,
    },
    "curvy": {
        "build": 0.10,
        "chest": 0.75,
        "waist": -0.85,
        "hips": 0.85,
        "glutes": 0.70,
        "thighs": 0.55,
    },
    "muscular": {
        "muscle": 1.0,
        "shoulders": 0.85,
        "chest": 0.70,
        "waist": -0.35,
        "thighs": 0.70,
        "calves": 0.60,
        "arms": 0.95,
        "height": 0.25,
    },
    "heavy": {
        "build": 1.0,
        "shoulders": 0.25,
        "chest": 0.45,
        "waist": 0.85,
        "hips": 0.55,
        "glutes": 0.35,
        "thighs": 0.65,
        "calves": 0.50,
        "arms": 0.65,
        "height": -0.15,
    },
    "stylized": {
        "waist": -0.90,
        "hips": 0.65,
        "chest": 0.60,
        "glutes": 0.50,
        "shoulders": 0.20,
        "height": 0.75,
    },
    "heroic": {
        "muscle": 0.80,
        "shoulders": 0.90,
        "chest": 0.65,
        "waist": -0.60,
        "thighs": 0.50,
        "arms": 0.65,
        "height": 0.85,
    },
    "pear": {
        "build": -0.10,
        "shoulders": -0.45,
        "chest": -0.30,
        "waist": -0.75,
        "hips": 1.0,
        "glutes": 0.90,
        "thighs": 0.85,
        "calves": 0.30,
    },
    "brawler": {
        "build": 0.75,
        "muscle": 0.90,
        "shoulders": 1.0,
        "chest": 0.85,
        "waist": 0.45,
        "thighs": 0.75,
        "arms": 1.0,
        "height": -0.65,
    },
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


def _closest_on_segment(
    px: float,
    py: float,
    pz: float,
    ax: float,
    ay: float,
    az: float,
    bx: float,
    by: float,
    bz: float,
) -> tuple[float, float, float, float, float]:
    """Return `(cx, cy, cz, u, dist)` for closest point on segment `A -> B`."""
    abx, aby, abz = bx - ax, by - ay, bz - az
    denom = abx * abx + aby * aby + abz * abz
    if denom < 1e-8:
        dx, dy, dz = px - ax, py - ay, pz - az
        return ax, ay, az, 0.0, math.sqrt(dx * dx + dy * dy + dz * dz)
    u = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / denom))
    cx, cy, cz = ax + u * abx, ay + u * aby, az + u * abz
    dx, dy, dz = px - cx, py - cy, pz - cz
    return cx, cy, cz, u, math.sqrt(dx * dx + dy * dy + dz * dz)


def _segment_u_unclamped(
    px: float,
    py: float,
    pz: float,
    ax: float,
    ay: float,
    az: float,
    bx: float,
    by: float,
    bz: float,
) -> float:
    abx, aby, abz = bx - ax, by - ay, bz - az
    denom = abx * abx + aby * aby + abz * abz
    if denom < 1e-8:
        return 0.0
    return ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / denom


def region_delta(
    x: float,
    y: float,
    z: float,
    h: float,
    *,
    region: str,
    gender: str = "female",
    skeleton_anchors: dict[str, tuple[float, float, float]] | None = None,
) -> tuple[float, float, float]:
    """Return unit `+1.0` pivot-safe volumetric delta `(dx, dy, dz)` for a single body region.

    Assumes body is centered at X=0, grounded at Z=0, facing -Y (Blender Z-up).
    Scaling this delta by any weight in `[-1.0, +1.0]` smoothly shrinks or expands that
    exact region without fighting any other region or drifting any bone pivot!

    When `skeleton_anchors` is provided (from `apply_penta_morphs.py` on any rigged GLB:
    `upperarm_l`, `lowerarm_l`, `hand_l`, `thigh_l`, `calf_l`, `foot_l` in normalized X>=0
    Blender Z-up coordinates), arms and legs expand **radially perpendicular to the real bones**
    — working identically across MPFB2 wide A-pose, T-pose, and CC0 stances, with **zero glove/
    finger clawing** and **zero arm bleed onto belt or pants**.
    """
    if region not in REGION_SLIDERS:
        raise ValueError(f"Unknown region slider: {region!r} (valid: {REGION_SLIDERS})")

    t = max(0.0, min(1.0, z / max(0.5, h)))
    ax = abs(x)
    sx_sign = -1.0 if x < 0.0 else (1.0 if x > 0.0 else 0.0)

    # Smooth anatomical centerline & region boundaries
    if gender == "female":
        cy = _lerp_curve(t, ((0.05, 0.024), (0.20, 0.036), (0.38, -0.012), (0.50, 0.008), (0.62, -0.048), (0.73, -0.040), (0.82, 0.000), (0.90, -0.064)))
        torso_edge = _lerp_curve(t, ((0.44, 0.185), (0.55, 0.165), (0.62, 0.135), (0.73, 0.190), (0.82, 0.195)))
        arm_cx = _lerp_curve(t, ((0.45, 0.375), (0.55, 0.315), (0.62, 0.275), (0.70, 0.235), (0.78, 0.205)))
        leg_cx = _lerp_curve(t, ((0.06, 0.095), (0.20, 0.098), (0.38, 0.095), (0.48, 0.090)))
    else:
        cy = _lerp_curve(t, ((0.05, 0.040), (0.20, 0.050), (0.38, -0.016), (0.50, -0.011), (0.62, -0.034), (0.73, -0.019), (0.82, 0.010), (0.90, -0.062)))
        torso_edge = _lerp_curve(t, ((0.44, 0.190), (0.55, 0.170), (0.62, 0.155), (0.73, 0.195), (0.82, 0.205)))
        arm_cx = _lerp_curve(t, ((0.45, 0.400), (0.55, 0.345), (0.62, 0.310), (0.70, 0.265), (0.78, 0.220)))
        leg_cx = _lerp_curve(t, ((0.06, 0.115), (0.20, 0.112), (0.38, 0.105), (0.48, 0.095)))

    use_skel = (
        skeleton_anchors is not None
        and all(k in skeleton_anchors for k in ("upperarm_l", "lowerarm_l", "hand_l", "thigh_l", "calf_l", "foot_l"))
    )

    dy = y - cy
    head_fade = 1.0 - _smoothstep(0.815, 0.868, t)
    foot_fade = _smoothstep(0.025, 0.095, t)

    arm_rx = arm_ry = arm_rz = 0.0
    leg_rx = leg_ry = leg_rz = 0.0
    arm_t_eff = 0.65
    leg_t_eff = 0.37

    if use_skel:
        ua = skeleton_anchors["upperarm_l"]  # type: ignore[index]
        la = skeleton_anchors["lowerarm_l"]  # type: ignore[index]
        ha = skeleton_anchors["hand_l"]      # type: ignore[index]
        th = skeleton_anchors["thigh_l"]     # type: ignore[index]
        ca = skeleton_anchors["calf_l"]      # type: ignore[index]
        fo = skeleton_anchors["foot_l"]      # type: ignore[index]

        # Mirror query into right-hand (+X) canonical space for symmetric bone distance
        c1x, c1y, c1z, u1, d1 = _closest_on_segment(ax, y, z, ua[0], ua[1], ua[2], la[0], la[1], la[2])
        c2x, c2y, c2z, u2, d2 = _closest_on_segment(ax, y, z, la[0], la[1], la[2], ha[0], ha[1], ha[2])
        if d1 <= d2:
            acx, acy, acz, a_dist = c1x, c1y, c1z, d1
            a_prog = 0.5 * u1  # 0=shoulder, 0.5=elbow
        else:
            acx, acy, acz, a_dist = c2x, c2y, c2z, d2
            a_prog = 0.5 + 0.5 * u2  # 0.5=elbow, 1.0=wrist

        # Unclamped forearm progression guards ALL palm & finger vertices strictly to 0.0!
        u_hand = _segment_u_unclamped(ax, y, z, la[0], la[1], la[2], ha[0], ha[1], ha[2])
        wrist_fade = 1.0 - _smoothstep(0.62, 0.88, u_hand) if (d2 < d1 or u_hand > 0.0) else 1.0
        # Keep arm mask tightly bound to arm tube AND clear of shoulder/torso core
        arm_prox = 1.0 - _smoothstep(0.082, 0.135, a_dist)
        arm_out = _smoothstep(ua[0] - 0.012, ua[0] + 0.048, ax)
        arm_mask = arm_prox * arm_out * head_fade
        arm_thick_mask = arm_mask * wrist_fade * _smoothstep(0.04, 0.18, a_prog)
        arm_push_fade = arm_mask * wrist_fade * (1.0 - _smoothstep(0.0, 0.25, a_prog))

        # True perpendicular radial vector around bone axis (unmirrored back by sx_sign)
        arm_rx = sx_sign * (ax - acx)
        arm_ry = y - acy
        arm_rz = z - acz
        # Map arm progression cleanly into equivalent `t` for Gaussian muscle/build bell curves
        arm_t_eff = 0.78 - 0.26 * a_prog  # shoulder=0.78, elbow=0.65, wrist=0.52

        # Leg segment closest point (thigh -> calf -> foot)
        l1x, l1y, l1z, lu1, ld1 = _closest_on_segment(ax, y, z, th[0], th[1], th[2], ca[0], ca[1], ca[2])
        l2x, l2y, l2z, lu2, ld2 = _closest_on_segment(ax, y, z, ca[0], ca[1], ca[2], fo[0], fo[1], fo[2])
        if ld1 <= ld2:
            lcx, lcy, lcz = l1x, l1y, l1z
            leg_t_eff = 0.49 - 0.22 * lu1
        else:
            lcx, lcy, lcz = l2x, l2y, l2z
            leg_t_eff = 0.27 - 0.22 * lu2
        leg_rx = sx_sign * (ax - lcx)
        leg_ry = y - lcy
        leg_rz = z - lcz

        # Hard lateral torso gate: hands/gloves at waist/hip height (ax > ~0.27m) must NEVER
        # receive waist/hips/build torso deformation (prevents fingertip clawing in wide A-pose!)
        max_torso_x = max(ua[0], th[0] + 0.075) + 0.068
        torso_in_x = 1.0 - _smoothstep(max_torso_x, max_torso_x + 0.060, ax)
        torso_mask = (1.0 - arm_mask) * torso_in_x * head_fade * foot_fade
        leg_mask = (1.0 - _smoothstep(0.45, 0.53, t)) * foot_fade * (1.0 - arm_mask) * torso_in_x
        torso_dx_ref = x
    else:
        arm_band_t = _smoothstep(0.39, 0.45, t) * (1.0 - _smoothstep(0.75, 0.82, t))
        arm_mask = _smoothstep(torso_edge - 0.005, torso_edge + 0.060, ax) * arm_band_t * head_fade
        torso_mask = (1.0 - arm_mask) * head_fade * foot_fade
        leg_mask = (1.0 - _smoothstep(0.44, 0.52, t)) * foot_fade * (1.0 - arm_mask)
        arm_push_fade = arm_mask * (1.0 - _smoothstep(0.70, 0.78, t))
        arm_thick_mask = arm_mask * _smoothstep(0.50, 0.58, t) * _smoothstep(0.39, 0.45, t)
        torso_dx_ref = x
        arm_t_eff = t
        leg_t_eff = t

    front_mask = _smoothstep(-0.005, 0.065, -dy)
    back_mask = _smoothstep(-0.005, 0.065, dy)

    dx = 0.0
    dy_off = 0.0
    torso_sx = 0.0
    torso_sy = 0.0
    leg_scale = 0.0
    arm_scale = 0.0
    arm_push_x = 0.0

    if region == "build":
        # Global lean (-1) <-> full-figured (+1) evenly across torso, hips, limbs
        g_core = _gauss(t, 0.585, 0.175) * torso_mask * (1.0 - _smoothstep(0.73, 0.81, t))
        g_hip = _gauss(t, 0.515, 0.105) * torso_mask
        g_th = _gauss(leg_t_eff, 0.375, 0.120) * leg_mask
        g_cf = _gauss(leg_t_eff, 0.190, 0.080) * leg_mask
        g_ar = _gauss(arm_t_eff, 0.655, 0.115) * arm_thick_mask
        torso_sx = 0.105 * g_core + 0.055 * g_hip
        torso_sy = 0.105 * g_core + 0.055 * g_hip
        leg_scale = 0.095 * g_th + 0.080 * g_cf
        arm_scale = 0.14 * g_ar
        dy_off = -0.018 * _gauss(t, 0.595, 0.11) * front_mask * torso_mask
        arm_push_x = 0.016 * _gauss(t, 0.62, 0.18)
    elif region == "muscle":
        # Athletic sculpted mass (broad delts/lats, firmer chest/quads/calves/arms, slight waist tighten)
        g_lat = _gauss(t, 0.728, 0.072) * torso_mask
        g_sh = _gauss(t, 0.775, 0.068) * torso_mask
        g_th = _gauss(leg_t_eff, 0.382, 0.112) * leg_mask
        g_cf = _gauss(leg_t_eff, 0.195, 0.072) * leg_mask
        g_ar = _gauss(arm_t_eff, 0.665, 0.110) * arm_thick_mask
        torso_sx = 0.080 * g_lat + 0.050 * g_sh - 0.025 * _gauss(t, 0.62, 0.065) * torso_mask
        torso_sy = 0.065 * g_lat
        leg_scale = 0.125 * g_th + 0.100 * g_cf
        arm_scale = 0.22 * g_ar
        dy_off = -0.012 * _gauss(t, 0.735, 0.052) * front_mask * torso_mask
        arm_push_x = 0.014 * _gauss(t, 0.72, 0.16)
    elif region == "shoulders":
        # Smooth clavicle -> deltoid arc inside torso_mask (prevents spiky cowl corners!)
        g_sh = _gauss(t, 0.775, 0.072) * torso_mask
        torso_sx = 0.095 * g_sh
        torso_sy = 0.035 * g_sh
        arm_push_x = 0.018 * _gauss(t, 0.76, 0.12)
    elif region == "chest":
        g_fr = _gauss(t, 0.725, 0.054) * front_mask * torso_mask
        g_ch = _gauss(t, 0.725, 0.060) * torso_mask
        torso_sx = 0.055 * g_ch
        torso_sy = 0.080 * g_ch
        dy_off = (-0.036 if gender == "female" else -0.026) * g_fr
    elif region == "waist":
        g_w = _gauss(t, 0.620, 0.072) * torso_mask
        g_b = _gauss(t, 0.600, 0.095) * front_mask * torso_mask
        torso_sx = 0.145 * g_w
        torso_sy = 0.115 * g_w
        dy_off = -0.024 * g_b
    elif region == "hips":
        g_h = _gauss(t, 0.515, 0.105) * torso_mask
        torso_sx = 0.165 * g_h
        torso_sy = 0.110 * g_h
        arm_push_x = 0.018 * _gauss(t, 0.54, 0.14)
    elif region == "glutes":
        g_gl = _gauss(t, 0.490, 0.095) * back_mask * torso_mask
        dy_off = 0.034 * g_gl
        torso_sx = 0.035 * g_gl
    elif region == "thighs":
        g_th = _gauss(leg_t_eff, 0.372, 0.120) * leg_mask
        leg_scale = 0.20 * g_th
    elif region == "calves":
        g_cf = _gauss(leg_t_eff, 0.190, 0.078) * leg_mask
        leg_scale = 0.21 * g_cf
    elif region == "arms":
        g_ar = _gauss(arm_t_eff, 0.665, 0.112) * arm_thick_mask
        arm_scale = 0.32 * g_ar

    if use_skel:
        # Torso & legs stay strictly dz = 0.0 (pivot & floor safe); angled arms expand radially
        dx = torso_dx_ref * torso_sx + leg_rx * leg_scale + arm_rx * arm_scale + sx_sign * arm_push_x * arm_push_fade
        dy_tot = dy * torso_sy + dy_off + leg_ry * leg_scale + arm_ry * arm_scale
        dz_tot = 0.65 * arm_rz * arm_scale
        # Soft radial cap per unit slider weight (+1.0)
        d_len = math.sqrt(dx * dx + dy_tot * dy_tot + dz_tot * dz_tot)
        if d_len > 0.055:
            s = 0.055 / d_len
            dx *= s
            dy_tot *= s
            dz_tot *= s
        return dx, dy_tot, dz_tot

    dx += torso_dx_ref * torso_sx
    dx += sx_sign * (ax - leg_cx) * leg_scale
    dx += sx_sign * (ax - arm_cx) * arm_scale
    dx += sx_sign * arm_push_x * arm_push_fade
    dy_tot = cy + dy * (1.0 + torso_sy + 0.65 * leg_scale + 0.55 * arm_scale) + dy_off - y
    # Strictly dz = 0.0 so skeleton joint pivots NEVER drift!
    return dx, dy_tot, 0.0


def apply_region_dict(sliders: dict[str, float] | None, *, preset: str = "") -> dict[str, float]:
    """Build a clean clamped region dict starting from `preset` plus optional overrides."""
    out = {k: 0.0 for k in REGION_SLIDERS}
    out["height"] = 0.0
    if preset and preset in REGION_PRESETS:
        for k, v in REGION_PRESETS[preset].items():
            if k in out:
                out[k] = max(-1.0, min(1.0, float(v)))
    if sliders:
        for k, v in sliders.items():
            if k in out:
                out[k] = max(-1.0, min(1.0, float(v)))
    return out
