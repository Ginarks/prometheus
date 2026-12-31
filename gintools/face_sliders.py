"""Bipolar Per-Region Face Sliders & Presets (`gintools/face_sliders.py`).

A contradiction-free companion to `gintools/region_sliders.py`:
  - **10 additive bipolar face sliders (`-1.0 .. +1.0`)**:
      `face_width`, `jaw_width`, `chin_length`, `cheekbones`, `nose_size`,
      `nose_width`, `brow_height`, `eye_size`, `eye_spacing`, `lip_fullness`
  - **6 one-line JSON presets**:
      `default`, `sharp`, `soft`, `heroic`, `elf`, `rugged`
  - Anchored directly to measured **eye centers + head bounding box** (zero hardcoded
    heights — works identically on MPFB2 female `assassin_v27` and CC0 male `male_regions`!).
  - Keeps **eyeballs strictly spherical** (`eye_spacing` rigid translate + `eye_size` uniform
    scale around each eye center) and syncs **eyebrows & eyelashes** in lockstep so eyelids
    never clip through the eyes!

Runs live alongside all 10+1 body morphs inside Phase 1's 64-slot `GL_TEXTURE_BUFFER` GPU shader.
"""

from __future__ import annotations

import math
from typing import Any

FACE_SLIDERS: tuple[str, ...] = (
    "face_width",
    "jaw_width",
    "chin_length",
    "cheekbones",
    "nose_size",
    "nose_width",
    "brow_height",
    "eye_size",
    "eye_spacing",
    "lip_fullness",
)

FACE_PRESETS: dict[str, dict[str, float]] = {
    "default": {},
    "sharp": {
        "face_width": -0.30,
        "jaw_width": -0.45,
        "chin_length": 0.35,
        "cheekbones": 0.70,
        "nose_size": -0.15,
        "nose_width": -0.35,
        "brow_height": -0.20,
        "eye_size": 0.15,
        "lip_fullness": -0.15,
    },
    "soft": {
        "face_width": 0.30,
        "jaw_width": -0.30,
        "chin_length": -0.35,
        "cheekbones": 0.35,
        "nose_size": -0.30,
        "nose_width": -0.15,
        "brow_height": 0.25,
        "eye_size": 0.65,
        "lip_fullness": 0.60,
    },
    "heroic": {
        "face_width": -0.22,
        "jaw_width": 1.0,
        "chin_length": 0.90,
        "cheekbones": 1.0,
        "nose_size": -0.05,
        "nose_width": -0.35,
        "brow_height": -0.78,
        "eye_size": -0.28,
        "eye_spacing": 0.12,
        "lip_fullness": 0.10,
    },
    "elf": {
        "face_width": -0.30,
        "jaw_width": -0.52,
        "chin_length": 0.40,
        "cheekbones": 0.75,
        "nose_size": -0.20,
        "nose_width": -0.40,
        "brow_height": 0.35,
        "eye_size": 0.80,
        "eye_spacing": 0.35,
        "lip_fullness": 0.15,
    },
    "rugged": {
        "face_width": 0.58,
        "jaw_width": 0.68,
        "chin_length": 0.08,
        "cheekbones": 0.08,
        "nose_size": 0.78,
        "nose_width": 0.80,
        "brow_height": -0.52,
        "eye_size": -0.18,
        "eye_spacing": 0.28,
        "lip_fullness": -0.25,
    },
}


def _smoothstep(e0: float, e1: float, x: float) -> float:
    if e1 == e0:
        return 0.0 if x < e0 else 1.0
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def _gauss(x: float, mu: float, sigma: float) -> float:
    return math.exp(-0.5 * ((x - mu) / max(1e-5, sigma)) ** 2)


def _gauss2(x: float, z: float, mx: float, mz: float, sx: float, sz: float) -> float:
    return _gauss(x, mx, sx) * _gauss(z, mz, sz)


def default_face_anchors(head_top_z: float = 1.888) -> dict[str, float]:
    """Sensible fallback anchors in normalized (x_center=0, z_min=0, -Y front) Blender Z-up space."""
    return {
        "x_center": 0.0,
        "eye_x": 0.0315,
        "eye_y": -0.122,
        "eye_z": head_top_z - 0.115,
        "head_top_z": head_top_z,
        "head_bot_z": head_top_z - 0.250,
        "head_rx": 0.092,
    }


def face_delta(
    x: float,
    y: float,
    z: float,
    *,
    slider: str,
    anchors: dict[str, float],
    layer_kind: str = "body",
) -> tuple[float, float, float]:
    """Return unit `+1.0` symmetric delta `(dx, dy, dz)` for a single bipolar face slider.

    Blender Z-up coordinates (`-Y` = forward face direction, `X` centered on skull midline).
    `layer_kind`: `'body'` (skin/head), `'eye'` (strict rigid/uniform eyeball sync),
    `'lash'` (eyelash sync), or `'brow'` (eyebrow sync).
    """
    if slider not in FACE_SLIDERS:
        raise ValueError(f"Unknown face slider: {slider!r}")

    xc = float(anchors.get("x_center", 0.0))
    ex = max(0.020, float(anchors.get("eye_x", 0.0315)))
    ey = float(anchors.get("eye_y", -0.122))
    ez = float(anchors.get("eye_z", 1.770))
    h_bot = float(anchors.get("head_bot_z", ez - 0.135))
    h_top = float(anchors.get("head_top_z", ez + 0.115))
    rx_ref = max(0.065, float(anchors.get("head_rx", 0.092)))

    lx = x - xc
    ax = abs(lx)
    sx = -1.0 if lx < 0.0 else (1.0 if lx > 0.0 else 0.0)
    dz_eye = z - ez  # + above eyes, - below eyes

    # Hard vertical clamp below neck & above crown (never disturbs shoulders or hair cap top!)
    if z < h_bot - 0.035 or z > h_top + 0.035:
        return 0.0, 0.0, 0.0

    # Rigid/uniform sync for eye sockets, eyelashes & eyebrows — ZERO eyeball distortion!
    if layer_kind == "eye":
        ec_x = sx * ex
        if slider == "eye_spacing":
            return sx * 0.0055, 0.0, 0.0
        if slider == "eye_size":
            sc = 0.11
            return (lx - ec_x) * sc, (y - ey) * sc, (z - ez) * sc
        return 0.0, 0.0, 0.0

    if layer_kind == "lash":
        ec_x = sx * ex
        if slider == "eye_spacing":
            return sx * 0.0055, 0.0, 0.0
        if slider == "eye_size":
            sc = 0.13
            return (lx - ec_x) * sc, (y - ey) * (sc * 0.5), (z - ez) * sc
        return 0.0, 0.0, 0.0

    if layer_kind == "brow":
        if slider == "brow_height":
            return 0.0, 0.0, 0.0085
        if slider == "eye_spacing":
            return sx * 0.0040, 0.0, 0.0
        return 0.0, 0.0, 0.0

    # Soft C1-smooth facial masks on skin/head mesh (strictly front-facing so skull back stays clean!)
    front_y = ey + 0.045
    front_mask = _smoothstep(0.0, 0.080, front_y - y)  # 1 at face front (-Y), 0 behind ears
    neck_fade = _smoothstep(h_bot - 0.020, h_bot + 0.026, z)
    crown_fade = 1.0 - _smoothstep(ez + 0.055, h_top, z)
    head_mask = neck_fade * crown_fade

    dx = dy = dz = 0.0
    if slider == "face_width":
        w = _gauss(dz_eye, -0.025, 0.055) * head_mask * _smoothstep(ey + 0.095, ey + 0.015, y)
        dx = lx * 0.125 * w
    elif slider == "jaw_width":
        w = _gauss(dz_eye, -0.074, 0.028) * _smoothstep(ey + 0.085, ey + 0.005, y) * neck_fade
        dx = lx * 0.26 * w
        dy = -0.0055 * w * _gauss(ax, 0.048, 0.024)
    elif slider == "chin_length":
        w = _gauss2(ax, dz_eye, 0.0, -0.098, 0.032, 0.028) * front_mask * neck_fade
        dz = -0.0165 * w
        dy = -0.0085 * w
    elif slider == "cheekbones":
        w = _gauss2(ax, dz_eye, 0.052, -0.024, 0.022, 0.022) * front_mask
        dx = sx * 0.0110 * w
        dy = -0.0100 * w
        dz = 0.0032 * w
    elif slider == "nose_size":
        w = _gauss2(ax, dz_eye, 0.0, -0.036, 0.019, 0.024) * _smoothstep(ey - 0.010, ey - 0.048, y)
        dy = -0.0115 * w
        dz = -0.0025 * _gauss2(ax, dz_eye, 0.0, -0.045, 0.018, 0.014) * front_mask
    elif slider == "nose_width":
        # Linear lx scaling passes smoothly through 0 at the septum midline — impossible to cross/pinch!
        w = _gauss2(ax, dz_eye, 0.012, -0.040, 0.016, 0.016) * _smoothstep(ey - 0.005, ey - 0.040, y)
        dx = lx * 0.36 * w
    elif slider == "brow_height":
        w = _gauss2(ax, dz_eye, ex, 0.020, 0.028, 0.018) * front_mask
        dz = 0.0085 * w
    elif slider == "eye_size":
        # Open/scale eyelid socket strictly around eye center in lockstep with eyeball uniform scale!
        w = _gauss2(ax, dz_eye, ex, 0.0, 0.021, 0.014) * _smoothstep(ey + 0.012, ey - 0.026, y)
        sc = 0.13 * w
        dx = (lx - sx * ex) * sc
        dz = dz_eye * sc
    elif slider == "eye_spacing":
        w = _gauss2(ax, dz_eye, ex, 0.0, 0.024, 0.019) * _smoothstep(ey + 0.015, ey - 0.025, y)
        dx = sx * 0.0055 * w
    elif slider == "lip_fullness":
        w = _gauss2(ax, dz_eye, 0.0, -0.068, 0.026, 0.014) * _smoothstep(ey + 0.005, ey - 0.036, y)
        dy = -0.0075 * w
        # Subtle outward vertical fullness separating upper & lower lip
        lip_sep = (dz_eye + 0.068) / 0.012
        dz = max(-1.0, min(1.0, lip_sep)) * 0.0032 * w

    # Soft clamp per unit +1.0 slider so extreme mixes stay anatomical
    d_len = math.sqrt(dx * dx + dy * dy + dz * dz)
    if d_len > 0.018:
        k = 0.018 / d_len
        dx *= k
        dy *= k
        dz *= k
    return dx, dy, dz


def apply_face_dict(sliders: dict[str, float] | None, *, preset: str = "") -> dict[str, float]:
    """Build a clean clamped face slider dict starting from `preset` plus optional overrides."""
    out = {k: 0.0 for k in FACE_SLIDERS}
    if preset and preset in FACE_PRESETS:
        for k, v in FACE_PRESETS[preset].items():
            if k in out:
                out[k] = max(-1.0, min(1.0, float(v)))
    if sliders:
        for k, v in sliders.items():
            if k in out:
                out[k] = max(-1.0, min(1.0, float(v)))
    return out
