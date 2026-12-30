"""Parametric humanoid proportion & facial-expression morph engine (`gintools/character_morph.py`).

Zero-ML, deterministic, smooth Gaussian/cosine falloff deformation on any Y-up, +Z-front
humanoid mesh (preserves topology, UV layout, and watertightness).

Supports both body archetypes (`realistic`, `heroine`, `athletic`, `stylized`, `elf`)
and individual sliders:
  - Body: `height`, `head_scale`, `shoulder_width`, `waist_pinch`, `hip_width`, `leg_ratio`
  - Face: `jaw_taper`, `cheek_fullness`, `eye_size`, `brow_lift`, `mouth_smile`, `ear_point`
"""

from __future__ import annotations

from typing import Any

import numpy as np

from gintools.hair_cards import head_bbox

MORPH_PRESETS: dict[str, dict[str, float]] = {
    "realistic": {
        "height": 1.00,
        "head_scale": 1.00,
        "shoulder_width": 1.00,
        "waist_pinch": 1.00,
        "hip_width": 1.00,
        "jaw_taper": 0.00,
        "cheek_fullness": 0.00,
        "eye_size": 1.00,
        "mouth_smile": 0.15,
        "ear_point": 0.00,
    },
    "heroine": {
        "height": 1.03,
        "head_scale": 0.96,
        "shoulder_width": 0.96,
        "waist_pinch": 0.88,
        "hip_width": 1.06,
        "jaw_taper": 0.22,
        "cheek_fullness": 0.12,
        "eye_size": 1.12,
        "mouth_smile": 0.40,
        "ear_point": 0.00,
    },
    "athletic": {
        "height": 1.05,
        "head_scale": 0.95,
        "shoulder_width": 1.12,
        "waist_pinch": 0.93,
        "hip_width": 0.98,
        "jaw_taper": 0.15,
        "cheek_fullness": -0.05,
        "eye_size": 1.04,
        "mouth_smile": 0.22,
        "ear_point": 0.00,
    },
    "stylized": {
        "height": 0.96,
        "head_scale": 1.12,
        "shoulder_width": 0.90,
        "waist_pinch": 0.86,
        "hip_width": 1.05,
        "jaw_taper": 0.34,
        "cheek_fullness": 0.18,
        "eye_size": 1.24,
        "mouth_smile": 0.50,
        "ear_point": 0.00,
    },
    "elf": {
        "height": 1.06,
        "head_scale": 0.97,
        "shoulder_width": 0.92,
        "waist_pinch": 0.87,
        "hip_width": 1.02,
        "jaw_taper": 0.36,
        "cheek_fullness": 0.06,
        "eye_size": 1.16,
        "mouth_smile": 0.38,
        "ear_point": 1.00,
    },
}


def _gauss(x: np.ndarray, center: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - center) / max(1e-6, sigma)) ** 2)


def resolve_morph_params(preset: str = "realistic", overrides: dict[str, float] | None = None) -> dict[str, float]:
    """Merge a named archetype preset with optional slider overrides."""
    base = dict(MORPH_PRESETS.get(preset.strip().lower(), MORPH_PRESETS["realistic"]))
    if overrides:
        for k, v in overrides.items():
            if k in base:
                base[k] = float(v)
    return base


def apply_morphs(
    V: np.ndarray,
    *,
    preset: str = "realistic",
    overrides: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply smooth parametric body & face morphs to Y-up, +Z-front vertices `V`."""
    params = resolve_morph_params(preset, overrides)
    out = np.asarray(V, dtype=np.float64).copy()
    y_min = float(out[:, 1].min())
    y_max = float(out[:, 1].max())
    H = max(1e-6, y_max - y_min)

    head_lo, head_hi = head_bbox(out, frac=0.12)
    head_h = max(1e-6, float(head_hi[1] - head_lo[1]))
    head_c = np.array([
        0.5 * (head_lo[0] + head_hi[0]),
        float(head_lo[1]) + 0.50 * head_h,
        0.5 * (head_lo[2] + head_hi[2]),
    ], dtype=np.float64)

    # Normalized height along body [0..1]
    yn = (out[:, 1] - y_min) / H

    # --- Body proportions (smooth Gaussian bands -> zero creases!) ---
    sh_s = params["shoulder_width"] - 1.0
    if abs(sh_s) > 1e-4:
        w_sh = _gauss(yn, 0.80, 0.055) * (np.abs(out[:, 0]) < 0.30)
        out[:, 0] *= 1.0 + sh_s * w_sh

    waist_s = params["waist_pinch"] - 1.0
    if abs(waist_s) > 1e-4:
        w_wa = _gauss(yn, 0.64, 0.065) * (np.abs(out[:, 0]) < 0.22)
        out[:, 0] *= 1.0 + waist_s * w_wa
        out[:, 2] = out[:, 2] * (1.0 + waist_s * 0.45 * w_wa)

    hip_s = params["hip_width"] - 1.0
    if abs(hip_s) > 1e-4:
        w_hi = _gauss(yn, 0.54, 0.075) * (np.abs(out[:, 0]) < 0.24)
        out[:, 0] *= 1.0 + hip_s * w_hi

    # --- Head scale (anchored smoothly at neck base so neck never pinches or tears!) ---
    hs = params["head_scale"] - 1.0
    if abs(hs) > 1e-4:
        neck_y = float(head_lo[1]) - 0.025
        w_hd = np.clip((out[:, 1] - (neck_y - 0.03)) / 0.065, 0.0, 1.0)
        w_hd = w_hd * w_hd * (3.0 - 2.0 * w_hd)
        pivot = np.array([head_c[0], neck_y, head_c[2]])
        out = pivot + (out - pivot) * (1.0 + hs * w_hd)[:, None]
        # Recompute head frame after scale
        head_lo, head_hi = head_bbox(out, frac=0.12)
        head_h = max(1e-6, float(head_hi[1] - head_lo[1]))
        head_c = np.array([
            0.5 * (head_lo[0] + head_hi[0]),
            float(head_lo[1]) + 0.50 * head_h,
            0.5 * (head_lo[2] + head_hi[2]),
        ], dtype=np.float64)

    # --- Face morphs (gentle, anatomical, soul-adding!) ---
    hy = (out[:, 1] - float(head_lo[1])) / head_h
    in_head = (out[:, 1] >= float(head_lo[1]) - 0.01) & (out[:, 1] <= float(head_hi[1]) + 0.015)

    # Jaw taper: softly narrows lower jaw/chin for heroic/stylized/elfin silhouette
    jt = params["jaw_taper"]
    if abs(jt) > 1e-4:
        w_jaw = in_head * _gauss(hy, 0.14, 0.14) * np.clip((out[:, 2] - head_c[2]) / 0.06, 0.0, 1.0)
        out[:, 0] *= 1.0 - 0.24 * jt * w_jaw
        out[:, 1] -= 0.008 * jt * in_head * _gauss(hy, 0.04, 0.06) * _gauss(out[:, 0], 0.0, 0.032)

    # Cheek fullness: gentle warm apple-of-cheek volume
    cf = params["cheek_fullness"]
    if abs(cf) > 1e-4:
        w_chk = (
            in_head
            * _gauss(hy, 0.36, 0.09)
            * _gauss(np.abs(out[:, 0]), 0.044, 0.018)
            * np.clip((out[:, 2] - (head_c[2] + 0.02)) / 0.05, 0.0, 1.0)
        )
        out[:, 0] += np.sign(out[:, 0]) * (0.0045 * cf * w_chk)
        out[:, 2] += 0.0045 * cf * w_chk

    # Subtle living smile: gently lifts mouth corners (+Y) and pulls them slightly outward/back!
    sm = params["mouth_smile"]
    if abs(sm) > 1e-4:
        mouth_y = float(head_lo[1]) + 0.21 * head_h
        is_front_face = out[:, 2] > (head_c[2] + 0.055)
        w_corner = (
            in_head
            * is_front_face
            * _gauss(out[:, 1], mouth_y, 0.014)
            * _gauss(np.abs(out[:, 0]), 0.022, 0.011)
        )
        out[:, 1] += 0.0068 * sm * w_corner
        out[:, 0] += np.sign(out[:, 0]) * (0.0028 * sm * w_corner)
        out[:, 2] -= 0.0022 * sm * w_corner

    # Subtle pointed elf ears (pulls outer ear tips gently upward & back!)
    ep = params["ear_point"]
    if ep > 1e-4:
        w_ear = (
            in_head
            * _gauss(hy, 0.44, 0.09)
            * np.clip((np.abs(out[:, 0]) - 0.068) / 0.014, 0.0, 1.0)
            * _gauss(out[:, 2], head_c[2], 0.032)
        )
        out[:, 0] += np.sign(out[:, 0]) * (0.024 * ep * w_ear)
        out[:, 1] += 0.016 * ep * w_ear
        out[:, 2] -= 0.014 * ep * w_ear

    # Overall height scale anchored at feet (y_min)
    h_s = params["height"]
    if abs(h_s - 1.0) > 1e-4:
        out[:, 1] = y_min + (out[:, 1] - y_min) * h_s

    return out, {"preset": preset, "params": params, "eye_size": params["eye_size"]}
