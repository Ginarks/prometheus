"""Procedural living skin, blush, lip tint, eyeshadow, and freckle vertex-color painter (`gintools/face_paint.py`).

Brings flat mannequin/plaster humanoids to life in <0.1s with zero ML or external files!
Paints directly onto `Body` vertex colors (`COLOR_0`, 100% portable to Blender Cycles,
Three.js, Godot, Unity, and glTF viewers) using anatomical coordinates measured directly
from the input Y-up, +Z-front mesh.
"""

from __future__ import annotations

import numpy as np

from gintools.hair_cards import head_bbox

SKIN_TONES: dict[str, dict[str, tuple[float, float, float]]] = {
    "fair": {
        "base": (0.82, 0.64, 0.54),
        "blush": (0.80, 0.34, 0.34),
        "lip": (0.64, 0.22, 0.24),
        "shadow": (0.50, 0.34, 0.28),
    },
    "peach": {
        "base": (0.76, 0.55, 0.42),
        "blush": (0.76, 0.30, 0.28),
        "lip": (0.58, 0.19, 0.21),
        "shadow": (0.44, 0.28, 0.21),
    },
    "olive": {
        "base": (0.64, 0.47, 0.34),
        "blush": (0.62, 0.26, 0.22),
        "lip": (0.46, 0.17, 0.18),
        "shadow": (0.35, 0.23, 0.16),
    },
    "bronze": {
        "base": (0.56, 0.39, 0.27),
        "blush": (0.56, 0.27, 0.22),
        "lip": (0.40, 0.20, 0.19),
        "shadow": (0.31, 0.20, 0.14),
    },
    "ebony": {
        "base": (0.30, 0.20, 0.15),
        "blush": (0.35, 0.16, 0.14),
        "lip": (0.24, 0.12, 0.12),
        "shadow": (0.15, 0.10, 0.08),
    },
}


def _gauss(x: np.ndarray, center: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - center) / max(1e-6, sigma)) ** 2)


def paint_living_skin(
    V: np.ndarray,
    *,
    ref_V: np.ndarray | None = None,
    tone: str = "peach",
    style: str = "female",
    blush: float | None = None,
    lip_tint: float | None = None,
    freckles: float | None = None,
    stubble: float = 0.0,
    seed: int = 7,
) -> np.ndarray:
    """Return per-vertex RGBA `uint8` painting living skin onto `V` (gender-aware: female/male/neutral)."""
    P = np.asarray(ref_V if ref_V is not None else V, dtype=np.float64)
    st = style.strip().lower()
    if blush is None:
        blush = 0.06 if st == "male" else (0.18 if st == "neutral" else 0.42)
    if lip_tint is None:
        lip_tint = 0.20 if st == "male" else (0.40 if st == "neutral" else 0.72)
    if freckles is None:
        freckles = 0.08 if st == "male" else 0.28
    pal = SKIN_TONES.get(tone.strip().lower(), SKIN_TONES["peach"])
    base = np.asarray(pal["base"], dtype=np.float64)
    blush_c = np.asarray(pal["blush"], dtype=np.float64)
    lip_c = np.asarray(pal["lip"], dtype=np.float64)
    shadow_c = np.asarray(pal["shadow"], dtype=np.float64)

    rgb = np.broadcast_to(base, (len(P), 3)).copy()
    head_lo, head_hi = head_bbox(P, frac=0.12)
    head_h = max(1e-6, float(head_hi[1] - head_lo[1]))
    head_cz = 0.5 * float(head_lo[2] + head_hi[2])
    hy = (P[:, 1] - float(head_lo[1])) / head_h
    is_head = (P[:, 1] >= float(head_lo[1]) - 0.06) & (P[:, 1] <= float(head_hi[1]) + 0.02)
    front_w = np.clip((P[:, 2] - (head_cz + 0.02)) / 0.065, 0.0, 1.0)

    # 1) Soft warm ambient shadow under chin / neck & collarbone warmth (gentler on female for softer glow!)
    chin_sh_str = 0.14 if st == "female" else 0.28
    neck_sh = _gauss(P[:, 1], float(head_lo[1]) - 0.015, 0.042) * np.clip(1.0 - (P[:, 2] - head_cz) / 0.10, 0.0, 1.0)
    rgb = rgb * (1.0 - chin_sh_str * neck_sh[:, None]) + shadow_c * (chin_sh_str * neck_sh[:, None])
    collar = _gauss(P[:, 1], float(head_lo[1]) - 0.125, 0.028) * np.clip((P[:, 2] - head_cz) / 0.05, 0.0, 1.0) * (np.abs(P[:, 0]) < 0.14)
    rgb = rgb * (1.0 - 0.16 * collar[:, None]) + blush_c * (0.16 * collar[:, None])

    # 2) Cheek blush (warm radiant on female, very subtle weathered undertone on male)
    w_cheek = is_head * front_w * _gauss(hy, 0.34, 0.082) * _gauss(np.abs(P[:, 0]), 0.042, 0.022)
    w_nose = is_head * front_w * _gauss(hy, 0.285, 0.028) * _gauss(P[:, 0], 0.0, 0.013) * np.clip((P[:, 2] - (head_cz + 0.080)) / 0.018, 0.0, 1.0)
    w_ear = is_head * _gauss(hy, 0.40, 0.08) * np.clip((np.abs(P[:, 0]) - 0.068) / 0.015, 0.0, 1.0)
    blush_mul = 1.32 if st == "female" else 1.10
    w_blush = np.clip(blush * blush_mul * (w_cheek + 0.16 * w_nose + 0.24 * w_ear), 0.0, 0.65)
    rgb = rgb * (1.0 - w_blush[:, None]) + blush_c * w_blush[:, None]

    # 3) Eye-socket depth (natural brow-ridge shadow on male, soft warm shade on female)
    eye_sh_str = 0.24 if st == "male" else 0.30
    w_eye_sh = is_head * front_w * _gauss(hy, 0.478, 0.036) * _gauss(np.abs(P[:, 0]), 0.030, 0.017)
    rgb = rgb * (1.0 - eye_sh_str * w_eye_sh[:, None]) + shadow_c * (eye_sh_str * w_eye_sh[:, None])

    # 4) Exact midline-calibrated lip tint (tight sigma prevents pink "mustache" bleed onto philtrum!)
    # Detect real mouth-slit height dynamically from midline geometry directly below nose base
    mid_lip_m = is_head & (np.abs(P[:, 0]) < 0.012) & (P[:, 2] > head_cz + 0.055) & (hy >= 0.08) & (hy <= 0.23)
    if mid_lip_m.sum() >= 10:
        ml_hy = hy[mid_lip_m]
        ml_z = P[mid_lip_m, 2]
        # Lip peak sits around 0.14..0.19; center smoothly right below peak so philtrum stays clean!
        lip_cand = (ml_hy >= 0.12) & (ml_hy <= 0.19)
        if lip_cand.any():
            hy_lip = float(ml_hy[lip_cand][int(np.argmax(ml_z[lip_cand]))]) - 0.016
            hy_lip = float(np.clip(hy_lip, 0.112, 0.168))
        else:
            hy_lip = 0.132
    else:
        hy_lip = 0.132
    w_lip = (
        is_head
        * front_w
        * _gauss(hy, hy_lip, 0.020)
        * _gauss(P[:, 0], 0.0, 0.018)
        * np.clip((P[:, 2] - (head_cz + 0.072)) / 0.014, 0.0, 1.0)
    )
    # Hard philtrum cutoff prevents ANY color bleeding upward toward the nose!
    w_lip *= np.clip((hy_lip + 0.032 - hy) / 0.016, 0.0, 1.0)
    lip_target = (0.55 * lip_c + 0.45 * shadow_c) if st == "male" else lip_c
    w_lip_eff = np.clip(w_lip * lip_tint * 1.28, 0.0, 0.80)
    rgb = rgb * (1.0 - w_lip_eff[:, None]) + lip_target * w_lip_eff[:, None]

    # Subtle glossy lower-lip highlight only for female/neutral (keeps male skin matte & grounded!)
    if st != "male":
        w_lip_hi = is_head * front_w * _gauss(hy, hy_lip - 0.012, 0.009) * _gauss(P[:, 0], 0.0, 0.009) * np.clip((P[:, 2] - (head_cz + 0.076)) / 0.014, 0.0, 1.0)
        rgb = np.clip(rgb + w_lip_hi[:, None] * np.array([0.035, 0.020, 0.020]), 0.0, 1.0)

    # 4b) Masculine jaw / cheek / chin / upper-lip stubble shading!
    if stubble > 0.01:
        rng_s = np.random.default_rng(seed + 101)
        st_noise = 0.72 + 0.56 * rng_s.random(len(P))
        beard_c = np.array([0.14, 0.12, 0.11], dtype=np.float64) * (0.65 + 0.35 * base.mean())
        w_jaw = (
            is_head
            * np.clip((P[:, 2] - (head_cz + 0.005)) / 0.045, 0.0, 1.0)
            * _gauss(hy, 0.11, 0.105)
            * np.clip(1.0 - (np.abs(P[:, 0]) / 0.072) ** 3, 0.0, 1.0)
        )
        # Keep mouth interior & nose bridge clean; concentrate on jaw, chin, mustache zone
        w_mouth_cut = _gauss(hy, 0.132, 0.020) * _gauss(P[:, 0], 0.0, 0.026)
        w_stache = is_head * front_w * _gauss(hy, 0.186, 0.018) * _gauss(P[:, 0], 0.0, 0.024)
        w_stub = np.clip(stubble * 0.58 * (np.clip(w_jaw - 0.85 * w_mouth_cut, 0.0, 1.0) + 0.75 * w_stache) * st_noise, 0.0, 0.58)
        rgb = rgb * (1.0 - w_stub[:, None]) + beard_c * w_stub[:, None]

    # 5) Subtle organic nose/cheek freckles
    if freckles > 0.01:
        rng = np.random.default_rng(seed)
        noise = rng.random(len(P))
        freck_zone = (
            is_head
            * front_w
            * _gauss(hy, 0.33, 0.058)
            * _gauss(P[:, 0], 0.0, 0.052)
            * np.clip((P[:, 2] - (head_cz + 0.068)) / 0.02, 0.0, 1.0)
        )
        dots = (noise < (freckles * 0.24)).astype(np.float64) * freck_zone
        rgb = rgb * (1.0 - 0.42 * dots[:, None]) + shadow_c * (0.42 * dots[:, None])

    rgba = np.empty((len(P), 4), dtype=np.uint8)
    rgba[:, :3] = np.clip((rgb ** 1.35) * 255.0, 0.0, 255.0).astype(np.uint8)
    rgba[:, 3] = 255
    return rgba
