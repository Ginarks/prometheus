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
    blush: float = 0.42,
    lip_tint: float = 0.72,
    freckles: float = 0.28,
    seed: int = 7,
) -> np.ndarray:
    """Return per-vertex RGBA `uint8` painting warm living skin onto `V` (anchored on `ref_V` if morphed)."""
    P = np.asarray(ref_V if ref_V is not None else V, dtype=np.float64)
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

    # 1) Soft warm ambient shadow under chin / neck & collarbone warmth
    neck_sh = _gauss(P[:, 1], float(head_lo[1]) - 0.015, 0.042) * np.clip(1.0 - (P[:, 2] - head_cz) / 0.10, 0.0, 1.0)
    rgb = rgb * (1.0 - 0.30 * neck_sh[:, None]) + shadow_c * (0.30 * neck_sh[:, None])
    collar = _gauss(P[:, 1], float(head_lo[1]) - 0.125, 0.028) * np.clip((P[:, 2] - head_cz) / 0.05, 0.0, 1.0) * (np.abs(P[:, 0]) < 0.14)
    rgb = rgb * (1.0 - 0.14 * collar[:, None]) + blush_c * (0.14 * collar[:, None])

    # 2) Rosy cheek blush + gentle nose-tip warmth (measured cleanly on P=ref_V!)
    w_cheek = is_head * front_w * _gauss(hy, 0.34, 0.082) * _gauss(np.abs(P[:, 0]), 0.042, 0.022)
    w_nose = is_head * front_w * _gauss(hy, 0.285, 0.028) * _gauss(P[:, 0], 0.0, 0.013) * np.clip((P[:, 2] - (head_cz + 0.080)) / 0.018, 0.0, 1.0)
    w_ear = is_head * _gauss(hy, 0.40, 0.08) * np.clip((np.abs(P[:, 0]) - 0.068) / 0.015, 0.0, 1.0)
    w_blush = np.clip(blush * 1.15 * (w_cheek + 0.18 * w_nose + 0.28 * w_ear), 0.0, 0.65)
    rgb = rgb * (1.0 - w_blush[:, None]) + blush_c * w_blush[:, None]

    # 3) Soft eyeshadow / socket depth around eyes
    w_eye_sh = is_head * front_w * _gauss(hy, 0.478, 0.036) * _gauss(np.abs(P[:, 0]), 0.030, 0.017)
    rgb = rgb * (1.0 - 0.42 * w_eye_sh[:, None]) + shadow_c * (0.42 * w_eye_sh[:, None])

    # 4) Rich rose-coral lips covering BOTH upper & lower lips evenly (mouth slit ~ hy=0.135 on raw head!)
    w_lip = (
        is_head
        * front_w
        * _gauss(hy, 0.126, 0.042)
        * _gauss(P[:, 0], 0.0, 0.022)
        * np.clip((P[:, 2] - (head_cz + 0.070)) / 0.015, 0.0, 1.0)
    )
    w_lip_eff = np.clip(w_lip * lip_tint * 1.48, 0.0, 0.88)
    rgb = rgb * (1.0 - w_lip_eff[:, None]) + lip_c * w_lip_eff[:, None]

    # Subtle glossy lower-lip highlight (gentle so lower lip stays richly rosy!)
    w_lip_hi = is_head * front_w * _gauss(hy, 0.105, 0.012) * _gauss(P[:, 0], 0.0, 0.010) * np.clip((P[:, 2] - (head_cz + 0.075)) / 0.014, 0.0, 1.0)
    rgb = np.clip(rgb + w_lip_hi[:, None] * np.array([0.03, 0.015, 0.015]), 0.0, 1.0)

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
