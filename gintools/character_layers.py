"""Modular Layered Character Parts (`gintools/character_layers.py`).

Respects the locked `3D_PLAN.md` modular architecture: every part (Base Body, Eyes,
Brows/Lashes, ScalpRoot, HairCards, GarmentTop) stays its OWN separate named mesh node
assembled cleanly into one glTF/GLB scene (never destructively merged!).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from gintools.character_morph import MORPH_PRESETS, apply_morphs
from gintools.clump_hair import COLOR_PALETTES, BodyColliders
from gintools.face_paint import SKIN_TONES, paint_living_skin
from gintools.hair_card_atlas import (
    bake_beard_card_atlas,
    bake_hair_card_atlas,
    build_hair_cards,
    patch_glb_hair_alpha_mask,
)
from gintools.fabric_presets import FABRIC_PRESETS
from gintools.hair_cards import head_bbox
from gintools.hair_from_shell import build_hair_cards_from_shell, extract_hair_shell
from gintools.hair_groom import GROOM_STYLES, build_hair_from_recipe, build_hair_groom
from gintools.mesh_wrap import load_mesh_arrays, wrap_face_and_proportions
from gintools.facial_hair import BEARD_STYLES, build_facial_hair
from gintools.ranger_kit import attach_ranger_kit
from gintools.wardrobe import WARDROBE_COLORS, build_wardrobe_layers

EYE_COLORS: dict[str, tuple[float, float, float]] = {
    "hazel": (0.34, 0.25, 0.13),
    "emerald": (0.14, 0.36, 0.22),
    "blue": (0.16, 0.32, 0.56),
    "amber": (0.48, 0.28, 0.10),
    "brown": (0.19, 0.11, 0.06),
}

GARMENT_COLORS: dict[str, tuple[int, int, int]] = {
    "forest": (42, 68, 54),
    "navy": (36, 48, 72),
    "crimson": (108, 34, 42),
    "charcoal": (48, 50, 56),
    "ivory": (214, 206, 192),
}


def bake_eye_texture(eye_color: str = "hazel", *, size: int = 512) -> Any:
    """Bake a crisp equirectangular eyeball texture (+Z pole = front iris/pupil/limbal ring)."""
    from PIL import Image

    iris_rgb = np.asarray(EYE_COLORS.get(eye_color.strip().lower(), EYE_COLORS["hazel"]), dtype=np.float64)
    # UV sphere texture: u = longitude [0..1], v = latitude [0 top pole .. 1 bottom pole]
    u = np.linspace(0.0, 1.0, size, endpoint=False)[None, :]
    v = np.linspace(0.0, 1.0, size)[:, None]
    # Angle from front (+Z axis centered at u=0.5, v=0.5)
    lon = (u - 0.5) * 2.0 * np.pi
    lat = (v - 0.5) * np.pi
    dx = np.sin(lon) * np.cos(lat)
    dy = np.sin(lat)
    dz = np.cos(lon) * np.cos(lat)
    ang = np.arccos(np.clip(dz, -1.0, 1.0))  # 0 at pupil center, pi at back of eye
    theta = np.arctan2(dy, dx)

    # Sclera off-white with subtle edge shadow
    sclera = np.array([0.92, 0.89, 0.86], dtype=np.float64) * (0.76 + 0.24 * np.clip(dz, 0.0, 1.0))[..., None]
    img = np.broadcast_to(sclera, (size, size, 3)).copy()

    iris_r = 0.54
    pupil_r = 0.21
    # Radial stroma fibres inside the iris
    rng = np.random.default_rng(19)
    fibres = np.zeros_like(theta)
    for freq in (19.0, 37.0, 61.0):
        fibres += np.sin(freq * theta + float(rng.uniform(0.0, 2.0 * np.pi))) * (1.0 / 3.0)
    radial_t = np.clip((ang - pupil_r) / max(1e-6, iris_r - pupil_r), 0.0, 1.0)
    # Warm golden inner ring -> main iris color -> dark limbal ring at outer edge
    inner_gold = np.clip(iris_rgb * 1.45 + np.array([0.14, 0.09, 0.02]), 0.0, 1.0)
    iris_col = inner_gold * (1.0 - radial_t)[..., None] + iris_rgb * radial_t[..., None]
    iris_col = iris_col * (0.78 + 0.26 * fibres[..., None])
    # Dark limbal ring framing the iris
    limbal = np.exp(-((ang - iris_r) / 0.045) ** 2)
    iris_col *= (1.0 - 0.65 * limbal[..., None])

    in_iris = np.clip((iris_r + 0.02 - ang) / 0.035, 0.0, 1.0)[..., None]
    img = img * (1.0 - in_iris) + iris_col * in_iris

    in_pupil = np.clip((pupil_r + 0.015 - ang) / 0.025, 0.0, 1.0)[..., None]
    img = img * (1.0 - in_pupil) + np.array([0.015, 0.012, 0.015]) * in_pupil

    return Image.fromarray((np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")


def _uv_sphere_facing_plus_z(center: np.ndarray, radius: float, segs: int = 32, rings: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a UV sphere whose `(u=0.5, v=0.5)` faces cleanly toward `+Z` (front face)."""
    verts = []
    uvs = []
    for r in range(rings + 1):
        v = r / rings
        lat = (v - 0.5) * np.pi
        cy, sy = np.cos(lat), np.sin(lat)
        for s in range(segs + 1):
            u = s / segs
            lon = (u - 0.5) * 2.0 * np.pi
            x = np.sin(lon) * cy
            y = sy
            z = np.cos(lon) * cy
            verts.append(center + np.array([x, y, z]) * radius)
            uvs.append((u, v))
    faces = []
    stride = segs + 1
    for r in range(rings):
        for s in range(segs):
            a = r * stride + s
            b = a + 1
            c = a + stride
            d = c + 1
            faces.append([a, b, c])
            faces.append([b, d, c])
    return (
        np.asarray(verts, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
        np.asarray(uvs, dtype=np.float64),
    )


def build_eyes_layer(
    V: np.ndarray,
    *,
    ref_V: np.ndarray | None = None,
    eye_color: str = "hazel",
    eye_scale: float = 1.0,
    exact_eyes: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any, dict[str, Any]]:
    """Use exact MPFB2 helper eye spheres when available, otherwise measure recessed socket bowls."""
    V = np.asarray(V, dtype=np.float64)
    if exact_eyes and len(exact_eyes) == 2:
        centers = [np.asarray(e["center"], dtype=np.float64) for e in exact_eyes]
        radius = float(np.mean([float(e["radius"]) for e in exact_eyes])) * float(max(0.95, min(1.04, eye_scale)))
        # Ensure clean anatomical eyeball radius (MPFB2 helper spheres are ~12.4–13.5mm)
        radius = max(0.0118, min(0.0142, radius))
        v_l, f_l, uv_l = _uv_sphere_facing_plus_z(centers[0], radius)
        v_r, f_r, uv_r = _uv_sphere_facing_plus_z(centers[1], radius)
        verts = np.concatenate([v_l, v_r], axis=0)
        faces = np.concatenate([f_l, f_r + len(v_l)], axis=0)
        uvs = np.concatenate([uv_l, uv_r], axis=0)
        tex = bake_eye_texture(eye_color=eye_color, size=512)
        return verts, faces, uvs, tex, {"centers": [np.round(c, 4).tolist() for c in centers], "radius": radius, "source": "mpfb2_exact"}

    P = np.asarray(ref_V if ref_V is not None else V, dtype=np.float64)
    head_lo, head_hi = head_bbox(P, frac=0.12)
    head_h = max(1e-6, float(head_hi[1] - head_lo[1]))
    head_d = max(1e-6, float(head_hi[2] - head_lo[2]))
    y0 = float(head_lo[1]) + 0.435 * head_h
    y1 = float(head_lo[1]) + 0.495 * head_h

    centers = []
    scs = []
    for side in (-1.0, 1.0):
        mask = (
            (P[:, 1] >= y0)
            & (P[:, 1] <= y1)
            & (P[:, 0] * side > 0.018)
            & (P[:, 0] * side < 0.040)
            & (P[:, 2] > head_lo[2] + 0.62 * head_d)
        )
        idxs = np.where(mask)[0]
        if len(idxs) >= 20:
            # Isolate the TRUE recessed socket bowl (within 8mm of cavity floor) — never outer cheek/temple!
            pz = P[idxs, 2]
            bowl_idx = idxs[pz <= pz.min() + 0.008]
            if len(bowl_idx) < 10:
                bowl_idx = idxs[pz <= np.percentile(pz, 15)]
            mv = V[bowl_idx]
            cx = side * float(np.median(np.abs(mv[:, 0])))
            cy = float(np.median(mv[:, 1]))
            # Eyelid rim is measured right over the bowl's X band on the unmorphed mesh
            rim_mask = (
                (P[:, 1] >= y0)
                & (P[:, 1] <= y1)
                & (np.abs(P[:, 0] - side * float(np.median(np.abs(P[bowl_idx, 0])))) < 0.006)
                & (P[:, 2] > head_lo[2] + 0.78 * head_d)
            )
            rim_idx = np.where(rim_mask)[0] if rim_mask.any() else idxs
            lid_z = float(np.percentile(V[rim_idx, 2], 95))
            p_span = max(1e-5, float(np.percentile(P[bowl_idx, 1], 95) - np.percentile(P[bowl_idx, 1], 5)))
            v_span = max(1e-5, float(np.percentile(V[bowl_idx, 1], 95) - np.percentile(V[bowl_idx, 1], 5)))
            sc = max(0.90, min(1.12, v_span / p_span))
            cz = lid_z - 0.0156 * sc
        else:
            sc = 1.0
            cx, cy, cz = side * 0.0295, float(head_lo[1]) + 0.464 * head_h, float(head_hi[2]) - 0.044
        centers.append(np.array([cx, cy, cz], dtype=np.float64))
        scs.append(sc)

    radius = 0.0124 * float(np.mean(scs)) * float(max(0.95, min(1.04, eye_scale)))
    v_l, f_l, uv_l = _uv_sphere_facing_plus_z(centers[0], radius)
    v_r, f_r, uv_r = _uv_sphere_facing_plus_z(centers[1], radius)
    verts = np.concatenate([v_l, v_r], axis=0)
    faces = np.concatenate([f_l, f_r + len(v_l)], axis=0)
    uvs = np.concatenate([uv_l, uv_r], axis=0)
    tex = bake_eye_texture(eye_color=eye_color, size=512)
    return verts, faces, uvs, tex, {"centers": [np.round(c, 4).tolist() for c in centers], "radius": radius}


def _snap_curve_to_front_face(V: np.ndarray, xs: np.ndarray, ys: np.ndarray, z_offset: float) -> np.ndarray:
    """Snap smooth `(x, y)` facial curve points onto the front `+Z` face surface cleanly."""
    out = []
    for x, y in zip(xs, ys):
        band = V[(np.abs(V[:, 0] - x) < 0.0045) & (np.abs(V[:, 1] - y) < 0.0045)]
        z = float(band[:, 2].max()) + z_offset if len(band) else 0.132
        out.append([float(x), float(y), z])
    return np.asarray(out, dtype=np.float64)


def _curved_strip(curve: np.ndarray, half_h: np.ndarray, *, z_nudge: float = 0.0005) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts, uvs, faces = [], [], []
    n = len(curve)
    for i in range(n):
        t = i / max(1, n - 1)
        p = curve[i]
        hh = float(half_h[i])
        verts.append([p[0], p[1] - hh, p[2] + z_nudge])
        verts.append([p[0], p[1] + hh, p[2] + z_nudge])
        uvs.extend([(t, 0.0), (t, 1.0)])
    for i in range(n - 1):
        b = i * 2
        faces.append([b, b + 2, b + 3])
        faces.append([b, b + 3, b + 1])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64), np.asarray(uvs, dtype=np.float64)


def build_brows_lashes_layer(
    V: np.ndarray,
    *,
    eye_centers: list[list[float]] | None = None,
    eye_radius: float = 0.0128,
    hair_color: str = "chestnut",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
    """Build smooth arched eyebrows and upper lash fringes anchored directly to the actual eye centers."""
    from PIL import Image

    V = np.asarray(V, dtype=np.float64)
    head_lo, head_hi = head_bbox(V, frac=0.12)
    head_h = float(head_hi[1] - head_lo[1])
    if eye_centers and len(eye_centers) == 2:
        sc = max(0.85, min(1.30, eye_radius / 0.0128))
        base_cy = 0.5 * (float(eye_centers[0][1]) + float(eye_centers[1][1]))
        cx_abs = 0.5 * (abs(float(eye_centers[0][0])) + abs(float(eye_centers[1][0])))
    else:
        sc = 1.0
        base_cy = float(head_lo[1]) + 0.466 * head_h
        cx_abs = 0.0296

    all_v, all_f, all_uv = [], [], []
    off = 0
    for side in (-1.0, 1.0):
        # Soft natural arched eyebrow positioned cleanly above actual eye center (smooth z_offset!)
        ts = np.linspace(0.0, 1.0, 14)
        bx = side * (cx_abs - 0.015 * sc + 0.036 * sc * ts)
        by = (base_cy + 0.0185 * sc) + 0.0050 * sc * np.sin(np.pi * np.clip(ts * 1.05, 0.0, 1.0)) - 0.0020 * sc * ts
        b_curve = _snap_curve_to_front_face(V, bx, by, z_offset=0.0032)
        b_hh = 0.0034 * sc * (0.45 + 0.78 * np.sin(np.pi * ts)) * (1.0 - 0.35 * ts)
        bv, bf, buv = _curved_strip(b_curve, b_hh)
        all_v.append(bv); all_f.append(bf + off); all_uv.append(buv); off += len(bv)

        # Crisp fine upper eyelash line hugging the ACTUAL upper eyelid rim
        lx = side * (cx_abs - 0.0115 * sc + 0.0255 * sc * ts)
        ly = (base_cy + 0.0042 * sc) + 0.0034 * sc * np.sin(np.pi * ts)
        l_curve = _snap_curve_to_front_face(V, lx, ly, z_offset=0.0028)
        l_hh = 0.0017 * sc * (0.5 + 0.8 * np.sin(np.pi * ts))
        lv, lf, luv = _curved_strip(l_curve, l_hh)
        all_v.append(lv); all_f.append(lf + off); all_uv.append(luv); off += len(lv)

    # Bake soft feathered RGBA brow/lash strip texture (darker than scalp hair for natural contrast)
    pal = COLOR_PALETTES.get(hair_color.strip().lower(), COLOR_PALETTES["chestnut"])
    col = np.clip(np.asarray(pal[0]) * 0.90 + np.asarray(pal[1]) * 0.25, 0.0, 1.0)
    h, w = 64, 256
    u = np.linspace(0.0, 1.0, w)[None, :]
    v = np.linspace(0.0, 1.0, h)[:, None]
    env_u = np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 0.55
    env_v = np.sin(np.pi * np.clip(v, 0.0, 1.0)) ** 0.85
    fib = 0.72 + 0.28 * np.sin(2.0 * np.pi * 42.0 * (u + 0.14 * v))
    a = np.clip(env_u * env_v * fib * 1.15, 0.0, 1.0)
    rgb = np.broadcast_to(col[None, None, :], (h, w, 3)).copy()
    tex = Image.fromarray((np.concatenate([rgb, a[..., None]], axis=-1) * 255.0).astype(np.uint8), mode="RGBA")
    return (
        np.concatenate(all_v, axis=0),
        np.concatenate(all_f, axis=0),
        np.concatenate(all_uv, axis=0),
        tex,
    )


def build_garment_top_layer(
    V: np.ndarray,
    F: np.ndarray,
    *,
    garment_color: str = "forest",
    garment_style: str = "dress",
    offset: float = 0.0065,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    """Build a clean, smooth, tailored parametric bodice or flared A-line dress wrapped to the torso.

    `garment_style`: `"bodice"` (fitted waist), `"tunic"` (hip-grazing), or `"dress"` (flared A-line skirt!).
    """
    from scipy.spatial import cKDTree

    V = np.asarray(V, dtype=np.float64)
    head_lo, _ = head_bbox(V, frac=0.12)
    h_tot = max(0.5, float(head_lo[1] - V[:, 1].min()))
    st = garment_style.strip().lower()
    y_waist = float(V[:, 1].min()) + 0.61 * h_tot
    if st == "dress":
        y_bot = float(V[:, 1].min()) + 0.36 * h_tot
        n_y = 26
    elif st == "tunic":
        y_bot = float(V[:, 1].min()) + 0.50 * h_tot
        n_y = 22
    else:
        y_bot = y_waist
        n_y = 18
    y_top_base = float(head_lo[1]) - 0.145 * (h_tot / 1.42)
    torso_m = (V[:, 1] >= max(y_bot - 0.04, y_waist - 0.06)) & (V[:, 1] <= y_top_base + 0.05) & (np.abs(V[:, 0]) < 0.19)
    t_pts = V[torso_m]
    if len(t_pts) < 8:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), GARMENT_COLORS["forest"]

    t_cx = float(np.median(t_pts[:, 0]))
    t_cz = float(np.median(t_pts[:, 2]))
    n_theta = 56
    th_edges = np.linspace(0.0, 2.0 * np.pi, n_theta + 1)[:-1]

    ys_ring = np.linspace(y_bot, y_top_base, n_y)
    R = np.full((n_y, n_theta), 0.10, dtype=np.float64)
    dx_t = t_pts[:, 0] - t_cx
    dz_t = t_pts[:, 2] - t_cz
    rr_t = np.hypot(dx_t, dz_t)
    th_t = np.mod(np.arctan2(dx_t, dz_t), 2.0 * np.pi)
    has = np.zeros((n_y, n_theta), dtype=bool)
    dth = 2.0 * np.pi / n_theta

    for yi, y in enumerate(ys_ring):
        y_sample = max(y, y_waist - 0.02) if st == "dress" else y
        ym = np.abs(t_pts[:, 1] - y_sample) < max(0.024, (y_top_base - y_waist) / 14.0)
        if not ym.any():
            continue
        for ti, th in enumerate(th_edges):
            diff = np.abs(np.arctan2(np.sin(th_t[ym] - th), np.cos(th_t[ym] - th)))
            sm = diff < dth * 0.95
            if sm.sum() >= 2:
                R[yi, ti] = float(np.percentile(rr_t[ym][sm], 88))
                has[yi, ti] = True

    for _ in range(5):
        Rp = np.pad(R, ((1, 1), (1, 1)), mode="wrap")
        Rp[0, :] = Rp[1, :]
        Rp[-1, :] = Rp[-2, :]
        sm = 0.28 * Rp[1:-1, 1:-1] + 0.18 * (Rp[1:-1, :-2] + Rp[1:-1, 2:]) + 0.18 * (Rp[:-2, 1:-1] + Rp[2:, 1:-1])
        R = np.where(has, 0.55 * R + 0.45 * sm, sm)

    verts = []
    for yi in range(n_y):
        v_t = yi / (n_y - 1)
        y_cur_nom = ys_ring[yi]
        # Graceful A-line skirt flare below waist (subtle pleated drape!)
        below_w = max(0.0, (y_waist - y_cur_nom) / max(0.08, y_waist - y_bot)) if st in ("dress", "tunic") else 0.0
        flare_base = (0.115 if st == "dress" else 0.045) * (below_w ** 1.15)
        for ti, th in enumerate(th_edges):
            front = max(0.0, float(np.cos(th))) ** 2
            back = max(0.0, float(-np.cos(th))) ** 2
            y_top_th = y_top_base - 0.030 * front + 0.008 * back
            y_bot_th = y_bot - 0.012 * front
            y_pos = y_bot_th * (1.0 - v_t) + y_top_th * v_t
            r_lip = offset * (0.65 if (yi == 0 or yi == n_y - 1) else 1.0)
            pleat = 0.007 * below_w * float(np.sin(8.0 * th)) if st == "dress" else 0.0
            rad = R[yi, ti] + r_lip + flare_base + pleat
            verts.append([t_cx + rad * np.sin(th), y_pos, t_cz + rad * np.cos(th)])

    faces = []
    for yi in range(n_y - 1):
        for ti in range(n_theta):
            ti1 = (ti + 1) % n_theta
            a = yi * n_theta + ti
            b = yi * n_theta + ti1
            c = (yi + 1) * n_theta + ti
            d = (yi + 1) * n_theta + ti1
            faces.append([a, b, c])
            faces.append([b, d, c])

    verts_arr = np.asarray(verts, dtype=np.float64)
    faces_arr = np.asarray(faces, dtype=np.int64)
    # Only clamp against real core-body points in the torso band (skirt flares freely!)
    tree = cKDTree(t_pts)
    dists, idxs = tree.query(verts_arr)
    for vi in range(len(verts_arr)):
        p = verts_arr[vi]
        if p[1] < y_waist - 0.02:
            continue
        r_cur = np.hypot(p[0] - t_cx, p[2] - t_cz)
        q = t_pts[idxs[vi]]
        r_q = np.hypot(q[0] - t_cx, q[2] - t_cz)
        if abs(p[1] - q[1]) < 0.020 and r_cur < r_q + 0.0055:
            scale = (r_q + 0.0055) / max(1e-5, r_cur)
            verts_arr[vi, 0] = t_cx + (p[0] - t_cx) * scale
            verts_arr[vi, 2] = t_cz + (p[2] - t_cz) * scale

    rgb = GARMENT_COLORS.get(garment_color.strip().lower(), GARMENT_COLORS["forest"])
    return verts_arr, faces_arr, rgb


def assemble_hero_glb(
    body_glb: str | Path,
    out_glb: str | Path,
    *,
    style: str = "parted",
    hair_color: str = "chestnut",
    eye_color: str = "hazel",
    garment_color: str = "forest",
    garment_style: str = "dress",
    pants_color: str = "charcoal",
    skin_tone: str = "peach",
    gender_style: str = "",
    stubble: float = 0.0,
    beard: str = "none",
    morph: str = "heroine",
    morph_overrides: dict[str, float] | None = None,
    ref_mesh: str | Path | None = None,
    wrap_head_blend: float = 0.34,
    wrap_body_blend: float = 1.0,
    torso_detail_blend: float = 0.0,
    hair_from_ref: bool = False,
    hair_recipe: list[dict[str, Any]] | None = None,
    hair_stiffness: float | None = None,
    root_opacity: float = 0.88,
    tip_alpha: float = 1.0,
    fabric: str = "linen",
    freckles: float | None = None,
    alpha_mode: str = "BLEND",
    n_cards: int = 1050,
    ranger_kit: bool = False,
    armor_kit: str = "",
    theme: str = "ranger",
    preserve_skin_texture: bool = True,
    seed: int = 11,
) -> dict[str, Any]:
    """Assemble living modular layers (`Body`, `Eyes`, `BrowsLashes`, `ScalpRoot`, `HairCards`, `GarmentTop`, optional `GarmentBottom`/`GarmentBelt`/`GarmentShoes`)."""
    import trimesh

    passthrough_assets: dict[str, Any] = {}
    sc = trimesh.load(str(body_glb))
    if isinstance(sc, trimesh.Scene):
        gname = "base" if "base" in sc.geometry else next(iter(sc.geometry.keys()))
        body = sc.geometry[gname]
        for k, geom in sc.geometry.items():
            if k != gname:
                passthrough_assets[k] = geom
    else:
        body = sc

    # Read MPFB2 metadata (`eyes` + `gender_style`) cleanly once
    exact_eyes = None
    meta_gender = ""
    meta_path = Path(body_glb).with_suffix(".meta.json")
    if meta_path.is_file():
        import json as _json
        try:
            meta_doc = _json.loads(meta_path.read_text(encoding="utf-8"))
            meta_gender = str(meta_doc.get("gender_style") or "").strip().lower()
            raw_eyes = meta_doc.get("eyes")
            if isinstance(raw_eyes, list) and len(raw_eyes) == 2 and morph == "realistic":
                exact_eyes = raw_eyes
        except Exception:
            exact_eyes = None
    eff_gender = (gender_style or meta_gender or "female").strip().lower()

    V_raw = np.asarray(body.vertices, dtype=np.float64)
    F = np.asarray(body.faces, dtype=np.int64)
    wrap_info: dict[str, Any] | None = None
    if ref_mesh:
        ref_V, ref_F = load_mesh_arrays(ref_mesh)
        V_wrapped, wrap_info = wrap_face_and_proportions(
            V_raw,
            F,
            ref_V,
            ref_F,
            head_blend=wrap_head_blend,
            body_blend=wrap_body_blend,
            torso_detail_blend=torso_detail_blend,
        )
        V, morph_info = apply_morphs(V_wrapped, preset=morph, overrides=morph_overrides)
    else:
        V, morph_info = apply_morphs(V_raw, preset=morph, overrides=morph_overrides)
    out = trimesh.Scene()

    # 1) Base body layer — preserve REAL UV PBR skin textures (`skins01`) when present!
    body_mat = getattr(getattr(body, "visual", None), "material", None)
    body_has_pbr_tex = bool(
        preserve_skin_texture
        and body_mat is not None
        and getattr(body_mat, "baseColorTexture", None) is not None
        and getattr(body.visual, "uv", None) is not None
        and len(body.visual.uv) == len(V)
    )
    bg = trimesh.Trimesh(vertices=V, faces=F, process=False)
    if body_has_pbr_tex:
        body_normals = np.asarray(body.vertex_normals, dtype=np.float64).copy()
        if len(body_normals) == len(V):
            bg = trimesh.Trimesh(vertices=V, faces=F, vertex_normals=body_normals, process=False)
        bg.visual = trimesh.visual.TextureVisuals(uv=np.asarray(body.visual.uv, dtype=np.float64), material=body_mat)
        skin_source = f"pbr:{getattr(body_mat, 'name', 'skin')}"
    else:
        skin_rgba = paint_living_skin(
            V, ref_V=V_raw, tone=skin_tone, style=eff_gender, freckles=freckles, stubble=stubble, seed=seed
        )
        bg.visual = trimesh.visual.ColorVisuals(bg, vertex_colors=skin_rgba)
        skin_source = f"vertex:{skin_tone}"
    out.add_geometry(bg, node_name="Body", geom_name="Body")

    # 2) Glossy anatomically fitted Eyes layer (MPFB2 exact helpers when present, zero rolled-back eyes!)
    ev, ef, euv, etex, eye_stats = build_eyes_layer(
        V,
        ref_V=V_raw,
        eye_color=eye_color,
        eye_scale=float(morph_info.get("eye_size", 1.0)),
        exact_eyes=exact_eyes,
    )
    emat = trimesh.visual.material.PBRMaterial(
        name=f"Eyes_{eye_color}",
        baseColorTexture=etex,
        metallicFactor=0.0,
        roughnessFactor=0.06,
    )
    em = trimesh.Trimesh(vertices=ev, faces=ef, process=False)
    em.visual = trimesh.visual.TextureVisuals(uv=euv, material=emat)
    out.add_geometry(em, node_name="Eyes", geom_name="Eyes")

    # 3) Soft feathered Brows & Upper Lashes layer — skipped when real CC0 brows/lashes are fitted!
    has_cc0_brows = any("brow" in k.lower() or "eyebrow" in k.lower() for k in passthrough_assets)
    has_cc0_lashes = any("lash" in k.lower() or "eyelash" in k.lower() for k in passthrough_assets)
    if not (has_cc0_brows and has_cc0_lashes):
        bv, bf, buv, btex = build_brows_lashes_layer(
            V,
            eye_centers=eye_stats.get("centers"),
            eye_radius=float(eye_stats.get("radius", 0.0128)),
            hair_color=hair_color,
        )
        bmat = trimesh.visual.material.PBRMaterial(
            name="BrowsLashes",
            baseColorTexture=btex,
            metallicFactor=0.0,
            roughnessFactor=0.58,
        )
        bm = trimesh.Trimesh(vertices=bv, faces=bf, process=False)
        bm.visual = trimesh.visual.TextureVisuals(uv=buv, material=bmat)
        out.add_geometry(bm, node_name="BrowsLashes", geom_name="BrowsLashes")

    # 4) AAA Baked Alpha Hair Cards + ScalpRoot underlay — skipped when using fitted CC0 `hair01` assets!
    has_cc0_hair = any(
        any(h in k.lower() for h in ("hair", "braid", "bob", "long01", "bun", "bangs", "messy", "curly"))
        and "brow" not in k.lower()
        and "lash" not in k.lower()
        for k in passthrough_assets
    )
    use_proc_hair = not (has_cc0_hair and style == "asset")
    shell_info: dict[str, Any] | None = None
    hair_stats: dict[str, Any] | None = None
    tie_v = np.zeros((0, 3), dtype=np.float64)
    tie_f = np.zeros((0, 3), dtype=np.int64)
    if use_proc_hair:
        if hair_recipe:
            hv, hf, huv, hnrm, (cap_v, cap_f), (tie_v, tie_f), hair_stats = build_hair_from_recipe(
                V, F, hair_recipe, color=hair_color, seed=seed
            )
        elif hair_from_ref and ref_mesh:
            sh_pts, sh_nrms, _, shell_info = extract_hair_shell(V, F, ref_mesh)
            hv, hf, huv, hnrm, (cap_v, cap_f), hair_stats = build_hair_cards_from_shell(
                V, F, sh_pts, sh_nrms, color=hair_color, n_cards=max(n_cards, 1200), seed=seed
            )
        elif style in GROOM_STYLES:
            hv, hf, huv, hnrm, (cap_v, cap_f), (tie_v, tie_f), hair_stats = build_hair_groom(
                V, F, style=style, color=hair_color, n_cards=n_cards, stiffness=hair_stiffness, seed=seed
            )
        else:
            hv, hf, huv, hnrm, (cap_v, cap_f), hair_stats = build_hair_cards(
                V, F, style=style, color=hair_color, n_cards=n_cards, seed=seed
            )
        if len(cap_v) > 0:
            pal = COLOR_PALETTES.get(hair_color.strip().lower(), COLOR_PALETTES["chestnut"])
            root_rgb = [int(np.clip(c * 0.85, 0.0, 1.0) * 255) for c in pal[0]]
            cm = trimesh.Trimesh(vertices=cap_v, faces=cap_f, process=False)
            cm.visual = trimesh.visual.ColorVisuals(
                cm,
                vertex_colors=np.full((len(cap_v), 4), root_rgb + [255], dtype=np.uint8),
            )
            out.add_geometry(cm, node_name="ScalpRoot", geom_name="ScalpRoot")

        albedo_img, normal_img, mr_img = bake_hair_card_atlas(
            color=hair_color, size=1024, root_opacity=root_opacity, tip_alpha=tip_alpha
        )
        hmat = trimesh.visual.material.PBRMaterial(
            name=f"HairCards_{hair_color}",
            baseColorTexture=albedo_img,
            normalTexture=normal_img,
            metallicRoughnessTexture=mr_img,
            metallicFactor=0.0,
            roughnessFactor=0.85,
        )
        hm = trimesh.Trimesh(vertices=hv, faces=hf, vertex_normals=hnrm, process=False)
        hm.visual = trimesh.visual.TextureVisuals(uv=huv, material=hmat)
        out.add_geometry(hm, node_name="HairCards", geom_name="HairCards")

        if len(tie_f) > 0:
            tm = trimesh.Trimesh(vertices=tie_v, faces=tie_f, process=False)
            tie_rgb = list(GARMENT_COLORS.get(garment_color.strip().lower(), (48, 50, 56))) + [255]
            tm.visual = trimesh.visual.ColorVisuals(tm, vertex_colors=np.full((len(tie_v), 4), tie_rgb, dtype=np.uint8))
            out.add_geometry(tm, node_name="HairAccessory", geom_name="HairAccessory")
    else:
        hair_stats = {"style": "cc0_asset", "assets": [k for k in sorted(passthrough_assets) if any(h in k.lower() for h in ("hair", "braid", "bob", "long01", "bun", "bangs"))]}

    # 4b) Modular 3D Facial Hair layer with its OWN coarse, matte, curled beard atlas!
    beard_stats: dict[str, Any] | None = None
    if beard and beard.strip().lower() not in ("", "none", "clean", "shaved"):
        fhv, fhf, fhuv, fhn, beard_stats = build_facial_hair(V, F, style=beard, seed=seed + 7)
        if len(fhf) > 0:
            b_alb, b_nrm, b_mr = bake_beard_card_atlas(color=hair_color, size=512, seed=seed + 97)
            fh_mat = trimesh.visual.material.PBRMaterial(
                name=f"FacialHair_{hair_color}",
                baseColorTexture=b_alb,
                normalTexture=b_nrm,
                metallicRoughnessTexture=b_mr,
                metallicFactor=0.0,
                roughnessFactor=0.90,
            )
            fhm = trimesh.Trimesh(vertices=fhv, faces=fhf, vertex_normals=fhn, process=False)
            fhm.visual = trimesh.visual.TextureVisuals(uv=fhuv, material=fh_mat)
            out.add_geometry(fhm, node_name="FacialHair", geom_name="FacialHair")

    # 5) Keep fitted CC0 `.mhclo` Asset_* garments untouched when present; otherwise build procedural wardrobe!
    wardrobe_info: dict[str, Any] | None = None
    gf = np.zeros((0, 3), dtype=np.int64)
    has_cc0_clothes = any(
        not any(h in k.lower() for h in ("hair", "eyebrow", "brow"))
        for k in passthrough_assets
    )
    for k, geom in passthrough_assets.items():
        out.add_geometry(geom, node_name=k, geom_name=k)
    if has_cc0_clothes and garment_style == "cc0":
        wardrobe_info = {"style": "cc0_assets", "assets": sorted(passthrough_assets.keys()), "faces": int(sum(len(g.faces) for g in passthrough_assets.values()))}
    elif garment_style in ("dress_draped", "tunic_belted", "bodice_straps", "skirt_pleated", "shirt_pants", "tunic_pants", "jacket_pants"):
        (gv, gf, guv, gtex), belt_t, wardrobe_info = build_wardrobe_layers(
            V, F, garment_style=garment_style, garment_color=garment_color, pants_color=pants_color, fabric=fabric
        )
        bottom_t = wardrobe_info.pop("bottom_layer", None) if wardrobe_info else None
        shoes_t = wardrobe_info.pop("shoes_layer", None) if wardrobe_info else None
        pbr_maps = wardrobe_info.pop("pbr_maps", None) if wardrobe_info else None
        if len(gv) > 0:
            gm = trimesh.Trimesh(vertices=gv, faces=gf, process=False)
            gn = np.asarray(gm.vertex_normals, dtype=np.float64).copy()
            gm = trimesh.Trimesh(vertices=gv, faces=gf, vertex_normals=gn, process=False)
            mat_kw: dict[str, Any] = {
                "name": f"Garment_{garment_style}_{fabric}_{garment_color}",
                "baseColorTexture": gtex,
                "metallicFactor": 0.0,
                "roughnessFactor": 0.78,
            }
            if pbr_maps is not None:
                mat_kw["normalTexture"] = pbr_maps[0]
                mat_kw["metallicRoughnessTexture"] = pbr_maps[1]
            gmat = trimesh.visual.material.PBRMaterial(**mat_kw)
            gm.visual = trimesh.visual.TextureVisuals(uv=guv, material=gmat)
            out.add_geometry(gm, node_name="GarmentTop", geom_name="GarmentTop")
        if bottom_t is not None and len(bottom_t[0]) > 0:
            pv2, pf2, puv2, ptex2 = bottom_t
            pm2 = trimesh.Trimesh(vertices=pv2, faces=pf2, process=False)
            pn2 = np.asarray(pm2.vertex_normals, dtype=np.float64).copy()
            pm2 = trimesh.Trimesh(vertices=pv2, faces=pf2, vertex_normals=pn2, process=False)
            pmat = trimesh.visual.material.PBRMaterial(
                name=f"GarmentBottom_{pants_color}",
                baseColorTexture=ptex2,
                metallicFactor=0.0,
                roughnessFactor=0.82,
            )
            pm2.visual = trimesh.visual.TextureVisuals(uv=puv2, material=pmat)
            out.add_geometry(pm2, node_name="GarmentBottom", geom_name="GarmentBottom")
        if shoes_t is not None and len(shoes_t[0]) > 0:
            sv2, sf2, _ = shoes_t
            sm2 = trimesh.Trimesh(vertices=sv2, faces=sf2, process=False)
            sn2 = np.asarray(sm2.vertex_normals, dtype=np.float64).copy()
            sm2 = trimesh.Trimesh(vertices=sv2, faces=sf2, vertex_normals=sn2, process=False)
            sh_mat = trimesh.visual.material.PBRMaterial(
                name="GarmentShoes_Leather",
                baseColorFactor=[42, 32, 26, 255],
                metallicFactor=0.05,
                roughnessFactor=0.45,
            )
            sm2.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(sv2), 2)), material=sh_mat)
            out.add_geometry(sm2, node_name="GarmentShoes", geom_name="GarmentShoes")
        if belt_t is not None:
            bv2, bf2, buv2 = belt_t
            bm2 = trimesh.Trimesh(vertices=bv2, faces=bf2, process=False)
            bn2 = np.asarray(bm2.vertex_normals, dtype=np.float64).copy()
            bm2 = trimesh.Trimesh(vertices=bv2, faces=bf2, vertex_normals=bn2, process=False)
            b_rgb = [44, 32, 24, 255] if garment_color != "charcoal" else [148, 120, 70, 255]
            b_mat = trimesh.visual.material.PBRMaterial(
                name="GarmentBelt_Leather",
                baseColorFactor=b_rgb,
                metallicFactor=0.10,
                roughnessFactor=0.42,
            )
            bm2.visual = trimesh.visual.TextureVisuals(uv=buv2, material=b_mat)
            out.add_geometry(bm2, node_name="GarmentBelt", geom_name="GarmentBelt")
    else:
        gv, gf, g_rgb = build_garment_top_layer(V, F, garment_color=garment_color, garment_style=garment_style)
        if len(gv) > 0:
            gm = trimesh.Trimesh(vertices=gv, faces=gf, process=False)
            gn = np.asarray(gm.vertex_normals, dtype=np.float64).copy()
            gm = trimesh.Trimesh(vertices=gv, faces=gf, vertex_normals=gn, process=False)
            gm.visual = trimesh.visual.ColorVisuals(
                gm,
                vertex_colors=np.full((len(gv), 4), list(g_rgb) + [255], dtype=np.uint8),
            )
            out.add_geometry(gm, node_name="GarmentTop", geom_name="GarmentTop")

    # 6) Optional modular high-contrast PBR Ranger outerwear & armor kit!
    # Pass combined Body + pants vertices so knee guards & corset hug outer trousers cleanly!
    ranger_info: dict[str, Any] | None = None
    if ranger_kit:
        pants_pts = [
            np.asarray(g.vertices, dtype=np.float64)
            for k, g in passthrough_assets.items()
            if any(w in k.lower() for w in ("pant", "trouser", "jean", "short", "skirt"))
        ]
        outer_V = np.concatenate([V] + pants_pts, axis=0) if pants_pts else V
        ranger_info = attach_ranger_kit(out, V, outer_V=outer_V)

    out_path = Path(out_glb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.export(str(out_path))
    patch_glb_hair_alpha_mask(out_path, cutoff=0.14, alpha_mode=alpha_mode)

    # Optional native Blender-powered armor & cloak fitter (`armor_kit="ranger"`)!
    blender_armor_info: dict[str, Any] | None = None
    if armor_kit and armor_kit.strip().lower() == "ranger":
        import shutil as _shutil
        import subprocess as _sp
        blender_bin = _shutil.which("blender")
        script_p = Path(__file__).resolve().parent / "blender_ranger_armor.py"
        if blender_bin and script_p.is_file():
            fitted_tmp = out_path.with_suffix(".fitted.glb")
            proc = _sp.run(
                [blender_bin, "--background", "--python", str(script_p), "--", "--in", str(out_path), "--out", str(fitted_tmp), "--theme", theme or "ranger"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode == 0 and fitted_tmp.is_file():
                fitted_tmp.replace(out_path)
                patch_glb_hair_alpha_mask(out_path, cutoff=0.14, alpha_mode=alpha_mode)
                line = next((ln for ln in reversed(proc.stdout.splitlines()) if "RANGER_ARMOR_OK" in ln), "RANGER_ARMOR_OK")
                blender_armor_info = {"ok": True, "kit": "ranger", "summary": line[-260:]}
            else:
                blender_armor_info = {"ok": False, "kit": "ranger", "error": (proc.stderr or proc.stdout)[-300:]}
        else:
            blender_armor_info = {"ok": False, "kit": "ranger", "error": "blender binary or script missing"}

    return {
        "out_glb": str(out_path),
        "morph": morph,
        "skin_tone": skin_tone,
        "skin_source": skin_source,
        "alpha_mode": alpha_mode,
        "layers": list(out.geometry.keys()),
        "total_verts": int(sum(len(g.vertices) for g in out.geometry.values())),
        "hair": hair_stats,
        "hair_shell": shell_info,
        "eyes": eye_stats,
        "wrap": wrap_info,
        "root_opacity": float(root_opacity),
        "beard": beard_stats,
        "wardrobe": wardrobe_info,
        "ranger_kit": ranger_info,
        "armor_kit": blender_armor_info,
        "garment_faces": int(len(gf)),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Assemble living modular humanoid hero GLB with morphs, wrap, shell hair, skin paint, eyes, brows, hair cards & garment.")
    p.add_argument("--body", default="/home/ginarks/projects/humanoid/3d/benchmark/HEROINE_BENCHMARK_v2_nuderef.glb")
    p.add_argument("--out", default="/tmp/hero_assembled.glb")
    p.add_argument("--style", choices=("asset", "parted", "bangs", "bob") + GROOM_STYLES, default="parted_lush")
    p.add_argument("--morph", choices=tuple(MORPH_PRESETS.keys()), default="heroine")
    p.add_argument("--ref-mesh", default="", help="Optional Hunyuan3D/reference GLB to wrap onto base face/proportions.")
    p.add_argument("--hair-from-ref", action="store_true", help="Extract hairstyle volume shell from --ref-mesh and fill with HairCards.")
    p.add_argument("--hair-recipe", default="", help="Optional JSON array of HairGroup specs (lets agents invent custom hairstyles!).")
    p.add_argument("--root-opacity", type=float, default=0.88, help="Hair root opacity 0.0 (feathered) .. 1.0 (lush opaque).")
    p.add_argument("--tip-alpha", type=float, default=1.0, help="Hair tip translucency 0.15..1.0.")
    p.add_argument("--hair-stiffness", type=float, default=-1.0, help="Hair stiffness 0.0 (fluid drape) .. 1.0 (firm volume); -1 = per-style default.")
    p.add_argument("--fabric", choices=tuple(FABRIC_PRESETS.keys()), default="linen", help="Procedural garment PBR fabric preset (fluid-fabric inspired).")
    p.add_argument("--wrap-head-blend", type=float, default=0.34)
    p.add_argument("--wrap-body-blend", type=float, default=1.0)
    p.add_argument("--torso-detail-blend", type=float, default=0.0)
    p.add_argument("--skin", choices=tuple(SKIN_TONES.keys()), default="peach")
    p.add_argument("--gender-style", choices=("", "female", "male", "neutral"), default="", help="Override skin/lip paint style (auto-read from .meta.json).")
    p.add_argument("--stubble", type=float, default=0.0, help="Facial stubble intensity 0.0..1.0 for masculine presets.")
    p.add_argument("--beard", choices=BEARD_STYLES, default="none", help="3D facial hair style (mustache/goatee/short_beard/full_beard/elder_beard).")
    p.add_argument("--pants-color", choices=tuple(WARDROBE_COLORS.keys()), default="charcoal")
    p.add_argument("--freckles", type=float, default=None)
    p.add_argument("--hair-color", choices=tuple(COLOR_PALETTES.keys()), default="chestnut")
    p.add_argument("--eye-color", choices=tuple(EYE_COLORS.keys()), default="hazel")
    p.add_argument("--garment-color", choices=tuple(WARDROBE_COLORS.keys()), default="forest")
    p.add_argument("--garment-style", choices=("cc0", "bodice", "tunic", "dress", "dress_draped", "tunic_belted", "bodice_straps", "skirt_pleated", "shirt_pants", "tunic_pants", "jacket_pants"), default="dress_draped")
    p.add_argument("--alpha-mode", choices=("BLEND", "MASK"), default="BLEND")
    p.add_argument("--ranger-kit", action="store_true", help="Attach numpy modular PBR ranger kit.")
    p.add_argument("--armor-kit", choices=("", "ranger"), default="", help="Run Blender-native shrinkwrap/solidify/bevel armor & hood-collision kit.")
    p.add_argument("--theme", default="ranger", help="60-30-10 PBR color theme (ranger|shadow_rogue|paladin|autumn_warden).")
    p.add_argument("--no-preserve-skin-tex", action="store_true", help="Override real UV PBR skin texture with flat vertex color paint.")
    p.add_argument("--cards", type=int, default=1050)
    args = p.parse_args(argv)
    import json as _json
    recipe_obj = _json.loads(args.hair_recipe) if args.hair_recipe.strip() else None
    stats = assemble_hero_glb(
        args.body,
        args.out,
        style=args.style,
        hair_color=args.hair_color,
        eye_color=args.eye_color,
        garment_color=args.garment_color,
        garment_style=args.garment_style,
        pants_color=args.pants_color,
        skin_tone=args.skin,
        gender_style=args.gender_style,
        stubble=args.stubble,
        beard=args.beard,
        morph=args.morph,
        ref_mesh=args.ref_mesh or None,
        wrap_head_blend=args.wrap_head_blend,
        wrap_body_blend=args.wrap_body_blend,
        torso_detail_blend=args.torso_detail_blend,
        hair_from_ref=bool(args.hair_from_ref),
        hair_recipe=recipe_obj,
        hair_stiffness=(None if args.hair_stiffness < 0.0 else args.hair_stiffness),
        root_opacity=args.root_opacity,
        tip_alpha=args.tip_alpha,
        fabric=args.fabric,
        freckles=args.freckles,
        alpha_mode=args.alpha_mode,
        n_cards=args.cards,
        ranger_kit=bool(args.ranger_kit),
        armor_kit=args.armor_kit,
        theme=args.theme,
        preserve_skin_texture=(not args.no_preserve_skin_tex),
    )
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
