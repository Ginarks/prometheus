"""Tailored Draped Modular Wardrobe Engine (`gintools/wardrobe.py`).

Replaces rigid cylinders with expressive, sculpted, multi-layer garments featuring:
  - Soft gravity **fabric pleat/fold waves** (multi-harmonic organic drape, NOT stiff cones!)
  - **Sweetheart scoop bodice** + **delicate shoulder straps** (anchored cleanly to real shoulders!)
  - **Woven subtle fabric PBR texture** (`albedo` + micro-weave shading!)
  - **Separate waist sash / belt ring** accent (`GarmentBelt`)
  - Styles: `"dress_draped"`, `"tunic_belted"`, `"bodice_straps"`, `"skirt_pleated"`, `"pants_fitted"`
"""

from __future__ import annotations

from typing import Any

import numpy as np

from gintools.hair_cards import head_bbox

WARDROBE_COLORS: dict[str, tuple[int, int, int]] = {
    "forest": (42, 74, 58),
    "navy": (34, 48, 78),
    "crimson": (118, 36, 46),
    "charcoal": (48, 52, 60),
    "ivory": (222, 214, 198),
    "emerald": (28, 92, 68),
    "plum": (84, 42, 74),
    "terracotta": (148, 74, 52),
}


def bake_fabric_texture(base_rgb: tuple[int, int, int], *, size: int = 256, seed: int = 31) -> Any:
    """Bake a crisp subtle woven linen/wool PBR baseColorTexture with vertical drape shading."""
    from PIL import Image

    col = np.asarray(base_rgb, dtype=np.float64) / 255.0
    u = np.linspace(0.0, 1.0, size, endpoint=False)[None, :]
    v = np.linspace(0.0, 1.0, size)[:, None]
    # Crisp fine cross-weave micro-pattern + gentle vertical pleat-depth AO gradient
    warp = 0.5 + 0.5 * np.sin(2.0 * np.pi * 64.0 * u)
    weft = 0.5 + 0.5 * np.sin(2.0 * np.pi * 64.0 * v)
    weave = 0.94 + 0.06 * ((warp * 0.5 + weft * 0.5))
    pleat_ao = 0.88 + 0.14 * (0.5 + 0.5 * np.cos(2.0 * np.pi * 10.0 * u)) * (0.3 + 0.7 * v)
    # Soft hem darkening for grounded tailored finish
    hem_ao = 0.90 + 0.10 * np.sin(np.pi * np.clip(v, 0.05, 0.95)) ** 0.35
    rng = np.random.default_rng(seed)
    grain = 0.97 + 0.06 * rng.random((size, size))
    rgb = np.clip(col[None, None, :] * (weave * pleat_ao * hem_ao * grain)[..., None], 0.0, 1.0)
    return Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")


def _sample_torso_radii(
    t_pts: np.ndarray,
    t_cx: float,
    t_cz: float,
    ys_ring: np.ndarray,
    y_waist: float,
    y_top_base: float,
    *,
    n_theta: int = 64,
    clamp_below_waist: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    th_edges = np.linspace(0.0, 2.0 * np.pi, n_theta + 1)[:-1]
    n_y = len(ys_ring)
    R = np.full((n_y, n_theta), 0.10, dtype=np.float64)
    dx = t_pts[:, 0] - t_cx
    dz = t_pts[:, 2] - t_cz
    rr = np.hypot(dx, dz)
    th_t = np.mod(np.arctan2(dx, dz), 2.0 * np.pi)
    has = np.zeros((n_y, n_theta), dtype=bool)
    dth = 2.0 * np.pi / n_theta

    for yi, y in enumerate(ys_ring):
        ys = max(y, y_waist - 0.025) if clamp_below_waist else y
        ym = np.abs(t_pts[:, 1] - ys) < max(0.024, (y_top_base - y_waist) / 14.0)
        if not ym.any():
            continue
        for ti, th in enumerate(th_edges):
            diff = np.abs(np.arctan2(np.sin(th_t[ym] - th), np.cos(th_t[ym] - th)))
            sm = diff < dth * 0.95
            if sm.sum() >= 2:
                R[yi, ti] = float(np.percentile(rr[ym][sm], 90))
                has[yi, ti] = True

    for _ in range(6):
        Rp = np.pad(R, ((1, 1), (1, 1)), mode="wrap")
        Rp[0, :] = Rp[1, :]
        Rp[-1, :] = Rp[-2, :]
        sm = 0.28 * Rp[1:-1, 1:-1] + 0.18 * (Rp[1:-1, :-2] + Rp[1:-1, 2:]) + 0.18 * (Rp[:-2, 1:-1] + Rp[2:, 1:-1])
        R = np.where(has, 0.52 * R + 0.48 * sm, sm)
    return R, th_edges


def _quad_grid_faces(n_y: int, n_theta: int) -> np.ndarray:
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
    return np.asarray(faces, dtype=np.int64)


def _add_shoulder_straps(
    V: np.ndarray,
    gv: np.ndarray,
    n_y: int,
    n_theta: int,
    t_cx: float,
    t_cz: float,
    y_top_base: float,
    chest_hw: float,
    *,
    offset: float = 0.0055,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build two graceful curved fitted shoulder straps anchored directly into the bodice top rim."""
    all_v, all_f, all_uv = [], [], []
    off = 0
    head_lo, _ = head_bbox(V, frac=0.12)
    y_shoulder_max = float(head_lo[1]) - 0.048  # strictly BELOW chin/head -> NEVER hits skull!
    top_ring = gv[(n_y - 1) * n_theta : n_y * n_theta]
    front_ring = top_ring[top_ring[:, 2] >= t_cz]
    back_ring = top_ring[top_ring[:, 2] < t_cz]
    strap_offset_x = float(np.clip(0.58 * chest_hw, 0.068, 0.102))

    for side in (-1.0, 1.0):
        x_s = t_cx + side * strap_offset_x
        # Exact bodice front & back rim anchors so strap NEVER floats above the neckline!
        p_front = front_ring[int(np.argmin(np.abs(front_ring[:, 0] - x_s)))].copy()
        p_back = back_ring[int(np.argmin(np.abs(back_ring[:, 0] - x_s)))].copy()
        # Slightly tuck ends inside & below the rim for a seamless stitched join
        p_front[1] -= 0.014
        p_front[2] -= 0.004
        p_back[1] -= 0.014
        p_back[2] += 0.004

        n_s = 18
        pts = []
        for i in range(n_s):
            t = i / (n_s - 1)
            if i == 0:
                pts.append(p_front)
                continue
            if i == n_s - 1:
                pts.append(p_back)
                continue
            # Interpolate smoothly across real shoulder depth from front rim to back rim
            x_i = p_front[0] * (1.0 - t) + p_back[0] * t
            z_i = p_front[2] * (1.0 - t) + p_back[2] * t
            y_chord = p_front[1] * (1.0 - t) + p_back[1] * t
            band = V[
                (np.abs(V[:, 0] - x_i) < 0.020)
                & (np.abs(V[:, 2] - z_i) < 0.022)
                & (V[:, 1] >= min(p_front[1], p_back[1]) - 0.015)
                & (V[:, 1] <= y_shoulder_max)
            ]
            if len(band):
                y_s = max(y_chord, float(np.percentile(band[:, 1], 95)) + offset)
            else:
                y_s = y_chord + 0.085 * np.sin(t * np.pi)
            pts.append([x_i, y_s, z_i])

        pts_a = np.asarray(pts, dtype=np.float64)
        # Keep endpoints glued to bodice, smooth interior nicely over clavicle/trapezius
        for _ in range(4):
            pts_a[1:-1] = 0.25 * pts_a[:-2] + 0.50 * pts_a[1:-1] + 0.25 * pts_a[2:]
        # Push slightly outward on front/back slopes so strap sits cleanly atop skin
        for i in range(1, n_s - 1):
            t = i / (n_s - 1)
            # Gentle front/back outward offset tapering to 0 at endpoints
            bump = np.sin(t * np.pi) ** 0.7
            pts_a[i, 1] += 0.0025 * bump
            pts_a[i, 2] += 0.0035 * np.cos(t * np.pi) * bump

        hw = 0.0075
        sv, sf, suv = [], [], []
        for i, p in enumerate(pts_a):
            sv.append([p[0] - hw, p[1], p[2]])
            sv.append([p[0] + hw, p[1], p[2]])
            suv.extend([(0.2, i / (n_s - 1)), (0.8, i / (n_s - 1))])
        for i in range(n_s - 1):
            b = i * 2
            sf.append([b, b + 1, b + 2])
            sf.append([b + 1, b + 3, b + 2])
        sv_a = np.asarray(sv, dtype=np.float64)
        all_v.append(sv_a); all_f.append(np.asarray(sf, dtype=np.int64) + off); all_uv.append(np.asarray(suv, dtype=np.float64))
        off += len(sv_a)
    return np.concatenate(all_v, axis=0), np.concatenate(all_f, axis=0), np.concatenate(all_uv, axis=0)


def _build_waist_belt(
    t_cx: float,
    t_cz: float,
    y_waist: float,
    R_waist: np.ndarray,
    th_edges: np.ndarray,
    *,
    band_h: float = 0.026,
    offset: float = 0.0105,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp tailored waist sash / belt ring hugging the cinch of the garment."""
    n_t = len(th_edges)
    verts, uvs = [], []
    for yi, y in enumerate((y_waist - 0.5 * band_h, y_waist, y_waist + 0.5 * band_h)):
        bulge = 0.0025 if yi == 1 else 0.0
        for ti, th in enumerate(th_edges):
            rad = R_waist[ti] + offset + bulge
            verts.append([t_cx + rad * np.sin(th), y, t_cz + rad * np.cos(th)])
            uvs.append((ti / n_t, yi / 2.0))
    return np.asarray(verts, dtype=np.float64), _quad_grid_faces(3, n_t), np.asarray(uvs, dtype=np.float64)


def build_wardrobe_layers(
    V: np.ndarray,
    F: np.ndarray,
    *,
    garment_style: str = "dress_draped",
    garment_color: str = "forest",
    offset: float = 0.0085,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, Any], tuple[np.ndarray, np.ndarray, np.ndarray] | None, dict[str, Any]]:
    """Return `(garment_mesh_tuple, optional_belt_tuple, stats)` with woven PBR fabric texture!"""
    from scipy.spatial import cKDTree

    V = np.asarray(V, dtype=np.float64)
    head_lo, _ = head_bbox(V, frac=0.12)
    h_tot = max(0.5, float(head_lo[1] - V[:, 1].min()))
    st = garment_style.strip().lower()
    if st in ("tunic_belted", "tunic"):
        y_waist = float(V[:, 1].min()) + 0.635 * h_tot
    else:
        y_waist = float(V[:, 1].min()) + 0.665 * h_tot
    y_top_base = float(head_lo[1]) - 0.165 * (h_tot / 1.42)

    is_skirt = st in ("dress_draped", "dress", "skirt_pleated", "tunic_belted", "tunic")
    if st in ("dress_draped", "dress"):
        y_bot, n_y, flare_max, pleat_amp, hem_amp = float(V[:, 1].min()) + 0.30 * h_tot, 30, 0.155, 0.018, 0.010
    elif st == "skirt_pleated":
        y_top_base = y_waist + 0.015
        y_bot, n_y, flare_max, pleat_amp, hem_amp = float(V[:, 1].min()) + 0.34 * h_tot, 22, 0.140, 0.022, 0.010
    elif st in ("tunic_belted", "tunic"):
        y_bot, n_y, flare_max, pleat_amp, hem_amp = float(V[:, 1].min()) + 0.47 * h_tot, 24, 0.068, 0.009, 0.003
    else:  # bodice_straps / bodice
        y_bot, n_y, flare_max, pleat_amp, hem_amp = y_waist, 18, 0.0, 0.0, 0.0

    # Measure safe mid-torso half-width BELOW armpits so upper arms never create boxy wings,
    # while keeping full width (0.24) below mid-chest so hips & thighs are NEVER clipped!
    y_ref_chest = y_waist + 0.45 * max(0.08, y_top_base - y_waist)
    mid_band = V[(np.abs(V[:, 1] - y_ref_chest) < 0.045) & (np.abs(V[:, 0]) < 0.22)]
    if len(mid_band) >= 8:
        chest_hw = float(np.percentile(np.abs(mid_band[:, 0]), 94))
        x_clip_upper = float(np.clip(chest_hw * 1.12, 0.125, 0.180))
    else:
        chest_hw = 0.135
        x_clip_upper = 0.195

    x_ok = np.where(V[:, 1] >= y_ref_chest, np.abs(V[:, 0]) < x_clip_upper, np.abs(V[:, 0]) < 0.24)
    torso_m = (V[:, 1] >= max(y_bot - 0.04, y_waist - 0.06)) & (V[:, 1] <= y_top_base + 0.04) & x_ok
    t_pts = V[torso_m]
    if len(t_pts) < 8:
        empty_v = np.zeros((0, 3), dtype=np.float64)
        empty_f = np.zeros((0, 3), dtype=np.int64)
        empty_uv = np.zeros((0, 2), dtype=np.float64)
        return (empty_v, empty_f, empty_uv, None), None, {"style": st, "faces": 0}

    t_cx = float(np.median(t_pts[:, 0]))
    t_cz = float(np.median(t_pts[:, 2]))
    n_theta = 64
    ys_ring = np.linspace(y_bot, y_top_base, n_y)
    R, th_edges = _sample_torso_radii(
        t_pts, t_cx, t_cz, ys_ring, y_waist, y_top_base, n_theta=n_theta, clamp_below_waist=is_skirt
    )

    # Guarantee skirts/tunics clear the real hip/thigh silhouette completely (zero side slits!)
    if is_skirt:
        hip_pts = V[(V[:, 1] >= y_bot) & (V[:, 1] <= y_waist + 0.03) & (np.abs(V[:, 0] - t_cx) < 0.26)]
        if len(hip_pts) >= 12:
            h_dx = hip_pts[:, 0] - t_cx
            h_dz = hip_pts[:, 2] - t_cz
            h_rr = np.hypot(h_dx, h_dz)
            h_th = np.mod(np.arctan2(h_dx, h_dz), 2.0 * np.pi)
            dth = 2.0 * np.pi / n_theta
            for yi, y in enumerate(ys_ring):
                if y >= y_waist:
                    continue
                ym = np.abs(hip_pts[:, 1] - y) < 0.045
                if not ym.any():
                    continue
                for ti, th in enumerate(th_edges):
                    diff = np.abs(np.arctan2(np.sin(h_th[ym] - th), np.cos(h_th[ym] - th)))
                    sm = diff < dth * 1.15
                    if sm.sum() >= 2:
                        need_r = float(np.percentile(h_rr[ym][sm], 96)) + 0.014
                        if R[yi, ti] < need_r:
                            R[yi, ti] = need_r

    # Prevent upper-arm flare near armpits: cap lateral |R*sin(th)| on rings above mid-chest
    if st != "skirt_pleated":
        yi_mid = int(np.argmin(np.abs(ys_ring - y_ref_chest)))
        sin_t = np.sin(th_edges)
        cos_t = np.cos(th_edges)
        lat_cap = max(0.115, float(np.max(np.abs(R[yi_mid] * sin_t))) * 1.03)
        for yi in range(yi_mid + 1, n_y):
            lat = np.abs(R[yi] * sin_t)
            over = (np.abs(sin_t) > 0.45) & (lat > lat_cap)
            if over.any():
                R[yi, over] = np.hypot(lat_cap, R[yi, over] * cos_t[over])
        # Extra smooth pass along top 4 rings so neckline hugs ribcage cleanly
        for _ in range(3):
            for yi in range(max(1, n_y - 5), n_y):
                prev_r = R[yi - 1]
                r_wrap = np.pad(R[yi], (1, 1), mode="wrap")
                R[yi] = 0.25 * (r_wrap[:-2] + r_wrap[2:]) + 0.35 * r_wrap[1:-1] + 0.15 * prev_r

    verts, uvs = [], []
    for yi in range(n_y):
        v_t = yi / max(1, n_y - 1)
        below_w = max(0.0, (y_waist - ys_ring[yi]) / max(0.08, y_waist - y_bot)) if is_skirt else 0.0
        flare_base = flare_max * (below_w ** 1.08)
        for ti, th in enumerate(th_edges):
            front = max(0.0, float(np.cos(th))) ** 2
            back = max(0.0, float(-np.cos(th))) ** 2
            side_arm = float(np.sin(th)) ** 2
            if st != "skirt_pleated":
                # Graceful sweetheart neckline in front, subtle peak at strap line, soft armhole curve
                strap_peak = float(np.exp(-((abs(np.sin(th)) - 0.52) / 0.22) ** 2)) * max(0.0, float(np.cos(th)))
                y_top_th = y_top_base - 0.032 * front + 0.014 * strap_peak - 0.010 * side_arm - 0.008 * back
            else:
                y_top_th = y_top_base
            # Soft wavy scalloped hemline driven by real pleat amplitude!
            hem_wave = hem_amp * float(np.cos(10.0 * th)) if is_skirt else 0.0
            y_bot_th = y_bot - (0.008 if is_skirt else 0.0) * front + hem_wave * (1.0 - v_t)
            y_pos = y_bot_th * (1.0 - v_t) + y_top_th * v_t
            # Natural multi-harmonic cloth drape folds (breaks rigid cone silhouette!)
            pleat = pleat_amp * (below_w ** 0.85) * (0.72 * float(np.cos(10.0 * th)) + 0.28 * float(np.sin(6.0 * th + 0.6)))
            r_lip = offset * (0.70 if (yi == 0 or yi == n_y - 1) else 1.0)
            rad = R[yi, ti] + r_lip + flare_base + pleat
            verts.append([t_cx + rad * np.sin(th), y_pos, t_cz + rad * np.cos(th)])
            uvs.append((ti / n_theta, 1.0 - v_t))

    gv = np.asarray(verts, dtype=np.float64)
    gf = _quad_grid_faces(n_y, n_theta)
    guv = np.asarray(uvs, dtype=np.float64)

    # Clear bust/ribs cleanly so zero skin pokes through even on extreme Homunculus wrap!
    tree = cKDTree(t_pts)
    _, idxs = tree.query(gv)
    for vi in range(len(gv)):
        p = gv[vi]
        if is_skirt and p[1] < y_waist - 0.02:
            continue
        r_cur = np.hypot(p[0] - t_cx, p[2] - t_cz)
        q = t_pts[idxs[vi]]
        r_q = np.hypot(q[0] - t_cx, q[2] - t_cz)
        if abs(p[1] - q[1]) < 0.024 and r_cur < r_q + 0.0080:
            sc = (r_q + 0.0080) / max(1e-5, r_cur)
            gv[vi, 0] = t_cx + (p[0] - t_cx) * sc
            gv[vi, 2] = t_cz + (p[2] - t_cz) * sc

    # Add curved shoulder straps anchored directly into the top rim of `gv`!
    if st in ("dress_draped", "tunic_belted", "bodice_straps"):
        sv, sf, suv = _add_shoulder_straps(
            V, gv, n_y, n_theta, t_cx, t_cz, y_top_base, chest_hw, offset=0.0055
        )
        off_g = len(gv)
        gv = np.concatenate([gv, sv], axis=0)
        gf = np.concatenate([gf, sf + off_g], axis=0)
        guv = np.concatenate([guv, suv], axis=0)

    # Optional separate waist belt/sash accessory (`GarmentBelt`) hugging the exact garment ring
    belt_tuple = None
    if st in ("dress_draped", "tunic_belted", "skirt_pleated"):
        wi = int(np.argmin(np.abs(ys_ring - y_waist)))
        g_ring = gv[wi * n_theta : (wi + 1) * n_theta]
        r_garment_w = np.hypot(g_ring[:, 0] - t_cx, g_ring[:, 2] - t_cz)
        y_belt = float(np.median(g_ring[:, 1]))
        bv, bf, buv = _build_waist_belt(t_cx, t_cz, y_belt, r_garment_w, th_edges, offset=0.0025)
        belt_tuple = (bv, bf, buv)

    base_rgb = WARDROBE_COLORS.get(garment_color.strip().lower(), WARDROBE_COLORS["forest"])
    tex = bake_fabric_texture(base_rgb, size=256)
    return (gv, gf, guv, tex), belt_tuple, {
        "style": st,
        "color": garment_color,
        "faces": int(len(gf)),
        "has_belt": belt_tuple is not None,
        "has_straps": st in ("dress_draped", "tunic_belted", "bodice_straps"),
    }
