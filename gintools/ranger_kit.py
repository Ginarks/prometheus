"""Modular High-Contrast PBR Fantasy Ranger Outerwear & Armor Kit (`gintools/ranger_kit.py`).

Bridges the exact visual gap between single-mesh concept renders and clean modular rigs:
keeps `Body`, `Eyes`, `Brows`, `Lashes`, `Hair`, `Pants`, and `Boots` 100% separate and swappable
while adding heroic, sculpted, multi-material costume drama with REAL sRGB-baked PBR textures
(matte forest moss wool / warm pewter brushed steel / rich espresso-cognac leather / antique brass):

  - `RangerCloakHood`   : continuous matte forest-green cape, wide draped shoulder cowl & closed pointed hood
  - `RangerBrass`       : antique brass collarbone cloak brooch + sculpted waist belt buckle + pouch rivets
  - `RangerCuirass`     : contoured pewter brushed-steel breastplate with sweetheart V-neck & sternum ridge
  - `RangerCorset`      : rich dark cognac leather waist corset with stitched panel seams (zero skin-gap!)
  - `RangerBeltPouches` : angled leather utility belt + sleek contoured hip flap-pouches + shoulder straps
  - `RangerBracers`     : dark cognac leather forearm guards fitted along real elbow→wrist axes (never hands!)
  - `RangerKneeGuards`  : outer-pants-aware pewter-steel domed knee cops with leather straps
"""

from __future__ import annotations

from typing import Any

import numpy as np

from gintools.hair_cards import head_bbox
from gintools.wardrobe import _build_limb_tube, _concat_meshes, _quad_grid_faces, _sample_torso_radii


def _bake_wool_cloak_maps(size: int = 512) -> tuple[Any, Any, Any]:
    """Bake subtle high-res matte forest-green wool weave (NO coarse corduroy stripes!)."""
    from PIL import Image

    rng = np.random.default_rng(41)
    y = np.linspace(0.0, 1.0, size)[:, None]
    x = np.linspace(0.0, 1.0, size)[None, :]
    # Very fine micro-weave + soft organic mottled wool tonal depth (darker toward bottom hem!)
    warp = 0.5 + 0.5 * np.sin(2.0 * np.pi * x * 120.0)
    weft = 0.5 + 0.5 * np.sin(2.0 * np.pi * y * 120.0)
    weave = 0.5 * (warp * (1.0 - 0.35 * weft) + weft * (1.0 - 0.35 * warp))
    mottle = (
        0.5 * np.sin(2.0 * np.pi * (x * 3.0 + 0.15) + 0.4 * np.cos(2.0 * np.pi * y * 2.0))
        + 0.3 * np.sin(2.0 * np.pi * (y * 5.0 - x * 2.0))
        + 0.2 * rng.normal(0.0, 0.35, (size, size))
    )
    # Rich forest moss green (#2f5a1e mid -> #1d3a12 hem/shadow)
    base = np.array([48.0, 92.0, 30.0], dtype=np.float64) / 255.0
    grad = (0.76 + 0.28 * np.clip(1.0 - y * 0.75, 0.0, 1.0))[..., None]
    rgb = base[None, None, :] * grad * (0.90 + 0.10 * weave[..., None] + 0.06 * np.clip(mottle, -1.0, 1.0)[..., None])
    albedo = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")

    # Gentle normal relief (strength 0.35 so cloth looks soft matte wool, never corrugated tin!)
    h = 0.65 * weave + 0.35 * rng.normal(0.5, 0.06, (size, size))
    gx = np.gradient(h, axis=1) * 0.38
    gy = np.gradient(h, axis=0) * 0.38
    nx, ny, nz = -gx, gy, np.ones_like(h)
    nl = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    nrm = Image.fromarray((np.clip(np.stack([nx / nl, ny / nl, nz / nl], axis=-1) * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")

    # High matte roughness (0.86..0.95), zero metal
    rough = np.clip(0.90 + 0.05 * (1.0 - weave), 0.84, 0.96)
    mr = Image.fromarray((np.stack([np.ones_like(rough), rough, np.zeros_like(rough)], axis=-1) * 255.0).astype(np.uint8), mode="RGB")
    return albedo, nrm, mr


def _bake_leather_maps(base_srgb: tuple[int, int, int] = (92, 46, 22), *, size: int = 512, seams: bool = True) -> tuple[Any, Any, Any]:
    """Bake rich dark espresso-cognac pebble-grain leather PBR maps in true sRGB space."""
    from PIL import Image

    rng = np.random.default_rng(73)
    y = np.linspace(0.0, 1.0, size)[:, None]
    x = np.linspace(0.0, 1.0, size)[None, :]
    grain = (
        0.45 * np.sin(2.0 * np.pi * (x * 46.0 + 0.15 * np.sin(2.0 * np.pi * y * 14.0)))
        * np.cos(2.0 * np.pi * (y * 42.0 + 0.15 * np.cos(2.0 * np.pi * x * 12.0)))
        + 0.35 * rng.normal(0.0, 0.25, (size, size))
    )
    burnish = 0.82 + 0.24 * np.sin(np.pi * y)
    base = np.asarray(base_srgb, dtype=np.float64) / 255.0
    rgb = base[None, None, :] * burnish[..., None] * (0.92 + 0.10 * np.clip(grain, -1.0, 1.0)[..., None])

    h = 0.5 + 0.18 * np.clip(grain, -1.0, 1.0)
    if seams:
        # Subtle vertical corset panel seams + dark recessed top/bottom edge binding!
        seam_dist = np.min(np.abs((x * 8.0) - np.round(x * 8.0)), axis=0, keepdims=True)
        panel_seam = np.exp(-((seam_dist / 0.032) ** 2))
        edge_band = np.maximum(np.exp(-((y / 0.045) ** 2)), np.exp(-(((1.0 - y) / 0.045) ** 2)))
        stitch = np.exp(-(((y - 0.065) / 0.008) ** 2)) + np.exp(-(((y - 0.935) / 0.008) ** 2))
        stitch = stitch * (np.sin(2.0 * np.pi * x * 64.0) > 0.25).astype(np.float64)
        rgb *= (1.0 - 0.38 * panel_seam[..., None] - 0.24 * edge_band[..., None])
        rgb = np.where(stitch[..., None] > 0.5, np.clip(base[None, None, :] * 1.9 + 0.08, 0.0, 1.0), rgb)
        h -= 0.25 * panel_seam + 0.12 * edge_band

    albedo = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    gx = np.gradient(h, axis=1) * 0.85
    gy = np.gradient(h, axis=0) * 0.85
    nx, ny, nz = -gx, gy, np.ones_like(h)
    nl = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    nrm = Image.fromarray((np.clip(np.stack([nx / nl, ny / nl, nz / nl], axis=-1) * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    rough = np.clip(0.56 - 0.08 * np.clip(grain, -1.0, 1.0), 0.44, 0.72)
    mr = Image.fromarray((np.stack([np.ones_like(rough), rough, np.full_like(rough, 0.04)], axis=-1) * 255.0).astype(np.uint8), mode="RGB")
    return albedo, nrm, mr


def _bake_brushed_steel_maps(size: int = 512) -> tuple[Any, Any, Any]:
    """Bake warm weathered pewter brushed steel PBR maps (never flat mirror chrome!)."""
    from PIL import Image

    rng = np.random.default_rng(19)
    y = np.linspace(0.0, 1.0, size)[:, None]
    x = np.linspace(0.0, 1.0, size)[None, :]
    brush = (
        0.55 * np.sin(2.0 * np.pi * y * 95.0 + 0.3 * np.sin(2.0 * np.pi * x * 4.0))
        + 0.45 * rng.normal(0.0, 0.35, (size, size))
    )
    # Warm silver-pewter base (#9e9c96) with darker riveted/beveled trim & subtle center line
    base = np.array([162.0, 158.0, 148.0], dtype=np.float64) / 255.0
    rgb = base[None, None, :] * (0.90 + 0.09 * np.clip(brush, -1.0, 1.0)[..., None])
    border = np.maximum(np.exp(-((y / 0.055) ** 2)), np.exp(-(((1.0 - y) / 0.055) ** 2)))
    center_rib = np.exp(-(((x - 0.5) / 0.014) ** 2)) + np.exp(-((x / 0.014) ** 2)) + np.exp(-(((1.0 - x) / 0.014) ** 2))
    rgb *= (1.0 - 0.36 * border[..., None])
    rgb = np.clip(rgb + 0.07 * center_rib[..., None], 0.0, 1.0)

    albedo = Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")
    h = 0.5 + 0.08 * np.clip(brush, -1.0, 1.0) + 0.25 * center_rib - 0.18 * border
    gx = np.gradient(h, axis=1) * 0.90
    gy = np.gradient(h, axis=0) * 0.90
    nx, ny, nz = -gx, gy, np.ones_like(h)
    nl = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    nrm = Image.fromarray((np.clip(np.stack([nx / nl, ny / nl, nz / nl], axis=-1) * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    rough = np.clip(0.38 + 0.09 * border - 0.05 * center_rib + 0.04 * np.clip(brush, -1.0, 1.0), 0.28, 0.54)
    metal = np.broadcast_to(np.clip(0.76 - 0.12 * border, 0.58, 0.84), rough.shape)
    mr = Image.fromarray((np.stack([np.ones_like(rough), rough, metal], axis=-1) * 255.0).astype(np.uint8), mode="RGB")
    return albedo, nrm, mr


def _bake_brass_map(size: int = 128) -> tuple[Any, Any]:
    """Bake rich warm antique brass albedo + metallic-roughness maps."""
    from PIL import Image

    rgb = np.full((size, size, 3), [196, 152, 68], dtype=np.uint8)
    mr = np.full((size, size, 3), [255, 72, 228], dtype=np.uint8)  # rough=0.28, metal=0.89
    return Image.fromarray(rgb, mode="RGB"), Image.fromarray(mr, mode="RGB")


def _box_mesh(center: np.ndarray, size: np.ndarray, rot_y: float = 0.0, rot_z: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a sleek beveled/rounded leather pouch or brass buckle with simple planar UVs."""
    import trimesh

    m = trimesh.creation.box(extents=size).subdivide().subdivide()
    V = np.asarray(m.vertices, dtype=np.float64)
    hn = np.maximum(1e-6, size * 0.5)
    q = np.abs(V) / hn
    # Superellipsoid-like rounding for stitched leather shape
    r = np.linalg.norm(q, axis=1, keepdims=True)
    V = V * np.where(r > 1.0, 1.0 - 0.22 * np.clip(r - 1.0, 0.0, 1.0), 1.0)
    uv = np.column_stack([(V[:, 0] / size[0]) + 0.5, (V[:, 1] / size[1]) + 0.5])
    if rot_z != 0.0:
        cz, sz = np.cos(rot_z), np.sin(rot_z)
        V = V @ np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]).T
    if rot_y != 0.0:
        cy, sy = np.cos(rot_y), np.sin(rot_y)
        V = V @ np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]).T
    V += center[None, :]
    return V, np.asarray(m.faces, dtype=np.int64), np.clip(uv, 0.0, 1.0)


def _open_grid_faces(n_r: int, n_c: int) -> np.ndarray:
    fs = []
    for r in range(n_r - 1):
        for c in range(n_c - 1):
            a = r * n_c + c
            fs.append([a, a + 1, a + n_c])
            fs.append([a + 1, a + n_c + 1, a + n_c])
    return np.asarray(fs, dtype=np.int64)


def _build_cloak_and_hood(
    V: np.ndarray,
    h_tot: float,
    y_min: float,
    head_lo: np.ndarray,
    head_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ONE cohesive draped forest-green ranger cloak: wide cape + sculpted cowl + closed pointed hood."""
    head_h = float(head_hi[1] - head_lo[1])
    head_c = 0.5 * (head_lo + head_hi)
    head_rx = 0.5 * float(head_hi[0] - head_lo[0])
    head_rz = 0.5 * float(head_hi[2] - head_lo[2])
    y_neck = float(head_lo[1]) - 0.015
    y_sh = float(head_lo[1]) - 0.088 * (h_tot / 1.42)
    y_hem = y_min + 0.16 * h_tot

    sh_band = V[(np.abs(V[:, 1] - y_sh) < 0.05) & (np.abs(V[:, 0]) < 0.28)]
    sh_hw = float(np.percentile(np.abs(sh_band[:, 0]), 94)) if len(sh_band) >= 8 else 0.195
    torso_mid = V[(V[:, 1] >= y_min + 0.45 * h_tot) & (V[:, 1] <= y_sh)]
    back_z = float(np.percentile(torso_mid[:, 2], 4)) if len(torso_mid) else head_c[2] - 0.09
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    # 1) WIDE Flowing Draped Back Cape — flares outward past shoulders, elbows & calves with deep vertical pleats!
    n_y, n_t = 34, 48
    # Span across full back arc so cape frames her whole silhouette from the front view!
    ths = np.linspace(np.pi - 1.56, np.pi + 1.56, n_t)
    cv, cuv = [], []
    for yi in range(n_y):
        vt = yi / (n_y - 1)  # 0 = hem, 1 = shoulder top
        down = 1.0 - vt
        y = y_hem * down + (y_sh + 0.042) * vt
        # Generous heroic drape width visible cleanly outside waist, hips & legs!
        w_x = sh_hw * (1.14 + 0.88 * (down ** 0.82))
        depth_z = 0.105 + 0.115 * (down ** 0.72)
        cz = back_z - 0.008 - 0.068 * (down ** 0.72)
        for ti, th in enumerate(ths):
            ut = ti / (n_t - 1)
            pleat = (0.024 * np.sin(7.0 * np.pi * ut) + 0.011 * np.cos(14.0 * np.pi * ut)) * (0.18 + 0.82 * (down ** 0.65))
            # Curve upper front shoulders gently forward into the cowl AND drop outer top corners inside cowl!
            edge_u = abs(ut - 0.5) * 2.0
            edge_fwd = 0.088 * (edge_u ** 2.0) * (vt ** 1.15)
            x = head_c[0] + (w_x + 0.4 * pleat) * np.sin(th)
            z = cz + (depth_z + pleat) * np.cos(th) + edge_fwd
            y_adj = y - 0.036 * (np.sin(np.pi * ut) ** 1.4) * down - 0.056 * (edge_u ** 1.8) * (vt ** 1.6)
            cv.append([x, y_adj, z])
            cuv.append((ut, vt))
    parts.append((np.asarray(cv, dtype=np.float64), _open_grid_faces(n_y, n_t), np.asarray(cuv, dtype=np.float64)))

    # 2) Wide Draped Shoulder Mantle / Cowl — hugs collarbones & top of deltoids softly down to clasp notch!
    n_my, n_mt = 14, 56
    m_ths = np.linspace(-np.pi, np.pi, n_mt, endpoint=False)
    mv, muv = [], []
    for yi in range(n_my):
        vt = yi / (n_my - 1)  # 0 = lower shoulder drape, 1 = neck/hood seam
        for ti, th in enumerate(m_ths):
            front = max(0.0, float(np.cos(th)))
            side = abs(float(np.sin(th)))
            # Hug upper chest tightly over clasp notch, flare gently over shoulders
            rad_x = (sh_hw * 1.24) * (1.0 - vt) + (0.092) * vt
            rad_z = (0.125 + 0.025 * (1.0 - front)) * (1.0 - vt) + (0.092) * vt
            # Draped horizontal scarf folds!
            fold = 0.008 * np.sin(3.5 * np.pi * vt)
            y_lo = y_sh - 0.036 - 0.028 * front + 0.018 * side
            y_hi = y_neck + 0.006 - 0.018 * front
            y = y_lo * (1.0 - vt) + y_hi * vt
            mv.append([head_c[0] + (rad_x + fold) * np.sin(th), y, head_c[2] - 0.014 + (rad_z + fold) * np.cos(th)])
            muv.append((ti / n_mt, vt))
    parts.append((np.asarray(mv, dtype=np.float64), _quad_grid_faces(n_my, n_mt), np.asarray(muv, dtype=np.float64)))

    # 3) Fully CLOSED Sleek Pointed Medieval Ranger Hood — seamless down into cowl, zero back V-notch!
    n_hs, n_ht = 26, 44
    h_angs = np.linspace(-2.78, 2.78, n_ht)
    hv, huv = [], []
    z_front = float(head_hi[2]) - 0.006
    z_tip = float(head_lo[2]) - 0.155
    for si in range(n_hs):
        st = si / (n_hs - 1)  # 0 = front face-framing brow lip, 1 = closed pointed tail
        taper = max(0.0, 1.0 - (st ** 1.85))
        r_x = (head_rx + 0.046) * (0.015 + 0.985 * taper)
        r_y = (head_h * 0.65) * (0.015 + 0.985 * taper)
        z_cur = z_front * (1.0 - st) + z_tip * st
        y_cen = (head_c[1] - 0.004) * (1.0 - st) + (head_c[1] + 0.020) * st
        for ti, a in enumerate(h_angs):
            ca, sa = np.cos(a), np.sin(a)
            brow_peak = 0.048 * (max(0.0, ca) ** 2.6) * ((1.0 - st) ** 1.7)
            x = head_c[0] + r_x * sa
            y = y_cen + r_y * ca + brow_peak * 0.25 - (0.048 * max(0.0, -ca) * (0.3 + 0.7 * st))
            z = z_cur + brow_peak - 0.018 * (abs(sa) ** 1.5) * (1.0 - st)
            y = max(y, y_neck - 0.032)
            hv.append([x, y, z])
            huv.append((ti / (n_ht - 1), st))
    parts.append((np.asarray(hv, dtype=np.float64), _open_grid_faces(n_hs, n_ht), np.asarray(huv, dtype=np.float64)))

    return _concat_meshes(parts)


def _build_armor_body_layers(
    V: np.ndarray,
    outer_V: np.ndarray,
    y_min: float,
    h_tot: float,
    head_lo: np.ndarray,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Return `(cuirass_steel, corset_leather, belt_pouches_straps_leather, brass_hardware)`."""
    from scipy.spatial import cKDTree
    import trimesh

    y_waist = y_min + 0.635 * h_tot
    y_bust_lo = y_min + 0.728 * h_tot
    y_bust_hi = float(head_lo[1]) - 0.148 * (h_tot / 1.42)
    y_hip_lo = y_min + 0.548 * h_tot  # overlaps top waistband of cargo pants cleanly!

    t_pts = outer_V[(outer_V[:, 1] >= y_hip_lo - 0.04) & (outer_V[:, 1] <= y_bust_hi + 0.06) & (np.abs(outer_V[:, 0]) < 0.22)]
    t_cx = float(np.median(t_pts[:, 0]))
    t_cz = float(np.median(t_pts[:, 2]))
    tree = cKDTree(t_pts)

    def _fit_band(
        y_lo: float,
        y_hi: float,
        n_y: int,
        n_t: int,
        off: float,
        *,
        sweetheart: bool = False,
        v_hem: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ys = np.linspace(y_lo, y_hi, n_y)
        R, ths = _sample_torso_radii(t_pts, t_cx, t_cz, ys, y_waist, y_hi, n_theta=n_t)
        if sweetheart:
            sin_t, cos_t = np.sin(ths), np.cos(ths)
            lat_cap = max(0.118, float(np.percentile(np.abs(R[0] * sin_t), 92)) * 1.10)
            for yi in range(1, n_y):
                over = (np.abs(sin_t) > 0.45) & (np.abs(R[yi] * sin_t) > lat_cap)
                if over.any():
                    R[yi, over] = np.hypot(lat_cap, R[yi, over] * cos_t[over])
        vs, uvs = [], []
        for yi in range(n_y):
            vt = yi / max(1, n_y - 1)
            for ti, th in enumerate(ths):
                front = max(0.0, float(np.cos(th)))
                f2 = front * front
                y_pos = ys[yi]
                # Dramatic sweetheart neckline dipping low at center chest!
                if sweetheart:
                    y_pos -= 0.048 * (front ** 2.6) * vt
                    # Subtle metallic sternum center keel + contoured bust fullness
                    keel = 0.008 * np.exp(-((np.sin(th) / 0.14) ** 2)) * (front ** 2)
                else:
                    keel = 0.0
                if v_hem:
                    y_pos -= 0.038 * (front ** 2.4) * (1.0 - vt)
                rad = R[yi, ti] + off + keel
                vs.append([t_cx + rad * np.sin(th), y_pos, t_cz + rad * np.cos(th)])
                uvs.append((ti / n_t, vt))
        va = np.asarray(vs, dtype=np.float64)
        _, idxs = tree.query(va)
        for vi in range(len(va)):
            p, q = va[vi], t_pts[idxs[vi]]
            rc = np.hypot(p[0] - t_cx, p[2] - t_cz)
            rq = np.hypot(q[0] - t_cx, q[2] - t_cz)
            if abs(p[1] - q[1]) < 0.026 and rc < rq + off:
                sc = (rq + off) / max(1e-5, rc)
                va[vi, 0] = t_cx + (p[0] - t_cx) * sc
                va[vi, 2] = t_cz + (p[2] - t_cz) * sc
        return va, _quad_grid_faces(n_y, n_t), np.asarray(uvs, dtype=np.float64)

    # 1) Contoured pewter-steel breastplate with sweetheart V-neck & pointed V lower waist!
    cuirass = _fit_band(y_bust_lo, y_bust_hi, 16, 60, 0.0110, sweetheart=True, v_hem=True)

    # 2) Rich dark cognac leather waist corset wrapping snugly from bust bottom DOWN OVER cargo_pants waistband!
    corset = _fit_band(y_hip_lo, y_bust_lo + 0.022, 14, 60, 0.0082, v_hem=True)

    # 3) Angled dark leather utility belt + sleek contoured hip flap-pouches + chest shoulder straps!
    belt_band = _fit_band(y_waist - 0.026, y_waist + 0.016, 4, 60, 0.0150, v_hem=True)
    # Slight realistic hero hip-tilt along belt front
    bv0 = belt_band[0]
    bv0[:, 1] -= 0.014 * np.clip(bv0[:, 0] / 0.14, -1.0, 1.0)
    belt_band = (bv0, belt_band[1], belt_band[2])

    front_pts = bv0[bv0[:, 2] > t_cz]
    front_z_belt = float(front_pts[:, 2].max()) if len(front_pts) else t_cz + 0.115
    side_x_belt = float(np.percentile(np.abs(bv0[:, 0] - t_cx), 95))

    pouch_l = _box_mesh(np.array([t_cx - side_x_belt - 0.014, y_waist - 0.056, t_cz + 0.018]), np.array([0.036, 0.088, 0.072]), rot_z=0.14)
    pouch_r = _box_mesh(np.array([t_cx + side_x_belt + 0.014, y_waist - 0.068, t_cz + 0.012]), np.array([0.036, 0.088, 0.072]), rot_z=-0.14)
    # Leather shoulder straps connecting top cups of steel cuirass over collarbones!
    straps = []
    for side in (-1.0, 1.0):
        sx = t_cx + side * 0.078
        s_pts = []
        for k in range(10):
            kt = k / 9.0
            sy = (y_bust_hi - 0.012) * (1.0 - kt) + (float(head_lo[1]) - 0.068) * kt
            band = V[(np.abs(V[:, 1] - sy) < 0.020) & (np.abs(V[:, 0] - sx) < 0.022) & (V[:, 2] > t_cz - 0.01)]
            sz = (float(band[:, 2].max()) + 0.009) if len(band) else t_cz + 0.075 * (1.0 - kt)
            s_pts.append([sx + side * 0.014 * kt, sy, sz])
        # Build flat thin strap ribbon
        sv, sf, suv = [], [], []
        for k, p in enumerate(s_pts):
            sv.append([p[0] - 0.012, p[1], p[2]])
            sv.append([p[0] + 0.012, p[1], p[2]])
            suv.extend([(0.0, k / 9.0), (1.0, k / 9.0)])
        for k in range(len(s_pts) - 1):
            b = k * 2
            sf.append([b, b + 2, b + 3])
            sf.append([b, b + 3, b + 1])
        straps.append((np.asarray(sv, dtype=np.float64), np.asarray(sf, dtype=np.int64), np.asarray(suv, dtype=np.float64)))
    belt_pouches = _concat_meshes([belt_band, pouch_l, pouch_r] + straps)

    # 4) Antique brass belt buckle, collarbone cloak brooch & pouch clasp rivets!
    buckle = _box_mesh(np.array([t_cx, y_waist - 0.016, front_z_belt + 0.008]), np.array([0.048, 0.044, 0.012]))
    clasp_pos = np.array([t_cx, float(head_lo[1]) - 0.095, t_cz + 0.090])
    c_band = V[(np.abs(V[:, 1] - clasp_pos[1]) < 0.025) & (np.abs(V[:, 0] - t_cx) < 0.03) & (V[:, 2] > t_cz)]
    if len(c_band):
        clasp_pos[2] = float(c_band[:, 2].max()) + 0.026
    disc = trimesh.creation.cylinder(radius=0.024, height=0.011, sections=28)
    disc.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0]))
    disc.apply_translation(clasp_pos)
    clasp = (np.asarray(disc.vertices, dtype=np.float64), np.asarray(disc.faces, dtype=np.int64), np.zeros((len(disc.vertices), 2)))
    rivet_l = _box_mesh(np.array([t_cx - side_x_belt - 0.032, y_waist - 0.036, t_cz + 0.024]), np.array([0.012, 0.012, 0.012]))
    rivet_r = _box_mesh(np.array([t_cx + side_x_belt + 0.032, y_waist - 0.048, t_cz + 0.018]), np.array([0.012, 0.012, 0.012]))
    brass = _concat_meshes([buckle, clasp, rivet_l, rivet_r])
    return cuirass, corset, belt_pouches, brass


def _build_bracers_and_knees(
    V: np.ndarray,
    outer_V: np.ndarray,
    y_min: float,
    h_tot: float,
    head_lo: np.ndarray,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build forearm bracers along the TRUE shoulder→wrist axis & outer-pants-aware pewter knee cops!"""
    import trimesh

    y_sh = float(head_lo[1]) - 0.088 * (h_tot / 1.42)
    br_parts = []
    for side in (-1.0, 1.0):
        # Gather whole arm segment (excluding torso!)
        arm = V[(V[:, 1] >= y_min + 0.42 * h_tot) & (V[:, 1] <= y_sh + 0.02) & ((V[:, 0] * side) > 0.16)]
        if len(arm) < 24:
            continue
        # Measure exact 3D forearm line from elbow centroid to wrist centroid (zero droop!)
        dist_x = np.abs(arm[:, 0])
        x_sh = float(np.percentile(dist_x, 4))
        x_tip = float(np.percentile(dist_x, 99))
        span = x_tip - x_sh
        if span < 0.18:
            continue
        sl_a = arm[(dist_x >= x_sh + 0.36 * span) & (dist_x <= x_sh + 0.42 * span)]
        sl_b = arm[(dist_x >= x_sh + 0.60 * span) & (dist_x <= x_sh + 0.66 * span)]
        if len(sl_a) < 4 or len(sl_b) < 4:
            continue
        p0 = np.median(sl_a, axis=0)
        p1 = np.median(sl_b, axis=0)
        ax_vec = p1 - p0
        ax_len = float(np.linalg.norm(ax_vec))
        if ax_len < 0.04:
            continue
        t_dir = ax_vec / ax_len
        ref_up = np.array([0.0, 0.0, 1.0]) if abs(t_dir[2]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u_dir = np.cross(t_dir, ref_up); u_dir /= np.linalg.norm(u_dir) + 1e-12
        v_dir = np.cross(t_dir, u_dir); v_dir /= np.linalg.norm(v_dir) + 1e-12
        n_rings, n_th = 8, 24
        ths = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
        rel = arm - p0[None, :]
        proj_t = rel @ t_dir
        proj_u = rel @ u_dir
        proj_v = rel @ v_dir
        rad_all = np.hypot(proj_u, proj_v)
        bv, buv = [], []
        for ri in range(n_rings):
            rt = ri / (n_rings - 1)
            c_t = rt * ax_len
            ring_m = (np.abs(proj_t - c_t) < max(0.018, ax_len / 5.0)) & (rad_all < 0.065)
            r_fit = float(np.percentile(rad_all[ring_m], 88)) if ring_m.sum() >= 6 else (0.036 * (1.0 - 0.18 * rt))
            r_fit = max(0.022, min(0.048, r_fit)) + 0.0045
            cp = p0 + t_dir * c_t
            for ti, th in enumerate(ths):
                bv.append(cp + (u_dir * np.cos(th) + v_dir * np.sin(th)) * r_fit)
                buv.append((ti / n_th, rt))
        br_parts.append((np.asarray(bv, dtype=np.float64), _quad_grid_faces(n_rings, n_th), np.asarray(buv, dtype=np.float64)))
    bracers = _concat_meshes(br_parts)

    # Domed brushed-steel knee cops seated proudly IN FRONT OF `outer_V` (Body + cargo_pants!)
    y_knee = y_min + 0.285 * h_tot
    kn_parts = []
    for side in (-1.0, 1.0):
        leg = outer_V[(np.abs(outer_V[:, 1] - y_knee) < 0.055) & ((outer_V[:, 0] * side) > 0.015)]
        if len(leg) < 8:
            continue
        lx = float(np.median(leg[:, 0]))
        front_z = float(np.percentile(leg[:, 2], 99))
        sp = trimesh.creation.icosphere(subdivisions=3, radius=0.052)
        sv = np.asarray(sp.vertices, dtype=np.float64)
        sv[:, 2] *= 0.48
        sv[:, 1] *= 1.24
        sv[:, 0] *= 0.96
        uv = np.column_stack([sv[:, 0] / 0.12 + 0.5, sv[:, 1] / 0.14 + 0.5])
        sv += np.array([lx, y_knee, front_z + 0.012])[None, :]
        kn_parts.append((sv, np.asarray(sp.faces, dtype=np.int64), np.clip(uv, 0.0, 1.0)))
    knees = _concat_meshes(kn_parts)
    return bracers, knees


def attach_ranger_kit(scene: Any, V: np.ndarray, *, outer_V: np.ndarray | None = None) -> dict[str, Any]:
    """Attach all modular sRGB-textured PBR ranger outerwear & armor layers onto a `trimesh.Scene`."""
    import trimesh

    V = np.asarray(V, dtype=np.float64)
    oV = np.asarray(outer_V, dtype=np.float64) if outer_V is not None and len(outer_V) else V
    y_min = float(V[:, 1].min())
    head_lo, head_hi = head_bbox(V, frac=0.12)
    h_tot = max(0.5, float(head_lo[1] - y_min))

    cloak_v, cloak_f, cloak_uv = _build_cloak_and_hood(V, h_tot, y_min, head_lo, head_hi)
    cuirass, corset, belt_pouches, brass = _build_armor_body_layers(V, oV, y_min, h_tot, head_lo)
    bracers, knees = _build_bracers_and_knees(V, oV, y_min, h_tot, head_lo)

    # True sRGB-baked PBR textures (eliminates pale linear baseColorFactor wash-out completely!)
    c_alb, c_nrm, c_mr = _bake_wool_cloak_maps(size=512)
    cloak_mat = trimesh.visual.material.PBRMaterial(
        name="Ranger_CloakWool", baseColorTexture=c_alb, normalTexture=c_nrm, metallicRoughnessTexture=c_mr,
        metallicFactor=0.0, roughnessFactor=1.0,
    )
    s_alb, s_nrm, s_mr = _bake_brushed_steel_maps(size=512)
    steel_mat = trimesh.visual.material.PBRMaterial(
        name="Ranger_BrushedSteel", baseColorTexture=s_alb, normalTexture=s_nrm, metallicRoughnessTexture=s_mr,
        metallicFactor=1.0, roughnessFactor=1.0,
    )
    l_alb, l_nrm, l_mr = _bake_leather_maps((96, 48, 22), size=512, seams=True)
    leather_mat = trimesh.visual.material.PBRMaterial(
        name="Ranger_CognacLeather", baseColorTexture=l_alb, normalTexture=l_nrm, metallicRoughnessTexture=l_mr,
        metallicFactor=1.0, roughnessFactor=1.0,
    )
    dl_alb, dl_nrm, dl_mr = _bake_leather_maps((68, 34, 16), size=512, seams=False)
    dark_leather_mat = trimesh.visual.material.PBRMaterial(
        name="Ranger_DarkLeather", baseColorTexture=dl_alb, normalTexture=dl_nrm, metallicRoughnessTexture=dl_mr,
        metallicFactor=1.0, roughnessFactor=1.0,
    )
    b_alb, b_mr = _bake_brass_map(size=128)
    brass_mat = trimesh.visual.material.PBRMaterial(
        name="Ranger_AntiqueBrass", baseColorTexture=b_alb, metallicRoughnessTexture=b_mr,
        metallicFactor=1.0, roughnessFactor=1.0,
    )

    added = []
    for name, (vv, ff, uuv), mat in (
        ("RangerCloakHood", (cloak_v, cloak_f, cloak_uv), cloak_mat),
        ("RangerCuirass", cuirass, steel_mat),
        ("RangerCorset", corset, leather_mat),
        ("RangerBeltPouches", belt_pouches, dark_leather_mat),
        ("RangerBrass", brass, brass_mat),
        ("RangerBracers", bracers, dark_leather_mat),
        ("RangerKneeGuards", knees, steel_mat),
    ):
        if len(vv) == 0 or len(ff) == 0:
            continue
        m = trimesh.Trimesh(vertices=vv, faces=ff, process=False)
        vn = np.asarray(m.vertex_normals, dtype=np.float64).copy()
        m = trimesh.Trimesh(vertices=vv, faces=ff, vertex_normals=vn, process=False)
        m.visual = trimesh.visual.TextureVisuals(uv=uuv, material=mat)
        scene.add_geometry(m, node_name=name, geom_name=name)
        added.append(name)

    return {"added": added, "count": len(added)}
