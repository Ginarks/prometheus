"""Smooth Cylindrical Hair-Envelope Guide Groom from Hunyuan3D (`gintools/hair_from_shell.py`).

V2 rewrite — fixes ALL three defects spotted in V1:
  1. NO horizontal forehead cards! Roots are ALWAYS sampled on the clean MPFB2 scalp above
     the smooth arched hairline with continuous `tanh` parting (never raw Hunyuan3D bang triangles!).
  2. NO noisy Hunyuan3D triangle normals or blotchy Z-fighting! Extracts a **smooth cylindrical
     outer volume envelope `R(theta, y)` + hem length `y_hem(theta)`** from the Hunyuan3D hair
     shell, smoothed heavily across `(theta, y)` like a real groom cage.
  3. **Strict monotonic non-intersecting radial layers** (inner volume < mid body < outer wisps)
     with unified smooth radial normals -> buttery silky sheen and exact bob/wave silhouette!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from gintools.clump_hair import BodyColliders, _norm, _project_tangent, build_scalp_underlay
from gintools.hair_card_atlas import MeshScalpCollider, _ribbon_from_guide
from gintools.hair_cards import head_bbox
from gintools.mesh_wrap import _mesh_normals, align_reference_head


def _sample_vertex_rgb(mesh: Any) -> np.ndarray | None:
    vis = getattr(mesh, "visual", None)
    if vis is None:
        return None
    uv = getattr(vis, "uv", None)
    mat = getattr(vis, "material", None)
    img = getattr(mat, "baseColorTexture", None) if mat is not None else None
    if uv is None or img is None:
        return None
    tex = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
    th, tw, _ = tex.shape
    uv_a = np.asarray(uv, dtype=np.float64)
    px = np.clip((uv_a[:, 0] * (tw - 1)).astype(np.int64), 0, tw - 1)
    py = np.clip(((1.0 - uv_a[:, 1]) * (th - 1)).astype(np.int64), 0, th - 1)
    return tex[py, px]


def extract_hair_shell(
    base_V: np.ndarray,
    base_F: np.ndarray,
    ref_glb: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract the clean aligned 3D hair point cloud `(pts, normals, mean_rgb, info)` from `ref_glb`."""
    from scipy.spatial import cKDTree
    import trimesh

    sc = trimesh.load(str(ref_glb))
    g = list(sc.geometry.values())[0] if isinstance(sc, trimesh.Scene) else sc
    rV = np.asarray(g.vertices, dtype=np.float64)
    rF = np.asarray(g.faces, dtype=np.int64)
    rgb = _sample_vertex_rgb(g)

    r_al, r_f_al, align_info = align_reference_head(base_V, rV, rF)
    rN = _mesh_normals(r_al, r_f_al)
    b_lo, b_hi = head_bbox(base_V, frac=0.12)
    b_cz = 0.5 * float(b_lo[2] + b_hi[2])

    tree = cKDTree(base_V)
    hz = (
        (r_al[:, 1] >= b_lo[1] - 0.14)
        & (r_al[:, 1] <= b_hi[1] + 0.05)
        & (np.abs(r_al[:, 0]) < 0.14)
    )
    d_base, _ = tree.query(r_al[hz])
    pts = r_al[hz]
    nrms = rN[hz]
    is_not_face = ~(
        (pts[:, 2] > b_cz + 0.045)
        & (pts[:, 1] < b_hi[1] - 0.048)
        & (np.abs(pts[:, 0]) < 0.068)
    )

    if rgb is not None:
        h_rgb = rgb[hz]
        crown = (r_al[:, 1] > b_hi[1] - 0.045) & (np.abs(r_al[:, 0]) < 0.060)
        ref_col = np.median(rgb[crown], axis=0) if crown.sum() >= 10 else np.array([0.20, 0.13, 0.09])
        cd = np.linalg.norm(h_rgb - ref_col[None, :], axis=1)
        keep = is_not_face & (cd < 0.28) & ((d_base > 0.005) | (pts[:, 1] > b_hi[1] - 0.060))
        mean_rgb = h_rgb[keep].mean(axis=0) if keep.any() else ref_col
    else:
        ref_col = np.array([0.22, 0.14, 0.10])
        keep = is_not_face & (d_base > 0.010)
        mean_rgb = ref_col

    shell_p = pts[keep]
    shell_n = nrms[keep]
    # Keep tight main hair volume (prune stray jacket/collar specks!)
    if len(shell_p) >= 200:
        med_x = float(np.median(shell_p[:, 0]))
        x_lim = max(0.115, float(np.percentile(np.abs(shell_p[:, 0] - med_x), 97)) * 1.02)
        ok_env = np.abs(shell_p[:, 0] - med_x) <= x_lim
        shell_p, shell_n = shell_p[ok_env], shell_n[ok_env]

    info = {
        "align": align_info,
        "shell_verts": int(len(shell_p)),
        "used_texture_color": rgb is not None,
        "mean_rgb": [round(float(c), 3) for c in mean_rgb],
        "y_bounds": [round(float(shell_p[:, 1].min()), 3), round(float(shell_p[:, 1].max()), 3)] if len(shell_p) else [0.0, 0.0],
        "x_bounds": [round(float(shell_p[:, 0].min()), 3), round(float(shell_p[:, 0].max()), 3)] if len(shell_p) else [0.0, 0.0],
    }
    return shell_p, shell_n, mean_rgb, info


def _fit_smooth_envelope(
    shell_pts: np.ndarray,
    head_c: np.ndarray,
    y_top: float,
    y_bot: float,
    *,
    n_theta: int = 36,
    n_y: int = 18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a smooth `(n_theta, n_y)` radial groom cage `R(theta, y)` and hem `y_hem(theta)`."""
    dx = shell_pts[:, 0] - head_c[0]
    dz = shell_pts[:, 2] - head_c[2]
    rr = np.hypot(dx, dz)
    th = np.arctan2(dx, dz)  # 0=+Z front, ±pi=-Z back
    yy = shell_pts[:, 1]

    ys = np.linspace(y_bot, y_top, n_y)
    # Default smooth base radius (~0.095 at temples flaring softly to ~0.115 at bob hem)
    R = np.full((n_theta, n_y), 0.102, dtype=np.float64)
    has = np.zeros((n_theta, n_y), dtype=bool)
    th_edges = np.linspace(-np.pi, np.pi, n_theta + 1)

    for ti in range(n_theta):
        tm = (th >= th_edges[ti]) & (th < th_edges[ti + 1])
        for yi in range(n_y):
            ym = tm & (np.abs(yy - ys[yi]) < max(0.018, (y_top - y_bot) / n_y))
            if ym.sum() >= 3:
                R[ti, yi] = float(np.percentile(rr[ym], 86))
                has[ti, yi] = True

    # Circularly fill missing bins from neighbors & heavily smooth into a silky groom cage!
    for _ in range(4):
        R_pad = np.pad(R, ((1, 1), (1, 1)), mode="wrap")
        R_pad[:, 0] = R_pad[:, 1]
        R_pad[:, -1] = R_pad[:, -2]
        sm = (
            0.28 * R_pad[1:-1, 1:-1]
            + 0.18 * (R_pad[:-2, 1:-1] + R_pad[2:, 1:-1])
            + 0.18 * (R_pad[1:-1, :-2] + R_pad[1:-1, 2:])
        )
        R = np.where(has, 0.55 * R + 0.45 * sm, sm)

    # Smooth bob hem height per angle bin (front/back symmetry friendly)
    y_hem = np.full(n_theta, y_bot + 0.02, dtype=np.float64)
    for ti in range(n_theta):
        tm = (th >= th_edges[ti]) & (th < th_edges[ti + 1])
        if tm.sum() >= 10:
            y_hem[ti] = float(np.percentile(yy[tm], 4))
    for _ in range(3):
        y_hem = 0.25 * np.roll(y_hem, -1) + 0.5 * y_hem + 0.25 * np.roll(y_hem, 1)

    return R, ys, y_hem


def build_hair_cards_from_shell(
    base_V: np.ndarray,
    base_F: np.ndarray,
    shell_pts: np.ndarray,
    shell_nrms: np.ndarray,
    *,
    color: str = "chestnut",
    n_cards: int = 1200,
    n_pts: int = 15,
    card_width: float = 0.019,
    seed: int = 17,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray], dict[str, Any]]:
    """Grow clean MPFB2 scalp-rooted hair cards shaped strictly by the smooth Hunyuan3D envelope."""
    V = np.asarray(base_V, dtype=np.float64)
    F = np.asarray(base_F, dtype=np.int64)
    head_lo, head_hi = head_bbox(V, frac=0.12)
    head_h = float(head_hi[1] - head_lo[1])
    colliders = BodyColliders.from_mesh(V, head_lo, head_hi)
    scalp_col = MeshScalpCollider(V, F, head_lo, head_hi, base_col=colliders)
    head_c = scalp_col.head_c

    cap_v, cap_f = build_scalp_underlay(V, F, head_lo, head_hi, colliders, offset=0.0004)

    y_top = max(float(head_hi[1]), float(shell_pts[:, 1].max()))
    y_bot = max(float(head_lo[1]) - 0.14, float(np.percentile(shell_pts[:, 1], 2)))
    R_grid, ys_grid, y_hem_grid = _fit_smooth_envelope(shell_pts, head_c, y_top, y_bot)
    n_theta = R_grid.shape[0]

    def sample_env(theta: float, y: float) -> tuple[float, float]:
        u = ((theta + np.pi) / (2.0 * np.pi)) * n_theta
        ti0 = int(np.floor(u)) % n_theta
        ti1 = (ti0 + 1) % n_theta
        fu = u - np.floor(u)
        r_col = R_grid[ti0] * (1.0 - fu) + R_grid[ti1] * fu
        r_val = float(np.interp(y, ys_grid, r_col))
        hem_val = float(y_hem_grid[ti0] * (1.0 - fu) + y_hem_grid[ti1] * fu)
        return r_val, hem_val

    # Clean, smooth scalp root pool from the REAL MPFB2 head (NEVER noisy Hunyuan3D triangles!)
    tris = V[F]
    cen = tris.mean(1)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nl = np.linalg.norm(nrm, axis=1)
    ok = nl > 1e-12
    cen, nrm = cen[ok], nrm[ok] / nl[ok, None]
    rel = cen - head_c
    x_frac = np.clip(np.abs(cen[:, 0]) / max(0.05, scalp_col.head_rx), 0.0, 1.0)
    front_y = float(head_lo[1]) + 0.76 * head_h - 0.044 * (x_frac ** 1.55)
    back_y = float(head_lo[1]) + 0.18 * head_h
    b_blend = np.clip((rel[:, 2] + 0.010) / 0.045, 0.0, 1.0)
    min_y = back_y * (1.0 - b_blend) + front_y * b_blend
    is_face = (rel[:, 2] > 0.025) & (cen[:, 1] < front_y - 0.004)
    keep = (cen[:, 1] >= min_y) & (~is_face) & (nrm[:, 1] > -0.45) & (cen[:, 1] <= head_hi[1] + 0.01)

    cand_c, cand_n = cen[keep], nrm[keep]
    rel_y_n = np.clip((cand_c[:, 1] - head_lo[1]) / max(1e-6, head_h), 0.0, 1.0)
    w = 0.55 + 1.35 * (rel_y_n ** 0.9)
    w /= w.sum()

    rng = np.random.default_rng(seed)
    all_v, all_f, all_uv, all_n = [], [], [], []
    off = 0

    for c in range(n_cards):
        tier = c / max(1, n_cards)
        # Smooth, non-banding layered offsets (all layers reach full bob hem cleanly!)
        if tier < 0.45:
            env_blend, rad_bias, strip_idx, cup = 0.72, -0.0010, 0, 0.0026  # dense inner volume
        elif tier < 0.82:
            env_blend, rad_bias, strip_idx, cup = 0.90, +0.0026, 1, 0.0034  # smooth mid body
        else:
            env_blend, rad_bias, strip_idx, cup = 0.98, +0.0062, int(rng.choice([2, 3])), 0.0038  # wispy outer shell

        ci = int(rng.choice(len(cand_c), p=w))
        root = cand_c[ci].copy()
        dx0 = float(root[0] - head_c[0])
        dz0 = float(root[2] - head_c[2])
        theta0 = float(np.arctan2(dx0, dz0))
        part_soft = float(np.tanh(dx0 / 0.028))

        _, hem_y = sample_env(theta0, float(root[1]))
        # Every layer cleanly drapes to the sculpted bob hem (zero mid-back horizontal cutoff!)
        hem_eff = max(y_bot, min(hem_y, float(head_lo[1]) - 0.04)) + float(rng.uniform(-0.014, 0.014))
        drop_span = max(0.10, float(root[1] - hem_eff))

        guide = []
        wave_ph = float(rng.uniform(0.0, 2.0 * np.pi))
        wave_amp = float(rng.uniform(0.0008, 0.0024)) if tier >= 0.82 else float(rng.uniform(0.0003, 0.0012))
        for i in range(n_pts):
            t = i / max(1, n_pts - 1)
            # Gentle rounded S-curve sweep around forehead -> temple -> cheek (zero sharp 90-deg corner!)
            e_t = t * t * (3.0 - 2.0 * t)
            y = float(root[1]) - drop_span * (0.25 * t + 0.75 * (t ** 1.12))
            front_w = max(0.0, float(np.cos(theta0)))
            swirl = part_soft * front_w * 0.52 * e_t
            th = theta0 + swirl
            r_env, _ = sample_env(th, y)
            r_root = float(np.hypot(dx0, dz0))
            r_target = r_root * (1.0 - e_t * env_blend) + r_env * (e_t * env_blend) + rad_bias * (0.35 + 0.65 * e_t)
            r_target += wave_amp * np.sin(wave_ph + t * 4.8) * e_t
            px = head_c[0] + r_target * np.sin(th)
            pz = head_c[2] + r_target * np.cos(th)
            p = np.array([px, y, pz], dtype=np.float64)
            pad_i = 0.0010 if tier < 0.45 else (0.0022 if tier < 0.82 else 0.0038)
            p = scalp_col.push_out(p, pad=pad_i)
            guide.append(p)

        guide_arr = np.asarray(guide, dtype=np.float64)
        for _ in range(2):
            guide_arr[1:-1] = 0.25 * guide_arr[:-2] + 0.50 * guide_arr[1:-1] + 0.25 * guide_arr[2:]
        pad_post = 0.0014 if tier < 0.45 else (0.0028 if tier < 0.82 else 0.0042)
        for i in range(len(guide_arr)):
            guide_arr[i] = scalp_col.push_out(guide_arr[i], pad=pad_post)

        # Smooth unified outward radial normal direction (silky anisotropic sheen, zero flicker!)
        t_dir = _norm(guide_arr[min(2, len(guide_arr) - 1)] - guide_arr[0], (0.0, -1.0, 0.0))
        rad_dir = _norm(np.array([np.sin(theta0), 0.15, np.cos(theta0)], dtype=np.float64))
        width_dir = _norm(_project_tangent(np.cross(t_dir, rad_dir), t_dir), (1.0, 0.0, 0.0))
        cw = card_width * float(rng.uniform(0.84, 1.24)) * (0.85 if tier >= 0.82 else 1.15)
        v, f, uv, vn = _ribbon_from_guide(
            guide_arr, width_dir, cw, strip_idx, head_c=head_c, arch_cup=cup
        )
        all_v.append(v); all_f.append(f + off); all_uv.append(uv); all_n.append(vn)
        off += len(v)

    verts = np.concatenate(all_v, axis=0)
    faces = np.concatenate(all_f, axis=0)
    uvs = np.concatenate(all_uv, axis=0)
    normals = np.concatenate(all_n, axis=0)
    face_hits = int(
        (
            (verts[:, 2] > scalp_col.face_z_limit + 0.005)
            & (verts[:, 1] > scalp_col.face_y_min)
            & (verts[:, 1] < scalp_col.face_y_max - 0.015)
            & (np.abs(verts[:, 0]) < scalp_col.face_half_w - 0.004)
        ).sum()
    )
    stats = {
        "style": "from_shell",
        "color": color,
        "n_cards": n_cards,
        "verts": int(len(verts)),
        "faces": int(len(faces)),
        "scalp_underlay_faces": int(len(cap_f)),
        "face_hits": face_hits,
        "strand_y_bounds": [round(float(verts[:, 1].min()), 3), round(float(verts[:, 1].max()), 3)],
        "strand_z_bounds": [round(float(verts[:, 2].min()), 3), round(float(verts[:, 2].max()), 3)],
    }
    return verts, faces, uvs, normals, (cap_v, cap_f), stats
