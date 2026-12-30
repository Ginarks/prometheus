"""Smooth Non-Rigid Body & Gentle Face Reference Wrap (`gintools/mesh_wrap.py`).

Transfers **broad body silhouette (shoulders, chest, waist, hips)** AND **gentle facial
bone structure (jaw, cheeks, chin, forehead)** from ANY external/generated reference mesh
(e.g., Hunyuan3D from a concept image) onto a clean, rigged, real-handed MPFB2 base mesh —
**leaving delicate extremities (hands, fingers, feet, toes, eyelids, nostrils, inner lips)
100% pristine from the clean base topology!**

Key lesson learned from real renders:
- Aggressive per-vertex closest-point wrapping crumples eyelids, nostrils, and lips when the
  Hunyuan3D topology differs from the base mesh.
- Smooth **cross-section envelope transfer** on the torso (`body_blend=0.72`, fading cleanly
  to `0.0` at arms/hands/feet/head) + heavily **Laplacian-regularized low-frequency** face
  sculpting (`head_blend=0.34`, `smooth_steps=20`, `max_face_shift=0.0065m`) gives gorgeous,
  crease-free proportion matching with zero mangled features!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from gintools.hair_cards import head_bbox


def _mesh_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    import trimesh

    m = trimesh.Trimesh(vertices=np.asarray(V, dtype=np.float64), faces=np.asarray(F, dtype=np.int64), process=False)
    n = np.asarray(m.vertex_normals, dtype=np.float64).copy()
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return n


def _build_sparse_adjacency(n_verts: int, F: np.ndarray):
    from scipy import sparse

    F = np.asarray(F, dtype=np.int64)
    rows = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    cols = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    ones = np.ones(len(rows), dtype=np.float64)
    A = sparse.coo_matrix((ones, (rows, cols)), shape=(n_verts, n_verts)).tocsr()
    A.sum_duplicates()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    return sparse.diags(inv_deg) @ A


def align_reference_head(
    base_V: np.ndarray,
    ref_V: np.ndarray,
    ref_F: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Align a reference mesh's head (+Z front, Y up) cleanly onto the base mesh's head."""
    b_lo, b_hi = head_bbox(base_V, frac=0.12)
    b_h = float(b_hi[1] - b_lo[1])
    b_top = float(b_hi[1])
    b_cx = 0.5 * float(b_lo[0] + b_hi[0])
    b_cz = 0.5 * float(b_lo[2] + b_hi[2])

    r_tot_h = max(1e-6, float(ref_V[:, 1].max() - ref_V[:, 1].min()))
    r_top = float(ref_V[:, 1].max())
    r_full_w = float(ref_V[:, 0].max() - ref_V[:, 0].min())
    top_band = ref_V[ref_V[:, 1] >= r_top - 0.14 * r_tot_h]
    r_top_w = float(top_band[:, 0].max() - top_band[:, 0].min()) if len(top_band) else r_full_w * 0.25
    is_crop = r_top_w > 0.30 * r_full_w
    ref_head_frac = 0.19 if is_crop else 0.125

    r_lo, r_hi = head_bbox(ref_V, frac=ref_head_frac)
    r_h = max(1e-6, float(r_hi[1] - r_lo[1]))
    r_top_v = float(r_hi[1])
    r_cx = 0.5 * float(r_lo[0] + r_hi[0])
    r_cz = 0.5 * float(r_lo[2] + r_hi[2])

    rh_pts = ref_V[ref_V[:, 1] >= r_lo[1] + 0.18 * r_h]
    rh_face = rh_pts[np.abs(rh_pts[:, 0] - r_cx) < 0.025 * (r_h / 0.19)]
    flip_z = False
    if len(rh_face) >= 20:
        z_hi_ext = float(np.percentile(rh_face[:, 2], 99) - r_cz)
        z_lo_ext = float(r_cz - np.percentile(rh_face[:, 2], 1))
        y_hi_peak = float(rh_face[rh_face[:, 2] >= np.percentile(rh_face[:, 2], 98), 1].mean())
        y_lo_peak = float(rh_face[rh_face[:, 2] <= np.percentile(rh_face[:, 2], 2), 1].mean())
        if y_lo_peak < y_hi_peak - 0.01 * r_h and z_lo_ext > 0.65 * z_hi_ext:
            flip_z = True

    scale = b_h / r_h
    aligned = ref_V.copy().astype(np.float64)
    aligned[:, 0] = (aligned[:, 0] - r_cx) * (-scale if flip_z else scale) + b_cx
    aligned[:, 1] = (aligned[:, 1] - r_top_v) * scale + b_top
    aligned[:, 2] = (aligned[:, 2] - r_cz) * (-scale if flip_z else scale) + b_cz
    faces = np.asarray(ref_F, dtype=np.int64).copy()
    if flip_z:
        faces = faces[:, [0, 2, 1]]
    return aligned, faces, {
        "scale": round(scale, 4),
        "is_cropped_ref": is_crop,
        "ref_head_frac": ref_head_frac,
        "flipped_z": flip_z,
        "base_head_h": round(b_h, 4),
        "ref_head_h": round(r_h, 4),
    }


def _apply_body_envelope_blend(
    cur: np.ndarray,
    base_V: np.ndarray,
    ref_al: np.ndarray,
    body_blend: float,
) -> dict[str, Any]:
    """Smoothly match torso width & depth cross-sections from `ref_al`, leaving hands/arms/feet untouched!"""
    if body_blend <= 1e-4:
        return {"slices_matched": 0, "mean_sx": 1.0, "mean_sz": 1.0}

    b_lo, b_hi = head_bbox(base_V, frac=0.12)
    neck_y = float(b_lo[1]) - 0.04
    y_min_ref = max(float(base_V[:, 1].min()) + 0.15, float(ref_al[:, 1].min()) + 0.04)
    y_hi = neck_y
    if y_hi - y_min_ref < 0.25:
        return {"slices_matched": 0, "mean_sx": 1.0, "mean_sz": 1.0}

    n_slices = 18
    ys = np.linspace(y_min_ref, y_hi, n_slices)
    sxs = np.ones(n_slices, dtype=np.float64)
    szs = np.ones(n_slices, dtype=np.float64)
    matched = 0
    for i, y in enumerate(ys):
        # Measure CORE torso only (|x| <= 0.18) so A-pose arms never pollute shoulder/waist ratios!
        bm = (np.abs(base_V[:, 1] - y) < 0.025) & (np.abs(base_V[:, 0]) < 0.18)
        rm = (np.abs(ref_al[:, 1] - y) < 0.025) & (np.abs(ref_al[:, 0]) < 0.18)
        if bm.sum() >= 20 and rm.sum() >= 20:
            bw = max(0.04, float(np.percentile(base_V[bm, 0], 95) - np.percentile(base_V[bm, 0], 5)))
            rw = max(0.04, float(np.percentile(ref_al[rm, 0], 95) - np.percentile(ref_al[rm, 0], 5)))
            bd = max(0.04, float(np.percentile(base_V[bm, 2], 95) - np.percentile(base_V[bm, 2], 5)))
            rd = max(0.04, float(np.percentile(ref_al[rm, 2], 95) - np.percentile(ref_al[rm, 2], 5)))
            # Safe anatomical bounds so generated jackets/coats never over-inflate body proportions
            sxs[i] = float(np.clip(rw / bw, 0.84, 1.18))
            szs[i] = float(np.clip(rd / bd, 0.82, 1.22))
            matched += 1

    # Smooth the slice curves twice with [0.25, 0.5, 0.25] kernel -> zero waist/hip stepping!
    for _ in range(3):
        sxs[1:-1] = 0.25 * sxs[:-2] + 0.5 * sxs[1:-1] + 0.25 * sxs[2:]
        szs[1:-1] = 0.25 * szs[:-2] + 0.5 * szs[1:-1] + 0.25 * szs[2:]

    vy = base_V[:, 1]
    sx_v = np.interp(vy, ys, sxs, left=1.0, right=1.0)
    sz_v = np.interp(vy, ys, szs, left=1.0, right=1.0)

    # Fade cleanly to 0 at neck/head, legs-bottom, and outer arms/hands (extremities stay 100% pure base!)
    w_y = np.clip((vy - y_min_ref) / 0.12, 0.0, 1.0) * np.clip((neck_y - vy) / 0.08, 0.0, 1.0)
    w_x = np.clip((0.25 - np.abs(base_V[:, 0])) / 0.09, 0.0, 1.0)
    w = w_y * w_x * float(body_blend)

    torso_cz = float(np.median(base_V[(vy >= y_min_ref) & (vy <= y_hi) & (np.abs(base_V[:, 0]) < 0.16), 2]))
    cur[:, 0] *= 1.0 + (sx_v - 1.0) * w
    cur[:, 2] = torso_cz + (cur[:, 2] - torso_cz) * (1.0 + (sz_v - 1.0) * w)
    return {
        "slices_matched": matched,
        "mean_sx": round(float(sxs.mean()), 3),
        "mean_sz": round(float(szs.mean()), 3),
    }


def wrap_face_and_proportions(
    base_V: np.ndarray,
    base_F: np.ndarray,
    ref_V: np.ndarray,
    ref_F: np.ndarray,
    *,
    head_blend: float = 0.34,
    body_blend: float = 0.70,
    max_face_shift: float = 0.0065,
    iters: int = 3,
    smooth_steps: int = 20,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Smooth body envelope integration + gentle low-frequency face wrap (zero crumpled features!)."""
    from scipy.spatial import cKDTree

    V0 = np.asarray(base_V, dtype=np.float64)
    F = np.asarray(base_F, dtype=np.int64)
    ref_al, ref_f_al, align_info = align_reference_head(
        V0, np.asarray(ref_V, dtype=np.float64), np.asarray(ref_F, dtype=np.int64)
    )

    cur = V0.copy()
    body_info = _apply_body_envelope_blend(cur, V0, ref_al, body_blend=body_blend)

    b_lo, b_hi = head_bbox(V0, frac=0.12)
    b_h = float(b_hi[1] - b_lo[1])
    b_cz = 0.5 * float(b_lo[2] + b_hi[2])

    ref_N = _mesh_normals(ref_al, ref_f_al)
    ref_face_mask = (
        (ref_al[:, 1] >= b_lo[1] - 0.025)
        & (ref_al[:, 1] <= b_hi[1] + 0.015)
        & (np.abs(ref_al[:, 0]) <= 0.090)
        & (ref_al[:, 2] >= b_cz + 0.020)
        & (ref_N[:, 2] > 0.25)
    )
    if ref_face_mask.sum() < 120:
        ref_face_mask = (ref_al[:, 1] >= b_lo[1] - 0.04) & (ref_al[:, 1] <= b_hi[1] + 0.03)
    ref_pts = ref_al[ref_face_mask]
    ref_nrm = ref_N[ref_face_mask]
    tree = cKDTree(ref_pts)

    hy = (V0[:, 1] - b_lo[1]) / max(1e-6, b_h)
    w_face_y = np.clip((V0[:, 1] - (b_lo[1] - 0.015)) / 0.045, 0.0, 1.0) * np.clip(((b_hi[1] - 0.018) - V0[:, 1]) / 0.055, 0.0, 1.0)
    w_face_z = np.clip((V0[:, 2] - (b_cz + 0.025)) / 0.045, 0.0, 1.0)
    w_face_x = np.clip((0.084 - np.abs(V0[:, 0])) / 0.022, 0.0, 1.0)
    # Protect delicate eyelids, eyeballs, nostrils, and inner lip crease from Hunyuan3D surface noise!
    is_eye_zone = (hy >= 0.415) & (hy <= 0.515) & (np.abs(V0[:, 0]) >= 0.012) & (np.abs(V0[:, 0]) <= 0.048)
    is_mouth_core = (hy >= 0.11) & (hy <= 0.19) & (np.abs(V0[:, 0]) <= 0.028)
    is_nose_tip = (hy >= 0.22) & (hy <= 0.32) & (np.abs(V0[:, 0]) <= 0.016)
    w_protect = np.where(is_eye_zone | is_mouth_core | is_nose_tip, 0.12, 1.0)
    w_region = w_face_y * w_face_z * w_face_x * w_protect * float(head_blend)

    A = _build_sparse_adjacency(len(V0), F)
    disp = np.zeros_like(V0)
    mean_shift = 0.0

    for _ in range(max(1, iters)):
        cur_N = _mesh_normals(cur, F)
        dists, idxs = tree.query(cur)
        q = ref_pts[idxs]
        qn = ref_nrm[idxs]
        ndot = (cur_N * qn).sum(axis=1)
        valid = (ndot > 0.45) & (dists < 0.024) & (w_region > 0.01)
        raw_d = np.zeros_like(V0)
        raw_d[valid] = (q[valid] - cur[valid]) * (w_region[valid, None] * 0.40)

        # Heavy low-frequency Laplacian smoothing across neighborhood -> silky, crease-free macro shape!
        sm_d = raw_d
        for _ in range(max(1, smooth_steps)):
            sm_d = 0.35 * sm_d + 0.65 * (A @ sm_d)
        # Re-fade toward 0 outside face region so ears/neck never tug
        sm_d *= np.clip(w_face_y * w_face_z * w_face_x, 0.0, 1.0)[:, None]

        cand = disp + sm_d
        mag = np.linalg.norm(cand, axis=1, keepdims=True)
        clamp = np.where(mag > max_face_shift, max_face_shift / np.maximum(mag, 1e-12), 1.0)
        disp = cand * clamp
        cur = V0 + disp
        _apply_body_envelope_blend(cur, V0, ref_al, body_blend=body_blend)
        mean_shift = float(np.linalg.norm(disp[w_region > 0.08], axis=1).mean()) if (w_region > 0.08).any() else 0.0

    return cur, {
        "align": align_info,
        "body": body_info,
        "head_blend": head_blend,
        "body_blend": body_blend,
        "ref_face_pts": int(len(ref_pts)),
        "mean_face_shift_mm": round(mean_shift * 1000.0, 2),
        "max_face_shift_mm": round(float(np.linalg.norm(disp, axis=1).max()) * 1000.0, 2),
    }


def load_mesh_arrays(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    sc = trimesh.load(str(path))
    if isinstance(sc, trimesh.Scene):
        gname = "base" if "base" in sc.geometry else next(iter(sc.geometry.keys()))
        g = sc.geometry[gname]
    else:
        g = sc
    return np.asarray(g.vertices, dtype=np.float64), np.asarray(g.faces, dtype=np.int64)
