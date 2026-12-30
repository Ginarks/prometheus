"""Non-Rigid Reference Mesh Wrap (`gintools/mesh_wrap.py`).

Transfers the **unique proportions, jawline, cheekbones, nose, brow, lips, and posture**
from ANY external/generated reference mesh (e.g., Hunyuan3D from a concept image, sculpt,
or scan) onto a clean, rigged, real-handed modular base mesh (MPFB2 / benchmark) —
keeping 100% of the base topology, UVs, rig compatibility, separate eyes, and layers!

Algorithm (zero-ML, fast coarse-to-fine non-rigid ICP + smooth Laplacian regularization):
  1. Detect whether the reference mesh is full-body or cropped waist/bust-up.
  2. Align reference **head frame** directly to the base head frame (handles arbitrary
     Hunyuan3D scale, height, and +Z vs -Z facing automatically!).
  3. Multi-stage smooth non-rigid wrap using `cKDTree` closest-point matching gated by
     surface-normal agreement (so front face only pulls toward front face, never clothing
     or back-of-hair!) followed by sparse Laplacian smoothing of the displacement field
     so topology stays silky-smooth with zero tearing or spiky artifacts.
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
    """Build row-normalized sparse vertex averaging matrix `A` for ultra-fast displacement smoothing."""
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

    # Auto-detect reference head slice (robust for both full-body and cropped waist-up Hunyuan3D!)
    r_tot_h = max(1e-6, float(ref_V[:, 1].max() - ref_V[:, 1].min()))
    # Check width profile near top 15% to estimate whether ref is full-body or upper-body crop
    r_top = float(ref_V[:, 1].max())
    r_full_w = float(ref_V[:, 0].max() - ref_V[:, 0].min())
    top_band = ref_V[ref_V[:, 1] >= r_top - 0.14 * r_tot_h]
    r_top_w = float(top_band[:, 0].max() - top_band[:, 0].min()) if len(top_band) else r_full_w * 0.25
    # Heuristic: if top-14% width > 32% of total width, mesh is waist-up/bust-up crop (bigger head fraction)
    ref_head_frac = 0.19 if (r_top_w > 0.30 * r_full_w) else 0.125

    r_lo, r_hi = head_bbox(ref_V, frac=ref_head_frac)
    r_h = max(1e-6, float(r_hi[1] - r_lo[1]))
    r_top_v = float(r_hi[1])
    r_cx = 0.5 * float(r_lo[0] + r_hi[0])
    r_cz = 0.5 * float(r_lo[2] + r_hi[2])

    # Check whether nose protrudes toward +Z or -Z on the reference head
    rh_pts = ref_V[ref_V[:, 1] >= r_lo[1] + 0.18 * r_h]
    rh_face = rh_pts[np.abs(rh_pts[:, 0] - r_cx) < 0.025 * (r_h / 0.19)]
    flip_z = False
    if len(rh_face) >= 20:
        z_hi_ext = float(np.percentile(rh_face[:, 2], 99) - r_cz)
        z_lo_ext = float(r_cz - np.percentile(rh_face[:, 2], 1))
        # Face nose sticks out farther than flat back of head? Wait: check vertical position of peak protrusion
        # On a real head, nose is at lower-mid height (0.28*h), back of skull is higher (0.60*h)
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
        "ref_head_frac": ref_head_frac,
        "flipped_z": flip_z,
        "base_head_h": round(b_h, 4),
        "ref_head_h": round(r_h, 4),
    }


def wrap_face_and_proportions(
    base_V: np.ndarray,
    base_F: np.ndarray,
    ref_V: np.ndarray,
    ref_F: np.ndarray,
    *,
    head_blend: float = 0.72,
    body_blend: float = 0.0,
    max_face_shift: float = 0.014,
    iters: int = 4,
    smooth_steps: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Coarse-to-fine non-rigid wrap transferring `ref` facial structure onto clean `base`.

    Protects the eyes, inner lips, nostrils, ears, and hair-free silhouette from collapsing
    by gating correspondences with normal agreement + clamping max displacement + smoothing
    the displacement field (never raw vertex projection!) across mesh neighborhoods.
    """
    from scipy.spatial import cKDTree

    V0 = np.asarray(base_V, dtype=np.float64)
    F = np.asarray(base_F, dtype=np.int64)
    ref_al, ref_f_al, align_info = align_reference_head(V0, np.asarray(ref_V, dtype=np.float64), np.asarray(ref_F, dtype=np.int64))

    b_lo, b_hi = head_bbox(V0, frac=0.12)
    b_h = float(b_hi[1] - b_lo[1])
    b_cz = 0.5 * float(b_lo[2] + b_hi[2])

    # Isolate the reference FRONT FACE region (so hair hanging down in Hunyuan3D doesn't warp the cheeks/jaw!)
    ref_N = _mesh_normals(ref_al, ref_f_al)
    ref_face_mask = (
        (ref_al[:, 1] >= b_lo[1] - 0.03)
        & (ref_al[:, 1] <= b_hi[1] + 0.02)
        & (np.abs(ref_al[:, 0]) <= 0.095)
        & (ref_al[:, 2] >= b_cz + 0.015)
        & (ref_N[:, 2] > 0.15)
    )
    if ref_face_mask.sum() < 120:
        ref_face_mask = (ref_al[:, 1] >= b_lo[1] - 0.04) & (ref_al[:, 1] <= b_hi[1] + 0.03)
    ref_pts = ref_al[ref_face_mask]
    ref_nrm = ref_N[ref_face_mask]
    tree = cKDTree(ref_pts)

    # Spatial mask on base mesh: smooth focus on face bone structure (jaw, chin, cheeks, nose, brow, lips)
    hy = (V0[:, 1] - b_lo[1]) / max(1e-6, b_h)
    w_face_y = np.clip((V0[:, 1] - (b_lo[1] - 0.025)) / 0.045, 0.0, 1.0) * np.clip(((b_hi[1] - 0.015) - V0[:, 1]) / 0.055, 0.0, 1.0)
    w_face_z = np.clip((V0[:, 2] - (b_cz + 0.020)) / 0.045, 0.0, 1.0)
    w_face_x = np.clip((0.088 - np.abs(V0[:, 0])) / 0.022, 0.0, 1.0)
    # Protect recessed eyeball socket interiors from collapsing shut against a smooth Hunyuan3D face!
    is_eye_socket = (
        (hy >= 0.435)
        & (hy <= 0.495)
        & (np.abs(V0[:, 0]) >= 0.018)
        & (np.abs(V0[:, 0]) <= 0.042)
        & (V0[:, 2] < b_hi[2] - 0.032)
    )
    w_region = np.where(is_eye_socket, 0.0, w_face_y * w_face_z * w_face_x) * float(head_blend)

    # Optional subtle body silhouette transfer (shoulders / waist / hips)
    if body_blend > 1e-4:
        body_tree = cKDTree(ref_al)
        b_mask = (V0[:, 1] >= b_lo[1] - 0.45) & (V0[:, 1] < b_lo[1] - 0.05) & (np.abs(V0[:, 0]) < 0.24)
    else:
        body_tree = None
        b_mask = None

    A = _build_sparse_adjacency(len(V0), F)
    cur = V0.copy()
    disp = np.zeros_like(V0)
    mean_shift = 0.0

    for it in range(max(1, iters)):
        step_w = 0.55 if it < iters - 1 else 0.70
        cur_N = _mesh_normals(cur, F)
        dists, idxs = tree.query(cur)
        q = ref_pts[idxs]
        qn = ref_nrm[idxs]
        # Reject wrong-side or far-away matches (normal dot > 0.35 & dist < 0.032m)
        ndot = (cur_N * qn).sum(axis=1)
        valid = (ndot > 0.35) & (dists < 0.032) & (w_region > 0.01)
        raw_d = np.zeros_like(V0)
        # Move smoothly mostly along surface normal + gentle tangential slide for silhouette match
        raw_d[valid] = (q[valid] - cur[valid]) * (w_region[valid, None] * step_w)

        if body_tree is not None and b_mask is not None and b_mask.any():
            bd, bi = body_tree.query(cur[b_mask])
            bok = bd < 0.035
            b_idx = np.where(b_mask)[0][bok]
            raw_d[b_idx] += (ref_al[bi[bok]] - cur[b_idx]) * (0.35 * float(body_blend))

        # Smooth displacement field over mesh neighborhoods so clean topology NEVER pinches or creases!
        sm_d = raw_d
        for _ in range(max(1, smooth_steps)):
            sm_d = 0.45 * sm_d + 0.55 * (A @ sm_d)
        # Accumulate and clamp total shift per vertex to preserve anatomical integrity
        cand_disp = disp + sm_d
        mag = np.linalg.norm(cand_disp, axis=1, keepdims=True)
        clamp = np.where(mag > max_face_shift, max_face_shift / np.maximum(mag, 1e-12), 1.0)
        disp = cand_disp * clamp
        cur = V0 + disp
        mean_shift = float(np.linalg.norm(disp[w_region > 0.2], axis=1).mean()) if (w_region > 0.2).any() else 0.0

    # Gentle final symmetry polish? NO — keep subtle organic asymmetry from the real generated face!
    return cur, {
        "align": align_info,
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
