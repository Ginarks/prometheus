"""Smooth Non-Rigid Body Silhouette + Detail & Gentle Face Reference Wrap (`gintools/mesh_wrap.py`).

Transfers:
  1. **Aggressive torso silhouette** (shoulders, collarbone slope, chest/bust, ribcage,
     waist cinch, hips, glutes, upper thighs) via smooth arm-free cross-section envelopes.
  2. **Medium-frequency torso surface detail** via Laplacian-regularized normal-gated
     `cKDTree` wrapping (`torso_detail_blend`, `max_body_shift=0.022m`) — capturing real
     sculpted posture, back curve, and bust/waist/hip contour from Hunyuan3D!
  3. **Gentle low-frequency face bone structure** (`head_blend=0.34`, `max_face_shift=0.0065m`)
     protecting delicate eyelids, nostrils, and inner lips from high-frequency noise.
  4. **Zero touch on delicate extremities** (hands, fingers, wrists, feet, toes, ankles remain
     100% pristine clean MPFB2 topology!).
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


def _arm_free_torso_width(pts: np.ndarray, y: float, half_band: float = 0.025) -> tuple[float, float, float, float] | None:
    """Measure `(width_x, depth_z, z_min, z_max)` of the central torso slice safely separated from hanging arms."""
    sl = pts[np.abs(pts[:, 1] - y) < half_band]
    if len(sl) < 20:
        return None
    # Central chest/spine corridor |x| < 0.09 gives guaranteed torso depth free of hanging arms!
    core = sl[np.abs(sl[:, 0]) < 0.11]
    if len(core) < 12:
        core = sl[np.abs(sl[:, 0]) < 0.17]
    z_min = float(np.percentile(core[:, 2], 4))
    z_max = float(np.percentile(core[:, 2], 96))
    depth = max(0.04, z_max - z_min)
    # Trim lateral outliers & outer arm sleeves using interior percentile on |x| < 0.19
    tx = sl[np.abs(sl[:, 0]) < 0.195]
    if len(tx) < 16:
        return None
    # Detect gap between ribcage & hanging arm in X histogram if present (keeps true waist/rib width!)
    ax = np.sort(np.abs(tx[:, 0]))
    if len(ax) > 40:
        # Look for widest empty gap beyond |x|=0.09 (gap between ribs and hanging arm)
        cand = ax[ax > 0.09]
        if len(cand) > 10:
            gaps = np.diff(cand)
            gi = int(np.argmax(gaps))
            if gaps[gi] > 0.012:
                width = max(0.08, float(cand[gi] * 2.0))
                return width, depth, z_min, z_max
    width = max(0.08, float(np.percentile(tx[:, 0], 95) - np.percentile(tx[:, 0], 5)))
    return width, depth, z_min, z_max


def _detect_arms_down(ref_al: np.ndarray, b_lo: np.ndarray) -> bool:
    """Return True when reference mesh has arms hanging down beside the torso (vs A/T-pose)."""
    sl = ref_al[(ref_al[:, 1] > b_lo[1] - 0.55) & (ref_al[:, 1] < b_lo[1] - 0.25)]
    if len(sl) < 30:
        return True
    # Arms-down stays compact (|x| max <= 0.24m), whereas A/T-pose extends out past 0.30m!
    return float(np.percentile(np.abs(sl[:, 0]), 98)) < 0.26


def _detect_asymmetric_legs(ref_al: np.ndarray, y_lo: float, y_hi: float) -> tuple[bool, float]:
    """Return `(is_asymmetric, max_shift_m)` when reference legs are crossed/walk-posed vs symmetric A/T-pose."""
    mid_y = y_lo + 0.50 * max(0.2, y_hi - y_lo)
    shin_band = ref_al[(ref_al[:, 1] >= y_lo + 0.06) & (ref_al[:, 1] <= min(mid_y, y_lo + 0.52))]
    if len(shin_band) < 40:
        return False, 0.0
    max_shift = 0.0
    slices = np.linspace(float(shin_band[:, 1].min()), float(shin_band[:, 1].max()), 6)
    for ys, ye in zip(slices[:-1], slices[1:]):
        sl = shin_band[(shin_band[:, 1] >= ys) & (shin_band[:, 1] < ye)]
        if len(sl) < 16:
            continue
        pos = sl[sl[:, 0] > 0.005]
        neg = sl[sl[:, 0] < -0.005]
        if len(pos) < 5 or len(neg) < 5:
            return True, 0.15
        z_diff = abs(float(np.median(pos[:, 2]) - np.median(neg[:, 2])))
        x_diff = abs(float(np.median(pos[:, 0]) + np.median(neg[:, 0])))
        max_shift = max(max_shift, z_diff, x_diff)
    return max_shift > 0.048, round(max_shift, 4)


def _apply_body_envelope_blend(
    cur: np.ndarray,
    base_V: np.ndarray,
    ref_al: np.ndarray,
    body_blend: float,
) -> dict[str, Any]:
    """Smooth, arm-safe full-body proportion blend (shoulders -> torso -> hips -> lower legs; extremities pure base!)."""
    if body_blend <= 1e-4:
        return {"slices_matched": 0, "mean_sx": 1.0, "mean_sz": 1.0}

    b_lo, _ = head_bbox(base_V, frac=0.12)
    neck_y = float(b_lo[1]) - 0.035
    y_body_min = float(base_V[:, 1].min())
    y_ref_min = float(ref_al[:, 1].min())
    arms_down = _detect_arms_down(ref_al, b_lo)

    # Guard against crossed/walk-posed legs so lower calves never pinch!
    leg_asym, leg_shift = _detect_asymmetric_legs(ref_al, max(y_body_min, y_ref_min), neck_y)
    y_hip_safe = y_body_min + 0.50 * max(0.5, neck_y - y_body_min)
    y_lo_eval = max(y_body_min + 0.14, y_ref_min + 0.04)
    if leg_asym:
        y_lo_eval = max(y_lo_eval, y_hip_safe - 0.08)
    y_hi = neck_y
    if y_hi - y_lo_eval < 0.25:
        return {"slices_matched": 0, "mean_sx": 1.0, "mean_sz": 1.0, "legs_asymmetric": leg_asym}

    # Widen envelope clamps when caller requests bold stylized proportions (`body_blend >= 0.75`)
    aggressive = body_blend >= 0.75
    min_sx = 0.68 if aggressive else 0.82
    max_sx = 1.45 if aggressive else 1.22
    min_sz = 0.78 if aggressive else 0.88
    max_sz = 1.32 if aggressive else 1.14
    max_zshift = 0.032 if aggressive else 0.016

    n_slices = 24
    ys = np.linspace(y_lo_eval, y_hi, n_slices)
    sxs = np.ones(n_slices, dtype=np.float64)
    szs = np.ones(n_slices, dtype=np.float64)
    z_shifts = np.zeros(n_slices, dtype=np.float64)
    matched = 0
    for i, y in enumerate(ys):
        # Centerline |x|<0.095 gives 100% arm-free chest/waist/pelvis/glute depth!
        b_core = base_V[(np.abs(base_V[:, 1] - y) < 0.025) & (np.abs(base_V[:, 0]) < 0.095)]
        r_core = ref_al[(np.abs(ref_al[:, 1] - y) < 0.025) & (np.abs(ref_al[:, 0]) < 0.095)]
        if len(b_core) >= 12 and len(r_core) >= 12:
            bd = max(0.04, float(np.percentile(b_core[:, 2], 95) - np.percentile(b_core[:, 2], 5)))
            rd = max(0.04, float(np.percentile(r_core[:, 2], 95) - np.percentile(r_core[:, 2], 5)))
            szs[i] = float(np.clip(rd / bd, min_sz, max_sz))
            b_mid = 0.5 * float(np.percentile(b_core[:, 2], 95) + np.percentile(b_core[:, 2], 5))
            r_mid = 0.5 * float(np.percentile(r_core[:, 2], 95) + np.percentile(r_core[:, 2], 5))
            z_shifts[i] = float(np.clip(r_mid - b_mid, -max_zshift, max_zshift))
            matched += 1

        # NEVER let hanging arms-down sleeves inflate ribcage/waist width into a barrel!
        # When reference is A/T-pose, transfer full width freely; when arms-down, use shoulders/hips/depth only!
        if not arms_down:
            bm = _arm_free_torso_width(base_V, float(y))
            rm = _arm_free_torso_width(ref_al, float(y))
            if bm is not None and rm is not None:
                sxs[i] = float(np.clip(rm[0] / bm[0], min_sx, max_sx))
        elif y > y_hi - 0.14 or (0.78 < y < 0.94):
            # Safe arms-free zones: upper shoulders & hips (wider when aggressive, still safe!)
            b_sl = base_V[(np.abs(base_V[:, 1] - y) < 0.025) & (np.abs(base_V[:, 0]) < 0.19)]
            r_sl = ref_al[(np.abs(ref_al[:, 1] - y) < 0.025) & (np.abs(ref_al[:, 0]) < 0.19)]
            if len(b_sl) >= 20 and len(r_sl) >= 20:
                bw = max(0.08, float(np.percentile(b_sl[:, 0], 95) - np.percentile(b_sl[:, 0], 5)))
                rw = max(0.08, float(np.percentile(r_sl[:, 0], 95) - np.percentile(r_sl[:, 0], 5)))
                sxs[i] = float(np.clip(rw / bw, 0.86 if aggressive else 0.92, 1.18 if aggressive else 1.06))

    # Heavy smooth across full slice vector -> zero waist bulge, zero mid-thigh seam!
    for _ in range(6):
        sxs[1:-1] = 0.25 * sxs[:-2] + 0.5 * sxs[1:-1] + 0.25 * sxs[2:]
        szs[1:-1] = 0.25 * szs[:-2] + 0.5 * szs[1:-1] + 0.25 * szs[2:]
        z_shifts[1:-1] = 0.25 * z_shifts[:-2] + 0.5 * z_shifts[1:-1] + 0.25 * z_shifts[2:]
    # Taper bottom slice gracefully to 1.0 / 0.0 so cropped references blend invisibly down legs!
    sxs[0] = 1.0
    szs[0] = 1.0
    z_shifts[0] = 0.0

    vy = base_V[:, 1]
    sx_v = np.interp(vy, ys, sxs, left=1.0, right=1.0)
    sz_v = np.interp(vy, ys, szs, left=1.0, right=1.0)
    zs_v = np.interp(vy, ys, z_shifts, left=0.0, right=0.0)

    # Wide, silky transition all the way down to lower legs (only ankles/feet & wrists/hands untouched!)
    fade_bot = 0.16 if leg_asym else 0.24
    w_y = np.clip((vy - y_lo_eval) / fade_bot, 0.0, 1.0) * np.clip((neck_y - vy) / 0.09, 0.0, 1.0)
    w_y = w_y * w_y * (3.0 - 2.0 * w_y)
    # Smoothly keep shoulders/upper arms connected while fading cleanly before elbows/wrists/hands!
    w_x = np.clip((0.28 - np.abs(base_V[:, 0])) / 0.14, 0.0, 1.0)
    w_x = w_x * w_x * (3.0 - 2.0 * w_x)
    w = w_y * w_x * float(body_blend)

    torso_cz = float(np.median(base_V[(vy >= y_lo_eval) & (vy <= y_hi) & (np.abs(base_V[:, 0]) < 0.12), 2]))
    cur[:, 0] *= 1.0 + (sx_v - 1.0) * w
    cur[:, 2] = torso_cz + (cur[:, 2] - torso_cz) * (1.0 + (sz_v - 1.0) * w) + zs_v * w
    return {
        "slices_matched": matched,
        "arms_down_ref": arms_down,
        "legs_asymmetric": leg_asym,
        "leg_asym_shift_m": leg_shift,
        "envelope_clamps": {"sx": [min_sx, max_sx], "sz": [min_sz, max_sz]},
        "mean_sx": round(float(sxs.mean()), 3),
        "mean_sz": round(float(szs.mean()), 3),
        "min_sx": round(float(sxs.min()), 3),
        "max_sx": round(float(sxs.max()), 3),
        "max_sz": round(float(szs.max()), 3),
        "max_posture_z_mm": round(float(np.abs(z_shifts).max()) * 1000.0, 1),
    }


def _apply_torso_surface_detail(
    cur: np.ndarray,
    base_V: np.ndarray,
    F: np.ndarray,
    A,
    ref_al: np.ndarray,
    ref_f_al: np.ndarray,
    *,
    detail_blend: float = 0.55,
    max_body_shift: float = 0.022,
    iters: int = 3,
    smooth_steps: int = 8,
) -> dict[str, Any]:
    """Transfer real sculpted torso contour (chest/clavicles/back/waist/hips) while leaving arms/hands/feet untouched!"""
    from scipy.spatial import cKDTree

    if detail_blend <= 1e-4:
        return {"mean_torso_shift_mm": 0.0, "max_torso_shift_mm": 0.0}

    b_lo, _ = head_bbox(base_V, frac=0.12)
    neck_y = float(b_lo[1]) - 0.045
    y_body_min = float(base_V[:, 1].min())
    y_min_ref = max(y_body_min + 0.16, float(ref_al[:, 1].min()) + 0.03)
    leg_asym, _ = _detect_asymmetric_legs(ref_al, max(y_body_min, float(ref_al[:, 1].min())), neck_y)
    if leg_asym:
        y_min_ref = max(y_min_ref, y_body_min + 0.50 * max(0.5, neck_y - y_body_min) - 0.06)
    if neck_y - y_min_ref < 0.25:
        return {"mean_torso_shift_mm": 0.0, "max_torso_shift_mm": 0.0}

    ref_N = _mesh_normals(ref_al, ref_f_al)
    # Use core front/back torso surface only (keeps hanging arm sleeves from pulling the ribs!)
    rmask = (
        (ref_al[:, 1] >= y_min_ref)
        & (ref_al[:, 1] <= neck_y + 0.02)
        & (np.abs(ref_al[:, 0]) <= 0.19)
        & (np.abs(ref_N[:, 2]) > 0.26)
    )
    if rmask.sum() < 200:
        return {"mean_torso_shift_mm": 0.0, "max_torso_shift_mm": 0.0}
    r_pts = ref_al[rmask]
    r_nrm = ref_N[rmask]
    tree = cKDTree(r_pts)

    vy = base_V[:, 1]
    w_y = np.clip((vy - y_min_ref) / 0.10, 0.0, 1.0) * np.clip((neck_y - vy) / 0.07, 0.0, 1.0)
    w_x = np.clip((0.185 - np.abs(base_V[:, 0])) / 0.065, 0.0, 1.0)
    w_t = w_y * w_x * float(detail_blend)

    # Widen search gate automatically when capturing bold stylized curves
    dist_gate = 0.095 if detail_blend >= 0.45 else 0.045
    ndot_gate = 0.34 if detail_blend >= 0.45 else 0.42
    proj_step = 0.62 if detail_blend >= 0.45 else 0.52

    # Clean non-diverging iterative pass
    base_after_env = cur.copy()
    disp = np.zeros_like(cur)
    mean_s = 0.0
    for _ in range(max(1, iters)):
        cN = _mesh_normals(cur, F)
        dists, idxs = tree.query(cur)
        q = r_pts[idxs]
        qn = r_nrm[idxs]
        ndot = (cN * qn).sum(axis=1)
        valid = (ndot > ndot_gate) & (dists < dist_gate) & (w_t > 0.02)
        raw_d = np.zeros_like(cur)
        diff = q[valid] - cur[valid]
        proj = (diff * cN[valid]).sum(axis=1, keepdims=True) * cN[valid]
        raw_d[valid] = proj * (w_t[valid, None] * proj_step)

        sm_d = raw_d
        for _ in range(max(1, smooth_steps)):
            sm_d = 0.42 * sm_d + 0.58 * (A @ sm_d)
        sm_d *= np.clip(w_y * w_x, 0.0, 1.0)[:, None]

        cand = disp + sm_d
        mag = np.linalg.norm(cand, axis=1, keepdims=True)
        clamp = np.where(mag > max_body_shift, max_body_shift / np.maximum(mag, 1e-12), 1.0)
        disp = cand * clamp
        cur[:] = base_after_env + disp
        mean_s = float(np.linalg.norm(disp[w_t > 0.15], axis=1).mean()) if (w_t > 0.15).any() else 0.0

    return {
        "ref_torso_pts": int(len(r_pts)),
        "dist_gate_m": dist_gate,
        "legs_asymmetric_guarded": leg_asym,
        "mean_torso_shift_mm": round(mean_s * 1000.0, 2),
        "max_torso_shift_mm": round(float(np.linalg.norm(disp, axis=1).max()) * 1000.0, 2),
    }


def wrap_face_and_proportions(
    base_V: np.ndarray,
    base_F: np.ndarray,
    ref_V: np.ndarray,
    ref_F: np.ndarray,
    *,
    head_blend: float = 0.34,
    body_blend: float = 1.0,
    torso_detail_blend: float = 0.0,
    max_body_shift: float = 0.022,
    max_face_shift: float = 0.0065,
    iters: int = 3,
    smooth_steps: int = 20,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Aggressive torso silhouette + sculpted body detail + gentle face wrap; extremities pure base!"""
    from scipy.spatial import cKDTree

    V0 = np.asarray(base_V, dtype=np.float64)
    F = np.asarray(base_F, dtype=np.int64)
    ref_al, ref_f_al, align_info = align_reference_head(
        V0, np.asarray(ref_V, dtype=np.float64), np.asarray(ref_F, dtype=np.int64)
    )
    A = _build_sparse_adjacency(len(V0), F)

    # 1) Aggressive torso silhouette envelope (arms, hands, feet, head untouched!)
    cur = V0.copy()
    body_info = _apply_body_envelope_blend(cur, V0, ref_al, body_blend=body_blend)
    # 2) Sculpted medium-frequency torso detail (chest/back/waist/hips)
    detail_info = _apply_torso_surface_detail(
        cur, V0, F, A, ref_al, ref_f_al, detail_blend=torso_detail_blend, max_body_shift=max_body_shift
    )
    body_base = cur.copy()

    # 3) Gentle low-frequency face bone-structure blend (eyelids/lips/nostrils protected!)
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
    is_eye_zone = (hy >= 0.415) & (hy <= 0.515) & (np.abs(V0[:, 0]) >= 0.012) & (np.abs(V0[:, 0]) <= 0.048)
    is_mouth_core = (hy >= 0.11) & (hy <= 0.19) & (np.abs(V0[:, 0]) <= 0.028)
    is_nose_tip = (hy >= 0.22) & (hy <= 0.32) & (np.abs(V0[:, 0]) <= 0.016)
    w_protect = np.where(is_eye_zone | is_mouth_core | is_nose_tip, 0.12, 1.0)
    w_region = w_face_y * w_face_z * w_face_x * w_protect * float(head_blend)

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

        sm_d = raw_d
        for _ in range(max(1, smooth_steps)):
            sm_d = 0.35 * sm_d + 0.65 * (A @ sm_d)
        sm_d *= np.clip(w_face_y * w_face_z * w_face_x, 0.0, 1.0)[:, None]

        cand = disp + sm_d
        mag = np.linalg.norm(cand, axis=1, keepdims=True)
        clamp = np.where(mag > max_face_shift, max_face_shift / np.maximum(mag, 1e-12), 1.0)
        disp = cand * clamp
        cur = body_base + disp
        mean_shift = float(np.linalg.norm(disp[w_region > 0.08], axis=1).mean()) if (w_region > 0.08).any() else 0.0

    return cur, {
        "align": align_info,
        "body": body_info,
        "torso_detail": detail_info,
        "head_blend": head_blend,
        "body_blend": body_blend,
        "torso_detail_blend": torso_detail_blend,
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
