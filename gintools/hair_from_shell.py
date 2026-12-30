"""Hunyuan3D Hair-Shell -> Layered Alpha Hair-Card Groom (`gintools/hair_from_shell.py`).

Inspired by `baitouwuya/any-hair` & `hyz317/HairDeck`:
Takes ANY generated Hunyuan3D character GLB (from a concept image), automatically extracts
its **exact 3D hairstyle volume shell** (crown + parting + waves + bob/ponytail hem), and
fills that exact volume with silky, whisper-fine soft-`BLEND` layered `HairCards` rooted on
the clean MPFB2 scalp — keeping zero blocky polygons, zero bald spots, zero throat pokes,
and 100% modular separation!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from gintools.clump_hair import BodyColliders, _norm, _project_tangent, build_scalp_underlay
from gintools.hair_card_atlas import (
    MeshScalpCollider,
    _ribbon_from_guide,
    bake_hair_card_atlas,
)
from gintools.hair_cards import head_bbox
from gintools.mesh_wrap import _mesh_normals, align_reference_head


def _sample_vertex_rgb(mesh: Any) -> np.ndarray | None:
    """Sample vertex RGB `[0..1]` from a trimesh's `baseColorTexture` via UV coordinates."""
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
    """Extract the aligned 3D hair volume shell `(pts, normals, mean_rgb, info)` from `ref_glb`."""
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
        (r_al[:, 1] >= b_lo[1] - 0.16)
        & (r_al[:, 1] <= b_hi[1] + 0.055)
        & (np.abs(r_al[:, 0]) < 0.145)
    )
    d_base, _ = tree.query(r_al[hz])
    pts = r_al[hz]
    nrms = rN[hz]
    is_not_face = ~(
        (pts[:, 2] > b_cz + 0.045)
        & (pts[:, 1] < b_hi[1] - 0.050)
        & (np.abs(pts[:, 0]) < 0.066)
    )

    if rgb is not None:
        h_rgb = rgb[hz]
        crown = (r_al[:, 1] > b_hi[1] - 0.045) & (np.abs(r_al[:, 0]) < 0.060)
        ref_col = np.median(rgb[crown], axis=0) if crown.sum() >= 10 else np.array([0.20, 0.13, 0.09])
        cd = np.linalg.norm(h_rgb - ref_col[None, :], axis=1)
        keep = is_not_face & (cd < 0.28) & ((d_base > 0.004) | (pts[:, 1] > b_hi[1] - 0.060))
        mean_rgb = h_rgb[keep].mean(axis=0) if keep.any() else ref_col
    else:
        ref_col = np.array([0.22, 0.14, 0.10])
        keep = is_not_face & (d_base > 0.009)
        mean_rgb = ref_col

    shell_p = pts[keep]
    shell_n = nrms[keep]
    # Prune tiny isolated shoulder specks outside the main hair volume envelope
    if len(shell_p) >= 200:
        med_x = float(np.median(shell_p[:, 0]))
        x_lim = max(0.115, float(np.percentile(np.abs(shell_p[:, 0] - med_x), 98)) * 1.04)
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


def build_hair_cards_from_shell(
    base_V: np.ndarray,
    base_F: np.ndarray,
    shell_pts: np.ndarray,
    shell_nrms: np.ndarray,
    *,
    color: str = "chestnut",
    n_cards: int = 1200,
    n_pts: int = 14,
    card_width: float = 0.020,
    seed: int = 17,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray], dict[str, Any]]:
    """Fill an extracted Hunyuan3D hair shell with whisper-fine layered alpha hair cards."""
    from scipy.spatial import cKDTree

    V = np.asarray(base_V, dtype=np.float64)
    F = np.asarray(base_F, dtype=np.int64)
    head_lo, head_hi = head_bbox(V, frac=0.12)
    colliders = BodyColliders.from_mesh(V, head_lo, head_hi)
    scalp_col = MeshScalpCollider(V, F, head_lo, head_hi, base_col=colliders)
    head_c = scalp_col.head_c

    cap_v, cap_f = build_scalp_underlay(V, F, head_lo, head_hi, colliders, offset=0.0005)
    shell_tree = cKDTree(shell_pts)
    shell_y_top = float(shell_pts[:, 1].max())
    shell_y_bot = float(np.percentile(shell_pts[:, 1], 1.5))
    shell_span_y = max(0.08, shell_y_top - shell_y_bot)

    # Bias root sampling toward upper 75% (especially dense crown & mid-shell!) so EVERY card drapes cleanly down
    rel_y = np.clip((shell_pts[:, 1] - shell_y_bot) / shell_span_y, 0.0, 1.0)
    is_top = shell_pts[:, 1] > shell_y_top - 0.065
    prob = np.where(rel_y > 0.22, 0.35 + 1.45 * (rel_y ** 1.15), 0.04)
    prob = np.where(is_top, prob * 1.9, prob)
    prob /= prob.sum()

    rng = np.random.default_rng(seed)
    all_v, all_f, all_uv, all_n = [], [], [], []
    off = 0

    for c in range(n_cards):
        is_outer = (c >= int(n_cards * 0.48))
        ri = int(rng.choice(len(shell_pts), p=prob))
        root = shell_pts[ri].copy()
        rnrm = _norm(shell_nrms[ri], (0.0, 1.0, 0.0))
        if float(np.dot(rnrm, root - head_c)) < 0.0:
            rnrm = -rnrm

        # Follow the shell's EXACT vertical curve & wave down toward the hairstyle hem!
        rem_drop = max(0.055, float(root[1] - shell_y_bot))
        lock_len = rem_drop * float(rng.uniform(0.84, 1.12))
        if root[1] > shell_y_top - 0.045:
            # Crown parting wisps curve cleanly outward across the apex before dropping down the sides/back!
            lock_len = min(shell_span_y * 0.92, lock_len)
        step = lock_len / max(1, n_pts - 1)
        part_soft = float(np.tanh(float(root[0]) / 0.020))

        # Slight outward layer offset so inner cards fill dense volume & outer cards add airy wispy depth
        layer_off = float(rng.uniform(0.001, 0.006)) if is_outer else float(rng.uniform(-0.004, 0.001))
        cur = root + rnrm * layer_off
        cur = scalp_col.push_out(cur, pad=(0.0022 if is_outer else 0.0010))

        guide = [cur.copy()]
        vel = _norm(np.array([part_soft * 0.16, -0.94, -0.10], dtype=np.float64))
        wave_ph = float(rng.uniform(0.0, 2.0 * np.pi))
        wave_amp = float(rng.uniform(0.0015, 0.0045)) if is_outer else float(rng.uniform(0.0005, 0.0020))

        for i in range(1, n_pts):
            t = i / max(1, n_pts - 1)
            # Step gently downward along gravity + slight lateral parting near the crown
            lat_push = (1.0 - t) * (1.0 - t) * 0.45 * part_soft
            cand = cur + vel * step + np.array([lat_push * step, -0.35 * step, 0.0])
            # Pull strongly onto the REAL extracted Hunyuan3D hair shell surface -> EXACT volume & bob flare!
            dist, s_idx = shell_tree.query(cand)
            sp = shell_pts[s_idx]
            sn = _norm(shell_nrms[s_idx], rnrm)
            if float(np.dot(sn, sp - head_c)) < 0.0:
                sn = -sn
            # Only snap when near the shell (at bottom hem let tips feather softly downward!)
            snap_w = 0.68 if (cand[1] > shell_y_bot + 0.015 and dist < 0.045) else 0.18
            target_p = sp + sn * (layer_off + wave_amp * np.sin(wave_ph + t * 5.2))
            nxt = cand * (1.0 - snap_w) + target_p * snap_w
            nxt[1] = min(nxt[1], cur[1] - 0.002)
            # Never poke into bare face, eyes, ears, or front neck!
            nxt = scalp_col.push_out(nxt, pad=(0.0024 if is_outer else 0.0012))
            vel = _norm((nxt - cur) * 0.72 + vel * 0.28, (0.0, -1.0, 0.0))
            cur = nxt
            guide.append(cur.copy())

        guide_arr = np.asarray(guide, dtype=np.float64)
        # Denoise guide curve softly (2 passes) so cards drape like silk!
        if len(guide_arr) >= 5:
            for _ in range(2):
                guide_arr[1:-1] = 0.24 * guide_arr[:-2] + 0.52 * guide_arr[1:-1] + 0.24 * guide_arr[2:]
        for i in range(len(guide_arr)):
            guide_arr[i] = scalp_col.push_out(guide_arr[i], pad=(0.0022 if is_outer else 0.0010))

        t_dir = _norm(guide_arr[min(2, len(guide_arr) - 1)] - guide_arr[0], (0.0, -1.0, 0.0))
        width_dir = _norm(_project_tangent(np.cross(t_dir, rnrm), t_dir), (1.0, 0.0, 0.0))
        strip_idx = int(rng.choice([2, 3])) if is_outer else int(rng.choice([0, 1]))
        cw = card_width * float(rng.uniform(0.82, 1.32)) * (0.90 if is_outer else 1.18)
        v, f, uv, vn = _ribbon_from_guide(
            guide_arr,
            width_dir,
            cw,
            strip_idx,
            head_c=head_c,
            arch_cup=(0.0040 if is_outer else 0.0028),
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
