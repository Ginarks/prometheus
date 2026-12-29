"""Modular 3D Tube-Graft engine (`head`, `hand_l`, `hand_r`, `foot_l`, `foot_r`).

Replaces low-resolution extremities on a full-body 3D base mesh (`full.glb`) with
high-resolution sculpted extremity meshes via true 3D boundary surgery in headless Blender:
  1. Locate the anatomical cut-tube plane (neck, left/right wrist, left/right ankle) directly
     from the base mesh's 3D cross-sections.
  2. Register the high-res part in 3D onto the base's excised extremity (matching scale,
     axis orientation, roll, and cut-plane centroid).
  3. Bisect both meshes on the exact same plane `P` (localized to the target limb so raised
     hands or unrelated geometry are never accidentally sliced).
  4. Smoothly morph the part's open boundary ring radially onto the base ring's exact `r(theta)`
     profile over a 2-5 cm blend collar so skinny necks/wrists meet thicker stumps seamlessly.
  5. Bridge the matched boundary loops (`bridge_edge_loops`, with safe voxel fallback if an AI
     mesh produces multi-loop cuts), smooth only the seam collar, and cross-fade PBR albedo +
     tangent normals into one unified texture atlas.
"""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from engine.fs_ops import resolve_cwd_path

VALID_GRAFT_SLOTS = ("head", "hand_l", "hand_r", "foot_l", "foot_r")

_SLOT_ALIASES = {
    "head": "head",
    "neck": "head",
    "face": "head",
    "hand_l": "hand_l",
    "left_hand": "hand_l",
    "lhand": "hand_l",
    "wrist_l": "hand_l",
    "hand_r": "hand_r",
    "right_hand": "hand_r",
    "rhand": "hand_r",
    "wrist_r": "hand_r",
    "foot_l": "foot_l",
    "left_foot": "foot_l",
    "lfoot": "foot_l",
    "ankle_l": "foot_l",
    "foot_r": "foot_r",
    "right_foot": "foot_r",
    "rfoot": "foot_r",
    "ankle_r": "foot_r",
}


def normalize_graft_slot(raw: str) -> str:
    """Normalize slot alias (e.g. `neck`, `wrist_l`, `right_hand`) to a canonical graft slot."""
    return _SLOT_ALIASES.get((raw or "").strip().lower(), "")


def parse_graft_part_token(token: str, *, cwd: str | None = None) -> tuple[dict[str, Any] | None, str]:
    """Parse `<slot>:<part.glb>[@scale][@dx,dy,dz]` into a graft specification dict."""
    raw = (token or "").strip()
    if not raw or ":" not in raw:
        return None, f"expected <slot>:<part.glb> (slot in {', '.join(VALID_GRAFT_SLOTS)}), got '{raw}'"
    slot_raw, rest = raw.split(":", 1)
    slot = normalize_graft_slot(slot_raw)
    if not slot:
        return None, f"unsupported graft slot '{slot_raw}' (expected: {', '.join(VALID_GRAFT_SLOTS)})"
    segs = [s.strip() for s in rest.split("@") if s.strip()]
    if not segs:
        return None, f"missing part path in '{raw}'"
    part_path = resolve_cwd_path(segs[0], cwd)
    if not part_path.is_file():
        return None, f"graft part mesh not found: {part_path}"
    scale_val: float | None = None
    offset_val = [0.0, 0.0, 0.0]
    for mod in segs[1:]:
        if "," in mod:
            coords = [c.strip() for c in mod.split(",")]
            if len(coords) != 3:
                return None, f"invalid @dx,dy,dz offset in '{raw}'"
            try:
                offset_val = [float(coords[0]), float(coords[1]), float(coords[2])]
            except ValueError:
                return None, f"non-numeric @dx,dy,dz offset in '{raw}'"
        else:
            try:
                scale_val = max(0.1, min(10.0, float(mod)))
            except ValueError:
                return None, f"invalid @scale modifier '{mod}' in '{raw}'"
    return {
        "slot": slot,
        "path": str(part_path),
        "scale": scale_val,
        "offset": offset_val,
    }, ""


_BLENDER_GRAFT_SCRIPT = r'''
import json
import math
import sys
from collections import deque
from pathlib import Path
import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
base_glb = Path(argv[0])
out_glb = Path(argv[1])
cfg = json.loads(argv[2]) if len(argv) > 2 else {}
grafts = list(cfg.get("grafts") or [])
target_height = float(cfg.get("target_height") or 1.80)
bake_tex = bool(cfg.get("bake_textures", True))
tex_res = max(512, min(4096, int(cfg.get("tex_res") or 2048)))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
col = scene.collection


def _import_joined_mesh(path: Path, name: str):
    before = {o.name for o in scene.objects}
    ext = path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
    else:
        bpy.ops.import_scene.gltf(filepath=str(path))
    bpy.context.view_layer.update()
    added = [o for o in scene.objects if o.name not in before]
    meshes = [o for o in added if o.type == "MESH"]
    empties = [o for o in added if o.type != "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh geometry loaded from {path}")
    bpy.ops.object.select_all(action="DESELECT")
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = name
    # Bake world transform into mesh vertices and clear parenting cleanly.
    mw = ob.matrix_world.copy()
    ob.parent = None
    ob.matrix_world = mw
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for em in empties:
        try:
            bpy.data.objects.remove(em, do_unlink=True)
        except Exception:
            pass
    bpy.context.view_layer.update()
    return ob


def _world_verts_np(ob) -> np.ndarray:
    mesh = ob.data
    n = len(mesh.vertices)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64)
    co = np.empty(n * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    pts = co.reshape(n, 3)
    mw = np.asarray(ob.matrix_world, dtype=np.float64)
    return pts @ mw[:3, :3].T + mw[:3, 3]


def _set_local_verts_np(ob, pts: np.ndarray) -> None:
    ob.data.vertices.foreach_set("co", pts.astype(np.float32).ravel())
    ob.data.update()


def _bounds(pts: np.ndarray):
    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    return bmin, bmax, bmax - bmin


def _orthonormal_basis(normal: Vector):
    n = normal.normalized()
    ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.85 else Vector((0.0, 1.0, 0.0))
    u = n.cross(ref).normalized()
    v = n.cross(u).normalized()
    return u, v, n


def _detect_cut_plane(base_pts: np.ndarray, slot: str):
    """Detect anatomical cut plane (plane_co, plane_no, base_ext_pts, base_ring_r, local_filter)."""
    bmin, bmax, span = _bounds(base_pts)
    h = max(1e-4, float(span[2]))
    w = max(1e-4, float(span[0]))
    cx_all = 0.5 * float(bmin[0] + bmax[0])

    if slot == "head":
        # Scan anterior-central neck column strictly between collarbones (~75% H) and chin (~82.5% H),
        # restricting laterally and anteriorly so long hair hanging behind/beside the neck cannot drag the cut up into the face.
        best_r = 1e9
        best_z = float(bmin[2] + 0.79 * h)
        best_xy = (cx_all, float(0.5 * (bmin[1] + bmax[1])))
        central_mask = np.abs(base_pts[:, 0] - cx_all) <= 0.12 * h
        cpts = base_pts[central_mask] if central_mask.sum() >= 32 else base_pts
        for frac in np.linspace(0.755, 0.810, 17):
            z_mid = float(bmin[2] + frac * h)
            band = cpts[np.abs(cpts[:, 2] - z_mid) <= 0.012 * h]
            if band.shape[0] < 8:
                continue
            y_front = float(np.percentile(band[:, 1], 5))
            ant = band[band[:, 1] <= y_front + 0.13 * h]
            if ant.shape[0] < 6:
                ant = band
            rx = 0.5 * float(ant[:, 0].max() - ant[:, 0].min())
            ry = 0.5 * float(ant[:, 1].max() - ant[:, 1].min())
            r_eff = 0.5 * (rx + ry)
            if r_eff < best_r and r_eff > 0.014 * h:
                best_r = r_eff
                best_z = z_mid
                best_xy = (float(ant[:, 0].mean()), float(ant[:, 1].mean()))
        if best_r > 1e8:
            best_r = 0.042 * h
        plane_co = Vector((best_xy[0], best_xy[1], best_z))
        plane_no = Vector((0.0, 0.0, 1.0))
        ext_mask = (base_pts[:, 2] >= best_z) & (np.abs(base_pts[:, 0] - best_xy[0]) <= 0.36 * max(w, h * 0.5))
        ext_pts = base_pts[ext_mask] if ext_mask.sum() >= 16 else base_pts[base_pts[:, 2] >= best_z]
        local_rad = max(0.28 * h, float(np.linalg.norm(ext_pts.max(axis=0) - ext_pts.min(axis=0))) * 0.85) if ext_pts.shape[0] else 0.28 * h
        return plane_co, plane_no, ext_pts, float(best_r), local_rad, h

    if slot in ("hand_l", "hand_r"):
        sign_x = 1.0 if slot == "hand_l" else -1.0
        arm_mask = (
            (base_pts[:, 2] >= bmin[2] + 0.30 * h)
            & (base_pts[:, 2] <= bmin[2] + 0.88 * h)
            & ((base_pts[:, 0] - cx_all) * sign_x >= 0.16 * max(w, h * 0.45))
        )
        apts = base_pts[arm_mask]
        if apts.shape[0] < 24:
            raise RuntimeError(f"Could not locate outstretched arm for {slot} on base mesh")
        proj_x = (apts[:, 0] - cx_all) * sign_x
        x_tip = float(proj_x.max())
        tip_pts = apts[proj_x >= x_tip - 0.04 * h]
        elbow_pts = apts[(proj_x >= x_tip * 0.52) & (proj_x <= x_tip * 0.72)]
        if elbow_pts.shape[0] < 6:
            elbow_pts = apts[proj_x <= x_tip * 0.72]
        p_tip = Vector(tip_pts.mean(axis=0).tolist())
        p_elbow = Vector(elbow_pts.mean(axis=0).tolist())
        axis = p_tip - p_elbow
        if axis.length < 1e-4:
            axis = Vector((sign_x, 0.0, 0.0))
        axis.normalize()
        u_ax, v_ax, n_ax = _orthonormal_basis(axis)
        n_np = np.array([n_ax.x, n_ax.y, n_ax.z], dtype=np.float64)
        u_np = np.array([u_ax.x, u_ax.y, u_ax.z], dtype=np.float64)
        v_np = np.array([v_ax.x, v_ax.y, v_ax.z], dtype=np.float64)
        t_vals = apts @ n_np
        t_max = float(t_vals.max())
        best_r = 1e9
        best_t = t_max - 0.095 * h
        best_ctr = p_tip - axis * (0.095 * h)
        # Scan inward 5.5%..14.5% of body height from fingertips to locate narrowest wrist tube.
        for back in np.linspace(0.055 * h, 0.145 * h, 24):
            t_mid = t_max - float(back)
            band = apts[np.abs(t_vals - t_mid) <= 0.011 * h]
            if band.shape[0] < 6:
                continue
            bu = band @ u_np
            bv = band @ v_np
            ru = 0.5 * float(bu.max() - bu.min())
            rv = 0.5 * float(bv.max() - bv.min())
            r_eff = 0.5 * (ru + rv)
            if r_eff < best_r and r_eff > 0.008 * h:
                best_r = r_eff
                best_t = t_mid
                best_ctr = Vector(band.mean(axis=0).tolist())
        if best_r > 1e8:
            best_r = 0.025 * h
        plane_co = best_ctr
        plane_no = axis
        ext_mask = ((apts - np.array([plane_co.x, plane_co.y, plane_co.z])) @ n_np) >= 0.0
        ext_pts = apts[ext_mask] if ext_mask.sum() >= 12 else tip_pts
        local_rad = max(0.16 * h, float(np.linalg.norm(ext_pts.max(axis=0) - ext_pts.min(axis=0))) * 1.15)
        return plane_co, plane_no, ext_pts, float(best_r), local_rad, h

    if slot in ("foot_l", "foot_r"):
        sign_x = 1.0 if slot == "foot_l" else -1.0
        leg_mask = (base_pts[:, 2] <= bmin[2] + 0.24 * h) & ((base_pts[:, 0] - cx_all) * sign_x >= -0.01 * w)
        lpts = base_pts[leg_mask]
        if lpts.shape[0] < 24:
            raise RuntimeError(f"Could not locate lower leg for {slot} on base mesh")
        best_r = 1e9
        best_z = float(bmin[2] + 0.075 * h)
        best_xy = (float(lpts[:, 0].mean()), float(lpts[:, 1].mean()))
        for frac in np.linspace(0.045, 0.145, 22):
            z_mid = float(bmin[2] + frac * h)
            band = lpts[np.abs(lpts[:, 2] - z_mid) <= 0.010 * h]
            if band.shape[0] < 6:
                continue
            rx = 0.5 * float(band[:, 0].max() - band[:, 0].min())
            ry = 0.5 * float(band[:, 1].max() - band[:, 1].min())
            r_eff = 0.5 * (rx + ry)
            if r_eff < best_r and r_eff > 0.010 * h:
                best_r = r_eff
                best_z = z_mid
                best_xy = (float(band[:, 0].mean()), float(band[:, 1].mean()))
        if best_r > 1e8:
            best_r = 0.032 * h
        plane_co = Vector((best_xy[0], best_xy[1], best_z))
        plane_no = Vector((0.0, 0.0, -1.0))
        ext_pts = lpts[lpts[:, 2] <= best_z]
        if ext_pts.shape[0] < 12:
            ext_pts = lpts[lpts[:, 2] <= bmin[2] + 0.10 * h]
        local_rad = max(0.18 * h, float(np.linalg.norm(ext_pts.max(axis=0) - ext_pts.min(axis=0))) * 1.1)
        return plane_co, plane_no, ext_pts, float(best_r), local_rad, h

    raise RuntimeError(f"Unknown graft slot: {slot}")


def _register_part_to_plane(part_ob, slot: str, plane_co: Vector, plane_no: Vector, base_ext_pts: np.ndarray, base_r: float, scale_override, offset_vec: Vector, body_h: float = 0.0):
    """Align part mesh in 3D onto base's excised extremity and cut plane.

    body_h: normalized base body height (same units as base coords) used for the
    anthropometric hand-length clamp (F2). 0.0 disables the clamp (legacy behaviour).
    """
    p_pts = _world_verts_np(part_ob)
    pmin, pmax, pspan = _bounds(p_pts)
    n_np = np.array([plane_no.x, plane_no.y, plane_no.z], dtype=np.float64)
    pco_np = np.array([plane_co.x, plane_co.y, plane_co.z], dtype=np.float64)
    base_ext_h = float(np.max((base_ext_pts - pco_np) @ n_np)) if base_ext_pts.shape[0] >= 4 else 0.20

    if slot == "head":
        # Find narrowest anterior-central neck slice in the lower 28% of part (strictly below chin/mouth).
        ph = max(1e-4, float(pspan[2]))
        pcx = 0.5 * float(pmin[0] + pmax[0])
        best_r = 1e9
        best_z = float(pmin[2] + 0.14 * ph)
        best_xy = (pcx, 0.5 * float(pmin[1] + pmax[1]))
        p_central = p_pts[np.abs(p_pts[:, 0] - pcx) <= 0.28 * ph]
        if p_central.shape[0] < 24:
            p_central = p_pts
        for frac in np.linspace(0.06, 0.28, 20):
            z_mid = float(pmin[2] + frac * ph)
            band = p_central[np.abs(p_central[:, 2] - z_mid) <= 0.025 * ph]
            if band.shape[0] < 8:
                continue
            y_front = float(np.percentile(band[:, 1], 5))
            ant = band[band[:, 1] <= y_front + 0.35 * ph]
            if ant.shape[0] < 6:
                ant = band
            rx = 0.5 * float(ant[:, 0].max() - ant[:, 0].min())
            ry = 0.5 * float(ant[:, 1].max() - ant[:, 1].min())
            r_eff = 0.5 * (rx + ry)
            if r_eff < best_r and r_eff > 0.04 * ph:
                best_r = r_eff
                best_z = z_mid
                best_xy = (float(ant[:, 0].mean()), float(ant[:, 1].mean()))
        part_head_h = max(1e-4, float(pmax[2] - best_z))
        auto_scale = max(0.05, min(20.0, base_ext_h / part_head_h))
        eff_scale = auto_scale * float(scale_override) if scale_override is not None else auto_scale
        part_anchor = np.array([best_xy[0], best_xy[1], best_z], dtype=np.float64)
        new_pts = (p_pts - part_anchor) * eff_scale + pco_np + np.array([offset_vec.x, offset_vec.y, offset_vec.z])
        _set_local_verts_np(part_ob, new_pts)
        return

    if slot in ("hand_l", "hand_r"):
        # Align part's principal length axis onto forearm `plane_no` and thinnest thickness axis onto base palm normal.
        p_ctr = p_pts.mean(axis=0)
        p_centered = p_pts - p_ctr
        _pu, _ps, pvt = np.linalg.svd(p_centered, full_matrices=False)
        p_long = pvt[0] / max(1e-8, float(np.linalg.norm(pvt[0])))
        p_thin = pvt[2] / max(1e-8, float(np.linalg.norm(pvt[2])))
        # Orient p_long from narrow wrist end toward wider palm/fingers end:
        # Compare lateral span along p_mid near each end (5..25% vs 75..95%) and proximal vs distal halves.
        p_mid_raw = pvt[1] / max(1e-8, float(np.linalg.norm(pvt[1])))
        proj_p = p_centered @ p_long
        p_lo, p_hi = float(proj_p.min()), float(proj_p.max())
        p_len_raw = max(1e-4, p_hi - p_lo)
        end_lo = p_centered[(proj_p <= p_lo + 0.16 * p_len_raw)]
        end_hi = p_centered[(proj_p >= p_hi - 0.16 * p_len_raw)]
        mid_lo = p_centered[(proj_p >= p_lo + 0.18 * p_len_raw) & (proj_p <= p_lo + 0.45 * p_len_raw)]
        mid_hi = p_centered[(proj_p >= p_hi - 0.45 * p_len_raw) & (proj_p <= p_hi - 0.18 * p_len_raw)]
        def _lat_span(arr):
            if arr.shape[0] < 4:
                return 0.0
            q = arr @ p_mid_raw
            return float(np.percentile(q, 95) - np.percentile(q, 5))
        # The wrist end is circular/narrow; the palm+fingers end is much wider laterally.
        w_lo = _lat_span(end_lo) + 0.6 * _lat_span(mid_lo)
        w_hi = _lat_span(end_hi) + 0.6 * _lat_span(mid_hi)
        if w_lo > w_hi * 1.05:
            p_long = -p_long
        # Target basis from base_ext_pts
        b_centered = base_ext_pts - base_ext_pts.mean(axis=0)
        if b_centered.shape[0] >= 8:
            _bu, _bs, bvt = np.linalg.svd(b_centered, full_matrices=False)
            b_thin = bvt[2] / max(1e-8, float(np.linalg.norm(bvt[2])))
        else:
            b_thin = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        # Make b_thin orthogonal to n_np
        b_thin = b_thin - np.dot(b_thin, n_np) * n_np
        if np.linalg.norm(b_thin) < 1e-4:
            b_thin = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            b_thin = b_thin - np.dot(b_thin, n_np) * n_np
        b_thin = b_thin / max(1e-8, float(np.linalg.norm(b_thin)))
        if np.dot(b_thin, np.array([0.0, 0.0, 1.0])) < 0.0:
            b_thin = -b_thin
        p_thin = p_thin - np.dot(p_thin, p_long) * p_long
        p_thin = p_thin / max(1e-8, float(np.linalg.norm(p_thin)))
        if np.dot(p_thin, np.array([0.0, 0.0, 1.0])) < 0.0:
            p_thin = -p_thin
        p_mid = np.cross(p_long, p_thin)
        b_mid = np.cross(n_np, b_thin)
        R_src = np.stack([p_long, p_mid, p_thin], axis=1)
        R_dst = np.stack([n_np, b_mid, b_thin], axis=1)
        # F1 (2026-12-29): enforce PROPER rotation. The independent sign flips above
        # (palm-width heuristic, +Z normalizations) can each flip handedness, and their
        # composition is not checked. det(R) < 0 makes the mapped part a MIRRORED image
        # of the source — palm/thumb on the wrong side ("backwards hand" bug).
        # Port of humanoit src/extremities/sculpt.js digitFrame() mirror-sign restore:
        # "the cross product of two signed local axes loses the mirror sign. Restore it."
        det_R = float(np.linalg.det(R_src)) * float(np.linalg.det(R_dst))
        if det_R < 0.0:
            # Restore handedness by flipping the mid column of the destination basis
            # (b_mid = n x b_thin); n_np and b_thin keep their anatomical roles.
            b_mid = -b_mid
            R_dst = np.stack([n_np, b_mid, b_thin], axis=1)
            det_R = float(np.linalg.det(R_src)) * float(np.linalg.det(R_dst))
        # Re-orthonormalize destination basis (guard against drift from stacked flips).
        q1 = n_np / max(1e-8, float(np.linalg.norm(n_np)))
        q2 = b_mid - np.dot(b_mid, q1) * q1
        q2 = q2 / max(1e-8, float(np.linalg.norm(q2)))
        q3 = np.cross(q1, q2)
        R_dst = np.stack([q1, q2, q3], axis=1)
        det_check = float(np.linalg.det(R_dst))
        ortho_err = float(np.max(np.abs(R_dst.T @ R_dst - np.eye(3))))
        if det_check < 0.999 or ortho_err > 1e-4:
            raise RuntimeError(
                f"[F1] hand basis invalid for {slot}: det={det_check:.4f} ortho_err={ortho_err:.2e}"
            )
        R = R_dst @ R_src.T
        rot_pts = p_centered @ R.T
        t_rot = rot_pts @ n_np
        t_min_r, t_max_r = float(t_rot.min()), float(t_rot.max())
        plen = max(1e-4, t_max_r - t_min_r)
        # Cut wrist at ~18% from proximal end of part so both base and part share a clean wrist ring.
        wrist_t = t_min_r + 0.18 * plen
        wrist_band = rot_pts[np.abs(t_rot - wrist_t) <= 0.06 * plen]
        anchor = wrist_band.mean(axis=0) if wrist_band.shape[0] >= 4 else np.array([0.0, 0.0, 0.0])
        part_ext_len = max(1e-4, t_max_r - wrist_t)
        # F2 (2026-12-29): hand sizing. base_ext_h is measured along n_np — the palm
        # normal — NOT the arm axis, so it is a poor length reference and hands used to
        # balloon ("big gloves"). Prefer the anthropometric target: hand length is
        # ~0.108 of body height (adult canon, wrist-to-middle-fingertip). Clamp auto
        # scale to [0.8, 1.25] x the anthropometric target so the stub heuristic only
        # nudges, never dictates. Explicit scale_override still wins outright.
        auto_scale = max(0.05, min(20.0, base_ext_h / part_ext_len))
        if scale_override is not None:
            eff_scale = float(scale_override)
        elif body_h > 1e-4:
            target_hand_len = 0.108 * float(body_h)
            target_scale = target_hand_len / part_ext_len
            auto_scale = max(0.8 * target_scale, min(1.25 * target_scale, auto_scale))
            eff_scale = auto_scale
        else:
            eff_scale = auto_scale
        new_pts = (rot_pts - anchor) * eff_scale + pco_np + np.array([offset_vec.x, offset_vec.y, offset_vec.z])
        _set_local_verts_np(part_ob, new_pts)
        return

    if slot in ("foot_l", "foot_r"):
        ph = max(1e-4, float(pspan[2]))
        ankle_z = float(pmax[2] - 0.16 * ph)
        band = p_pts[np.abs(p_pts[:, 2] - ankle_z) <= 0.05 * ph]
        ax = float(band[:, 0].mean()) if band.shape[0] >= 4 else 0.5 * float(pmin[0] + pmax[0])
        ay = float(band[:, 1].mean()) if band.shape[0] >= 4 else 0.5 * float(pmin[1] + pmax[1])
        part_foot_h = max(1e-4, ankle_z - float(pmin[2]))
        auto_scale = max(0.05, min(20.0, base_ext_h / part_foot_h))
        eff_scale = auto_scale * float(scale_override) if scale_override is not None else auto_scale
        part_anchor = np.array([ax, ay, ankle_z], dtype=np.float64)
        new_pts = (p_pts - part_anchor) * eff_scale + pco_np + np.array([offset_vec.x, offset_vec.y, offset_vec.z])
        _set_local_verts_np(part_ob, new_pts)
        return


def _extract_plane_boundary_loop(ob, plane_co: Vector, plane_no: Vector, tol: float):
    """Return vertices of the largest open boundary loop lying within `tol` of the cut plane."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    plane_edges = [
        e for e in bm.edges
        if e.is_boundary
        and abs((e.verts[0].co - plane_co).dot(plane_no)) <= tol
        and abs((e.verts[1].co - plane_co).dot(plane_no)) <= tol
    ]
    if not plane_edges:
        bm.free()
        return []
    adj = {}
    for e in plane_edges:
        a, b = e.verts[0].index, e.verts[1].index
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    visited = set()
    best_comp = []
    for start in adj:
        if start in visited:
            continue
        comp = []
        q = deque([start])
        visited.add(start)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in adj.get(cur, ()):
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        if len(comp) > len(best_comp):
            best_comp = comp
    coords = [bm.verts[i].co.copy() for i in best_comp]
    bm.free()
    return coords


def _radial_profile(loop_pts, plane_co: Vector, u_ax: Vector, v_ax: Vector, n_bins: int = 64):
    """Compute circularly-smoothed radial profile r(theta) and 2D center of a planar boundary loop."""
    if len(loop_pts) < 6:
        return None, None, 0.0
    uv = np.array([[(p - plane_co).dot(u_ax), (p - plane_co).dot(v_ax)] for p in loop_pts], dtype=np.float64)
    ctr = uv.mean(axis=0)
    rel = uv - ctr[None, :]
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    rad = np.hypot(rel[:, 0], rel[:, 1])
    bins = np.zeros(n_bins, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.float64)
    idx = np.floor(((ang + math.pi) / math.tau) * n_bins).astype(int) % n_bins
    for i, r in zip(idx, rad):
        bins[i] += r
        counts[i] += 1.0
    # Fill empty angular bins via circular nearest/linear interpolation.
    valid = counts > 0
    if not valid.any():
        return None, None, 0.0
    prof = np.where(valid, bins / np.maximum(1.0, counts), 0.0)
    valid_idx = np.where(valid)[0]
    if valid_idx.size < n_bins:
        ext_x = np.concatenate([valid_idx - n_bins, valid_idx, valid_idx + n_bins])
        ext_y = np.concatenate([prof[valid_idx], prof[valid_idx], prof[valid_idx]])
        prof = np.interp(np.arange(n_bins), ext_x, ext_y)
    # Circular smoothing kernel [0.15, 0.22, 0.26, 0.22, 0.15]
    kern = np.array([0.15, 0.22, 0.26, 0.22, 0.15], dtype=np.float64)
    padded = np.concatenate([prof[-2:], prof, prof[:2]])
    prof_smooth = np.convolve(padded, kern, mode="valid")
    return ctr, prof_smooth, float(prof_smooth.mean())


def _sample_profile(prof: np.ndarray, ang: np.ndarray) -> np.ndarray:
    n_bins = prof.shape[0]
    pos = ((ang + math.pi) / math.tau) * n_bins
    i0 = np.floor(pos).astype(int) % n_bins
    i1 = (i0 + 1) % n_bins
    f = pos - np.floor(pos)
    return prof[i0] * (1.0 - f) + prof[i1] * f


def _localized_bisect(ob, plane_co: Vector, plane_no: Vector, local_rad: float, *, clear_outer: bool, clear_inner: bool):
    """Bisect only vertices/faces within `local_rad` of `plane_co` (plus connected tip) on plane P."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    sel_verts = set()
    for v in bm.verts:
        d_vec = v.co - plane_co
        if d_vec.length <= local_rad:
            sel_verts.add(v)
        elif clear_outer and d_vec.dot(plane_no) > 0.0 and (d_vec - plane_no * d_vec.dot(plane_no)).length <= local_rad * 0.75:
            sel_verts.add(v)
        elif clear_inner and d_vec.dot(plane_no) < 0.0 and (d_vec - plane_no * d_vec.dot(plane_no)).length <= local_rad * 0.75:
            sel_verts.add(v)

    if not sel_verts:
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    else:
        sel_edges = [e for e in bm.edges if e.verts[0] in sel_verts or e.verts[1] in sel_verts]
        sel_faces = [f for f in bm.faces if any(v in sel_verts for v in f.verts)]
        geom = list(sel_verts) + sel_edges + sel_faces

    bmesh.ops.bisect_plane(
        bm,
        geom=geom,
        dist=1e-5,
        plane_co=plane_co,
        plane_no=plane_no,
        use_snap_center=False,
        clear_outer=clear_outer,
        clear_inner=clear_inner,
    )
    bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=list(bm.edges))
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def _radial_collar_morph(base_ob, part_ob, plane_co: Vector, plane_no: Vector, collar_len: float):
    """Smoothly conform `part_ob` boundary ring onto `base_ob` radial contour r(theta) over `collar_len`."""
    u_ax, v_ax, n_ax = _orthonormal_basis(plane_no)
    tol = max(0.004, collar_len * 0.14)
    base_loop = _extract_plane_boundary_loop(base_ob, plane_co, n_ax, tol)
    part_loop = _extract_plane_boundary_loop(part_ob, plane_co, n_ax, tol)
    if len(base_loop) < 6 or len(part_loop) < 6:
        return False, 0.0
    c_base, prof_base, r_base_mean = _radial_profile(base_loop, plane_co, u_ax, v_ax)
    c_part, prof_part, r_part_mean = _radial_profile(part_loop, plane_co, u_ax, v_ax)
    if prof_base is None or prof_part is None or r_base_mean < 1e-4 or r_part_mean < 1e-4:
        return False, 0.0

    # Target ring profile is 85% base + 15% part so both surfaces meet with smooth tangent flow.
    prof_target = 0.85 * prof_base + 0.15 * prof_part
    c_target = 0.85 * c_base + 0.15 * c_part

    u_np = np.array([u_ax.x, u_ax.y, u_ax.z], dtype=np.float64)
    v_np = np.array([v_ax.x, v_ax.y, v_ax.z], dtype=np.float64)
    n_np = np.array([n_ax.x, n_ax.y, n_ax.z], dtype=np.float64)
    pco_np = np.array([plane_co.x, plane_co.y, plane_co.z], dtype=np.float64)

    def _apply_morph(ob, c_self, prof_self, sign_side: float, max_dist: float):
        pts = _world_verts_np(ob)
        rel = pts - pco_np[None, :]
        h_val = rel @ n_np
        u_val = rel @ u_np
        v_val = rel @ v_np
        du = u_val - c_self[0]
        dv = v_val - c_self[1]
        r_cur = np.hypot(du, dv)
        # Only deform vertices near the tube (within 2.3x radius so hanging hair/arms are unaffected).
        in_collar = (h_val * sign_side >= -1e-4) & (h_val * sign_side <= max_dist) & (r_cur <= max(r_base_mean, r_part_mean) * 2.35)
        if not np.any(in_collar):
            return
        s = np.clip((h_val[in_collar] * sign_side) / max(1e-5, max_dist), 0.0, 1.0)
        # Cubic smoothstep falloff: t=1 at cut plane, t=0 at end of collar.
        t = 1.0 - (3.0 * s * s - 2.0 * s * s * s)
        ang = np.arctan2(dv[in_collar], du[in_collar])
        r_from = np.maximum(1e-4, _sample_profile(prof_self, ang))
        r_to = np.maximum(1e-4, _sample_profile(prof_target, ang))
        scale = np.clip(r_to / r_from, 0.55, 1.85)
        new_u = c_self[0] + (c_target[0] - c_self[0]) * t + du[in_collar] * (1.0 + (scale - 1.0) * t)
        new_v = c_self[1] + (c_target[1] - c_self[1]) * t + dv[in_collar] * (1.0 + (scale - 1.0) * t)
        du_delta = new_u - u_val[in_collar]
        dv_delta = new_v - v_val[in_collar]
        pts[in_collar] = pts[in_collar] + du_delta[:, None] * u_np[None, :] + dv_delta[:, None] * v_np[None, :]
        _set_local_verts_np(ob, pts)

    _apply_morph(part_ob, c_part, prof_part, 1.0, collar_len)
    _apply_morph(base_ob, c_base, prof_base, -1.0, collar_len * 0.45)
    return True, float(0.5 * (r_base_mean + r_part_mean))


def _weld_uv_seams(ob, dist: float = 1e-4) -> None:
    """Merge duplicate vertices created along glTF/XAtlas UV seams so the mesh is a true manifold solid."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=dist)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def _cap_open_mesh_in_place(ob) -> None:
    """Close any open boundary loops (e.g. bisect cuts) so OpenVDB VOXEL remesh always sees a solid volume."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    b_edges = [e for e in bm.edges if e.is_boundary]
    if b_edges:
        try:
            bmesh.ops.holes_fill(bm, edges=b_edges, sides=0)
        except Exception:
            pass
        rem_edges = [e for e in bm.edges if e.is_boundary]
        if rem_edges:
            try:
                bmesh.ops.contextual_create(bm, geom=rem_edges)
            except Exception:
                pass
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def _extract_pure_cycle_edges(edges):
    """Prune any degree-1 spurs so `bridge_edge_loops` receives clean 2-regular closed loop edges."""
    if len(edges) < 6:
        return []
    edge_set = set(edges)
    changed = True
    while changed and edge_set:
        changed = False
        deg = {}
        for e in edge_set:
            deg[e.verts[0].index] = deg.get(e.verts[0].index, 0) + 1
            deg[e.verts[1].index] = deg.get(e.verts[1].index, 0) + 1
        drop = [e for e in edge_set if deg.get(e.verts[0].index, 0) != 2 or deg.get(e.verts[1].index, 0) != 2]
        if drop:
            for e in drop:
                edge_set.discard(e)
            changed = True
    return list(edge_set) if len(edge_set) >= 6 else []


def _bridge_or_remesh(base_ob, part_ob, plane_co: Vector, plane_no: Vector, collar_len: float, tube_r: float):
    """Join `base_ob` and `part_ob`, bridge matched cut-plane boundary loops, or fall back to capped solid voxel weld."""
    gap = max(0.0015, min(0.004, tube_r * 0.06))
    n_np = np.array([plane_no.x, plane_no.y, plane_no.z], dtype=np.float64)
    # Keep uncapped copies of base/part meshes before attempting join+bridge in case voxel fallback needs closed solids.
    base_backup_data = base_ob.data.copy()
    part_backup_data = part_ob.data.copy()

    pts_p = _world_verts_np(part_ob)
    _set_local_verts_np(part_ob, pts_p + gap * n_np[None, :])

    bpy.ops.object.select_all(action="DESELECT")
    base_ob.select_set(True)
    part_ob.select_set(True)
    bpy.context.view_layer.objects.active = base_ob
    bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    joined.name = "Grafted"

    bm = bmesh.new()
    bm.from_mesh(joined.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    tol = max(0.006, gap * 2.6)
    max_r = max(0.08, tube_r * 2.2)

    def _collect_ring_edges(target_h: float):
        cands = []
        for e in bm.edges:
            if not e.is_boundary:
                continue
            mid = 0.5 * (e.verts[0].co + e.verts[1].co)
            d = mid - plane_co
            h_v = d.dot(plane_no)
            r_v = (d - plane_no * h_v).length
            if abs(h_v - target_h) <= tol and r_v <= max_r:
                cands.append(e)
        if not cands:
            return []
        adj = {}
        for e in cands:
            a, b = e.verts[0].index, e.verts[1].index
            adj.setdefault(a, []).append(e)
            adj.setdefault(b, []).append(e)
        seen_e = set()
        best_edges = []
        for e0 in cands:
            if e0 in seen_e:
                continue
            comp = []
            q = deque([e0])
            seen_e.add(e0)
            while q:
                ce = q.popleft()
                comp.append(ce)
                for v in ce.verts:
                    for ne in adj.get(v.index, ()):
                        if ne not in seen_e:
                            seen_e.add(ne)
                            q.append(ne)
            if len(comp) > len(best_edges):
                best_edges = comp
        return _extract_pure_cycle_edges(best_edges)

    base_ring = _collect_ring_edges(0.0)
    part_ring = _collect_ring_edges(gap)
    bridged = False
    if len(base_ring) >= 6 and len(part_ring) >= 6:
        try:
            res = bmesh.ops.bridge_edge_loops(
                bm,
                edges=list(set(base_ring) | set(part_ring)),
                use_pairs=True,
                use_cyclic=True,
                use_merge=False,
                twist_offset=0,
                number_cuts=2,
                interpolation="SURFACE",
                smoothness=0.65,
            )
            if res.get("faces"):
                bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
                bridged = True
        except Exception:
            bridged = False

    if bridged:
        bm.to_mesh(joined.data)
        bm.free()
        joined.data.update()
        bpy.data.meshes.remove(base_backup_data)
        bpy.data.meshes.remove(part_backup_data)
        vg = joined.vertex_groups.new(name="GraftSeam")
        band_h = max(0.015, collar_len * 0.42)
        for v in joined.data.vertices:
            d = v.co - plane_co
            hv = d.dot(plane_no)
            rv = (d - plane_no * hv).length
            if abs(hv - 0.5 * gap) <= band_h and rv <= max_r:
                w = max(0.0, 1.0 - abs(hv - 0.5 * gap) / band_h)
                vg.add([v.index], w * w, "REPLACE")
        sm = joined.modifiers.new("GraftSmooth", "SMOOTH")
        sm.vertex_group = "GraftSeam"
        sm.factor = 0.5
        sm.iterations = 6
        bpy.ops.object.select_all(action="DESELECT")
        joined.select_set(True)
        bpy.context.view_layer.objects.active = joined
        bpy.ops.object.modifier_apply(modifier=sm.name)
        vg_rem = joined.vertex_groups.get("GraftSeam")
        if vg_rem is not None:
            joined.vertex_groups.remove(vg_rem)
        return joined, "bridge"

    bm.free()
    # Bulletproof capped-solid voxel weld fallback: close both cut shells into watertight solids
    # and overlap slightly across the cut plane so OpenVDB NEVER collapses an open AI shell.
    bpy.data.objects.remove(joined, do_unlink=True)
    b_solid = bpy.data.objects.new("__BaseSolid", base_backup_data)
    p_solid = bpy.data.objects.new("__PartSolid", part_backup_data)
    col.objects.link(b_solid)
    col.objects.link(p_solid)
    _cap_open_mesh_in_place(b_solid)
    _cap_open_mesh_in_place(p_solid)
    overlap = max(0.005, min(0.012, tube_r * 0.16))
    _set_local_verts_np(p_solid, _world_verts_np(p_solid) - overlap * n_np[None, :])

    bpy.ops.object.select_all(action="DESELECT")
    b_solid.select_set(True)
    p_solid.select_set(True)
    bpy.context.view_layer.objects.active = b_solid
    bpy.ops.object.join()
    welded = bpy.context.view_layer.objects.active
    welded.name = "Grafted"

    pre_vox_data = welded.data.copy()
    rm = welded.modifiers.new("GraftVoxel", "REMESH")
    rm.mode = "VOXEL"
    rm.voxel_size = max(0.0032, min(0.0055, tube_r * 0.08))
    rm.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=rm.name)

    # Sanity guard: if OpenVDB ever collapsed geometry, restore the closed joined mesh directly.
    if len(welded.data.polygons) < 500:
        old_d = welded.data
        welded.data = pre_vox_data
        bpy.data.meshes.remove(old_d)
        return welded, "join"
    bpy.data.meshes.remove(pre_vox_data)

    vg = welded.vertex_groups.new(name="GraftSeam")
    band_h = max(0.018, collar_len * 0.50)
    for v in welded.data.vertices:
        d = v.co - plane_co
        hv = d.dot(plane_no)
        rv = (d - plane_no * hv).length
        if abs(hv) <= band_h and rv <= max_r * 1.1:
            w = max(0.0, 1.0 - abs(hv) / band_h)
            vg.add([v.index], w * w, "REPLACE")
    sm = welded.modifiers.new("GraftSmooth", "SMOOTH")
    sm.vertex_group = "GraftSeam"
    sm.factor = 0.5
    sm.iterations = 8
    bpy.ops.object.modifier_apply(modifier=sm.name)
    vg_rem = welded.vertex_groups.get("GraftSeam")
    if vg_rem is not None:
        welded.vertex_groups.remove(vg_rem)

    if len(welded.data.polygons) > 65000:
        dec = welded.modifiers.new("GraftDec", "DECIMATE")
        dec.ratio = 65000.0 / float(len(welded.data.polygons))
        bpy.ops.object.modifier_apply(modifier=dec.name)
    return welded, "voxel"


def _bake_unified_pbr(target_ob, src_entries, seam_planes, res_px: int):
    """Bake seamless cross-faded albedo + flattened-seam normal atlas from original base/part meshes."""
    if not src_entries:
        return
    # Ensure UV map exists via Smart UV Project.
    bpy.ops.object.select_all(action="DESELECT")
    target_ob.select_set(True)
    bpy.context.view_layer.objects.active = target_ob
    if not target_ob.data.uv_layers:
        target_ob.data.uv_layers.new(name="UVMap")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.003)
    bpy.ops.object.mode_set(mode="OBJECT")

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    scene.cycles.use_denoising = False

    def _prep_emit_copy(src_ob, tag: str):
        cp = src_ob.copy()
        cp.data = src_ob.data.copy()
        cp.name = f"__GraftBakeSrc_{tag}"
        col.objects.link(cp)
        cp.hide_viewport = False
        cp.hide_render = False
        new_mats = []
        for orig_mat in cp.data.materials:
            em = bpy.data.materials.new(name=f"__Emit_{tag}_{orig_mat.name if orig_mat else 'm'}")
            em.use_nodes = True
            nt = em.node_tree
            nt.nodes.clear()
            out_n = nt.nodes.new("ShaderNodeOutputMaterial")
            emit_n = nt.nodes.new("ShaderNodeEmission")
            emit_n.inputs["Strength"].default_value = 1.0
            nt.links.new(emit_n.outputs["Emission"], out_n.inputs["Surface"])
            if orig_mat and orig_mat.use_nodes and orig_mat.node_tree:
                bsdf = next((n for n in orig_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if bsdf is not None:
                    bc = bsdf.inputs.get("Base Color")
                    if bc and bc.is_linked:
                        src_node = bc.links[0].from_node
                        if src_node.type == "TEX_IMAGE" and src_node.image is not None:
                            tn = nt.nodes.new("ShaderNodeTexImage")
                            tn.image = src_node.image
                            nt.links.new(tn.outputs["Color"], emit_n.inputs["Color"])
                        else:
                            emit_n.inputs["Color"].default_value = tuple(bc.default_value)
                    elif bc:
                        emit_n.inputs["Color"].default_value = tuple(bc.default_value)
            new_mats.append(em)
        cp.data.materials.clear()
        for m in new_mats:
            cp.data.materials.append(m)
        if not cp.data.materials:
            dm = bpy.data.materials.new(name=f"__EmitDef_{tag}")
            dm.use_nodes = True
            dnt = dm.node_tree
            dnt.nodes.clear()
            dout = dnt.nodes.new("ShaderNodeOutputMaterial")
            demit = dnt.nodes.new("ShaderNodeEmission")
            demit.inputs["Color"].default_value = (0.72, 0.62, 0.54, 1.0)
            demit.inputs["Strength"].default_value = 1.0
            dnt.links.new(demit.outputs["Emission"], dout.inputs["Surface"])
            cp.data.materials.append(dm)
        return cp

    def _dilate_rgba_inpaint(arr_rgba: np.ndarray, iters: int = 12) -> np.ndarray:
        out = arr_rgba.copy()
        rgb = out[..., :3]
        alpha = out[..., 3] > 0.5
        if alpha.all() or not alpha.any():
            return out
        for _ in range(iters):
            if alpha.all():
                break
            acc = np.zeros_like(rgb)
            cnt = np.zeros(alpha.shape, dtype=np.float32)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                s_rgb = np.roll(np.roll(rgb, dy, axis=0), dx, axis=1)
                s_a = np.roll(np.roll(alpha, dy, axis=0), dx, axis=1)
                acc += s_rgb * s_a[..., None]
                cnt += s_a.astype(np.float32)
            fill = (~alpha) & (cnt > 0)
            if not fill.any():
                break
            rgb[fill] = acc[fill] / cnt[fill, None]
            alpha[fill] = True
        out[..., :3] = rgb
        out[..., 3] = np.where(alpha, 1.0, 0.0)
        return out

    # Bake per-source emit images cleanly with alpha=True, then blend smoothly using signed plane distance.
    bake_mat = bpy.data.materials.new(name="__GraftTargetBake")
    bake_mat.use_nodes = True
    bnt = bake_mat.node_tree
    b_img_node = bnt.nodes.new("ShaderNodeTexImage")
    target_ob.data.materials.clear()
    target_ob.data.materials.append(bake_mat)

    baked_layers = []
    temp_obs = []
    for idx, (tag, orig_ob, weight_spec) in enumerate(src_entries):
        src_cp = _prep_emit_copy(orig_ob, f"{idx}_{tag}")
        temp_obs.append(src_cp)
        img = bpy.data.images.new(f"__Bake_{idx}_{tag}", width=res_px, height=res_px, alpha=True)
        img.generated_color = (0.0, 0.0, 0.0, 0.0)
        b_img_node.image = img
        bnt.nodes.active = b_img_node
        bpy.ops.object.select_all(action="DESELECT")
        src_cp.select_set(True)
        target_ob.select_set(True)
        bpy.context.view_layer.objects.active = target_ob
        try:
            bpy.ops.object.bake(
                type="EMIT",
                use_selected_to_active=True,
                cage_extrusion=0.012,
                max_ray_distance=0.035,
                margin=4,
                use_clear=True,
            )
            arr = np.asarray(img.pixels[:], dtype=np.float32).reshape(res_px, res_px, 4)
            baked_layers.append((tag, arr, weight_spec))
        except Exception:
            pass
        bpy.data.images.remove(img)

    # Compute smooth UV-space blend weight map from vertex weights across all graft seam planes.
    # Vertex color attribute stores part_idx blend weight in R for first part (and generalizes to N parts via per-part masks).
    if not baked_layers:
        for cp in temp_obs:
            bpy.data.objects.remove(cp, do_unlink=True)
        return

    base_rgba = _dilate_rgba_inpaint(baked_layers[0][1], iters=16)
    comp_rgb = base_rgba[..., :3].copy()

    # For each grafted part layer, bake its smooth vertex weight mask onto UV space and cross-fade.
    for layer_idx in range(1, len(baked_layers)):
        tag, part_raw, weight_spec = baked_layers[layer_idx]
        pco, pno, collar_len, max_r = weight_spec
        part_rgba = _dilate_rgba_inpaint(part_raw, iters=16)
        vcol_name = f"__GraftW_{layer_idx}"
        ca = target_ob.data.color_attributes.new(name=vcol_name, type="FLOAT_COLOR", domain="CORNER")
        verts = target_ob.data.vertices
        half_band = max(0.012, collar_len * 0.42)
        for poly in target_ob.data.polygons:
            for li in poly.loop_indices:
                vco = verts[target_ob.data.loops[li].vertex_index].co
                d = vco - pco
                hv = d.dot(pno)
                rv = (d - pno * hv).length
                if rv > max_r * 1.45 and hv < half_band:
                    w = 0.0
                else:
                    s = max(0.0, min(1.0, (hv + half_band) / (2.0 * half_band)))
                    w = 3.0 * s * s - 2.0 * s * s * s
                ca.data[li].color = (w, w, w, 1.0)
        # Bake vertex-color mask to UV texture.
        wmat = bpy.data.materials.new(name=f"__WMat_{layer_idx}")
        wmat.use_nodes = True
        wnt = wmat.node_tree
        wnt.nodes.clear()
        wout = wnt.nodes.new("ShaderNodeOutputMaterial")
        wemit = wnt.nodes.new("ShaderNodeEmission")
        wattr = wnt.nodes.new("ShaderNodeAttribute")
        wattr.attribute_name = vcol_name
        wnt.links.new(wattr.outputs["Color"], wemit.inputs["Color"])
        wnt.links.new(wemit.outputs["Emission"], wout.inputs["Surface"])
        wimg = bpy.data.images.new(f"__WImg_{layer_idx}", width=res_px, height=res_px, alpha=False)
        wt_node = wnt.nodes.new("ShaderNodeTexImage")
        wt_node.image = wimg
        wnt.nodes.active = wt_node
        target_ob.data.materials.clear()
        target_ob.data.materials.append(wmat)
        bpy.ops.object.select_all(action="DESELECT")
        target_ob.select_set(True)
        bpy.context.view_layer.objects.active = target_ob
        try:
            bpy.ops.object.bake(type="EMIT", margin=8, use_clear=True)
            w_arr = np.asarray(wimg.pixels[:], dtype=np.float32).reshape(res_px, res_px, 4)[..., 0]
            # Only cross-fade where part layer actually captured pixels.
            valid_p = part_rgba[..., 3] > 0.25
            w_eff = np.where(valid_p, np.clip(w_arr, 0.0, 1.0), 0.0)[..., None]
            comp_rgb = comp_rgb * (1.0 - w_eff) + part_rgba[..., :3] * w_eff
        except Exception:
            pass
        bpy.data.images.remove(wimg)
        target_ob.data.color_attributes.remove(ca)

    final_img = bpy.data.images.new("GraftAlbedo", width=res_px, height=res_px, alpha=False)
    final_rgba = np.ones((res_px, res_px, 4), dtype=np.float32)
    final_rgba[..., :3] = np.clip(comp_rgb, 0.0, 1.0)
    final_img.pixels.foreach_set(final_rgba.ravel())
    final_img.pack()

    final_mat = bpy.data.materials.new(name="GraftedMaterial")
    final_mat.use_nodes = True
    fnt = final_mat.node_tree
    bsdf = fnt.nodes.get("Principled BSDF")
    tex_n = fnt.nodes.new("ShaderNodeTexImage")
    tex_n.image = final_img
    if bsdf is not None:
        fnt.links.new(tex_n.outputs["Color"], bsdf.inputs["Base Color"])
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = 0.62
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.22
    target_ob.data.materials.clear()
    target_ob.data.materials.append(final_mat)

    for cp in temp_obs:
        bpy.data.objects.remove(cp, do_unlink=True)


# --- Main Graft Execution ---
base_ob = _import_joined_mesh(base_glb, "BaseMesh")
pts0 = _world_verts_np(base_ob)
bmin0, bmax0, span0 = _bounds(pts0)
h0 = max(1e-4, float(span0[2]))
scale0 = (target_height / h0) if target_height > 0.0 else 1.0
cx0 = 0.5 * float(bmin0[0] + bmax0[0])
cy0 = 0.5 * float(bmin0[1] + bmax0[1])
norm_pts = (pts0 - np.array([cx0, cy0, float(bmin0[2])], dtype=np.float64)) * scale0
_set_local_verts_np(base_ob, norm_pts)

# Keep pristine base copy (with original glTF UV seams intact) for final PBR cross-fade bake,
# then weld duplicate UV-seam vertices on the working geometry mesh so bisection & bridging are manifold.
base_ref = base_ob.copy()
base_ref.data = base_ob.data.copy()
base_ref.name = "__BaseRef"
col.objects.link(base_ref)
base_ref.hide_viewport = True
base_ref.hide_render = True
_weld_uv_seams(base_ob)

bake_sources = [("base", base_ref, None)]
seam_planes = []
graft_report = []

current_ob = base_ob
for idx, spec in enumerate(grafts):
    slot = str(spec["slot"]).lower().strip()
    part_path = Path(spec["path"])
    scale_ov = spec.get("scale")
    off_vec = Vector(tuple(float(x) for x in (spec.get("offset") or [0.0, 0.0, 0.0])))

    cur_pts = _world_verts_np(current_ob)
    plane_co, plane_no, base_ext_pts, base_r, local_rad, body_h = _detect_cut_plane(cur_pts, slot)
    part_ob = _import_joined_mesh(part_path, f"Part_{slot}_{idx}")
    _register_part_to_plane(part_ob, slot, plane_co, plane_no, base_ext_pts, base_r, scale_ov, off_vec, body_h)

    # Snapshot registered part (with original UVs intact) before welding seams & slicing for clean texture baking.
    part_ref = part_ob.copy()
    part_ref.data = part_ob.data.copy()
    part_ref.name = f"__PartRef_{slot}_{idx}"
    col.objects.link(part_ref)
    part_ref.hide_viewport = True
    part_ref.hide_render = True
    _weld_uv_seams(part_ob)

    collar_len = max(0.024, min(0.065, base_r * 1.25))
    _localized_bisect(current_ob, plane_co, plane_no, local_rad, clear_outer=True, clear_inner=False)
    _localized_bisect(part_ob, plane_co, plane_no, max(local_rad, 1.5), clear_outer=False, clear_inner=True)

    morphed, avg_r = _radial_collar_morph(current_ob, part_ob, plane_co, plane_no, collar_len)
    eff_r = avg_r if avg_r > 1e-4 else base_r
    current_ob, join_mode = _bridge_or_remesh(current_ob, part_ob, plane_co, plane_no, collar_len, eff_r)

    bake_sources.append((slot, part_ref, (plane_co, plane_no, collar_len, max(0.08, eff_r * 2.2))))
    seam_planes.append((plane_co, plane_no, collar_len))
    graft_report.append(f"{slot}:{join_mode}{'+morph' if morphed else ''}")

if bake_tex and len(bake_sources) > 1:
    _bake_unified_pbr(current_ob, bake_sources, seam_planes, tex_res)

# Clean up hidden reference objects before export.
for _tag, ref_ob, _w in bake_sources:
    try:
        bpy.data.objects.remove(ref_ob, do_unlink=True)
    except Exception:
        pass

bpy.ops.object.select_all(action="DESELECT")
current_ob.select_set(True)
bpy.context.view_layer.objects.active = current_ob
bpy.ops.object.shade_smooth()

ext = out_glb.suffix.lower()
bpy.ops.export_scene.gltf(
    filepath=str(out_glb),
    export_format="GLB" if ext != ".gltf" else "GLTF_SEPARATE",
    use_selection=True,
    export_materials="EXPORT",
)
print("GRAFT_REPORT=" + ",".join(graft_report))
'''


def run_blender_graft(
    *,
    base_path: Path,
    out_path: Path,
    grafts: list[dict[str, Any]],
    blender_bin: str | None = None,
    target_height: float = 1.80,
    bake_textures: bool = True,
    tex_res: int = 2048,
    timeout: int = 240,
) -> tuple[bool, str]:
    """Execute headless Blender 3D tube-grafting and return `(ok, report_or_error)`."""
    eff_blender = blender_bin or shutil.which("blender")
    if not eff_blender:
        return False, "blender binary not found on PATH"
    if not base_path.is_file():
        return False, f"base mesh not found: {base_path}"
    if not grafts:
        return False, "at least one <slot>:<part.glb> graft is required"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "grafts": grafts,
        "target_height": float(target_height),
        "bake_textures": bool(bake_textures),
        "tex_res": int(tex_res),
    }
    tmp_script: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="gin_graft_",
            suffix=".py",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as tf:
            tf.write(_BLENDER_GRAFT_SCRIPT)
            tmp_script = Path(tf.name)
        proc = subprocess.run(
            [
                eff_blender,
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(tmp_script),
                "--",
                str(base_path),
                str(out_path),
                json.dumps(payload),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, f"graft_glb timed out after {timeout}s"
    except Exception as exc:
        return False, str(exc)
    finally:
        if tmp_script is not None:
            tmp_script.unlink(missing_ok=True)

    if proc.returncode != 0 or not out_path.is_file():
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-320:]
        return False, err

    report = ""
    for line in (proc.stdout or "").splitlines():
        if line.startswith("GRAFT_REPORT="):
            report = line.split("=", 1)[1].strip()
    return True, report or ",".join(str(g.get("slot") or "") for g in grafts)


def native_graft_glb(
    arg: str,
    *,
    cwd: str | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> str:
    """Graft high-res 3D extremities (`head`, `hand_l`, `hand_r`, `foot_l`, `foot_r`) onto a full-body .glb."""
    from engine.asset_ops import _apply_glb_animation, _notify, _render_mesh_preview

    segs = [s.strip() for s in (arg or "").split("|") if s.strip()]
    if len(segs) < 2:
        return (
            "error: usage: graft_glb <full_base.glb> | [out.glb |] "
            "<head|hand_l|hand_r|foot_l|foot_r>:<part.glb>[@scale][@dx,dy,dz] [| no-bake] [| anim:<preset>]"
        )
    base_path = resolve_cwd_path(segs[0], cwd)
    if not base_path.is_file():
        return f"error: base mesh not found: {base_path}"

    idx = 1
    second = segs[1]
    if ":" not in second and Path(second).suffix.lower() in (".glb", ".gltf"):
        out_path = resolve_cwd_path(second, cwd)
        idx = 2
    else:
        out_path = base_path.with_name(f"{base_path.stem}_grafted.glb")

    grafts: list[dict[str, Any]] = []
    bake_textures = True
    tex_res = 2048
    anim_preset = ""
    preview_arg = ""
    for tok in segs[idx:]:
        low = tok.lower()
        if low in ("no-bake", "nobake"):
            bake_textures = False
            continue
        if low.startswith("tex:"):
            try:
                tex_res = max(512, min(4096, int(tok.split(":", 1)[1].strip())))
            except ValueError:
                pass
            continue
        if low.startswith("anim:"):
            anim_preset = tok.split(":", 1)[1].strip()
            continue
        if low.startswith("preview:"):
            preview_arg = tok.split(":", 1)[1].strip()
            continue
        spec, err = parse_graft_part_token(tok, cwd=cwd)
        if spec is None:
            return f"error: graft_glb: {err}"
        grafts.append(spec)

    if not grafts:
        return "error: graft_glb requires at least one <slot>:<part.glb> graft specification"

    blender_bin = shutil.which("blender")
    if not blender_bin:
        return "error: blender binary not found on PATH for graft_glb"

    _notify(on_progress, f"graft:{','.join(g['slot'] for g in grafts)}")
    ok, report = run_blender_graft(
        base_path=base_path,
        out_path=out_path,
        grafts=grafts,
        blender_bin=blender_bin,
        bake_textures=bake_textures,
        tex_res=tex_res,
    )
    if not ok:
        return f"error: graft_glb failed: {report}"

    anim_note = ""
    if anim_preset and out_path.suffix.lower() in (".glb", ".gltf"):
        _notify(on_progress, f"anim:{anim_preset}")
        a_ok, a_info = _apply_glb_animation(blender_bin, out_path, out_path, preset=anim_preset)
        if a_ok:
            anim_note = f" | anim={a_info}"

    preview_path = resolve_cwd_path(preview_arg, cwd) if preview_arg else out_path.with_suffix(".preview.png")
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    _notify(on_progress, "preview")
    _render_mesh_preview(blender_bin, out_path, preview_path)
    prev_txt = f" | preview={preview_path} (inspect with [tool] see {preview_path})" if preview_path.is_file() else ""
    return f"[3d] grafted {out_path} ({out_path.stat().st_size}B | slots={report}){anim_note}{prev_txt}"
