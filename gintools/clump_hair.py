"""Procedural volumetric clump-hair generator with body collision, XPBD-lite settling, UVs, and melanin AO.

Durable, zero-ML, Y-up glTF-native module (`+Y` up, `+Z` front, `-Z` back, `X` left/right).
Directly replaces the `/tmp/build_clump_hair.py` scratch script.

Key upgrades over v17-v20:
  1. `BodyColliders.from_mesh(V, head_lo, head_hi)`: skull ellipsoid + front face corridor +
     neck cylinder + upper-torso/shoulder capsule fitted directly from the input mesh.
  2. Scalp-pinned length-preserving XPBD-lite relaxation (`settle_strand`) so hair drapes
     organically around the neck & shoulders with zero clipping.
  3. Watertight 8-sided tapered tubes carrying BOTH `(u, v: 0 root -> 1 tip)` UV coordinates
     AND per-vertex melanin/AO RGBA colors (`COLOR_0`), giving rich depth in Cycles & glTF.
  4. Cohesive guide style presets (`parted`, `bangs`, `bob`) & color palettes (`chestnut`,
     `blonde`, `auburn`, `raven`, `silver`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gintools.hair_cards import head_bbox

COLOR_PALETTES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = {
    # (root_rgb, mid_rgb, tip_rgb) in sRGB 0..1
    "chestnut": ((0.06, 0.032, 0.018), (0.24, 0.125, 0.062), (0.34, 0.195, 0.105)),
    "blonde": ((0.22, 0.16, 0.08), (0.68, 0.54, 0.30), (0.84, 0.72, 0.45)),
    "auburn": ((0.09, 0.028, 0.015), (0.38, 0.115, 0.045), (0.54, 0.195, 0.075)),
    "raven": ((0.018, 0.018, 0.024), (0.06, 0.062, 0.082), (0.11, 0.115, 0.145)),
    "silver": ((0.18, 0.19, 0.22), (0.56, 0.58, 0.63), (0.78, 0.80, 0.84)),
}

STYLE_DEFAULTS: dict[str, dict[str, float]] = {
    "parted": {"length": 0.27, "front_len_scale": 0.88, "bang_drop": 0.0, "part_width": 0.012},
    "bangs": {"length": 0.27, "front_len_scale": 0.90, "bang_drop": 0.035, "part_width": 0.0},
    "bob": {"length": 0.165, "front_len_scale": 0.82, "bang_drop": 0.0, "part_width": 0.012},
}


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = float(np.clip((x - edge0) / max(1e-9, edge1 - edge0), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _norm(v: np.ndarray, fallback: tuple[float, float, float] = (0.0, -1.0, 0.0)) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        f = np.asarray(fallback, dtype=np.float64)
        return f / np.linalg.norm(f)
    return v / n


def _project_tangent(v: np.ndarray, nrm: np.ndarray) -> np.ndarray:
    return v - np.dot(v, nrm) * nrm


@dataclass(frozen=True)
class BodyColliders:
    """Analytical multi-region collision proxy fitted directly from a Y-up, +Z-front humanoid."""

    head_c: np.ndarray
    head_rx: float
    head_ry: float
    head_rz: float
    face_z_limit: float
    face_half_w: float
    face_y_min: float
    face_y_max: float
    neck_c: np.ndarray
    neck_r: float
    neck_y_min: float
    neck_y_max: float
    shoulder_y: float
    shoulder_z: float
    shoulder_r: float
    shoulder_half_w: float

    @classmethod
    def from_mesh(cls, V: np.ndarray, head_lo: np.ndarray, head_hi: np.ndarray) -> "BodyColliders":
        V = np.asarray(V, dtype=np.float64)
        head_c = np.array([
            0.5 * (head_lo[0] + head_hi[0]),
            head_lo[1] + 0.56 * (head_hi[1] - head_lo[1]),
            0.5 * (head_lo[2] + head_hi[2]),
        ], dtype=np.float64)
        head_h = float(head_hi[1] - head_lo[1])
        rx = 0.5 * float(head_hi[0] - head_lo[0]) * 0.96
        ry = 0.5 * head_h * 0.92
        rz = 0.5 * float(head_hi[2] - head_lo[2]) * 0.92

        # Measure neck radius & center from the band right below the chin
        ny0 = float(head_lo[1]) - 0.08
        ny1 = float(head_lo[1]) + 0.01
        neck_v = V[(V[:, 1] >= ny0) & (V[:, 1] <= ny1) & (np.abs(V[:, 0]) < 0.09)]
        if len(neck_v) >= 16:
            ncx = float(np.median(neck_v[:, 0]))
            ncz = float(np.percentile(neck_v[:, 2], 45))
            nr = float(np.percentile(np.hypot(neck_v[:, 0] - ncx, neck_v[:, 2] - ncz), 88))
            nr = max(0.048, min(0.075, nr))
        else:
            ncx, ncz, nr = float(head_c[0]), float(head_c[2]) - 0.006, 0.056

        # Measure upper-torso / shoulder bar capsule right below the neck
        sy_hi = float(head_lo[1]) - 0.085
        sy_lo = float(head_lo[1]) - 0.25
        sh_v = V[(V[:, 1] >= sy_lo) & (V[:, 1] <= sy_hi) & (np.abs(V[:, 0]) < 0.24)]
        if len(sh_v) >= 24:
            sh_y = float(np.percentile(sh_v[:, 1], 55))
            sh_z = float(np.median(sh_v[:, 2]))
            sh_half_z = 0.5 * float(np.percentile(sh_v[:, 2], 95) - np.percentile(sh_v[:, 2], 5))
            sh_r = max(0.068, min(0.115, sh_half_z + 0.012))
            sh_hw = max(0.14, min(0.22, float(np.percentile(np.abs(sh_v[:, 0]), 92))))
        else:
            sh_y, sh_z, sh_r, sh_hw = float(head_lo[1]) - 0.16, ncz, 0.085, 0.17

        return cls(
            head_c=head_c,
            head_rx=rx,
            head_ry=ry,
            head_rz=rz,
            face_z_limit=float(head_c[2]) + 0.025,
            face_half_w=max(0.066, rx * 0.86),
            face_y_min=float(head_lo[1]) - 0.01,
            face_y_max=float(head_lo[1]) + 0.68 * head_h,
            neck_c=np.array([ncx, 0.5 * (ny0 + ny1), ncz], dtype=np.float64),
            neck_r=nr,
            neck_y_min=sy_hi - 0.02,
            neck_y_max=float(head_lo[1]) + 0.035,
            shoulder_y=sh_y,
            shoulder_z=sh_z,
            shoulder_r=sh_r,
            shoulder_half_w=sh_hw,
        )

    def push_out(self, pt: np.ndarray, pad: float = 0.0035) -> np.ndarray:
        """Project `pt` cleanly outside skull, face corridor, neck cylinder, and shoulder capsule."""
        p = pt.copy()
        # 1) Skull ellipsoid
        if p[1] > self.head_c[1] - self.head_ry * 0.96:
            d = p - self.head_c
            ex, ey, ez = self.head_rx + pad, self.head_ry + pad, self.head_rz + pad
            u = np.array([d[0] / ex, d[1] / ey, d[2] / ez], dtype=np.float64)
            un = float(np.linalg.norm(u))
            if 1e-9 < un < 1.0:
                p = self.head_c + np.array([u[0] * ex, u[1] * ey, u[2] * ez]) / un

        # 2) Front face corridor (+Z front: keep eyes/nose/mouth/chin 100% clear)
        if self.face_y_min < p[1] < self.face_y_max and abs(p[0]) < self.face_half_w and p[2] > self.face_z_limit:
            side = 1.0 if p[0] >= 0.0 else -1.0
            p[0] = side * max(abs(p[0]), self.face_half_w + pad)
            p[2] = min(p[2], self.face_z_limit)

        # 3) Neck vertical cylinder
        if self.neck_y_min <= p[1] <= self.neck_y_max:
            dx = p[0] - self.neck_c[0]
            dz = p[2] - self.neck_c[2]
            dist = float(np.hypot(dx, dz))
            min_r = self.neck_r + pad + 0.004
            if dist < min_r:
                if dist < 1e-6:
                    # Push straight back toward -Z rather than forward into throat
                    p[2] = self.neck_c[2] - min_r
                else:
                    s = min_r / dist
                    p[0] = self.neck_c[0] + dx * s
                    p[2] = self.neck_c[2] + dz * s

        # 4) Upper torso / shoulder horizontal capsule (segment along X)
        sx = float(np.clip(p[0], -self.shoulder_half_w, self.shoulder_half_w))
        seg_pt = np.array([sx, self.shoulder_y, self.shoulder_z], dtype=np.float64)
        dv = p - seg_pt
        dlen = float(np.linalg.norm(dv))
        min_sr = self.shoulder_r + pad
        if dlen < min_sr:
            if dlen < 1e-6:
                p[2] = self.shoulder_z - min_sr
            else:
                # Bias pushed tips slightly back (-Z) or outward (+-X) rather than forward over chest
                if dv[2] > 0.0 and dv[2] < min_sr * 0.45:
                    dv[2] = -abs(dv[2]) - 0.008
                    dlen = float(np.linalg.norm(dv))
                p = seg_pt + (dv / max(1e-9, dlen)) * min_sr
        return p


def _settle_strand(
    pts: np.ndarray,
    seg_len: float,
    colliders: BodyColliders,
    *,
    iters: int = 3,
    gravity_step: float = 0.0018,
) -> np.ndarray:
    """Scalp-pinned length-preserving XPBD-lite relaxation against body colliders."""
    out = pts.copy()
    n = len(out)
    for _ in range(max(1, iters)):
        # Subtle downward settle
        for i in range(1, n):
            t = i / max(1, n - 1)
            out[i, 1] -= gravity_step * (0.25 + 0.75 * t)
            out[i] = colliders.push_out(out[i], pad=0.0038)
        # Distance constraint pass (root pinned at i=0)
        for i in range(1, n):
            d = out[i] - out[i - 1]
            dl = float(np.linalg.norm(d))
            if dl > 1e-9:
                corr = (dl - seg_len) / dl
                if i == 1:
                    out[i] -= d * corr
                else:
                    out[i - 1] += d * (corr * 0.25)
                    out[i] -= d * (corr * 0.75)
            out[i] = colliders.push_out(out[i], pad=0.0038)
    return out


def grow_clump_strand(
    root: np.ndarray,
    normal: np.ndarray,
    flow_dir: np.ndarray,
    colliders: BodyColliders,
    *,
    length: float,
    n_pts: int,
    gravity: np.ndarray,
    offset: float = 0.0028,
    jitter: float = 0.013,
    seed: int = 0,
    curl_amp: float = 0.0038,
    curl_freq: float = 1.25,
    bob_curl_in: bool = False,
) -> np.ndarray:
    """Grow one tangent-hugging strand and settle it cleanly against `BodyColliders`."""
    rng = np.random.default_rng(seed)
    n0 = _norm(normal, (0.0, 1.0, 0.0))
    g = _norm(gravity, (0.0, -1.0, -0.08))
    fd = _norm(flow_dir, (0.0, -1.0, -0.08))

    cur = _project_tangent(fd * 0.85 + g * 0.15, n0)
    if np.linalg.norm(cur) < 1e-5:
        cur = _project_tangent(np.array([0.0, -1.0, -0.25]), n0)
    cur = _norm(cur)

    side = np.cross(cur, n0)
    if np.linalg.norm(side) < 1e-5:
        side = np.cross(cur, np.array([0.0, 0.0, 1.0]))
    side = _norm(side, (1.0, 0.0, 0.0))
    cur = _norm(cur + side * rng.uniform(-0.11, 0.11) + n0 * 0.05)

    seg = length / max(1, n_pts - 1)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    base = colliders.push_out(root + n0 * offset, pad=0.0018)
    pts = [base.copy()]

    for i in range(1, n_pts):
        t = i / max(1, n_pts - 1)
        want = fd * (1.0 - 0.72 * t) + g * (0.30 + 0.70 * t)
        if bob_curl_in and t > 0.65:
            to_neck = _norm(np.array([colliders.neck_c[0] - base[0], -0.45, colliders.neck_c[2] - base[2]]))
            want = want + to_neck * (0.45 * (t - 0.65) / 0.35)
        cur = _norm(cur + (_norm(want) - cur) * (0.38 + 0.44 * t) + rng.normal(0.0, jitter, 3))
        base = base + cur * seg

        wave = np.sin(phase + t * curl_freq * 2.0 * np.pi)
        cand = base + side * (wave * curl_amp * (0.12 + 0.88 * t))
        cand = colliders.push_out(cand, pad=0.0038)
        base = 0.6 * base + 0.4 * cand
        pts.append(cand)

    return _settle_strand(np.asarray(pts, dtype=np.float64), seg, colliders, iters=3, gravity_step=0.0014)


def _strand_tube_with_uv_color(
    seq: np.ndarray,
    n0: np.ndarray,
    width: float,
    sides: int,
    palette: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    tone_jitter: float,
    ao_depth: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build watertight capped tapered tube returning `(verts, faces, uvs, colors_rgba)`."""
    n_rings = len(seq)
    T = np.gradient(seq, axis=0)
    tn = np.linalg.norm(T, axis=1, keepdims=True)
    T = T / (tn + 1e-12)
    if n_rings > 1:
        T[0] = T[1]

    up = np.asarray(n0, dtype=np.float64)
    normals = []
    for i in range(n_rings):
        v = up - np.dot(up, T[i]) * T[i]
        nv = float(np.linalg.norm(v))
        if nv < 1e-9:
            v = np.cross(T[i], (0.0, 0.0, 1.0))
            nv = float(np.linalg.norm(v))
        v = v / max(1e-12, nv)
        normals.append(v)
        up = v
    normals_arr = np.asarray(normals, dtype=np.float64)

    r_col = np.asarray(palette[0], dtype=np.float64)
    m_col = np.asarray(palette[1], dtype=np.float64)
    t_col = np.asarray(palette[2], dtype=np.float64)

    verts: list[np.ndarray] = []
    uvs: list[tuple[float, float]] = []
    colors: list[tuple[int, int, int, int]] = []

    for i in range(n_rings):
        v_coord = i / max(1, n_rings - 1)
        w = width
        if v_coord > 0.68:
            w *= 1.0 - ((v_coord - 0.68) / 0.32) * 0.78
        rad = 0.5 * w

        # Neutral AO + per-strand brightness jitter (so baseColorTexture * COLOR_0 never double-darkens!)
        root_ao = 0.62 + 0.38 * _smoothstep(0.0, 0.30, v_coord)
        val = float(np.clip(root_ao * ao_depth * tone_jitter, 0.35, 1.0))
        c_u8 = int(val * 255)
        rgba = (c_u8, c_u8, c_u8, 255)

        nn = normals_arr[i]
        g = _norm(_project_tangent(T[i], nn), (1.0, 0.0, 0.0))
        b = np.cross(nn, g)
        p = seq[i]
        for k in range(sides):
            ang = 2.0 * np.pi * k / sides
            verts.append(p + rad * (np.cos(ang) * nn + np.sin(ang) * b))
            uvs.append((k / sides, v_coord))
            colors.append(rgba)

    faces: list[list[int]] = []
    for i in range(n_rings - 1):
        b0 = i * sides
        b1 = (i + 1) * sides
        for k in range(sides):
            k2 = (k + 1) % sides
            faces.append([b0 + k, b1 + k, b1 + k2])
            faces.append([b0 + k, b1 + k2, b0 + k2])

    tip_idx = len(verts)
    verts.append(seq[-1])
    uvs.append((0.5, 1.0))
    colors.append(colors[-1])

    root_idx = len(verts)
    verts.append(seq[0])
    uvs.append((0.5, 0.0))
    colors.append(colors[0])

    last_b = (n_rings - 1) * sides
    for k in range(sides):
        k2 = (k + 1) % sides
        faces.append([tip_idx, last_b + k2, last_b + k])
        faces.append([root_idx, k, k2])

    return (
        np.asarray(verts, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
        np.asarray(uvs, dtype=np.float64),
        np.asarray(colors, dtype=np.uint8),
    )


def build_clump_hair(
    V: np.ndarray,
    F: np.ndarray,
    *,
    style: str = "parted",
    color: str = "chestnut",
    n_clumps: int = 1600,
    strands_per: int = 6,
    n_pts: int = 12,
    width: float = 0.0022,
    spread: float = 0.011,
    length: float | None = None,
    seed: int = 1,
    sides: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build cohesive collision-settled hair `(verts, faces, uvs, colors_rgba, stats)`."""
    style_key = style if style in STYLE_DEFAULTS else "parted"
    s_cfg = STYLE_DEFAULTS[style_key]
    eff_len = float(length if length is not None else s_cfg["length"])
    palette = COLOR_PALETTES.get(color.strip().lower(), COLOR_PALETTES["chestnut"])
    gravity = np.array([0.0, -1.0, -0.09], dtype=np.float64)

    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    head_lo, head_hi = head_bbox(V, frac=0.12)
    colliders = BodyColliders.from_mesh(V, head_lo, head_hi)
    head_c = colliders.head_c

    tris = V[F]
    cen = tris.mean(1)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nl = np.linalg.norm(nrm, axis=1)
    ok = nl > 1e-12
    cen, nrm = cen[ok], nrm[ok] / nl[ok, None]

    in_head = (
        (cen[:, 1] >= head_lo[1] + 0.01)
        & (cen[:, 1] <= head_hi[1] + 0.01)
        & (np.abs(cen[:, 0]) <= colliders.head_rx * 1.15)
        & (cen[:, 2] >= head_lo[2] - 0.01)
        & (cen[:, 2] <= head_hi[2] + 0.01)
    )
    cen, nrm = cen[in_head], nrm[in_head]
    rel = cen - head_c

    # Natural forehead/temple/nape hairline (Y-up, +Z = front)
    x_frac = np.clip(np.abs(cen[:, 0]) / max(0.05, colliders.head_rx), 0.0, 1.0)
    front_y = float(head_lo[1]) + 0.74 * float(head_hi[1] - head_lo[1]) - 0.048 * (x_frac ** 1.6)
    back_y = float(head_lo[1]) + 0.16 * float(head_hi[1] - head_lo[1])
    back_blend = np.clip((rel[:, 2] + 0.010) / 0.045, 0.0, 1.0)
    min_y = back_y * (1.0 - back_blend) + front_y * back_blend
    is_face = (rel[:, 2] > 0.025) & (cen[:, 1] < front_y - 0.004)

    keep = (cen[:, 1] >= min_y) & (~is_face) & (nrm[:, 1] > -0.45)
    cand_c, cand_n = cen[keep], nrm[keep]
    if len(cand_c) < 20:
        raise RuntimeError(f"hairline mask left too few roots: {len(cand_c)}")

    rel_y_n = np.clip((cand_c[:, 1] - head_lo[1]) / max(1e-6, head_hi[1] - head_lo[1]), 0.0, 1.0)
    back_boost = np.where((rel[keep, 2] < 0.03) & (rel_y_n > 0.42), 2.45, 1.0)
    w = (0.55 + 0.95 * (rel_y_n ** 1.1)) * back_boost
    w /= w.sum()

    rng = np.random.default_rng(seed)
    all_v, all_f, all_uv, all_col = [], [], [], []
    off = 0

    for c in range(n_clumps):
        ci = int(rng.choice(len(cand_c), p=w))
        croot, cnrm = cand_c[ci], cand_n[ci]
        crel = croot - head_c
        front_w = _smoothstep(-0.020, 0.070, float(crel[2]))

        if style_key == "bangs":
            # Soft forward framing fringe on forehead, downward drape everywhere else
            part_x = float(np.tanh(crel[0] / 0.030))
            front_vec = np.array([part_x * 0.28, -0.88, 0.22], dtype=np.float64)
            down_vec = np.array([part_x * 0.16, -0.96, -0.20], dtype=np.float64)
            flow = _norm(down_vec * (1.0 - 0.65 * front_w) + front_vec * (0.65 * front_w))
        else:
            # Sleek natural center parting that sweeps gently left/right over temples & back
            part_sign = 1.0 if crel[0] >= 0.0 else -1.0
            part_x = part_sign * (0.55 + 0.45 * _smoothstep(0.0, 0.028, abs(float(crel[0]))))
            front_vec = np.array([part_x * 0.68, -0.32, -0.66], dtype=np.float64)
            down_vec = np.array([part_x * 0.18, -0.96, -0.18], dtype=np.float64)
            flow = _norm(down_vec * (1.0 - 0.72 * front_w) + front_vec * (0.72 * front_w))

        flow = _norm(flow + rng.normal(0.0, 0.11, 3))
        clump_len_s = float(rng.uniform(0.76, 1.12)) * (1.0 - (1.0 - s_cfg["front_len_scale"]) * front_w)
        clump_tone = float(rng.uniform(0.84, 1.16))

        ref = np.array([0.0, 0.0, 1.0]) if abs(cnrm[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        t1 = _norm(_project_tangent(ref, cnrm), (1.0, 0.0, 0.0))
        t2 = np.cross(cnrm, t1)

        for s in range(strands_per):
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            rr = spread * float(np.sqrt(rng.uniform(0.0, 1.0)))
            root = croot + t1 * (rr * np.cos(ang)) + t2 * (rr * np.sin(ang))
            # Prevent disk jitter from crossing onto the forehead/face
            if (root[2] - head_c[2]) > 0.025:
                rx_f = min(1.0, abs(float(root[0])) / max(0.05, colliders.head_rx))
                lim_y = float(head_lo[1]) + 0.74 * float(head_hi[1] - head_lo[1]) - 0.044 * (rx_f ** 1.6)
                if root[1] < lim_y:
                    continue

            # Subtle inner/outer layering (inner strands slightly darker & hug scalp closer)
            is_inner = (s % 2 == 0)
            ao_depth = 0.80 if is_inner else 1.04
            offset = 0.0022 if is_inner else 0.0040
            slen = eff_len * clump_len_s * float(rng.uniform(0.64, 1.14))
            swid = width * float(rng.uniform(0.70, 1.32))
            tone_j = clump_tone * float(rng.uniform(0.90, 1.10))

            seq = grow_clump_strand(
                root,
                cnrm,
                flow,
                colliders,
                length=slen,
                n_pts=n_pts,
                gravity=gravity,
                offset=offset,
                jitter=0.012,
                curl_amp=0.0036 * float(rng.uniform(0.5, 1.5)),
                curl_freq=1.25 * float(rng.uniform(0.8, 1.3)),
                seed=seed + c * 100 + s,
                bob_curl_in=(style_key == "bob"),
            )
            n_w = _norm(_project_tangent(np.cross(flow, cnrm), cnrm), (1.0, 0.0, 0.0))
            v, f, uv, col = _strand_tube_with_uv_color(
                seq, n_w, swid, sides, palette, tone_jitter=tone_j, ao_depth=ao_depth
            )
            all_v.append(v)
            all_f.append(f + off)
            all_uv.append(uv)
            all_col.append(col)
            off += len(v)

    verts = np.concatenate(all_v, axis=0)
    faces = np.concatenate(all_f, axis=0)
    uvs = np.concatenate(all_uv, axis=0)
    colors = np.concatenate(all_col, axis=0)

    face_hits = int(
        (
            (verts[:, 2] > colliders.face_z_limit + 0.005)
            & (verts[:, 1] > colliders.face_y_min)
            & (verts[:, 1] < colliders.face_y_max - 0.015)
            & (np.abs(verts[:, 0]) < colliders.face_half_w - 0.004)
        ).sum()
    )
    neck_hits = int(
        (
            (verts[:, 1] >= colliders.neck_y_min)
            & (verts[:, 1] <= colliders.neck_y_max)
            & (np.hypot(verts[:, 0] - colliders.neck_c[0], verts[:, 2] - colliders.neck_c[2]) < colliders.neck_r - 0.002)
        ).sum()
    )
    stats = {
        "style": style_key,
        "color": color,
        "n_candidates": int(len(cand_c)),
        "verts": int(len(verts)),
        "faces": int(len(faces)),
        "has_uv": bool(uvs.shape == (len(verts), 2)),
        "has_color": bool(colors.shape == (len(verts), 4)),
        "face_hits": face_hits,
        "neck_hits": neck_hits,
        "head_c": np.round(head_c, 4).tolist(),
        "neck_r": round(colliders.neck_r, 4),
        "strand_y_bounds": [round(float(verts[:, 1].min()), 3), round(float(verts[:, 1].max()), 3)],
        "strand_z_bounds": [round(float(verts[:, 2].min()), 3), round(float(verts[:, 2].max()), 3)],
    }
    return verts, faces, uvs, colors, stats


def build_hair_strand_textures(
    color: str = "chestnut",
    *,
    size: int = 256,
) -> tuple[Any, Any]:
    """Generate procedural `(albedo_img, roughness_img)` PIL images mapped to tube `(u, v=0 root->1 tip)`."""
    from PIL import Image

    palette = COLOR_PALETTES.get(color.strip().lower(), COLOR_PALETTES["chestnut"])
    r_col = np.asarray(palette[0], dtype=np.float64)
    m_col = np.asarray(palette[1], dtype=np.float64)
    t_col = np.asarray(palette[2], dtype=np.float64)

    u = np.linspace(0.0, 1.0, size, endpoint=False)[None, :]  # around tube circumference
    v = np.linspace(0.0, 1.0, size)[:, None]                  # 0=root -> 1=tip

    # Root-to-tip melanin gradient (rich dark roots -> warm glossy body -> slightly lighter tips)
    k_lo = np.clip(v / 0.50, 0.0, 1.0)[..., None]
    k_hi = np.clip((v - 0.50) / 0.50, 0.0, 1.0)[..., None]
    base = r_col * (1.0 - k_lo) + m_col * k_lo
    base = base * (1.0 - k_hi) + t_col * k_hi

    # Fine longitudinal hair-fibre striations along U (makes each tube read as a bundle of silky strands!)
    rng = np.random.default_rng(7)
    freqs = (14.0, 29.0, 53.0, 89.0)
    striation = np.zeros((1, size), dtype=np.float64)
    for f in freqs:
        ph = float(rng.uniform(0.0, 2.0 * np.pi))
        striation += np.sin(2.0 * np.pi * f * u + ph) * (12.0 / f)
    striation = 0.86 + 0.14 * np.clip(striation, -1.0, 1.0)

    # Subtle glossy sheen band around mid-length (Chiang-inspired highlight modulation)
    sheen_band = np.exp(-((v - 0.42) / 0.18) ** 2) * 0.14
    root_ao = 0.58 + 0.42 * np.clip(v / 0.28, 0.0, 1.0)
    rgb = np.clip(base * striation[..., None] * root_ao[..., None] + sheen_band[..., None] * m_col, 0.0, 1.0)
    albedo_img = Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")

    # Roughness map: satin hair sheen (never wet plastic)
    rough = np.clip(0.58 - 0.14 * np.exp(-((v - 0.44) / 0.24) ** 2) + 0.06 * (1.0 - striation), 0.38, 0.72)
    rough_img = Image.fromarray((rough * 255.0).astype(np.uint8), mode="L")
    return albedo_img, rough_img


def _rename_glb_color_attr(glb_path: Path) -> None:
    """Rename trimesh's custom `_color_0` glTF primitive attribute to standard `COLOR_0` if present."""
    import json
    import struct

    raw = glb_path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        return
    j_len, j_type = struct.unpack_from("<II", raw, 12)
    if j_type != 0x4E4F534A:
        return
    json_bytes = raw[20 : 20 + j_len]
    rest = raw[20 + j_len :]
    doc = json.loads(json_bytes.decode("utf-8"))
    changed = False
    for mesh in doc.get("meshes") or []:
        for prim in mesh.get("primitives") or []:
            attrs = prim.get("attributes") or {}
            if "_color_0" in attrs and "COLOR_0" not in attrs:
                attrs["COLOR_0"] = attrs.pop("_color_0")
                changed = True
    if not changed:
        return
    new_j = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(new_j) % 4)) % 4
    new_j += b" " * pad
    total_len = 12 + 8 + len(new_j) + len(rest)
    out = struct.pack("<III", 0x46546C67, 2, total_len) + struct.pack("<II", len(new_j), 0x4E4F534A) + new_j + rest
    glb_path.write_bytes(out)


def export_hair_scene(
    body_glb: str | Path,
    out_glb: str | Path,
    *,
    style: str = "parted",
    color: str = "chestnut",
    n_clumps: int = 1600,
    strands_per: int = 6,
    width: float = 0.0022,
    length: float | None = None,
    seed: int = 1,
    include_body: bool = True,
) -> dict[str, Any]:
    """Load `body_glb`, build UV+vertex-color settled clump hair, and export `out_glb`."""
    import trimesh

    sc = trimesh.load(str(body_glb))
    if isinstance(sc, trimesh.Scene):
        geom_name = "base" if "base" in sc.geometry else next(iter(sc.geometry.keys()))
        body = sc.geometry[geom_name]
    else:
        body = sc

    sv, sf, suv, scol, stats = build_clump_hair(
        body.vertices,
        body.faces,
        style=style,
        color=color,
        n_clumps=n_clumps,
        strands_per=strands_per,
        width=width,
        length=length,
        seed=seed,
    )
    out = trimesh.Scene()
    if include_body:
        bg = body.copy()
        bg.visual = trimesh.visual.ColorVisuals(bg, vertex_colors=np.full((len(bg.vertices), 4), [208, 178, 158, 255], dtype=np.uint8))
        out.add_geometry(bg, node_name="Body", geom_name="Body")

    # Attach procedural hair-fibre PBR texture (TEXCOORD_0) + standard COLOR_0 vertex AO
    albedo_img, rough_img = build_hair_strand_textures(color=color, size=256)
    mat = trimesh.visual.material.PBRMaterial(
        name=f"Hair_{color}",
        baseColorTexture=albedo_img,
        metallicRoughnessTexture=rough_img,
        baseColorFactor=[255, 255, 255, 255],
        metallicFactor=0.0,
        roughnessFactor=0.52,
    )
    clm = trimesh.Trimesh(vertices=sv, faces=sf, process=False)
    clm.visual = trimesh.visual.TextureVisuals(uv=suv, material=mat)
    # Also store per-vertex melanin/AO color cleanly; renamed to standard glTF COLOR_0 below
    clm.vertex_attributes["color_0"] = scol.astype(np.float32) / 255.0
    out.add_geometry(clm, node_name="Clumps", geom_name="Clumps")

    out_path = Path(out_glb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.export(str(out_path))
    _rename_glb_color_attr(out_path)
    stats["out_glb"] = str(out_path)
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build collision-settled, UV+AO clump hair GLB.")
    p.add_argument("--body", default="/home/ginarks/projects/humanoid/3d/benchmark/HEROINE_BENCHMARK_v2_nuderef.glb")
    p.add_argument("--out", default="/tmp/hair_clump.glb")
    p.add_argument("--style", choices=tuple(STYLE_DEFAULTS.keys()), default="parted")
    p.add_argument("--color", choices=tuple(COLOR_PALETTES.keys()), default="chestnut")
    p.add_argument("--clumps", type=int, default=1600)
    p.add_argument("--strands-per", type=int, default=6)
    p.add_argument("--width", type=float, default=0.0022)
    p.add_argument("--length", type=float, default=None)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--hair-only", action="store_true", help="Export only the Hair mesh without Body.")
    args = p.parse_args(argv)

    stats = export_hair_scene(
        args.body,
        args.out,
        style=args.style,
        color=args.color,
        n_clumps=args.clumps,
        strands_per=args.strands_per,
        width=args.width,
        length=args.length,
        seed=args.seed,
        include_body=(not args.hair_only),
    )
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
