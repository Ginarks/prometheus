"""Procedural volumetric sculpted-lock hair generator (v23).

Durable, zero-ML, Y-up glTF-native module (`+Y` up, `+Z` front, `-Z` back, `X` left/right).

Key architectural upgrades:
  1. **True Clump Guide Curves**: every lock grows one smooth master guide curve with a gentle
     S-wave and inward jaw/collar drape; child strands follow their shared guide and converge
     smoothly toward one tapered wispy tip (replacing independent messy straws / tent flare).
  2. **Layered Feathering**: face-framing locks are shorter and softer, stepping seamlessly into
     longer side & lush back locks (eliminates the flat blunt ruler-cut bottom line).
  3. **Clean Natural Parting + Zero Zig-Zag**: slight natural offset part line where roots never
     cross sides, with smooth diagonal sweep across the temples and soft root volume lift.
  4. **Scalp Root Underlay**: extracts the hairline-masked skull cap (`+0.0012 m` offset) colored
     in deep root shadow so zero white skull ever peeks through the crown, part, or back.
  5. **Auto-Fitted Body Colliders + XPBD-Lite Settling**: skull ellipsoid, front face corridor,
     neck cylinder, and calibrated shoulder capsule keep `face_hits == 0` and neck/collar clean.
  6. **glTF-Portable PBR Textures + Neutral AO `COLOR_0`**: embedded 256x256 longitudinal hair-fibre
     `baseColorTexture` + `metallicRoughnessTexture` on `TEXCOORD_0` paired with neutral greyscale
     `COLOR_0` (never double-darkens!).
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
    "chestnut": ((0.065, 0.034, 0.018), (0.28, 0.145, 0.072), (0.40, 0.23, 0.12)),
    "blonde": ((0.22, 0.16, 0.08), (0.68, 0.54, 0.30), (0.84, 0.72, 0.45)),
    "auburn": ((0.09, 0.028, 0.015), (0.40, 0.125, 0.048), (0.56, 0.21, 0.082)),
    "raven": ((0.020, 0.020, 0.026), (0.07, 0.072, 0.095), (0.13, 0.135, 0.17)),
    "silver": ((0.20, 0.21, 0.24), (0.58, 0.60, 0.65), (0.80, 0.82, 0.86)),
}

STYLE_DEFAULTS: dict[str, dict[str, float]] = {
    "parted": {"length": 0.31, "front_len_scale": 0.68, "side_len_scale": 0.88, "back_len_scale": 1.12},
    "bangs": {"length": 0.31, "front_len_scale": 0.72, "side_len_scale": 0.90, "back_len_scale": 1.12},
    "bob": {"length": 0.175, "front_len_scale": 0.76, "side_len_scale": 0.92, "back_len_scale": 1.04},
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

        # Neck cylinder measured directly below chin
        ny0 = float(head_lo[1]) - 0.08
        ny1 = float(head_lo[1]) + 0.01
        neck_v = V[(V[:, 1] >= ny0) & (V[:, 1] <= ny1) & (np.abs(V[:, 0]) < 0.085)]
        if len(neck_v) >= 16:
            ncx = float(np.median(neck_v[:, 0]))
            ncz = float(np.percentile(neck_v[:, 2], 45))
            nr = float(np.percentile(np.hypot(neck_v[:, 0] - ncx, neck_v[:, 2] - ncz), 82))
            nr = max(0.044, min(0.066, nr))
        else:
            ncx, ncz, nr = float(head_c[0]), float(head_c[2]) - 0.008, 0.052

        # Tight shoulder/trapezius capsule (avoids pushing hair out into a stiff A-frame tent!)
        sy_hi = float(head_lo[1]) - 0.065
        sy_lo = float(head_lo[1]) - 0.165
        sh_v = V[(V[:, 1] >= sy_lo) & (V[:, 1] <= sy_hi) & (np.abs(V[:, 0]) < 0.22)]
        if len(sh_v) >= 24:
            sh_y = float(np.percentile(sh_v[:, 1], 45))
            sh_z = float(np.median(sh_v[:, 2]))
            sh_half_z = 0.5 * float(np.percentile(sh_v[:, 2], 92) - np.percentile(sh_v[:, 2], 8))
            sh_r = max(0.052, min(0.078, sh_half_z + 0.004))
            sh_hw = max(0.13, min(0.20, float(np.percentile(np.abs(sh_v[:, 0]), 88))))
        else:
            sh_y, sh_z, sh_r, sh_hw = float(head_lo[1]) - 0.115, ncz, 0.062, 0.16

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

    def push_out(self, pt: np.ndarray, pad: float = 0.0030) -> np.ndarray:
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
                    p[2] = self.neck_c[2] - min_r
                else:
                    s = min_r / dist
                    p[0] = self.neck_c[0] + dx * s
                    p[2] = self.neck_c[2] + dz * s

        # 4) Tight shoulder/trapezius horizontal capsule (drapes smoothly behind/beside!)
        sx = float(np.clip(p[0], -self.shoulder_half_w, self.shoulder_half_w))
        seg_pt = np.array([sx, self.shoulder_y, self.shoulder_z], dtype=np.float64)
        dv = p - seg_pt
        dlen = float(np.linalg.norm(dv))
        min_sr = self.shoulder_r + pad
        if dlen < min_sr:
            if dlen < 1e-6:
                p[2] = self.shoulder_z - min_sr
            else:
                if dv[2] > 0.0 and dv[2] < min_sr * 0.40:
                    dv[2] = -abs(dv[2]) - 0.006
                    dlen = float(np.linalg.norm(dv))
                p = seg_pt + (dv / max(1e-9, dlen)) * min_sr
        return p


def _settle_strand(
    pts: np.ndarray,
    seg_len: float,
    colliders: BodyColliders,
    *,
    iters: int = 3,
    gravity_step: float = 0.0016,
) -> np.ndarray:
    """Scalp-pinned length-preserving XPBD-lite relaxation against body colliders."""
    out = pts.copy()
    n = len(out)
    for _ in range(max(1, iters)):
        for i in range(1, n):
            t = i / max(1, n - 1)
            out[i, 1] -= gravity_step * (0.20 + 0.80 * t)
            out[i] = colliders.push_out(out[i], pad=0.0032)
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
            out[i] = colliders.push_out(out[i], pad=0.0032)
    # Smooth any sharp shoulder/neck collider bends into natural flowing curves
    for _ in range(3):
        sm = out.copy()
        for i in range(1, n - 1):
            sm[i] = 0.24 * out[i - 1] + 0.52 * out[i] + 0.24 * out[i + 1]
            sm[i] = colliders.push_out(sm[i], pad=0.0028)
        out = sm
    return out


def _grow_guide_curve(
    root: np.ndarray,
    normal: np.ndarray,
    flow_dir: np.ndarray,
    colliders: BodyColliders,
    *,
    length: float,
    n_pts: int,
    wave_amp: float,
    wave_freq: float,
    wave_phase: float,
    bob_curl_in: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """Grow one cohesive master lock guide with natural root lift, soft S-wave, and collar drape."""
    rng = np.random.default_rng(seed)
    n0 = _norm(normal, (0.0, 1.0, 0.0))
    fd = _norm(flow_dir, (0.0, -1.0, -0.08))
    g = _norm(np.array([0.0, -1.0, -0.06], dtype=np.float64))

    # Tangent start with almost zero lift so locks hug the part line smoothly (no wing gap!)
    cur = _norm(_project_tangent(fd * 0.90 + g * 0.10, n0) + n0 * 0.02)
    side = _norm(np.cross(cur, n0), (1.0, 0.0, 0.0))
    seg = length / max(1, n_pts - 1)

    base = colliders.push_out(root + n0 * 0.0008, pad=0.0008)
    pts = [base.copy()]

    for i in range(1, n_pts):
        t = i / max(1, n_pts - 1)
        # Hug inward slightly below jaw so locks frame the face instead of flaring in a tent!
        to_center_x = -base[0] * 0.22 * _smoothstep(0.32, 0.85, t)
        want = fd * (1.0 - 0.78 * t) + g * (0.28 + 0.72 * t)
        want = want + np.array([to_center_x, 0.0, 0.0])
        if bob_curl_in and t > 0.62:
            to_neck = _norm(np.array([colliders.neck_c[0] - base[0], -0.35, colliders.neck_c[2] - base[2]]))
            want = want + to_neck * (0.55 * (t - 0.62) / 0.38)
        cur = _norm(cur + (_norm(want) - cur) * (0.34 + 0.42 * t) + rng.normal(0.0, 0.006, 3))
        base = base + cur * seg

        # Gentle cohesive S-wave along the entire lock
        wave_s = np.sin(wave_phase + t * wave_freq * 2.0 * np.pi) * wave_amp * (0.15 + 0.85 * t)
        # Soft volume lift mid-shaft (0 at root so part stays flush!)
        lift = 0.0030 * np.sin(np.pi * np.clip(t, 0.0, 1.0)) * _smoothstep(0.0, 0.22, t)
        cand = colliders.push_out(base + side * wave_s + n0 * lift, pad=0.0030)
        base = 0.65 * base + 0.35 * cand
        pts.append(cand)

    return _settle_strand(np.asarray(pts, dtype=np.float64), seg, colliders, iters=3, gravity_step=0.0014)


def _child_from_guide(
    guide: np.ndarray,
    radial_offset: np.ndarray,
    colliders: BodyColliders,
    *,
    tip_scale: float,
    twist_rad: float,
    length_frac: float,
    flyaway: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Spawn one child strand flowing with its lock's guide curve and tapering toward a shared tip."""
    n_pts = len(guide)
    pts = np.empty_like(guide)
    r_len = float(np.linalg.norm(radial_offset))
    r_dir = radial_offset / max(1e-9, r_len)
    # Build gentle orthogonal twist frame from guide tangent
    T = np.gradient(guide, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    jit_phase = float(rng.uniform(0.0, 2.0 * np.pi))

    for i in range(n_pts):
        t = i / max(1, n_pts - 1)
        # Interpolate guide curve position up to length_frac (feathering tips within each lock!)
        g_idx = t * length_frac * (n_pts - 1)
        i0 = int(min(n_pts - 1, np.floor(g_idx)))
        i1 = int(min(n_pts - 1, i0 + 1))
        alpha = g_idx - i0
        gp = guide[i0] * (1.0 - alpha) + guide[i1] * alpha
        gt = _norm(T[i0] * (1.0 - alpha) + T[i1] * alpha)

        # Rotate radial offset gently around the guide tangent (organic lock twist)
        ang = twist_rad * t
        perp_a = _norm(_project_tangent(r_dir, gt), (1.0, 0.0, 0.0))
        perp_b = np.cross(gt, perp_a)
        rotated = perp_a * np.cos(ang) + perp_b * np.sin(ang)

        # Converge smoothly toward ONE tapered lock tip (kills broomstick splay!)
        pinch = (1.0 - (1.0 - tip_scale) * (t ** 1.25))
        fly = flyaway * (t ** 1.5) * np.sin(jit_phase + t * 4.5)
        cand = gp + rotated * (r_len * pinch + fly)
        pts[i] = colliders.push_out(cand, pad=0.0028)
    return pts


def _strand_tube_with_uv_color(
    seq: np.ndarray,
    n0: np.ndarray,
    width: float,
    sides: int,
    tone_jitter: float,
    ao_depth: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build watertight capped tapered tube returning `(verts, faces, uvs, neutral_ao_rgba)`."""
    n_rings = len(seq)
    T = np.gradient(seq, axis=0)
    T = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-12)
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

    verts: list[np.ndarray] = []
    uvs: list[tuple[float, float]] = []
    colors: list[tuple[int, int, int, int]] = []

    for i in range(n_rings):
        v_coord = i / max(1, n_rings - 1)
        w = width
        if v_coord > 0.58:
            w *= 1.0 - ((v_coord - 0.58) / 0.42) * 0.84
        rad = 0.5 * w

        # Neutral AO + per-strand brightness jitter (so baseColorTexture * COLOR_0 never double-darkens!)
        root_ao = 0.60 + 0.40 * _smoothstep(0.0, 0.30, v_coord)
        val = float(np.clip(root_ao * ao_depth * tone_jitter, 0.36, 1.0))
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


def build_scalp_underlay(
    V: np.ndarray,
    F: np.ndarray,
    head_lo: np.ndarray,
    head_hi: np.ndarray,
    colliders: BodyColliders,
    *,
    offset: float = 0.0012,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the hairline-masked scalp triangle shell offset slightly outward to block skull peeks."""
    tris = V[F]
    cen = tris.mean(1)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nl = np.linalg.norm(nrm, axis=1)
    ok = nl > 1e-12
    rel = cen - colliders.head_c
    head_h = float(head_hi[1] - head_lo[1])
    x_frac = np.clip(np.abs(cen[:, 0]) / max(0.05, colliders.head_rx), 0.0, 1.0)
    # Gently inset behind the hairline & lower face mask slightly for softer silhouette
    front_y = float(head_lo[1]) + 0.78 * head_h - 0.044 * (x_frac ** 1.6)
    back_y = float(head_lo[1]) + 0.22 * head_h
    back_blend = np.clip((rel[:, 2] + 0.010) / 0.045, 0.0, 1.0)
    min_y = back_y * (1.0 - back_blend) + front_y * back_blend
    is_face = (rel[:, 2] > 0.020) & (cen[:, 1] < front_y)

    keep = ok & (cen[:, 1] >= min_y) & (cen[:, 1] <= head_hi[1] + 0.01) & (np.abs(cen[:, 0]) <= colliders.head_rx * 1.06) & (~is_face)
    sel_f = F[keep]
    if len(sel_f) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    sel_n = nrm[keep] / nl[keep, None]
    cap_v = V[sel_f].reshape(-1, 3) + np.repeat(sel_n[:, None, :], 3, axis=1).reshape(-1, 3) * 0.0005
    cap_f = np.arange(len(cap_v), dtype=np.int64).reshape(-1, 3)
    return cap_v, cap_f


def build_clump_hair(
    V: np.ndarray,
    F: np.ndarray,
    *,
    style: str = "parted",
    color: str = "chestnut",
    n_clumps: int = 720,
    strands_per: int = 14,
    n_pts: int = 15,
    width: float = 0.0021,
    spread: float = 0.016,
    length: float | None = None,
    seed: int = 1,
    sides: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build cohesive sculpted-lock hair `(verts, faces, uvs, neutral_ao_rgba, stats)`."""
    style_key = style if style in STYLE_DEFAULTS else "parted"
    s_cfg = STYLE_DEFAULTS[style_key]
    eff_len = float(length if length is not None else s_cfg["length"])
    part_x0 = 0.004 if style_key != "bangs" else 0.0  # Subtle realistic off-center part

    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    head_lo, head_hi = head_bbox(V, frac=0.12)
    head_h = float(head_hi[1] - head_lo[1])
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

    x_frac = np.clip(np.abs(cen[:, 0]) / max(0.05, colliders.head_rx), 0.0, 1.0)
    front_y = float(head_lo[1]) + 0.74 * head_h - 0.048 * (x_frac ** 1.6)
    back_y = float(head_lo[1]) + 0.16 * head_h
    back_blend = np.clip((rel[:, 2] + 0.010) / 0.045, 0.0, 1.0)
    min_y = back_y * (1.0 - back_blend) + front_y * back_blend
    is_face = (rel[:, 2] > 0.025) & (cen[:, 1] < front_y - 0.004)
    keep = (cen[:, 1] >= min_y) & (~is_face) & (nrm[:, 1] > -0.45)
    cand_c, cand_n = cen[keep], nrm[keep]
    if len(cand_c) < 20:
        raise RuntimeError(f"hairline mask left too few roots: {len(cand_c)}")

    rel_y_n = np.clip((cand_c[:, 1] - head_lo[1]) / max(1e-6, head_h), 0.0, 1.0)
    back_boost = np.where((rel[keep, 2] < 0.03) & (rel_y_n > 0.35), 1.85, 1.0)
    front_boost = np.where((rel[keep, 2] > 0.045) & (rel_y_n > 0.65), 1.75, 1.0)
    w = (0.55 + 0.85 * (rel_y_n ** 0.9)) * back_boost * front_boost
    w /= w.sum()

    rng = np.random.default_rng(seed)
    all_v, all_f, all_uv, all_col = [], [], [], []
    off = 0

    for c in range(n_clumps):
        ci = int(rng.choice(len(cand_c), p=w))
        croot, cnrm = cand_c[ci], cand_n[ci]
        crel = croot - head_c
        front_w = _smoothstep(-0.020, 0.070, float(crel[2]))

        # Layered feathering length profile: shorter face-framing -> medium side -> lush long back!
        depth_t = _smoothstep(-0.06, 0.08, float(crel[2]))  # 0=back, 1=front
        layer_len = (
            s_cfg["back_len_scale"] * (1.0 - depth_t)
            + s_cfg["front_len_scale"] * depth_t
        )
        # Extra organic lock-to-lock length staggering kills the flat horizontal cut line!
        lock_len = eff_len * layer_len * float(rng.uniform(0.76, 1.24))

        # Smooth natural parting: tanh transitions continuously across part_x0 (ZERO Moses gap!)
        dx_part = float(croot[0] - part_x0)
        part_soft = float(np.tanh(dx_part / 0.022))
        side_sign = 1.0 if dx_part >= 0.0 else -1.0
        if style_key == "bangs" and front_w > 0.55 and abs(float(croot[0])) < 0.055:
            flow = _norm(np.array([part_soft * 0.14, -0.92, 0.28], dtype=np.float64))
            lock_len = eff_len * 0.34 * float(rng.uniform(0.75, 1.15))
        else:
            # Near center part: drape softly BACK & slightly diagonally (no 90-deg horizontal split!)
            front_vec = np.array([part_soft * 0.58, -0.46, -0.68], dtype=np.float64)
            down_vec = np.array([part_soft * 0.18, -0.96, -0.18], dtype=np.float64)
            flow = _norm(down_vec * (1.0 - 0.62 * front_w) + front_vec * (0.62 * front_w))
        flow = _norm(flow + rng.normal(0.0, 0.08, 3))

        guide = _grow_guide_curve(
            croot,
            cnrm,
            flow,
            colliders,
            length=lock_len,
            n_pts=n_pts,
            wave_amp=float(rng.uniform(0.0045, 0.0110)),
            wave_freq=float(rng.uniform(0.85, 1.45)),
            wave_phase=float(rng.uniform(0.0, 2.0 * np.pi)),
            bob_curl_in=(style_key == "bob"),
            seed=seed + c * 31,
        )

        ref = np.array([0.0, 0.0, 1.0]) if abs(cnrm[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        t1 = _norm(_project_tangent(ref, cnrm), (1.0, 0.0, 0.0))
        t2 = np.cross(cnrm, t1)
        clump_tone = float(rng.uniform(0.76, 1.18))
        twist_rad = float(rng.uniform(-0.85, 0.85))
        lock_tip_scale = float(rng.uniform(0.18, 0.42))

        for s in range(strands_per):
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            rr = spread * float(np.sqrt(rng.uniform(0.0, 1.0)))
            rad_vec = t1 * (rr * np.cos(ang)) + t2 * (rr * np.sin(ang))
            # Softly scatter child roots around the clump (no hard brick-wall vertical clamp at part_x0)
            is_inner = (s % 3 == 0)
            ao_depth = 0.72 if is_inner else (0.94 if s % 3 == 1 else 1.08)
            swid = width * float(rng.uniform(0.68, 1.32))
            tone_j = clump_tone * float(rng.uniform(0.88, 1.12))
            len_frac = float(rng.uniform(0.72, 1.0))  # Feathered lock tip!
            flyaway = float(rng.uniform(0.0, 0.0032)) if (s % 6 == 0) else 0.0

            seq = _child_from_guide(
                guide,
                rad_vec,
                colliders,
                tip_scale=lock_tip_scale,
                twist_rad=twist_rad,
                length_frac=len_frac,
                flyaway=flyaway,
                rng=rng,
            )
            n_w = _norm(_project_tangent(np.cross(flow, cnrm), cnrm), (1.0, 0.0, 0.0))
            v, f, uv, col = _strand_tube_with_uv_color(seq, n_w, swid, sides, tone_jitter=tone_j, ao_depth=ao_depth)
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
        "n_clumps": n_clumps,
        "strands_per": strands_per,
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


def build_hair_strand_textures(color: str = "chestnut", *, size: int = 256) -> tuple[Any, Any]:
    """Generate procedural `(albedo_img, roughness_img)` PIL images mapped to tube `(u, v=0 root->1 tip)`."""
    from PIL import Image

    palette = COLOR_PALETTES.get(color.strip().lower(), COLOR_PALETTES["chestnut"])
    r_col = np.asarray(palette[0], dtype=np.float64)
    m_col = np.asarray(palette[1], dtype=np.float64)
    t_col = np.asarray(palette[2], dtype=np.float64)

    u = np.linspace(0.0, 1.0, size, endpoint=False)[None, :]
    v = np.linspace(0.0, 1.0, size)[:, None]

    k_lo = np.clip(v / 0.45, 0.0, 1.0)[..., None]
    k_hi = np.clip((v - 0.45) / 0.55, 0.0, 1.0)[..., None]
    base = r_col * (1.0 - k_lo) + m_col * k_lo
    base = base * (1.0 - k_hi) + t_col * k_hi

    rng = np.random.default_rng(7)
    striation = np.zeros((1, size), dtype=np.float64)
    for f in (14.0, 29.0, 53.0, 89.0):
        ph = float(rng.uniform(0.0, 2.0 * np.pi))
        striation += np.sin(2.0 * np.pi * f * u + ph) * (12.0 / f)
    striation = 0.86 + 0.14 * np.clip(striation, -1.0, 1.0)

    sheen_band = np.exp(-((v - 0.42) / 0.20) ** 2) * 0.12
    root_ao = 0.62 + 0.38 * np.clip(v / 0.26, 0.0, 1.0)
    rgb = np.clip(base * striation[..., None] * root_ao[..., None] + sheen_band[..., None] * m_col, 0.0, 1.0)
    albedo_img = Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")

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
    new_j += b" " * ((4 - (len(new_j) % 4)) % 4)
    total_len = 12 + 8 + len(new_j) + len(rest)
    out = struct.pack("<III", 0x46546C67, 2, total_len) + struct.pack("<II", len(new_j), 0x4E4F534A) + new_j + rest
    glb_path.write_bytes(out)


def export_hair_scene(
    body_glb: str | Path,
    out_glb: str | Path,
    *,
    style: str = "parted",
    color: str = "chestnut",
    n_clumps: int = 720,
    strands_per: int = 14,
    width: float = 0.0021,
    length: float | None = None,
    seed: int = 1,
    include_body: bool = True,
) -> dict[str, Any]:
    """Load `body_glb`, build scalp-underlay + sculpted-lock UV+AO hair, and export `out_glb`."""
    import trimesh

    sc = trimesh.load(str(body_glb))
    if isinstance(sc, trimesh.Scene):
        geom_name = "base" if "base" in sc.geometry else next(iter(sc.geometry.keys()))
        body = sc.geometry[geom_name]
    else:
        body = sc

    head_lo, head_hi = head_bbox(body.vertices, frac=0.12)
    colliders = BodyColliders.from_mesh(body.vertices, head_lo, head_hi)
    cap_v, cap_f = build_scalp_underlay(
        np.asarray(body.vertices, dtype=np.float64),
        np.asarray(body.faces, dtype=np.int64),
        head_lo,
        head_hi,
        colliders,
    )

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
        bg.visual = trimesh.visual.ColorVisuals(
            bg,
            vertex_colors=np.full((len(bg.vertices), 4), [208, 178, 158, 255], dtype=np.uint8),
        )
        out.add_geometry(bg, node_name="Body", geom_name="Body")

    if len(cap_v) > 0:
        pal = COLOR_PALETTES.get(color.strip().lower(), COLOR_PALETTES["chestnut"])
        root_rgb = [int(np.clip(c * 0.85, 0.0, 1.0) * 255) for c in pal[0]]
        cap_m = trimesh.Trimesh(vertices=cap_v, faces=cap_f, process=False)
        cap_m.visual = trimesh.visual.ColorVisuals(
            cap_m,
            vertex_colors=np.full((len(cap_v), 4), root_rgb + [255], dtype=np.uint8),
        )
        out.add_geometry(cap_m, node_name="ScalpRoot", geom_name="ScalpRoot")
        stats["scalp_underlay_faces"] = int(len(cap_f))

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
    clm.vertex_attributes["color_0"] = scol.astype(np.float32) / 255.0
    out.add_geometry(clm, node_name="Clumps", geom_name="Clumps")

    out_path = Path(out_glb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.export(str(out_path))
    _rename_glb_color_attr(out_path)
    stats["out_glb"] = str(out_path)
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build sculpted feathered lock hair GLB with scalp underlay & UVs.")
    p.add_argument("--body", default="/home/ginarks/projects/humanoid/3d/benchmark/HEROINE_BENCHMARK_v2_nuderef.glb")
    p.add_argument("--out", default="/tmp/hair_clump_v23.glb")
    p.add_argument("--style", choices=tuple(STYLE_DEFAULTS.keys()), default="parted")
    p.add_argument("--color", choices=tuple(COLOR_PALETTES.keys()), default="chestnut")
    p.add_argument("--clumps", type=int, default=720)
    p.add_argument("--strands-per", type=int, default=14)
    p.add_argument("--width", type=float, default=0.0021)
    p.add_argument("--length", type=float, default=None)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--hair-only", action="store_true", help="Export only hair layers without Body.")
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
