"""Modular Composed HairGroup Groom Engine (`gintools/hair_groom.py`).

Inspired by `baitouwuya/any-hair`, `HairDeck`, and `VRoid Studio`:
Instead of one monolithic "root + gravity" loop, every hairstyle is a **declarative recipe
of modular `HairGroup`s** with real **root-lift volume**, multi-tier radial loft (inner / mid /
outer wisps), unified outward normals, and optional sculpted hair-tie accessories:

  - `parted_lush`: voluminous layered long waves with root-lift crown & soft curtain frame
  - `bob_vol`: lush rounded French bob with inward C-curl & airy cheek-framing wisps
  - `ponytail`: sleek gathered scalp + hair-tie ring + lush arched high ponytail
  - `twintails`: gathered scalp + dual hair-ties + bouncing twin-tails + swept bangs
  - `topbun`: sleek pulled-back scalp + hair-tie + lush coiled volumetric top bun
  - `braid`: gathered scalp + real 3-strand interlocking helical braid down the back
  - `curly_puff`: high-volume coily/helical cloud with bold dimensional silhouette
  - `wolf_bangs`: layered swept bangs + choppy cheek layers + flared volumetric back
"""

from __future__ import annotations

from typing import Any

import numpy as np

from gintools.clump_hair import COLOR_PALETTES, BodyColliders, _norm, _project_tangent, build_scalp_underlay
from gintools.hair_card_atlas import MeshScalpCollider, _ribbon_from_guide
from gintools.hair_cards import head_bbox

GROOM_STYLES: tuple[str, ...] = (
    "parted_lush",
    "bob_vol",
    "ponytail",
    "twintails",
    "topbun",
    "braid",
    "curly_puff",
    "wolf_bangs",
)


def _sample_scalp_roots(
    V: np.ndarray,
    F: np.ndarray,
    head_lo: np.ndarray,
    head_hi: np.ndarray,
    head_c: np.ndarray,
    head_rx: float,
    *,
    zone: str = "all",
    front_lift: float = 0.74,
) -> tuple[np.ndarray, np.ndarray]:
    tris = V[F]
    cen = tris.mean(1)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nl = np.linalg.norm(nrm, axis=1)
    ok = nl > 1e-12
    cen, nrm = cen[ok], nrm[ok] / nl[ok, None]
    head_h = float(head_hi[1] - head_lo[1])
    rel = cen - head_c
    x_frac = np.clip(np.abs(cen[:, 0]) / max(0.05, head_rx), 0.0, 1.0)
    front_y = float(head_lo[1]) + front_lift * head_h - 0.044 * (x_frac ** 1.5)
    back_y = float(head_lo[1]) + 0.16 * head_h
    b_blend = np.clip((rel[:, 2] + 0.010) / 0.045, 0.0, 1.0)
    min_y = back_y * (1.0 - b_blend) + front_y * b_blend
    is_face = (rel[:, 2] > 0.025) & (cen[:, 1] < front_y - 0.004)
    in_h = (cen[:, 1] >= min_y) & (~is_face) & (nrm[:, 1] > -0.45) & (cen[:, 1] <= head_hi[1] + 0.012)

    if zone == "bangs":
        in_h &= (rel[:, 2] > 0.032) & (cen[:, 1] > float(head_lo[1]) + 0.68 * head_h) & (np.abs(cen[:, 0]) < head_rx * 0.78)
    elif zone == "crown":
        in_h &= cen[:, 1] > float(head_hi[1]) - 0.058
    elif zone == "back":
        in_h &= rel[:, 2] <= 0.025
    elif zone == "left":
        in_h &= cen[:, 0] < -0.004
    elif zone == "right":
        in_h &= cen[:, 0] > 0.004

    pts, ns = cen[in_h], nrm[in_h]
    if len(pts) < 8:
        pts, ns = cen[(cen[:, 1] >= min_y) & (~is_face)], nrm[(cen[:, 1] >= min_y) & (~is_face)]
    return pts, ns


def _smooth_guide(guide: np.ndarray, passes: int = 2) -> np.ndarray:
    g = guide.copy()
    if len(g) >= 5:
        for _ in range(passes):
            g[1:-1] = 0.24 * g[:-2] + 0.52 * g[1:-1] + 0.24 * g[2:]
    return g


def _build_torus_tie(center: np.ndarray, axis: np.ndarray, major_r: float = 0.022, minor_r: float = 0.006, segs: int = 20, rings: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Create a small smooth hair-tie / scrunchie ring aligned to `axis`."""
    ax = _norm(axis, (0.0, 0.0, -1.0))
    ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = _norm(np.cross(ax, ref))
    v = _norm(np.cross(ax, u))
    verts = []
    for i in range(segs):
        a = 2.0 * np.pi * i / segs
        ca, sa = np.cos(a), np.sin(a)
        radial = ca * u + sa * v
        rc = center + major_r * radial
        for j in range(rings):
            b = 2.0 * np.pi * j / rings
            verts.append(rc + minor_r * (np.cos(b) * radial + np.sin(b) * ax))
    faces = []
    for i in range(segs):
        i1 = (i + 1) % segs
        for j in range(rings):
            j1 = (j + 1) % rings
            a0 = i * rings + j
            b0 = i1 * rings + j
            c0 = i1 * rings + j1
            d0 = i * rings + j1
            faces.append([a0, b0, c0])
            faces.append([a0, c0, d0])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


class _CardBuilder:
    def __init__(self, head_c: np.ndarray, scalp_col: MeshScalpCollider):
        self.head_c = head_c
        self.scalp_col = scalp_col
        self.v: list[np.ndarray] = []
        self.f: list[np.ndarray] = []
        self.uv: list[np.ndarray] = []
        self.n: list[np.ndarray] = []
        self.off = 0

    def add(self, guide: np.ndarray, width_dir: np.ndarray, card_width: float, strip_idx: int, *, arch_cup: float = 0.0040, ref_c: np.ndarray | None = None) -> None:
        v, f, uv, vn = _ribbon_from_guide(
            guide,
            width_dir,
            card_width,
            strip_idx,
            head_c=(ref_c if ref_c is not None else self.head_c),
            arch_cup=arch_cup,
        )
        self.v.append(v); self.f.append(f + self.off); self.uv.append(uv); self.n.append(vn)
        self.off += len(v)

    def build(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.concatenate(self.v, axis=0),
            np.concatenate(self.f, axis=0),
            np.concatenate(self.uv, axis=0),
            np.concatenate(self.n, axis=0),
        )


def _add_drape_group(
    cb: _CardBuilder,
    rng: np.random.Generator,
    roots: np.ndarray,
    nrms: np.ndarray,
    scalp_col: MeshScalpCollider,
    head_c: np.ndarray,
    *,
    n_cards: int,
    length: float,
    root_lift: float = 0.011,
    volume_loft: float = 0.012,
    card_width: float = 0.025,
    part_x0: float = 0.004,
    bob_curl_in: bool = False,
    flare_tips: bool = False,
    wave_amp_mul: float = 1.0,
    n_pts: int = 16,
) -> None:
    rel_y = np.clip((roots[:, 1] - roots[:, 1].min()) / max(1e-5, roots[:, 1].max() - roots[:, 1].min()), 0.0, 1.0)
    w = 0.55 + 1.25 * (rel_y ** 0.85)
    w /= w.sum()
    for c in range(n_cards):
        tier = c / max(1, n_cards)
        if tier < 0.42:
            loft, strip_idx, cup, pad_base = 0.002, 0, 0.0032, 0.0018
        elif tier < 0.78:
            loft, strip_idx, cup, pad_base = volume_loft * 0.65, 1, 0.0042, 0.0045
        else:
            loft, strip_idx, cup, pad_base = volume_loft * 1.15, int(rng.choice([2, 3])), 0.0046, 0.0075

        ri = int(rng.choice(len(roots), p=w))
        root, rn = roots[ri], nrms[ri]
        part_soft = float(np.tanh((float(root[0]) - part_x0) / 0.022))
        front_w = max(0.0, float((root[2] - head_c[2]) / 0.09))
        lock_len = length * float(rng.uniform(0.80, 1.22))
        if front_w > 0.3:
            lock_len *= 0.82 if bob_curl_in else 0.90

        # Real salon root-lift: springs gently outward off scalp before cascading downward!
        lift_dir = _norm(rn * 0.82 + np.array([part_soft * 0.25, 0.45, -0.10]))
        flow = _norm(np.array([
            part_soft * (0.18 + 0.38 * front_w),
            -0.92 + 0.32 * front_w,
            -0.20 - 0.38 * front_w,
        ]))
        wave_ph = float(rng.uniform(0.0, 2.0 * np.pi))
        wave_amp = float(rng.uniform(0.004, 0.011)) * wave_amp_mul * (1.25 if tier >= 0.78 else 0.85)
        wave_freq = float(rng.uniform(0.9, 1.6))

        guide = []
        cur = root + rn * (0.002 + loft * 0.3)
        step = lock_len / max(1, n_pts - 1)
        vel = lift_dir
        side_dir = _norm(np.cross(flow, rn), (1.0, 0.0, 0.0))
        for i in range(n_pts):
            t = i / max(1, n_pts - 1)
            # Blend from outward root-lift (t=0..0.18) -> smooth gravity cascade -> bob curl / flare!
            lift_w = np.exp(-((t / 0.16) ** 2))
            desired = _norm(lift_dir * (lift_w * 0.95) + flow * (1.0 - lift_w * 0.55) + np.array([0.0, -0.55 * t, 0.0]))
            if bob_curl_in and t > 0.58:
                to_neck = _norm(np.array([head_c[0] - cur[0], -0.45, head_c[2] - cur[2]]))
                desired = _norm(desired * 0.55 + to_neck * 0.45 * ((t - 0.58) / 0.42))
            elif flare_tips and t > 0.62:
                out_rad = _norm(np.array([cur[0] - head_c[0], -0.20, cur[2] - head_c[2]]))
                desired = _norm(desired * 0.60 + out_rad * 0.40 * ((t - 0.62) / 0.38))
            wave = side_dir * (wave_amp * np.sin(wave_ph + t * wave_freq * 2.0 * np.pi) * (0.2 + 0.8 * t))
            vel = _norm(vel * 0.48 + desired * 0.52)
            if i > 0:
                cur = cur + vel * step + wave * (1.0 / n_pts)
                # Extra lush radial root-volume puff around upper head!
                puff = root_lift * np.sin(np.pi * np.clip(t / 0.55, 0.0, 1.0)) + loft * (0.35 + 0.65 * t)
                cur = scalp_col.push_out(cur, pad=pad_base + puff * 0.55)
            else:
                cur = scalp_col.push_out(cur, pad=0.0014 + loft * 0.25)
            guide.append(cur.copy())

        guide_arr = _smooth_guide(np.asarray(guide, dtype=np.float64), passes=2)
        for i in range(len(guide_arr)):
            t = i / max(1, n_pts - 1)
            puff = root_lift * 0.35 * np.sin(np.pi * np.clip(t / 0.5, 0.0, 1.0))
            guide_arr[i] = scalp_col.push_out(guide_arr[i], pad=pad_base + puff)
        wdir = _norm(_project_tangent(np.cross(flow, rn), flow), (1.0, 0.0, 0.0))
        cw = card_width * float(rng.uniform(0.84, 1.28)) * (0.86 if tier >= 0.78 else 1.12)
        cb.add(guide_arr, wdir, cw, strip_idx, arch_cup=cup)


def _add_swept_bangs(
    cb: _CardBuilder,
    rng: np.random.Generator,
    roots: np.ndarray,
    nrms: np.ndarray,
    scalp_col: MeshScalpCollider,
    head_c: np.ndarray,
    *,
    n_cards: int = 120,
    length: float = 0.092,
    card_width: float = 0.018,
    sweep_sign: float = 1.0,
) -> None:
    """Soft arched face-framing curtain/side-swept bangs stopping gracefully above eyebrows!"""
    n_pts = 11
    for c in range(n_cards):
        ri = int(rng.integers(0, len(roots)))
        root, rn = roots[ri], nrms[ri]
        s_dir = float(np.sign(root[0])) if abs(root[0]) > 0.012 else sweep_sign
        lock_len = length * float(rng.uniform(0.76, 1.16))
        guide = []
        p = root + rn * float(rng.uniform(0.005, 0.012))
        for i in range(n_pts):
            t = i / (n_pts - 1)
            # Soft arched forward loft clearing forehead cleanly -> gently sweeping sideways toward temples
            d = _norm(np.array([s_dir * (0.38 + 0.42 * t), -0.82, 0.24 - 0.34 * t]))
            if i > 0:
                p = p + d * (lock_len / (n_pts - 1))
                p[2] = max(p[2], float(head_c[2]) + 0.082 + 0.008 * np.sin(np.pi * t))
            guide.append(p.copy())
        g = _smooth_guide(np.asarray(guide, dtype=np.float64), passes=2)
        wdir = np.array([1.0, 0.0, 0.0]) if abs(s_dir) < 0.5 else _norm(np.array([0.85, 0.10, -s_dir * 0.45]))
        cb.add(g, wdir, card_width * float(rng.uniform(0.78, 1.15)), int(rng.choice([1, 2, 3])), arch_cup=0.0036)


def _add_gathered_scalp(
    cb: _CardBuilder,
    rng: np.random.Generator,
    roots: np.ndarray,
    nrms: np.ndarray,
    scalp_col: MeshScalpCollider,
    tie_pos: np.ndarray,
    *,
    n_cards: int = 380,
    card_width: float = 0.024,
) -> None:
    """Pull every scalp root sleekly across the skull straight into the hair-tie anchor `tie_pos`!"""
    n_pts = 11
    for c in range(n_cards):
        ri = int(rng.integers(0, len(roots)))
        root, rn = roots[ri], nrms[ri]
        pad = 0.0018 if (c % 2 == 0) else 0.0048
        pts = []
        for i in range(n_pts):
            t = i / (n_pts - 1)
            # Slight graceful arch near crown so gathered scalp still has healthy soft volume!
            p = root * (1.0 - t) + tie_pos * t + rn * (0.008 * np.sin(np.pi * t))
            p = scalp_col.push_out(p, pad=pad)
            pts.append(p)
        g = _smooth_guide(np.asarray(pts, dtype=np.float64), passes=2)
        for i in range(len(g)):
            g[i] = scalp_col.push_out(g[i], pad=pad * 0.85)
        t_dir = _norm(tie_pos - root)
        wdir = _norm(_project_tangent(np.cross(t_dir, rn), t_dir), (1.0, 0.0, 0.0))
        cb.add(g, wdir, card_width * float(rng.uniform(0.85, 1.25)), 0 if (c % 3 == 0) else 1, arch_cup=0.0032)


def _add_tail_drop(
    cb: _CardBuilder,
    rng: np.random.Generator,
    tie_pos: np.ndarray,
    out_dir: np.ndarray,
    scalp_col: MeshScalpCollider,
    *,
    n_cards: int = 420,
    length: float = 0.36,
    spread: float = 0.048,
    card_width: float = 0.024,
) -> None:
    """Lush arched fountain ponytail / twin-tail erupting cleanly out of `tie_pos`!"""
    od = _norm(out_dir, (0.0, 0.35, -0.94))
    n_pts = 15
    for c in range(n_cards):
        tier = c / max(1, n_cards)
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        rad_j = float(rng.uniform(0.0, 0.015))
        jitter = np.array([np.cos(ang), np.sin(ang) * 0.65, np.sin(ang) * 0.45])
        start = tie_pos + jitter * rad_j
        lock_len = length * float(rng.uniform(0.76, 1.22))
        sp = spread * float(rng.uniform(0.45, 1.35)) * (1.25 if tier > 0.7 else 0.85)
        wph = float(rng.uniform(0.0, 2.0 * np.pi))
        guide = []
        p = start.copy()
        for i in range(n_pts):
            t = i / (n_pts - 1)
            # Fountain lift outward -> graceful gravity cascade with soft fanning volume!
            dir_v = _norm(
                od * np.exp(-t * 2.3)
                + np.array([jitter[0] * sp * 6.0 * t, -1.05 * (t ** 0.75), jitter[2] * sp * 3.5 * t - 0.14])
            )
            if i > 0:
                p = p + dir_v * (lock_len / (n_pts - 1))
                p = p + np.array([0.004 * np.sin(wph + t * 5.2) * t, 0.0, 0.004 * np.cos(wph + t * 5.2) * t])
                p = scalp_col.push_out(p, pad=0.006 + 0.006 * t)
            guide.append(p.copy())
        g = _smooth_guide(np.asarray(guide, dtype=np.float64), passes=2)
        wdir = _norm(np.array([np.cos(ang + 1.57), 0.15, np.sin(ang + 1.57)]), (1.0, 0.0, 0.0))
        strip_idx = 0 if tier < 0.40 else (1 if tier < 0.76 else int(rng.choice([2, 3])))
        cb.add(g, wdir, card_width * float(rng.uniform(0.82, 1.26)), strip_idx, arch_cup=0.0045, ref_c=tie_pos)


def _add_coil_bun(
    cb: _CardBuilder,
    rng: np.random.Generator,
    bun_center: np.ndarray,
    *,
    n_cards: int = 340,
    bun_r: float = 0.056,
    card_width: float = 0.024,
) -> None:
    """Lush coiled top bun formed from spiraled overlapping volumetric hair ribbons!"""
    n_pts = 14
    for c in range(n_cards):
        phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
        lat0 = float(rng.uniform(-0.45, 0.55)) * np.pi
        r_loc = bun_r * float(rng.uniform(0.68, 1.12))
        turns = float(rng.uniform(0.75, 1.45)) * (1.0 if (c % 2 == 0) else -1.0)
        pts = []
        for i in range(n_pts):
            t = i / (n_pts - 1)
            phi = phi0 + turns * np.pi * t
            lat = lat0 * (1.0 - 0.55 * t) + 0.25 * np.sin(t * np.pi)
            rr = r_loc * (0.85 + 0.22 * np.sin(np.pi * t))
            pts.append(bun_center + np.array([
                rr * np.cos(lat) * np.cos(phi),
                rr * np.sin(lat) * 0.88,
                rr * np.cos(lat) * np.sin(phi),
            ]))
        g = _smooth_guide(np.asarray(pts, dtype=np.float64), passes=1)
        wdir = _norm(np.array([0.0, 1.0, 0.0]) + rng.normal(0.0, 0.25, 3))
        cb.add(g, wdir, card_width * float(rng.uniform(0.85, 1.25)), int(rng.choice([0, 1, 2])), arch_cup=0.0042, ref_c=bun_center)


def _add_three_strand_braid(
    cb: _CardBuilder,
    rng: np.random.Generator,
    tie_pos: np.ndarray,
    scalp_col: MeshScalpCollider,
    *,
    n_cards: int = 360,
    length: float = 0.42,
    amp: float = 0.022,
    card_width: float = 0.024,
) -> None:
    """Real 3-strand interlocking helical braid tapering cleanly toward a wispy tassel tip!"""
    n_pts = 20
    for c in range(n_cards):
        strand_i = c % 3
        ph = (2.0 * np.pi * strand_i) / 3.0 + float(rng.uniform(-0.22, 0.22))
        r_j = float(rng.uniform(0.0, 0.008))
        ang_j = float(rng.uniform(0.0, 2.0 * np.pi))
        pts = []
        for i in range(n_pts):
            t = i / (n_pts - 1)
            taper = 1.0 - 0.62 * (t ** 1.15)
            bx = np.sin(ph + t * 5.2 * np.pi) * amp * taper + r_j * np.cos(ang_j)
            bz = np.cos(ph + t * 5.2 * np.pi) * (amp * 0.65) * taper + r_j * np.sin(ang_j) - 0.028 * t
            by = -length * t
            p = tie_pos + np.array([bx, by, bz])
            p = scalp_col.push_out(p, pad=0.008)
            pts.append(p)
        g = _smooth_guide(np.asarray(pts, dtype=np.float64), passes=1)
        wdir = _norm(np.array([np.cos(ph), 0.1, np.sin(ph)]))
        cb.add(g, wdir, card_width * float(rng.uniform(0.80, 1.15)) * (1.0 - 0.25 * (c % 2)), 0 if (c % 3 == 0) else 1, arch_cup=0.0045, ref_c=tie_pos)


def _add_curly_puff(
    cb: _CardBuilder,
    rng: np.random.Generator,
    roots: np.ndarray,
    nrms: np.ndarray,
    scalp_col: MeshScalpCollider,
    head_c: np.ndarray,
    *,
    n_cards: int = 1150,
    coil_len: float = 0.115,
    card_width: float = 0.026,
) -> None:
    """High-volume coily/helical curl cloud bursting boldly outward from the scalp!"""
    n_pts = 12
    for c in range(n_cards):
        ri = int(rng.integers(0, len(roots)))
        root, rn = roots[ri], nrms[ri]
        out = _norm(rn * 0.72 + _norm(root - head_c) * 0.45 + rng.normal(0.0, 0.28, 3))
        u = _norm(np.cross(out, np.array([0.0, 1.0, 0.0]) if abs(out[1]) < 0.8 else np.array([1.0, 0.0, 0.0])))
        v = _norm(np.cross(out, u))
        cl = coil_len * float(rng.uniform(0.65, 1.38))
        r_helix = float(rng.uniform(0.010, 0.022))
        turns = float(rng.uniform(1.6, 2.8))
        ph = float(rng.uniform(0.0, 2.0 * np.pi))
        pts = []
        for i in range(n_pts):
            t = i / (n_pts - 1)
            ang = ph + turns * 2.0 * np.pi * t
            gravity_droop = np.array([0.0, -0.028 * (t ** 1.6), 0.0])
            p = root + out * (cl * t) + (u * np.cos(ang) + v * np.sin(ang)) * (r_helix * (0.35 + 0.65 * t)) + gravity_droop
            p = scalp_col.push_out(p, pad=0.002 + 0.008 * t)
            pts.append(p)
        g = _smooth_guide(np.asarray(pts, dtype=np.float64), passes=1)
        cb.add(g, u, card_width * float(rng.uniform(0.85, 1.35)), int(rng.choice([1, 2, 3])), arch_cup=0.0055)


def build_hair_groom(
    V: np.ndarray,
    F: np.ndarray,
    *,
    style: str = "parted_lush",
    color: str = "chestnut",
    n_cards: int = 1200,
    seed: int = 19,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], dict[str, Any]]:
    """Build any of the 8 composed volumetric hairstyles + optional hair-tie accessory geometry."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    head_lo, head_hi = head_bbox(V, frac=0.12)
    head_h = float(head_hi[1] - head_lo[1])
    colliders = BodyColliders.from_mesh(V, head_lo, head_hi)
    scalp_col = MeshScalpCollider(V, F, head_lo, head_hi, base_col=colliders)
    head_c = scalp_col.head_c

    cap_v, cap_f = build_scalp_underlay(V, F, head_lo, head_hi, colliders, offset=0.0005)
    roots_all, nrms_all = _sample_scalp_roots(V, F, head_lo, head_hi, head_c, scalp_col.head_rx, zone="all")
    roots_bangs, nrms_bangs = _sample_scalp_roots(V, F, head_lo, head_hi, head_c, scalp_col.head_rx, zone="bangs")

    rng = np.random.default_rng(seed)
    cb = _CardBuilder(head_c, scalp_col)
    tie_vs, tie_fs = [], []
    t_off = 0

    def add_tie(pos: np.ndarray, axis: np.ndarray, maj: float = 0.022, mn: float = 0.007) -> None:
        nonlocal t_off
        tv, tf = _build_torus_tie(pos, axis, major_r=maj, minor_r=mn)
        tie_vs.append(tv); tie_fs.append(tf + t_off); t_off += len(tv)

    st = style.strip().lower()
    if st == "bob_vol":
        _add_drape_group(cb, rng, roots_all, nrms_all, scalp_col, head_c, n_cards=int(n_cards * 0.90), length=0.22, root_lift=0.015, volume_loft=0.016, card_width=0.026, bob_curl_in=True)
        _add_swept_bangs(cb, rng, roots_bangs, nrms_bangs, scalp_col, head_c, n_cards=int(n_cards * 0.14), length=0.088)
    elif st == "ponytail":
        tie = np.array([head_c[0], float(head_hi[1]) - 0.042, float(head_lo[2]) + 0.006])
        add_tie(tie, np.array([0.0, 0.35, -0.94]), maj=0.024, mn=0.008)
        _add_gathered_scalp(cb, rng, roots_all, nrms_all, scalp_col, tie, n_cards=int(n_cards * 0.44))
        _add_tail_drop(cb, rng, tie, np.array([0.0, 0.38, -0.92]), scalp_col, n_cards=int(n_cards * 0.56), length=0.40, spread=0.056)
    elif st == "twintails":
        tl = np.array([head_c[0] - scalp_col.head_rx * 0.92, float(head_hi[1]) - 0.072, float(head_c[2]) - 0.026])
        tr = np.array([head_c[0] + scalp_col.head_rx * 0.92, float(head_hi[1]) - 0.072, float(head_c[2]) - 0.026])
        rl, nl = _sample_scalp_roots(V, F, head_lo, head_hi, head_c, scalp_col.head_rx, zone="left")
        rr, nr = _sample_scalp_roots(V, F, head_lo, head_hi, head_c, scalp_col.head_rx, zone="right")
        add_tie(tl, np.array([-0.85, 0.25, -0.45]), maj=0.020, mn=0.007)
        add_tie(tr, np.array([0.85, 0.25, -0.45]), maj=0.020, mn=0.007)
        _add_gathered_scalp(cb, rng, rl, nl, scalp_col, tl, n_cards=int(n_cards * 0.20))
        _add_gathered_scalp(cb, rng, rr, nr, scalp_col, tr, n_cards=int(n_cards * 0.20))
        _add_tail_drop(cb, rng, tl, np.array([-0.72, 0.28, -0.52]), scalp_col, n_cards=int(n_cards * 0.26), length=0.38, spread=0.048)
        _add_tail_drop(cb, rng, tr, np.array([0.72, 0.28, -0.52]), scalp_col, n_cards=int(n_cards * 0.26), length=0.38, spread=0.048)
        _add_swept_bangs(cb, rng, roots_bangs, nrms_bangs, scalp_col, head_c, n_cards=int(n_cards * 0.14), length=0.086)
    elif st == "topbun":
        tie = np.array([head_c[0], float(head_hi[1]) + 0.012, float(head_c[2]) - 0.028])
        bun_c = tie + np.array([0.0, 0.042, -0.006])
        add_tie(tie, np.array([0.0, 0.96, -0.25]), maj=0.028, mn=0.008)
        _add_gathered_scalp(cb, rng, roots_all, nrms_all, scalp_col, tie, n_cards=int(n_cards * 0.52))
        _add_coil_bun(cb, rng, bun_c, n_cards=int(n_cards * 0.48), bun_r=0.056)
    elif st == "braid":
        tie = np.array([head_c[0], float(head_lo[1]) + 0.16 * head_h, float(head_lo[2]) + 0.002])
        add_tie(tie, np.array([0.0, 0.0, -1.0]), maj=0.022, mn=0.007)
        _add_gathered_scalp(cb, rng, roots_all, nrms_all, scalp_col, tie, n_cards=int(n_cards * 0.52))
        _add_three_strand_braid(cb, rng, tie, scalp_col, n_cards=int(n_cards * 0.48), length=0.40)
    elif st == "curly_puff":
        _add_curly_puff(cb, rng, roots_all, nrms_all, scalp_col, head_c, n_cards=n_cards, coil_len=0.118, card_width=0.028)
    elif st == "wolf_bangs":
        _add_drape_group(cb, rng, roots_all, nrms_all, scalp_col, head_c, n_cards=int(n_cards * 0.80), length=0.31, root_lift=0.020, volume_loft=0.020, card_width=0.025, flare_tips=True, wave_amp_mul=1.45)
        _add_swept_bangs(cb, rng, roots_bangs, nrms_bangs, scalp_col, head_c, n_cards=int(n_cards * 0.22), length=0.098, card_width=0.020)
    else:  # parted_lush (default)
        _add_drape_group(cb, rng, roots_all, nrms_all, scalp_col, head_c, n_cards=n_cards, length=0.36, root_lift=0.018, volume_loft=0.018, card_width=0.026, wave_amp_mul=1.25)

    hv, hf, huv, hnrm = cb.build()
    tie_v = np.concatenate(tie_vs, axis=0) if tie_vs else np.zeros((0, 3), dtype=np.float64)
    tie_f = np.concatenate(tie_fs, axis=0) if tie_fs else np.zeros((0, 3), dtype=np.int64)
    face_hits = int(
        (
            (hv[:, 2] > scalp_col.face_z_limit + 0.006)
            & (hv[:, 1] > scalp_col.face_y_min)
            & (hv[:, 1] < scalp_col.face_y_max - 0.015)
            & (np.abs(hv[:, 0]) < scalp_col.face_half_w - 0.004)
        ).sum()
    )
    stats = {
        "style": st,
        "color": color,
        "n_cards": int(n_cards),
        "verts": int(len(hv)),
        "faces": int(len(hf)),
        "has_tie_accessory": bool(len(tie_f) > 0),
        "scalp_underlay_faces": int(len(cap_f)),
        "face_hits": face_hits,
        "strand_y_bounds": [round(float(hv[:, 1].min()), 3), round(float(hv[:, 1].max()), 3)],
        "strand_z_bounds": [round(float(hv[:, 2].min()), 3), round(float(hv[:, 2].max()), 3)],
    }
    return hv, hf, huv, hnrm, (cap_v, cap_f), (tie_v, tie_f), stats
