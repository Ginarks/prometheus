"""Modular 3D Facial Hair Engine — Beards & Mustaches (`gintools/facial_hair.py`).

Generates real layered alpha-card 3D facial hair as a separate **`FacialHair`** glTF layer
using the exact same AAA baked hair-card atlas as `hair_groom.py` — zero floating blobs,
zero plastic tubes, 100% conformant to ANY face shape (including MPFB2 masculine presets
and `mesh_wrap.py` concept faces).

Styles:
  - `none`         : clean-shaven
  - `mustache`     : classic tapered upper-lip mustache
  - `goatee`       : sculpted mustache + soul patch + trimmed chin goatee
  - `short_beard`  : crisp trimmed boxed beard hugging jaw, cheeks & chin
  - `full_beard`   : lush layered hero / Viking beard tapering smoothly below chin
  - `elder_beard`  : long stately sage / wizard beard with layered drape
"""

from __future__ import annotations

from typing import Any

import numpy as np

from gintools.clump_hair import _norm
from gintools.hair_cards import head_bbox

BEARD_STYLES: tuple[str, ...] = (
    "none",
    "mustache",
    "goatee",
    "short_beard",
    "full_beard",
    "elder_beard",
)


def _ribbon(
    guide: np.ndarray,
    side_axis: np.ndarray,
    width: float,
    tile_idx: int,
    *,
    skin_normal: np.ndarray | None = None,
    n_tiles: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp tapered double-sided alpha-card ribbon along `guide` aligned to `skin_normal`."""
    n = len(guide)
    u0 = (tile_idx % n_tiles) / n_tiles + 0.015
    u1 = ((tile_idx % n_tiles) + 1) / n_tiles - 0.015
    verts, uvs, nrms = [], [], []
    side = _norm(side_axis, (1.0, 0.0, 0.0))
    ref_n = _norm(skin_normal, (0.0, 0.0, 1.0)) if skin_normal is not None else np.array([0.0, 0.0, 1.0])
    for i, p in enumerate(guide):
        t = i / max(1, n - 1)
        # Soft full root, graceful taper at tip
        w = width * (0.65 + 0.35 * np.sin(min(1.0, t * 1.15) * np.pi * 0.65)) * (1.0 - 0.56 * (t ** 1.6))
        p_next = guide[min(n - 1, i + 1)]
        p_prev = guide[max(0, i - 1)]
        tang = _norm(p_next - p_prev, (0.0, -1.0, 0.0))
        out_n = _norm(np.cross(side, tang), ref_n)
        if float(np.dot(out_n, ref_n)) < 0.0:
            out_n = -out_n
        verts.append(p - 0.5 * w * side)
        verts.append(p + 0.5 * w * side)
        # Flip V so dense opaque roots sit at guide[0] (skin anchor) and feather at tip!
        uvs.append((u0, 1.0 - t))
        uvs.append((u1, 1.0 - t))
        nrms.append(out_n)
        nrms.append(out_n)
    faces = []
    for i in range(n - 1):
        b = i * 2
        faces.append([b, b + 1, b + 2])
        faces.append([b + 1, b + 3, b + 2])
    return (
        np.asarray(verts, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
        np.asarray(uvs, dtype=np.float64),
        np.asarray(nrms, dtype=np.float64),
    )


def _sample_face_zone(
    V: np.ndarray,
    F: np.ndarray,
    head_lo: np.ndarray,
    head_hi: np.ndarray,
    *,
    zone: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample outward-facing surface triangle centers & normals in beard/mustache zones."""
    head_h = max(0.08, float(head_hi[1] - head_lo[1]))
    head_cz = 0.5 * float(head_lo[2] + head_hi[2])
    tris = V[F]
    cen = tris.mean(1)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nl = np.linalg.norm(nrm, axis=1)
    ok = nl > 1e-12
    cen, nrm = cen[ok], nrm[ok] / nl[ok, None]
    hy = (cen[:, 1] - float(head_lo[1])) / head_h
    ax = np.abs(cen[:, 0])
    front_z = cen[:, 2] - head_cz

    if zone == "mustache":
        # Upper lip band: hy ~ 0.165..0.228, narrow X, clearly forward of face center
        mask = (hy >= 0.162) & (hy <= 0.228) & (ax <= 0.036) & (front_z > 0.055) & (nrm[:, 2] > 0.15)
    elif zone == "chin":
        # Lower chin + soul patch directly below mouth slit
        mask = (hy >= 0.012) & (hy <= 0.118) & (ax <= 0.032) & (front_z > 0.030) & (nrm[:, 2] > -0.15)
    elif zone == "jaw":
        # Full jawline, sideburns, lower cheeks & under-chin!
        mouth_gap = (hy >= 0.122) & (hy <= 0.168) & (ax <= 0.025)
        side_y_ok = hy <= (0.21 + 0.22 * np.clip(ax / 0.068, 0.0, 1.0))
        mask = (hy >= 0.000) & side_y_ok & (~mouth_gap) & (ax <= 0.080) & (front_z > -0.020) & (nrm[:, 2] > -0.65)
    else:
        mask = np.zeros(len(cen), dtype=bool)
    pts, ns = cen[mask], nrm[mask]
    return pts, ns


def build_facial_hair(
    V: np.ndarray,
    F: np.ndarray,
    *,
    style: str = "short_beard",
    seed: int = 23,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build modular alpha-card 3D facial hair (`FacialHair`) for any humanoid face."""
    st = style.strip().lower()
    if st in ("", "none", "clean", "shaved"):
        ev = np.zeros((0, 3), dtype=np.float64)
        ef = np.zeros((0, 3), dtype=np.int64)
        euv = np.zeros((0, 2), dtype=np.float64)
        en = np.zeros((0, 3), dtype=np.float64)
        return ev, ef, euv, en, {"style": "none", "cards": 0, "faces": 0}

    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    head_lo, head_hi = head_bbox(V, frac=0.12)
    head_h = max(0.08, float(head_hi[1] - head_lo[1]))
    head_cx = float(np.median(V[V[:, 1] >= float(head_lo[1])][:, 0]))
    rng = np.random.default_rng(seed)

    vs, fs, uvs, ns = [], [], [], []
    off = 0
    n_cards = 0

    def _emit(guide: np.ndarray, side_ax: np.ndarray, w: float, sn: np.ndarray | None = None) -> None:
        nonlocal off, n_cards
        rv, rf, ruv, rn = _ribbon(guide, side_ax, w, int(rng.integers(0, 4)), skin_normal=sn)
        vs.append(rv); fs.append(rf + off); uvs.append(ruv); ns.append(rn)
        off += len(rv)
        n_cards += 1

    # 1) Mustache (present on mustache, goatee, short_beard, full_beard, elder_beard)
    m_pts, m_nrm = _sample_face_zone(V, F, head_lo, head_hi, zone="mustache")
    if len(m_pts) >= 4:
        m_cnt = 140 if st == "mustache" else (110 if st in ("goatee", "short_beard") else 140)
        m_len = 0.026 if st == "mustache" else (0.022 if st in ("goatee", "short_beard") else 0.030)
        m_w = 0.012 if st == "mustache" else 0.012
        for _ in range(m_cnt):
            ri = int(rng.integers(0, len(m_pts)))
            r, rn = m_pts[ri], m_nrm[ri]
            sx = np.sign(r[0] - head_cx) if abs(r[0] - head_cx) > 0.004 else float(rng.choice([-1.0, 1.0]))
            # Sweep gracefully outward & downward around mouth corners!
            out_dir = _norm(np.array([sx * 0.62, -0.78, 0.24]) + rn * 0.22 + rng.normal(0.0, 0.12, 3))
            ln = m_len * float(rng.uniform(0.70, 1.25))
            pts = []
            for i in range(6):
                t = i / 5.0
                curl = np.array([sx * 0.006 * (t ** 2), -0.004 * t, 0.0025 * (1.0 - t)]) if st == "mustache" else np.zeros(3)
                pts.append(r + rn * 0.0038 + out_dir * (ln * t) + curl)
            side_ax = _norm(np.cross(out_dir, rn), (1.0, 0.0, 0.0))
            _emit(np.asarray(pts), side_ax, m_w * float(rng.uniform(0.85, 1.25)), rn)

    # 2) Chin tuft / goatee
    if st == "goatee":
        c_pts, c_nrm = _sample_face_zone(V, F, head_lo, head_hi, zone="chin")
        if len(c_pts) >= 4:
            for _ in range(210):
                ri = int(rng.integers(0, len(c_pts)))
                r, rn = c_pts[ri], c_nrm[ri]
                flow = _norm(np.array([(r[0] - head_cx) * -1.1, -0.96, 0.18]) + rn * 0.20 + rng.normal(0.0, 0.14, 3))
                ln = 0.036 * float(rng.uniform(0.72, 1.24))
                pts = [r + rn * 0.0042 + flow * (ln * (i / 6.0)) for i in range(7)]
                side_ax = _norm(np.cross(flow, rn), (1.0, 0.0, 0.0))
                _emit(np.asarray(pts), side_ax, 0.015 * float(rng.uniform(0.85, 1.25)), rn)

    # 3) Full jawline beard (`short_beard`, `full_beard`, `elder_beard`)
    if st in ("short_beard", "full_beard", "elder_beard"):
        j_pts, j_nrm = _sample_face_zone(V, F, head_lo, head_hi, zone="jaw")
        if len(j_pts) >= 8:
            if st == "short_beard":
                b_cnt, b_len_base, b_w, droop_z = 640, 0.036, 0.017, 0.20
            elif st == "full_beard":
                b_cnt, b_len_base, b_w, droop_z = 620, 0.105, 0.020, 0.22
            else:  # elder_beard
                b_cnt, b_len_base, b_w, droop_z = 600, 0.200, 0.023, 0.26
            for _ in range(b_cnt):
                ri = int(rng.integers(0, len(j_pts)))
                r, rn = j_pts[ri], j_nrm[ri]
                dx = float(r[0] - head_cx)
                # Longer toward center chin, full organic coverage along sides & under-chin!
                chin_w = float(np.exp(-((dx / 0.056) ** 2)))
                ln = b_len_base * (0.48 + 0.72 * chin_w) * float(rng.uniform(0.70, 1.26))
                in_pull = -dx * (2.6 if st == "short_beard" else 3.2)
                # Soft organic flow variation breaks stiff vertical-curtain rigidity!
                swirl = float(rng.uniform(-0.22, 0.22))
                flow = _norm(np.array([in_pull + swirl, -0.96, droop_z]) + rn * 0.24 + rng.normal(0.0, 0.14, 3))
                n_pts = 8 if st == "short_beard" else 12
                ph = float(rng.uniform(0.0, 2.0 * np.pi))
                amp_x = 0.006 if st != "short_beard" else 0.002
                pts = []
                for i in range(n_pts):
                    t = i / (n_pts - 1)
                    # Graceful soft S-wave curl + gentle gravity tuck near bottom
                    wave = np.array([
                        amp_x * np.sin(t * np.pi * 2.4 + ph) * t,
                        0.0,
                        (0.009 * np.sin(t * np.pi) - 0.006 * (t ** 2)) if st != "short_beard" else 0.003 * np.sin(t * np.pi),
                    ])
                    loft = 0.0058 + (0.012 if st != "short_beard" else 0.0042) * np.sin(t * np.pi) * (0.50 + 0.50 * chin_w)
                    pts.append(r + rn * loft + flow * (ln * t) + wave)
                side_ax = _norm(np.cross(flow, rn), (1.0, 0.0, 0.0))
                _emit(np.asarray(pts), side_ax, b_w * float(rng.uniform(0.84, 1.28)), rn)

    if not vs:
        ev = np.zeros((0, 3), dtype=np.float64)
        ef = np.zeros((0, 3), dtype=np.int64)
        euv = np.zeros((0, 2), dtype=np.float64)
        en = np.zeros((0, 3), dtype=np.float64)
        return ev, ef, euv, en, {"style": st, "cards": 0, "faces": 0}

    hv = np.concatenate(vs, axis=0)
    hf = np.concatenate(fs, axis=0)
    huv = np.concatenate(uvs, axis=0)
    hn = np.concatenate(ns, axis=0)
    return hv, hf, huv, hn, {"style": st, "cards": n_cards, "faces": int(len(hf))}
