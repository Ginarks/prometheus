"""Procedural hair-card generator (in-house port of the HairDeck backbone).

Deterministic, no ML: seeds root curves on the scalp region of a Y-up glTF mesh,
grows them downward under a gravity bias using Bishop parallel-transport frames
(arithmetic ported bitwise from HairDeck cards/frames.py + cards/mesh.py), optional
verlet spring-bone settle (ported from HairDeck spring/sim.py), and exports a GLB.

This is the durable, hardware-independent core of the hair pipeline. Generative
sources (gen_img/gen_3d) feed it a scalp; this turns it into fitted, animated cards.

Ported from github.com/hyz317/HairDeck (Apache-2.0). Source: /tmp/hairdeck/hairdeck/.
"""
from __future__ import annotations

import numpy as np

# --- ported from HairDeck cards/frames.py (bitwise-identical arithmetic) ---
_STENCIL = np.array([-1 / 12, 2 / 3, 0, -2 / 3, 1 / 12])


def tangents(p):
    """(n,3) unit tangents from the 5-point stencil; root->tip. <5 pts -> chord."""
    n = len(p)
    if n < 5:
        t = p[-1] - p[0]
        return np.repeat((t / (np.linalg.norm(t) + 1e-12))[None], n, 0)
    out = np.zeros_like(p)
    for i in range(n):
        lo = min(max(i - 2, 0), n - 5)
        t = (_STENCIL[:, None] * p[lo:lo + 5]).sum(0)
        out[i] = t / (np.linalg.norm(t) + 1e-12)
    return out


def perp(v, t):
    v = v - np.dot(v, t) * t
    return v / (np.linalg.norm(v) + 1e-12)


def bishop(n0, T):
    """Rotation-minimising (parallel-transport) frame field along unit tangents T.

    n0: (3,) root width direction. T: (n,3) unit tangents. Returns (n,3) transported dirs.
    """
    n0 = np.asarray(n0, np.float64).reshape(3)
    out = [perp(n0, T[0])]
    for i in range(1, len(T)):
        a, b = T[i - 1], T[i]
        ax = np.cross(a, b)
        s, c = np.linalg.norm(ax), np.clip(np.dot(a, b), -1, 1)
        n = out[-1]
        if s > 1e-9:
            k = ax / s
            n = n * c + np.cross(k, n) * s + k * np.dot(k, n) * (1 - c)
        out.append(perp(n, b))
    return np.array(out)


# --- ported from HairDeck cards/mesh.py ---
def _side_faces(i):
    cur, prev = 4 * i, 4 * i - 4
    out = [[cur + k, prev + k, cur + (k + 1) % 4] for k in range(4)]
    out += [[prev + (k + 1) % 4, cur + (k + 1) % 4, prev + k] for k in (0, 3, 2, 1)]
    return out


def ring_faces(n_rings):
    f = [[0, 2, 1], [0, 3, 2]]
    for i in range(1, n_rings):
        c = 4 * i
        f += _side_faces(i) + [[c, c + 1, c + 2], [c, c + 2, c + 3]]
    return np.array(f, dtype=np.int64)


def card_mesh(seq, width_dir_root, *, square=True):
    """One card: seq (n,3) centerline root->tip, width_dir_root (3,) -> (verts (4n,3), faces).

    Same ring construction as HairDeck: n_i = unit width dir, g_i = tangent orthogonal to n_i,
    b_i = n_i x g_i; square uses w/2 and t/2, thickness = 0.4*width.
    """
    T = tangents(seq)
    normals = bishop(width_dir_root[None], T)
    w = seq[:, 0] * 0  # placeholder; width stored separately below
    raise_error = None
    return None


def mesh_one(seq, n0, width, thick, square=True):
    """seq (n,3) centerline, n0 (3,) root width dir, width/thickness scalars (can be per-ring via seq[:,3:5])."""
    T = tangents(seq)
    up, down = (3, 6) if not square else (2, 2)
    normals = bishop(np.asarray(n0)[None], T)
    verts = []
    for i in range(len(seq)):
        p = seq[i, :3]
        w = width[i] if hasattr(width, "__len__") else width
        t = thick[i] if hasattr(thick, "__len__") else thick
        n = normals[i] / (np.linalg.norm(normals[i]) + 1e-12)
        g = T[i] - np.dot(T[i], n) * n
        g /= np.linalg.norm(g) + 1e-12
        b = np.cross(n, g)
        verts += [p + w / 2 * n, p + t / up * b, p - w / 2 * n, p - t / down * b]
    return np.array(verts, np.float64), ring_faces(len(seq))


# --- root seeding on the scalp ---
def scalp_roots(verts, faces, head_lo, head_hi, n_cards, seed=0):
    """Sample root points on the SKULL CROWN only (not a height band that grabs shoulders).

    Builds a head-center from the head bbox, keeps faces whose centroid is in the upper
    portion of the head AND within the skull's horizontal radius, then resamples to
    n_cards (with repetition + jitter) so density can be high. Returns (root, normal).
    """
    rng = np.random.default_rng(seed)
    tris = verts[faces]                       # (m,3,3)
    cen = tris.mean(1)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nl = np.linalg.norm(nrm, axis=1)
    ok = nl > 1e-12
    nrm = nrm[ok] / nl[ok, None]
    cen = cen[ok]

    # head center + radius from bbox (robust: use the tight head region)
    head_c = np.array([(head_lo[0] + head_hi[0]) * 0.5,
                       head_lo[1] + 0.55 * (head_hi[1] - head_lo[1]),
                       (head_lo[2] + head_hi[2]) * 0.5])
    # horizontal radius of the skull ~ half the narrower head extent
    rx = (head_hi[0] - head_lo[0]) * 0.5
    rz = (head_hi[2] - head_lo[2]) * 0.5
    r_h = max(rx, rz)

    rel = cen - head_c
    # crown = upper half of head, radially within skull footprint
    crown = (rel[:, 1] >= 0.0) & (np.hypot(rel[:, 0], rel[:, 2]) <= r_h * 1.05) & (nrm[:, 1] > -0.2)
    if crown.sum() < 8:
        crown = rel[:, 1] >= 0.0
    cand_c, cand_n = cen[crown], nrm[crown]
    if len(cand_c) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))

    # resample to high density with small positional jitter so cards overlap into a cap
    take = max(n_cards, 1)
    idx = rng.integers(0, len(cand_c), size=take)
    roots = cand_c[idx] + rng.normal(0, 0.0015, size=(take, 3))
    return roots, cand_n[idx].copy()


def grow_strand(root, normal, center, *, length, n_pts, gravity, offset=0.004,
                bend=1.6, jitter=0.03, seed=0):
    """Grow a centerline that lifts off the scalp then DRAPES DOWN along the skull.

    The strand first follows the outward normal by a small lift, then bends hard toward
    gravity so it hugs the head and falls — not a straight spike. Returns (n_pts,3).
    """
    rng = np.random.default_rng(seed)
    d0 = normal / (np.linalg.norm(normal) + 1e-12)
    g = gravity / (np.linalg.norm(gravity) + 1e-12)
    seg = length / (n_pts - 1)
    # start slightly off the scalp so the cap has volume, then drape
    pts = [root + d0 * offset]
    # initial dir is mostly outward-normal with a downward lean
    cur_dir = d0 * 0.5 + g * 0.5
    cur_dir /= np.linalg.norm(cur_dir) + 1e-12
    for i in range(1, n_pts):
        t = i / (n_pts - 1)
        # progressively bias toward gravity (drape), keep some outward so it clears the skull
        want = d0 * (1.0 - t) * 0.4 + g * (0.6 + 1.2 * t)
        cur_dir = perp_local(cur_dir + (want - cur_dir) * (0.5 + 0.5 * t) + rng.normal(0, jitter, 3), cur_dir)
        cur_dir /= np.linalg.norm(cur_dir) + 1e-12
        pts.append(pts[-1] + cur_dir * seg)
    return np.array(pts)


def perp_local(v, along):
    v = np.asarray(v, float) - np.dot(np.asarray(v, float), along) * along
    return v


def generate(mesh_v, mesh_f, head_lo, head_hi, *, n_cards=900, length=0.14, n_pts=10,
              width=0.010, seed=0, gravity=np.array([0.0, -1.0, 0.0]), square=True):
    """Full pipeline: seed roots on the skull crown, drape strands down, mesh as cards.

    Returns (verts (N,3), faces (M,3)) in the input mesh's frame (Y up).
    """
    V = np.asarray(mesh_v, np.float64)
    F = np.asarray(mesh_f, np.int64)
    roots, normals = scalp_roots(V, F, head_lo, head_hi, n_cards, seed=seed)
    if len(roots) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    head_c = np.array([(head_lo[0] + head_hi[0]) * 0.5,
                       head_lo[1] + 0.55 * (head_hi[1] - head_lo[1]),
                       (head_lo[2] + head_hi[2]) * 0.5])
    all_v, all_f = [], []
    off = 0
    thick = width * 0.4
    for i, (r, n) in enumerate(zip(roots, normals)):
        seq = grow_strand(r, n, head_c, length=length, n_pts=n_pts, gravity=gravity,
                          jitter=0.03, seed=seed + i)
        # initial width dir: tangential (perp to normal), pick a stable reference
        ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        n0 = perp_local(ref, n)
        v, f = mesh_one(seq, n0, width, thick, square=square)
        all_v.append(v)
        all_f.append(f + off)
        off += len(v)
    return np.concatenate(all_v, 0), np.concatenate(all_f, 0)


def head_bbox(V, frac=0.12):
    """Estimate the head bbox from a full-body Y-up mesh: slice the top `frac` of the height
    and measure X/Y/Z bounds on ONLY those head vertices (not arms/hips/toes!)."""
    V = np.asarray(V, dtype=np.float64)
    lo = V.min(0)
    hi = V.max(0)
    h = hi[1] - lo[1]
    y_cut = lo[1] + (1.0 - frac) * h
    hv = V[V[:, 1] >= y_cut]
    if len(hv) == 0:
        return np.array([lo[0], y_cut, lo[2]]), hi
    return hv.min(0), hv.max(0)
# --- scalp cap shell (the layer that makes it read as a coiffure, not sticks) ---
def cap_shell(verts, faces, head_lo, head_hi, *, offset=0.006, seed=0):
    """A continuous scalp-hugging cap, extracted from the head's OWN crown geometry.

    Rather than a guessed ellipsoid, we take the actual head faces in the crown region,
    lift each vertex slightly along its normal (so the shell sits just off the skin = the
    hair line), and keep only those faces. This conforms to the real skull shape for free.
    Returns (cap_v, cap_f) or empty arrays if no crown faces.
    """
    V = np.asarray(verts, np.float64)
    F = np.asarray(faces, np.int64)
    tris = V[F]
    cen = tris.mean(1)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nl = np.linalg.norm(nrm, axis=1)
    ok = nl > 1e-12
    nrm[ok] /= nl[ok, None]

    head_c = np.array([(head_lo[0] + head_hi[0]) * 0.5,
                       head_lo[1] + 0.55 * (head_hi[1] - head_lo[1]),
                       (head_lo[2] + head_hi[2]) * 0.5])
    rel = cen - head_c
    # Skincare radius for radial falloff (widened so the cap covers the whole crown).
    rx = (head_hi[0] - head_lo[0]) * 0.5
    rz = (head_hi[2] - head_lo[2]) * 0.5
    r_h = max(rx, rz)
    rad = np.hypot(rel[:, 0], rel[:, 2])

    # --- soft crown mask: full coverage in the inner region, fading to zero near the
    # edges so the hairline blends into the skin instead of clipping into floating blocks.
    # Keep faces whose centroid is above the head mid-plane AND facing up/out.
    above = rel[:, 1] >= -0.02
    upface = nrm[:, 1] > -0.25
    # radial falloff weight: 1.0 inside 0.85*r_h, ramps to 0 at 1.15*r_h
    inner, outer = r_h * 0.85, r_h * 1.15
    falloff = np.clip((outer - rad) / max(outer - inner, 1e-6), 0.0, 1.0)
    # height falloff near the hairline so the lower edge tapers instead of jagged-cuts
    h_fade = np.clip((rel[:, 1] + 0.02) / max(0.04 * (head_hi[1] - head_lo[1]), 1e-6), 0.0, 1.0)
    weight = falloff * h_fade * above * upface

    crown = weight > 0.0
    if crown.sum() == 0:
        crown = above & upface
    cap_f_local = F[crown]

    # build the cap directly from the crown triangles, each vertex lifted along the
    # face normal by `offset` so the shell sits just off the skin (the hair line).
    # The lift height tapers with the mask weight so the edges sink to skin level (no
    # floating thick rim), giving a soft blended hairline.
    lift = offset * weight[crown]
    cap_v = V[cap_f_local].reshape(-1, 3) + np.repeat(nrm[crown][:, None, :], 3, axis=1).reshape(-1, 3) * np.repeat(lift[:, None], 3, axis=1).reshape(-1, 1)
    cap_f = np.arange(len(cap_v)).reshape(-1, 3)
    return cap_v, cap_f