"""AAA Baked Alpha Hair-Card Atlas & Layered Curved Ribbon Groom Engine (`gintools/hair_card_atlas.py`).

Generates game-ready, whisper-soft layered hair cards inspired by MetaHuman / Unreal / HairDeck:
  1. **Procedural 1024x1024 4-strip hair-card atlas** (`albedo RGBA`, `normal RGB`, `roughness L`):
     - Strip 0: Dense inner-volume card (high coverage, anchors silhouette)
     - Strip 1: Medium layered body card (rich natural clump separation)
     - Strip 2: Wispy face-framing lock card (soft tapered point, airy sides)
     - Strip 3: Fine flyaway accent card (light delicate silhouette breaker)
     Every strand is anti-aliased root->tip with real cylindrical tangent-space normal ridges,
     deep root AO, per-strand melanin hue/value variation, and silky mid-shaft specular modulation.
  2. **Curved tapered ribbon cards** built on top of `gintools.clump_hair`'s proven `BodyColliders`,
     `_grow_guide_curve`, smooth `tanh` parting, layered feathering, and `ScalpRoot` underlay.
  3. **~25x lighter geometry** (~28k–45k verts vs ~927k tube verts) with standard glTF
     `TEXCOORD_0`, `NORMAL`, `baseColorTexture`, `normalTexture`, `metallicRoughnessTexture`,
     `alphaMode: "MASK"`, and `doubleSided: true`.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any

import numpy as np

from gintools.clump_hair import (
    COLOR_PALETTES,
    STYLE_DEFAULTS,
    BodyColliders,
    _grow_guide_curve,
    _norm,
    _project_tangent,
    _smoothstep,
    build_scalp_underlay,
)
from gintools.hair_cards import head_bbox


class MeshScalpCollider:
    """True surface-hugging `cKDTree` collider built from the actual head/neck/torso vertices & normals.

    Fixes the ellipsoid-fit gap (+7.2mm floating temples / -12mm shallow upper crown) so hair cards
    follow the exact sculpted cranium, jaw, ears, neck, and shoulders of ANY custom or wrapped head!
    """

    def __init__(self, V: np.ndarray, F: np.ndarray, head_lo: np.ndarray, head_hi: np.ndarray, base_col: BodyColliders | None = None) -> None:
        from scipy.spatial import cKDTree
        import trimesh

        mesh = trimesh.Trimesh(vertices=np.asarray(V, dtype=np.float64), faces=np.asarray(F, dtype=np.int64), process=False)
        VN = np.asarray(mesh.vertex_normals, dtype=np.float64).copy()
        VN /= np.linalg.norm(VN, axis=1, keepdims=True) + 1e-12

        # Keep upper torso + shoulders + neck + full head (fast KDTree, zero leg noise)
        y_cut = float(head_lo[1]) - 0.34
        keep = (V[:, 1] >= y_cut) & (np.abs(V[:, 0]) <= 0.34)
        self.surf_v = np.asarray(V[keep], dtype=np.float64)
        self.surf_n = VN[keep]
        self.tree = cKDTree(self.surf_v)

        head_c = np.array([
            0.5 * (head_lo[0] + head_hi[0]),
            head_lo[1] + 0.52 * (head_hi[1] - head_lo[1]),
            0.5 * (head_lo[2] + head_hi[2]),
        ], dtype=np.float64)
        head_h = float(head_hi[1] - head_lo[1])
        self.head_c = head_c
        self.head_rx = 0.5 * float(head_hi[0] - head_lo[0])
        self.face_z_limit = float(head_c[2]) + 0.025
        self.face_half_w = max(0.062, self.head_rx * 0.85)
        self.face_y_min = float(head_lo[1]) - 0.01
        self.face_y_max = float(head_lo[1]) + 0.68 * head_h
        self.neck_c = base_col.neck_c if base_col is not None else np.array([head_c[0], float(head_lo[1]) - 0.04, head_c[2] - 0.008])
        self.neck_r = base_col.neck_r if base_col is not None else 0.052
        self.shoulder_y = base_col.shoulder_y if base_col is not None else float(head_lo[1]) - 0.115
        self.shoulder_z = base_col.shoulder_z if base_col is not None else float(head_c[2]) - 0.008

    def push_out(self, pt: np.ndarray, pad: float = 0.0022) -> np.ndarray:
        p = pt.copy()
        # 1) Keep front face corridor (+Z front: eyes/nose/mouth/chin) completely clear
        if self.face_y_min < p[1] < self.face_y_max and abs(p[0]) < self.face_half_w and p[2] > self.face_z_limit:
            side = 1.0 if p[0] >= 0.0 else -1.0
            p[0] = side * max(abs(p[0]), self.face_half_w + pad)
            p[2] = min(p[2], self.face_z_limit)
        # 2) Hard front-throat / neck keep-out cylinder (ZERO hair cards ever poke out front of neck!)
        if self.face_y_min - 0.22 < p[1] < self.face_y_min + 0.025 and abs(p[0]) < self.neck_r + 0.024 and p[2] > self.neck_c[2] - 0.012:
            side = 1.0 if p[0] >= 0.0 else -1.0
            p[0] = side * max(abs(p[0]), self.neck_r + 0.024 + pad)
            p[2] = min(p[2], self.neck_c[2] - 0.012)
        # 3) Direct signed-distance push against the ACTUAL nearest body vertex & normal
        dist, idx = self.tree.query(p)
        q = self.surf_v[idx]
        n = self.surf_n[idx]
        delta = p - q
        sd = float(np.dot(delta, n))
        if sd < pad:
            p = q + n * pad + (delta - sd * n) * 0.35 if dist < 0.045 else p + n * (pad - sd)
        return p


def bake_hair_card_atlas(
    color: str = "chestnut",
    *,
    size: int = 1024,
    seed: int = 42,
    root_opacity: float = 0.88,
    tip_alpha: float = 1.0,
) -> tuple[Any, Any, Any]:
    """Bake a 4-strip seamless RGBA `(albedo_rgba, normal_rgb, roughness_l)` hair-card atlas.

    `root_opacity` (`0.0` = whisper-soft feathered roots .. `1.0` = lush solid zero-peek roots).
    """
    from PIL import Image

    ro = float(np.clip(root_opacity, 0.0, 1.0))
    root_fade_end = 0.015 + 0.125 * (1.0 - ro)
    root_fade_pow = 0.25 + 0.55 * (1.0 - ro)
    top_rows = max(4, int(round((0.008 + 0.064 * (1.0 - ro)) * size)))

    palette = COLOR_PALETTES.get(color.strip().lower(), COLOR_PALETTES["chestnut"])
    # Rich sunlit chestnut palette (dark root -> warm glossy mid -> soft lighter tip; never pitch black!)
    r_col = np.clip(np.asarray(palette[0], dtype=np.float64) * 2.6 + 0.04, 0.0, 1.0)
    m_col = np.clip(np.asarray(palette[1], dtype=np.float64) * 1.45 + 0.03, 0.0, 1.0)
    t_col = np.clip(np.asarray(palette[2], dtype=np.float64) * 1.35 + 0.03, 0.0, 1.0)

    n_strips = 4
    strip_w = size // n_strips
    # Ultra-fine silky hair-fibre strip profiles: (n_strands, base_half_w, edge_fade, tip_taper)
    strip_cfgs = (
        (290, 0.0085, 0.14, 0.34),  # 0: dense silky volume
        (230, 0.0075, 0.18, 0.48),  # 1: fine layered body
        (160, 0.0068, 0.24, 0.64),  # 2: airy face-framing wisp
        (95,  0.0058, 0.30, 0.74),  # 3: whisper-fine flyaway
    )

    albedo = np.zeros((size, size, 3), dtype=np.float64)
    alpha = np.zeros((size, size), dtype=np.float64)
    height = np.zeros((size, size), dtype=np.float64)
    rough = np.full((size, size), 0.56, dtype=np.float64)

    v = np.linspace(0.0, 1.0, size)[:, None]  # 0 = root (top row), 1 = tip (bottom row)
    rng = np.random.default_rng(seed)

    # Precompute vertical melanin base gradient
    k_lo = np.clip(v / 0.44, 0.0, 1.0)[..., None]
    k_hi = np.clip((v - 0.44) / 0.56, 0.0, 1.0)[..., None]
    base_grad = r_col * (1.0 - k_lo) + m_col * k_lo
    base_grad = base_grad * (1.0 - k_hi) + t_col * k_hi
    root_ao = (0.76 + 0.24 * np.clip(v / 0.22, 0.0, 1.0))

    u_local = np.linspace(0.0, 1.0, strip_w, endpoint=False)[None, :]

    for s_idx, (n_strands, base_hw, edge_fade, tip_taper) in enumerate(strip_cfgs):
        x0 = s_idx * strip_w
        s_rgb = np.zeros((size, strip_w, 3), dtype=np.float64)
        s_a = np.zeros((size, strip_w), dtype=np.float64)
        s_h = np.zeros((size, strip_w), dtype=np.float64)
        s_r = np.full((size, strip_w), 0.58, dtype=np.float64)

        for k in range(n_strands):
            # Spread strands inside [edge_fade, 1-edge_fade] converging gently toward center near tip
            margin = edge_fade * 0.55
            u_root = float(rng.uniform(margin, 1.0 - margin))
            pinch = float(rng.uniform(0.18, tip_taper))
            u_center = 0.5 + (u_root - 0.5) * (1.0 - pinch * (v ** 1.25))
            # Gentle coherent micro-wave per hair fibre
            w_amp = float(rng.uniform(0.004, 0.018))
            w_freq = float(rng.uniform(0.8, 2.6))
            w_ph = float(rng.uniform(0.0, 2.0 * np.pi))
            u_c = u_center + w_amp * np.sin(w_ph + v * w_freq * 2.0 * np.pi) * (0.15 + 0.85 * v)

            # Individual strand length feathering so EVERY card tip melts into airy wisps
            len_end = float(rng.uniform(0.54, 0.98))
            tip_fade = np.clip((len_end - v) / max(0.14, 0.38 * len_end), 0.0, 1.0) ** 1.35
            # Controllable root opacity (ro=0.88 -> lush dense roots with zero bald scalp peek!)
            root_fade = np.clip(v / root_fade_end, 0.0, 1.0) ** root_fade_pow
            if ro > 0.5:
                root_fade = np.maximum(root_fade, (ro - 0.5) * 1.85)

            hw = base_hw * float(rng.uniform(0.60, 1.55)) * (1.0 - 0.65 * (v ** 1.4))
            dist = np.abs(u_local - u_c)
            # Soft cylindrical fibre profile
            mask = np.clip(1.0 - (dist / np.maximum(1e-4, hw)) ** 2, 0.0, 1.0)
            # Lateral elliptical feather kills hard card borders
            lat_env = np.sin(np.pi * np.clip(u_local, 0.0, 1.0)) ** 0.45
            a_st = (mask ** 0.80) * tip_fade * root_fade * lat_env
            depth_bias = float(rng.uniform(0.0, 0.35))
            h_st = np.sqrt(mask) * 0.65 + depth_bias * (a_st > 0.05)

            # Subtle strand-to-strand hue/value richness (breaks flat painted-card look!)
            val_j = float(rng.uniform(0.72, 1.24))
            warm_j = np.array([
                float(rng.uniform(0.92, 1.08)),
                float(rng.uniform(0.94, 1.06)),
                float(rng.uniform(0.90, 1.06)),
            ], dtype=np.float64)
            col_st = np.clip(base_grad * root_ao[..., None] * val_j * warm_j, 0.0, 1.0)
            # Glossy mid-shaft sheen hint
            sheen = np.exp(-((v - 0.40) / 0.22) ** 2) * 0.14 * val_j
            col_st = np.clip(col_st + sheen[..., None] * m_col, 0.0, 1.0)

            # Overwrite where this strand sits visibly on top (higher height)
            win = (h_st > s_h) & (a_st > 0.08)
            s_rgb = np.where(win[..., None], col_st, s_rgb)
            s_h = np.where(win, h_st, s_h)
            s_r = np.where(win, np.clip(0.56 - 0.18 * np.exp(-((v - 0.42) / 0.22) ** 2) + float(rng.uniform(-0.07, 0.07)), 0.32, 0.68), s_r)
            s_a = np.maximum(s_a, a_st)

        # Flood transparent pixels with midtone hair color so bilinear/mipmap filtering NEVER bleeds black!
        bg_fill = np.clip(base_grad * root_ao[..., None], 0.0, 1.0)
        s_rgb = np.where(s_a[..., None] > 0.02, s_rgb, bg_fill)
        # Keep vertical margins cleanly transparent so adjacent atlas strips never bleed
        s_a[:, :3] = 0.0
        s_a[:, -3:] = 0.0
        albedo[:, x0 : x0 + strip_w] = s_rgb
        alpha[:, x0 : x0 + strip_w] = s_a
        height[:, x0 : x0 + strip_w] = s_h
        rough[:, x0 : x0 + strip_w] = s_r

    # Soft top fade scaled by root_opacity (high root_opacity keeps hairline & part lush!)
    min_top_a = 0.88 * max(0.0, (ro - 0.35) / 0.65)
    r_fade = np.maximum(min_top_a, np.linspace(0.0, 1.0, top_rows)[:, None] ** root_fade_pow)
    alpha[:top_rows, :] *= r_fade
    # Optional tip translucency scaling (lets users dial airy feathered ends vs bold graphic tips)
    ta = float(np.clip(tip_alpha, 0.15, 1.0))
    if ta < 0.99:
        v_lin = np.linspace(0.0, 1.0, size)[:, None]
        tip_mul = 1.0 - (1.0 - ta) * (np.clip((v_lin - 0.35) / 0.65, 0.0, 1.0) ** 1.35)
        alpha *= tip_mul
    # Compute tangent-space normal map from strand height field (gives silky anisotropic sheen!)
    dh_du = np.gradient(height, axis=1) * 5.2
    dh_dv = np.gradient(height, axis=0) * 1.4
    nx = -dh_du
    ny = dh_dv
    nz = np.ones_like(height)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    n_rgb = np.stack([
        (nx / nlen) * 0.5 + 0.5,
        (ny / nlen) * 0.5 + 0.5,
        (nz / nlen) * 0.5 + 0.5,
    ], axis=-1)

    rgba = np.concatenate([albedo, alpha[..., None]], axis=-1)
    albedo_img = Image.fromarray((np.clip(rgba, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGBA")
    normal_img = Image.fromarray((np.clip(n_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    # glTF packs Metallic in B (0) and Roughness in G (rough)
    mr_rgb = np.stack([np.ones_like(rough), np.clip(rough, 0.0, 1.0), np.zeros_like(rough)], axis=-1)
    mr_img = Image.fromarray((mr_rgb * 255.0).astype(np.uint8), mode="RGB")
    return albedo_img, normal_img, mr_img


def bake_beard_card_atlas(
    color: str = "chestnut",
    *,
    size: int = 512,
    seed: int = 97,
) -> tuple[Any, Any, Any]:
    """Bake a dedicated coarse, matte, naturally curled 4-strip beard/mustache alpha-card atlas."""
    from PIL import Image

    palette = COLOR_PALETTES.get(color.strip().lower(), COLOR_PALETTES["chestnut"])
    r_col = np.clip(np.asarray(palette[0], dtype=np.float64) * 2.2 + 0.03, 0.0, 1.0)
    m_col = np.clip(np.asarray(palette[1], dtype=np.float64) * 1.25 + 0.02, 0.0, 1.0)
    t_col = np.clip(np.asarray(palette[2], dtype=np.float64) * 1.15 + 0.02, 0.0, 1.0)

    n_strips = 4
    strip_w = size // n_strips
    strip_cfgs = (
        (135, 0.0175, 0.09, 0.24),
        (110, 0.0155, 0.13, 0.36),
        (85,  0.0140, 0.17, 0.48),
        (65,  0.0125, 0.20, 0.56),
    )

    albedo = np.zeros((size, size, 3), dtype=np.float64)
    alpha = np.zeros((size, size), dtype=np.float64)
    height = np.zeros((size, size), dtype=np.float64)
    rough = np.full((size, size), 0.80, dtype=np.float64)

    v = np.linspace(0.0, 1.0, size)[:, None]
    u_local = np.linspace(0.0, 1.0, strip_w, endpoint=False)[None, :]
    rng = np.random.default_rng(seed)

    k_lo = np.clip(v / 0.52, 0.0, 1.0)[..., None]
    k_hi = np.clip((v - 0.52) / 0.48, 0.0, 1.0)[..., None]
    base_grad = r_col * (1.0 - k_lo) + m_col * k_lo
    base_grad = base_grad * (1.0 - k_hi) + t_col * k_hi
    root_ao = 0.72 + 0.28 * np.clip(v / 0.25, 0.0, 1.0)

    for s_idx, (n_strands, base_hw, edge_fade, tip_taper) in enumerate(strip_cfgs):
        x0 = s_idx * strip_w
        s_rgb = np.zeros((size, strip_w, 3), dtype=np.float64)
        s_a = np.zeros((size, strip_w), dtype=np.float64)
        s_h = np.zeros((size, strip_w), dtype=np.float64)
        s_r = np.full((size, strip_w), 0.82, dtype=np.float64)

        for _ in range(n_strands):
            margin = edge_fade * 0.45
            u_root = float(rng.uniform(margin, 1.0 - margin))
            pinch = float(rng.uniform(0.10, tip_taper))
            u_center = 0.5 + (u_root - 0.5) * (1.0 - pinch * (v ** 1.15))
            w_amp = float(rng.uniform(0.014, 0.042))
            w_freq = float(rng.uniform(1.6, 4.4))
            w_ph = float(rng.uniform(0.0, 2.0 * np.pi))
            u_c = u_center + w_amp * np.sin(w_ph + v * w_freq * 2.0 * np.pi) * (0.18 + 0.82 * v)

            len_end = float(rng.uniform(0.50, 0.99))
            tip_fade = np.clip((len_end - v) / max(0.12, 0.30 * len_end), 0.0, 1.0) ** 1.15
            hw = base_hw * float(rng.uniform(0.75, 1.45)) * (1.0 - 0.55 * (v ** 1.5))
            dist = np.abs(u_local - u_c)
            mask = np.clip(1.0 - (dist / np.maximum(1e-4, hw)) ** 2, 0.0, 1.0)
            lat_env = np.sin(np.pi * np.clip(u_local, 0.0, 1.0)) ** 0.35
            a_st = (mask ** 0.70) * tip_fade * lat_env
            h_st = np.sqrt(mask) * 0.75 + float(rng.uniform(0.0, 0.40)) * (a_st > 0.05)

            val_j = float(rng.uniform(0.62, 1.28))
            warm_j = np.array([float(rng.uniform(0.90, 1.10)), float(rng.uniform(0.92, 1.06)), float(rng.uniform(0.88, 1.05))])
            col_st = np.clip(base_grad * root_ao[..., None] * val_j * warm_j, 0.0, 1.0)
            win = (h_st > s_h) & (a_st > 0.08)
            s_rgb = np.where(win[..., None], col_st, s_rgb)
            s_h = np.where(win, h_st, s_h)
            s_r = np.where(win, np.clip(0.80 + float(rng.uniform(-0.08, 0.10)), 0.68, 0.94), s_r)
            s_a = np.maximum(s_a, a_st)

        bg_fill = np.clip(base_grad * root_ao[..., None], 0.0, 1.0)
        s_rgb = np.where(s_a[..., None] > 0.02, s_rgb, bg_fill)
        s_a[:, :2] = 0.0
        s_a[:, -2:] = 0.0
        albedo[:, x0 : x0 + strip_w] = s_rgb
        alpha[:, x0 : x0 + strip_w] = s_a
        height[:, x0 : x0 + strip_w] = s_h
        rough[:, x0 : x0 + strip_w] = s_r

    dh_du = np.gradient(height, axis=1) * 6.4
    dh_dv = np.gradient(height, axis=0) * 2.4
    nx, ny, nz = -dh_du, dh_dv, np.ones_like(height)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    n_rgb = np.stack([(nx / nlen) * 0.5 + 0.5, (ny / nlen) * 0.5 + 0.5, (nz / nlen) * 0.5 + 0.5], axis=-1)

    rgba = np.concatenate([albedo, alpha[..., None]], axis=-1)
    albedo_img = Image.fromarray((np.clip(rgba, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGBA")
    normal_img = Image.fromarray((np.clip(n_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    mr_rgb = np.stack([np.ones_like(rough), np.clip(rough, 0.0, 1.0), np.zeros_like(rough)], axis=-1)
    mr_img = Image.fromarray((mr_rgb * 255.0).astype(np.uint8), mode="RGB")
    return albedo_img, normal_img, mr_img


def _ribbon_from_guide(
    guide: np.ndarray,
    width_dir_root: np.ndarray,
    card_width: float,
    strip_idx: int,
    head_c: np.ndarray | None = None,
    *,
    n_strips: int = 4,
    arch_cup: float = 0.0045,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a 3-vertex-wide curved/cupped ribbon strip guaranteed to arch OUTWARD from `head_c`."""
    n_pts = len(guide)
    T = np.gradient(guide, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12

    up = _norm(width_dir_root, (1.0, 0.0, 0.0))
    u0 = strip_idx / n_strips + 0.004
    u1 = (strip_idx + 1) / n_strips - 0.004
    um = 0.5 * (u0 + u1)

    verts: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    uvs: list[tuple[float, float]] = []

    for i in range(n_pts):
        t = i / max(1, n_pts - 1)
        # Taper softly at BOTH root (t=0) and tip (t=1) so zero squared shingle edges show!
        w = card_width * (0.68 + 0.42 * np.sin(np.pi * np.clip(t * 0.94, 0.0, 1.0))) * (1.0 - 0.34 * (t ** 1.4))
        if head_c is not None:
            radial = _norm(guide[i] - head_c, (0.0, 1.0, 0.0))
            cand_side = _project_tangent(np.cross(radial, T[i]), T[i])
            if np.linalg.norm(cand_side) > 1e-4:
                side = _norm(cand_side, (1.0, 0.0, 0.0))
                if float(np.dot(side, up)) < 0.0:
                    side = -side
            else:
                side = _norm(_project_tangent(up, T[i]), (1.0, 0.0, 0.0))
        else:
            side = _norm(_project_tangent(up, T[i]), (1.0, 0.0, 0.0))
        out_n = _norm(np.cross(side, T[i]), (0.0, 0.0, 1.0))
        if head_c is not None and float(np.dot(out_n, guide[i] - head_c)) < 0.0:
            out_n = -out_n
        up = side
        p = guide[i]
        hw = 0.5 * w
        cup = arch_cup * (0.45 + 0.55 * np.sin(np.pi * np.clip(t, 0.0, 1.0)))
        verts.extend([p - side * hw, p + out_n * cup, p + side * hw])
        normals.extend([
            _norm(out_n - side * 0.30),
            out_n,
            _norm(out_n + side * 0.30),
        ])
        uvs.extend([(u0, 1.0 - t), (um, 1.0 - t), (u1, 1.0 - t)])

    verts_arr = np.asarray(verts, dtype=np.float64)
    normals_arr = np.asarray(normals, dtype=np.float64)
    faces: list[list[int]] = []
    for i in range(n_pts - 1):
        b0 = i * 3
        b1 = (i + 1) * 3
        for tri in (
            [b0 + 0, b1 + 0, b1 + 1],
            [b0 + 0, b1 + 1, b0 + 1],
            [b0 + 1, b1 + 1, b1 + 2],
            [b0 + 1, b1 + 2, b0 + 2],
        ):
            # Force triangle winding to agree with outward vertex normal (no dark back-flipped cards!)
            fn = np.cross(verts_arr[tri[1]] - verts_arr[tri[0]], verts_arr[tri[2]] - verts_arr[tri[0]])
            if float(np.dot(fn, normals_arr[tri[0]])) < 0.0:
                tri = [tri[0], tri[2], tri[1]]
            faces.append(tri)

    return (
        verts_arr,
        np.asarray(faces, dtype=np.int64),
        np.asarray(uvs, dtype=np.float64),
        normals_arr,
    )


def build_hair_cards(
    V: np.ndarray,
    F: np.ndarray,
    *,
    style: str = "parted",
    color: str = "chestnut",
    n_cards: int = 1050,
    n_pts: int = 16,
    card_width: float = 0.019,
    length: float | None = None,
    seed: int = 11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray], dict[str, Any]]:
    """Build lightweight curved layered alpha hair cards + `ScalpRoot` underlay."""
    style_key = style if style in STYLE_DEFAULTS else "parted"
    s_cfg = STYLE_DEFAULTS[style_key]
    eff_len = float(length if length is not None else s_cfg["length"])
    part_x0 = 0.004 if style_key != "bangs" else 0.0

    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    head_lo, head_hi = head_bbox(V, frac=0.12)
    head_h = float(head_hi[1] - head_lo[1])
    colliders = BodyColliders.from_mesh(V, head_lo, head_hi)
    scalp_col = MeshScalpCollider(V, F, head_lo, head_hi, base_col=colliders)
    head_c = scalp_col.head_c

    cap_v, cap_f = build_scalp_underlay(V, F, head_lo, head_hi, colliders, offset=0.0004)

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
    rel_y_n = np.clip((cand_c[:, 1] - head_lo[1]) / max(1e-6, head_h), 0.0, 1.0)
    back_boost = np.where((rel[keep, 2] < 0.03) & (rel_y_n > 0.30), 1.9, 1.0)
    front_boost = np.where((rel[keep, 2] > 0.045) & (rel_y_n > 0.65), 1.85, 1.0)
    w = (0.55 + 0.85 * (rel_y_n ** 0.85)) * back_boost * front_boost
    w /= w.sum()

    rng = np.random.default_rng(seed)
    all_v, all_f, all_uv, all_n = [], [], [], []
    off = 0

    # Two-tier shell + dedicated crown root-cover layer (kills the flat bald top completely!)
    crown_mask = (cen[keep, 1] > head_hi[1] - 0.055)
    crown_c, crown_n = cand_c[crown_mask], cand_n[crown_mask]
    n_crown = int(n_cards * 0.16) if len(crown_c) >= 10 else 0

    for c in range(n_cards):
        is_crown_cap = c >= (n_cards - n_crown)
        is_outer = (not is_crown_cap) and (c >= int((n_cards - n_crown) * 0.56))
        if is_crown_cap:
            ci = int(rng.integers(0, len(crown_c)))
            croot, cnrm = crown_c[ci], crown_n[ci]
        else:
            ci = int(rng.choice(len(cand_c), p=w))
            croot, cnrm = cand_c[ci], cand_n[ci]
        crel = croot - head_c
        front_w = _smoothstep(-0.020, 0.070, float(crel[2]))

        dx_part = float(croot[0] - part_x0)
        part_soft = float(np.tanh(dx_part / 0.022))

        depth_t = _smoothstep(-0.06, 0.08, float(crel[2]))
        layer_len = s_cfg["back_len_scale"] * (1.0 - depth_t) + s_cfg["front_len_scale"] * depth_t
        lock_len = eff_len * layer_len * float(rng.uniform(0.76, 1.24))

        if is_crown_cap:
            # Fine root-hugging crown wisps sweeping seamlessly across the apex & part line (kills bald wedge!)
            lock_len = eff_len * float(rng.uniform(0.38, 0.72))
            across = -part_soft * 0.16 if abs(dx_part) < 0.018 else part_soft * 0.38
            flow = _norm(np.array([across, -0.32, -0.88], dtype=np.float64))
        elif style_key == "bangs" and front_w > 0.55 and abs(float(croot[0])) < 0.055:
            flow = _norm(np.array([part_soft * 0.14, -0.92, 0.28], dtype=np.float64))
            lock_len = eff_len * 0.34 * float(rng.uniform(0.76, 1.12))
        else:
            front_vec = np.array([part_soft * 0.50, -0.58, -0.60], dtype=np.float64)
            down_vec = np.array([part_soft * 0.14, -0.97, -0.14], dtype=np.float64)
            flow = _norm(down_vec * (1.0 - 0.60 * front_w) + front_vec * (0.60 * front_w))
        flow = _norm(flow + rng.normal(0.0, 0.08, 3))

        # Tight surface-hugging lift above actual skull mesh (NO floating wig balloon!)
        lift_r = 0.0009 if is_crown_cap else (0.0032 if is_outer else 0.0016)
        layer_root = croot + cnrm * lift_r
        guide = _grow_guide_curve(
            layer_root,
            cnrm,
            flow,
            scalp_col,
            length=lock_len,
            n_pts=n_pts,
            wave_amp=float(rng.uniform(0.003, 0.009)) * (1.2 if is_outer else 0.80),
            wave_freq=float(rng.uniform(0.85, 1.45)),
            wave_phase=float(rng.uniform(0.0, 2.0 * np.pi)),
            bob_curl_in=(style_key == "bob"),
            seed=seed + c * 29,
        )
        pad_g = 0.0009 if is_crown_cap else (0.0032 if is_outer else 0.0016)
        guide = np.array([scalp_col.push_out(gp, pad=pad_g) for gp in guide], dtype=np.float64)

        width_dir = _norm(_project_tangent(np.cross(flow, cnrm), cnrm), (1.0, 0.0, 0.0))
        strip_idx = int(rng.choice([2, 3])) if (is_outer or is_crown_cap) else int(rng.choice([0, 1]))
        cw = card_width * float(rng.uniform(0.80, 1.28)) * (0.88 if is_outer else 1.15)
        v, f, uv, vn = _ribbon_from_guide(
            guide,
            width_dir,
            cw,
            strip_idx,
            head_c=head_c,
            arch_cup=(0.0034 if is_crown_cap else (0.0044 if is_outer else 0.0032)),
        )
        all_v.append(v)
        all_f.append(f + off)
        all_uv.append(uv)
        all_n.append(vn)
        off += len(v)

    verts = np.concatenate(all_v, axis=0)
    faces = np.concatenate(all_f, axis=0)
    uvs = np.concatenate(all_uv, axis=0)
    normals = np.concatenate(all_n, axis=0)

    face_hits = int(
        (
            (verts[:, 2] > colliders.face_z_limit + 0.005)
            & (verts[:, 1] > colliders.face_y_min)
            & (verts[:, 1] < colliders.face_y_max - 0.015)
            & (np.abs(verts[:, 0]) < colliders.face_half_w - 0.004)
        ).sum()
    )
    stats = {
        "style": style_key,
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


def patch_glb_hair_alpha_mask(glb_path: Path, *, cutoff: float = 0.28, alpha_mode: str = "MASK") -> None:
    """Set `alphaMode` (`MASK` or `BLEND`) and `doubleSided: true` on HairCards/BrowsLashes materials."""
    raw = glb_path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        return
    j_len, j_type = struct.unpack_from("<II", raw, 12)
    if j_type != 0x4E4F534A:
        return
    doc = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    rest = raw[20 + j_len :]
    changed = False
    for mat in doc.get("materials") or []:
        name = str(mat.get("name") or "")
        low = name.lower()
        if "facialhair" in low or "beard" in low or "mustache" in low:
            # Cutout MASK prevents EEVEE/glTF depth-sorting from dropping front/side beard patches!
            mat["alphaMode"] = "MASK"
            mat["alphaCutoff"] = 0.28
            mat["doubleSided"] = True
            changed = True
        elif low.startswith("skin_") or low.startswith("ranger_"):
            # Real UV PBR skins & solid ranger armor/leather/wool must never export as BLEND!
            if mat.get("alphaMode") != "OPAQUE" or (low.startswith("ranger_cloak") and not mat.get("doubleSided")):
                mat["alphaMode"] = "OPAQUE"
                mat.pop("alphaCutoff", None)
                if low.startswith("ranger_"):
                    mat["doubleSided"] = True
                changed = True
        elif "HairCard" in name or "Brows" in name or "Lash" in name or any(k in low for k in ("eyebrow", "eyelash", "braid", "long01", "bob_with_bangs", "blunt_bob", "hair_bun")):
            mat["alphaMode"] = alpha_mode
            if alpha_mode == "MASK":
                mat["alphaCutoff"] = float(cutoff)
            else:
                mat.pop("alphaCutoff", None)
            mat["doubleSided"] = True
            changed = True
        elif "eyes" not in low and (low.startswith("base.") or low.startswith("garment") or any(k in low for k in ("dress", "kimono", "shirt", "polo", "sweater", "pant", "skirt", "boot", "flat", "shoe", "suit"))):
            # Preserve real open-weave alpha cutout for `fluid-fabric` lace & fishnet presets!
            if "_lace_" in low or "_fishnet_" in low:
                mat["alphaMode"] = "MASK"
                mat["alphaCutoff"] = 0.35
                mat["doubleSided"] = True
                changed = True
            elif mat.get("alphaMode") != "OPAQUE" or not mat.get("doubleSided"):
                mat["alphaMode"] = "OPAQUE"
                mat.pop("alphaCutoff", None)
                mat["doubleSided"] = True
                changed = True
    if not changed:
        return
    new_j = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    new_j += b" " * ((4 - (len(new_j) % 4)) % 4)
    total_len = 12 + 8 + len(new_j) + len(rest)
    glb_path.write_bytes(
        struct.pack("<III", 0x46546C67, 2, total_len) + struct.pack("<II", len(new_j), 0x4E4F534A) + new_j + rest
    )
