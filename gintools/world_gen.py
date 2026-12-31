"""Procedural 3D Terrain, Biome & Prop World Generator (`gintools/world_gen.py`).

Pure NumPy + Pillow + stdlib binary glTF 2.0 (`.glb`) writer — **ZERO Blender required**,
generates a complete textured terrain + water plane + scattered biome props + `.world.json`
sidecar in **< 0.6s**, ready for Godot, Unity, Prometheus's game engine, `studio_inspect`,
`live_watch`, `term_studio`, and WebGL Studio v5!
"""
from __future__ import annotations

import argparse
import io
import json
import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class BiomeSpec:
    name: str
    low_rgb: tuple[int, int, int]
    mid_rgb: tuple[int, int, int]
    high_rgb: tuple[int, int, int]
    peak_rgb: tuple[int, int, int]
    rock_rgb: tuple[int, int, int]
    water_rgb: tuple[int, int, int]
    foliage_rgb: tuple[int, int, int]
    stone_rgb: tuple[int, int, int]
    water_level: float  # normalized height [0..1], <=0 disables water
    max_height_m: float
    island_falloff: bool
    tree_style: str  # 'pine' | 'broadleaf' | 'cactus' | 'spire' | 'monolith'
    tree_count: int
    rock_count: int
    ruin_count: int


BIOMES: dict[str, BiomeSpec] = {
    "temperate": BiomeSpec(
        "temperate", (204, 186, 134), (66, 134, 58), (54, 114, 48), (222, 228, 235),
        (114, 110, 102), (38, 118, 174), (44, 108, 42), (138, 134, 126),
        0.18, 12.0, True, "broadleaf", 58, 36, 8,
    ),
    "alpine": BiomeSpec(
        "alpine", (128, 134, 120), (66, 112, 64), (112, 114, 118), (240, 246, 252),
        (100, 104, 112), (44, 112, 158), (34, 82, 52), (128, 130, 138),
        0.16, 19.0, True, "pine", 70, 44, 6,
    ),
    "island": BiomeSpec(
        "island", (226, 204, 148), (68, 146, 60), (58, 128, 52), (108, 152, 72),
        (120, 114, 98), (28, 154, 188), (38, 126, 52), (146, 138, 122),
        0.24, 10.5, True, "broadleaf", 52, 30, 7,
    ),
    "desert": BiomeSpec(
        "desert", (222, 188, 126), (206, 162, 98), (180, 126, 72), (156, 102, 58),
        (146, 102, 66), (56, 144, 162), (56, 128, 64), (172, 140, 98),
        0.08, 11.0, False, "cactus", 38, 46, 10,
    ),
    "volcanic": BiomeSpec(
        "volcanic", (236, 86, 22), (52, 44, 44), (74, 64, 62), (108, 96, 94),
        (42, 38, 40), (244, 92, 18), (62, 50, 52), (76, 68, 70),
        0.16, 16.5, True, "spire", 32, 48, 6,
    ),
    "forest": BiomeSpec(
        "forest", (112, 98, 66), (52, 108, 46), (40, 88, 38), (168, 178, 162),
        (98, 98, 92), (40, 106, 136), (30, 78, 38), (120, 120, 112),
        0.14, 9.5, False, "pine", 110, 42, 8,
    ),
    "cyber": BiomeSpec(
        "cyber", (22, 32, 54), (34, 46, 72), (52, 60, 98), (94, 234, 212),
        (40, 48, 72), (16, 198, 222), (244, 114, 182), (74, 84, 116),
        0.18, 12.5, True, "monolith", 44, 34, 12,
    ),
}


def _value_noise(h: int, w: int, freq: int, rng: np.random.Generator) -> np.ndarray:
    """Smoothstep-interpolated 2D value noise in [0..1]."""
    grid = rng.random((freq + 1, freq + 1), dtype=np.float32)
    ys = np.linspace(0.0, float(freq) - 1e-4, h, dtype=np.float32)
    xs = np.linspace(0.0, float(freq) - 1e-4, w, dtype=np.float32)
    yi = ys.astype(np.int32)
    xi = xs.astype(np.int32)
    yf = ys - yi
    xf = xs - xi
    sy = yf * yf * (3.0 - 2.0 * yf)
    sx = xf * xf * (3.0 - 2.0 * xf)
    v00 = grid[yi[:, None], xi[None, :]]
    v10 = grid[yi[:, None], xi[None, :] + 1]
    v01 = grid[yi[:, None] + 1, xi[None, :]]
    v11 = grid[yi[:, None] + 1, xi[None, :] + 1]
    top = v00 + (v10 - v00) * sx[None, :]
    bot = v01 + (v11 - v01) * sx[None, :]
    return top + (bot - top) * sy[:, None]


def erode_heightmap(
    hm: np.ndarray,
    *,
    droplets: int = 1200,
    seed: int = 42,
    inertia: float = 0.25,
    capacity_factor: float = 3.2,
    erode_speed: float = 0.28,
    deposit_speed: float = 0.22,
    evaporate_speed: float = 0.03,
    max_steps: int = 30,
) -> np.ndarray:
    """Particle-based hydraulic erosion (SebLague pattern) carving natural gullies & ridges."""
    h = hm.astype(np.float32).copy()
    rows, cols = h.shape
    if rows < 8 or cols < 8 or droplets <= 0:
        return h
    rng = np.random.default_rng(int(seed) + 777)
    for _ in range(int(droplets)):
        px = float(rng.uniform(1.5, cols - 2.5))
        pz = float(rng.uniform(1.5, rows - 2.5))
        dx, dz = 0.0, 0.0
        speed = 1.0
        water = 1.0
        sediment = 0.0
        for _step in range(max_steps):
            xi, zi = int(px), int(pz)
            if xi < 1 or zi < 1 or xi >= cols - 2 or zi >= rows - 2:
                break
            fx, fz = px - xi, pz - zi
            h00 = float(h[zi, xi])
            h10 = float(h[zi, xi + 1])
            h01 = float(h[zi + 1, xi])
            h11 = float(h[zi + 1, xi + 1])
            gx = (h10 - h00) * (1.0 - fz) + (h11 - h01) * fz
            gz = (h01 - h00) * (1.0 - fx) + (h11 - h10) * fx
            old_h = h00 * (1.0 - fx) * (1.0 - fz) + h10 * fx * (1.0 - fz) + h01 * (1.0 - fx) * fz + h11 * fx * fz

            dx = dx * inertia - gx * (1.0 - inertia)
            dz = dz * inertia - gz * (1.0 - inertia)
            ln = math.hypot(dx, dz)
            if ln < 1e-6:
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                dx, dz = math.cos(ang), math.sin(ang)
            else:
                dx /= ln
                dz /= ln
            nx, nz = px + dx, pz + dz
            if nx < 1.0 or nz < 1.0 or nx >= cols - 2.0 or nz >= rows - 2.0:
                break
            nxi, nzi = int(nx), int(nz)
            nfx, nfz = nx - nxi, nz - nzi
            new_h = (
                float(h[nzi, nxi]) * (1.0 - nfx) * (1.0 - nfz)
                + float(h[nzi, nxi + 1]) * nfx * (1.0 - nfz)
                + float(h[nzi + 1, nxi]) * (1.0 - nfx) * nfz
                + float(h[nzi + 1, nxi + 1]) * nfx * nfz
            )
            dh = new_h - old_h
            cap = max(-dh * speed * water * capacity_factor, 0.004)
            if sediment > cap or dh > 0.0:
                amt = min(dh, sediment) if dh > 0.0 else (sediment - cap) * deposit_speed
                sediment -= amt
                h[zi, xi] += amt * (1.0 - fx) * (1.0 - fz)
                h[zi, xi + 1] += amt * fx * (1.0 - fz)
                h[zi + 1, xi] += amt * (1.0 - fx) * fz
                h[zi + 1, xi + 1] += amt * fx * fz
            else:
                amt = min((cap - sediment) * erode_speed, -dh)
                sediment += amt
                h[zi, xi] -= amt * (1.0 - fx) * (1.0 - fz)
                h[zi, xi + 1] -= amt * fx * (1.0 - fz)
                h[zi + 1, xi] -= amt * (1.0 - fx) * fz
                h[zi + 1, xi + 1] -= amt * fx * fz
            speed = math.sqrt(max(0.01, speed * speed - dh * 4.0))
            water *= 1.0 - evaporate_speed
            px, pz = nx, nz
    return np.clip(h, 0.0, 1.0)


def _flatten_disc(hm: np.ndarray, cx: float, cz: float, size_m: float, radius_m: float, target_h: float | None = None) -> float:
    """Smoothly level a circular building/plaza pad on the normalized heightmap."""
    res = hm.shape[0]
    half = size_m * 0.5
    ys, xs = np.mgrid[0:res, 0:res].astype(np.float32)
    wx = (xs / (res - 1)) * size_m - half
    wz = (ys / (res - 1)) * size_m - half
    d = np.hypot(wx - cx, wz - cz)
    inner = radius_m * 0.85
    outer = radius_m * 1.48
    if target_h is None:
        vals = hm[d <= inner]
        target_h = float(np.median(vals)) if vals.size else 0.45
    t = np.clip((d - inner) / max(0.5, outer - inner), 0.0, 1.0)
    blend = t * t * (3.0 - 2.0 * t)
    hm[:, :] = float(target_h) * (1.0 - blend) + hm * blend
    return float(target_h)


def build_heightmap(
    res: int,
    biome: BiomeSpec,
    seed: int = 42,
    *,
    pad_frac: float = 0.16,
    erode: bool = True,
) -> np.ndarray:
    """Generate a smooth multi-octave fBM heightmap in [0..1] with a flat spawn pad at center."""
    rng = np.random.default_rng(int(seed))
    hm = np.zeros((res, res), dtype=np.float32)
    amp = 1.0
    total_amp = 0.0
    for freq in (2, 4, 8, 16, 32):
        hm += amp * _value_noise(res, res, freq, rng)
        total_amp += amp
        amp *= 0.48
    hm /= max(1e-6, total_amp)
    # Sharpen ridges slightly for alpine/volcanic drama
    if biome.name in ("alpine", "volcanic"):
        hm = np.power(np.clip(hm, 0.0, 1.0), 1.35)
    elif biome.name == "desert":
        # Subtle wind-dune wave modulation
        xs = np.linspace(0.0, 10.0 * math.pi, res, dtype=np.float32)[None, :]
        hm = 0.72 * hm + 0.28 * (0.5 + 0.5 * np.sin(xs + 2.5 * hm))

    # Normalized radial distance from center
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    nx = (xx / (res - 1)) * 2.0 - 1.0
    ny = (yy / (res - 1)) * 2.0 - 1.0
    rr = np.sqrt(nx * nx + ny * ny)

    if biome.island_falloff:
        # Organic coastline warp with gentle rolling hills inland (no cupcake dome!)
        coast_warp = 0.28 * (_value_noise(res, res, 3, rng) - 0.5) + 0.12 * (_value_noise(res, res, 6, rng) - 0.5)
        r_eff = np.clip(rr + coast_warp, 0.0, 2.0)
        t = np.clip((r_eff - 0.42) / 0.54, 0.0, 1.0)
        edge_mask = 1.0 - t * t * (3.0 - 2.0 * t)
        hm = (0.14 + 0.86 * hm) * edge_mask

    # Hydraulic erosion carves natural gullies & ridges before normalizing
    if erode and res >= 32:
        n_drops = min(2200, max(450, int(res * res * 0.16)))
        hm = erode_heightmap(hm, droplets=n_drops, seed=seed)

    # Normalize cleanly to [0..1]
    hmin, hmax = float(hm.min()), float(hm.max())
    if hmax - hmin > 1e-5:
        hm = (hm - hmin) / (hmax - hmin)

    # Gently level a small flat spawn clearing at (0, 0) using its true local median (never a deep crater!)
    pad_r = min(0.16, max(0.09, pad_frac * 0.85))
    center_vals = hm[rr <= pad_r]
    local_h = float(np.median(center_vals)) if center_vals.size else 0.42
    pad_h = max(biome.water_level + 0.10, local_h) if biome.water_level > 0 else local_h
    # Blend smoothly across a generous apron so surrounding hills stay natural
    blend = np.clip((rr - pad_r * 0.75) / max(0.18, pad_r * 1.9), 0.0, 1.0)
    blend = blend * blend * (3.0 - 2.0 * blend)
    hm = pad_h * (1.0 - blend) + hm * blend
    return np.clip(hm, 0.0, 1.0).astype(np.float32)


def _compute_normals(pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
    nrm = np.zeros_like(pos, dtype=np.float32)
    v0 = pos[idx[:, 0]]
    v1 = pos[idx[:, 1]]
    v2 = pos[idx[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(nrm, idx[:, 0], fn)
    np.add.at(nrm, idx[:, 1], fn)
    np.add.at(nrm, idx[:, 2], fn)
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm /= np.maximum(ln, 1e-8)
    return nrm


def _load_tiled_ph_texture(slug: str, tex_size: int, tiles: int = 8, slot: str = "albedo") -> np.ndarray | None:
    """Load & tile a cached Poly Haven CC0 texture map (returns `(tex_size, tex_size, 3)` float32)."""
    base = Path("/home/ginarks/.gintools/assets/library/world_packs/polyhaven/textures") / slug
    if not base.is_dir():
        return None
    cand = sorted(base.glob(f"{slug}_{slot}_*.jpg")) + sorted(base.glob(f"{slug}_{slot}_*.png"))
    if not cand:
        return None
    try:
        tile_sz = max(64, tex_size // max(1, tiles))
        im = Image.open(cand[0]).convert("RGB").resize((tile_sz, tile_sz), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32)
        reps = int(math.ceil(tex_size / tile_sz))
        tiled = np.tile(arr, (reps, reps, 1))[:tex_size, :tex_size, :]
        return tiled
    except Exception:
        return None


def _bake_biome_albedo(
    hm: np.ndarray,
    nrm_y: np.ndarray,
    biome: BiomeSpec,
    tex_size: int = 512,
    *,
    size_m: float = 64.0,
    plaza_radius_m: float = 0.0,
    trail_endpoints: list[tuple[float, float]] | None = None,
) -> tuple[bytes, bytes | None]:
    """Bake biome albedo PNG + optional blended Poly Haven photogrammetry normal-map PNG."""
    hi_hm = np.asarray(
        Image.fromarray((hm * 255.0).astype(np.uint8)).resize((tex_size, tex_size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    hi_ny = np.asarray(
        Image.fromarray((np.clip(nrm_y, 0.0, 1.0) * 255.0).astype(np.uint8)).resize((tex_size, tex_size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    # Real CC0 photogrammetry splat layers (gracefully None on clean clones!)
    use_ph = biome.name in ("island", "temperate", "forest", "alpine")
    t_grass = _load_tiled_ph_texture("leafy_grass", tex_size, tiles=12) if use_ph else None
    t_rock = _load_tiled_ph_texture("rock_face_03", tex_size, tiles=10) if use_ph else None
    t_sand = _load_tiled_ph_texture("coast_sand_rocks_02", tex_size, tiles=10) if use_ph else None
    t_cobble = _load_tiled_ph_texture("grassy_cobblestone", tex_size, tiles=14) if use_ph else None

    if t_grass is not None and biome.name in ("island", "temperate", "forest"):
        # Shift raw olive photo grass subtly toward lush meadow green while preserving full photogrammetry detail
        t_grass = np.clip(t_grass * np.array((0.76, 1.14, 0.70), dtype=np.float32), 0.0, 255.0)

    c_low = t_sand if t_sand is not None else np.array(biome.low_rgb, dtype=np.float32)
    c_mid = t_grass if t_grass is not None else np.array(biome.mid_rgb, dtype=np.float32)
    c_high = (t_grass * 0.90 + np.array(biome.high_rgb, dtype=np.float32) * 0.10) if t_grass is not None else np.array(biome.high_rgb, dtype=np.float32)
    if t_grass is not None and biome.name in ("island", "temperate", "forest"):
        c_peak = t_grass * 0.72 + np.array(biome.peak_rgb, dtype=np.float32) * 0.28
    else:
        c_peak = np.array(biome.peak_rgb, dtype=np.float32)
    c_rock = t_rock if t_rock is not None else np.array(biome.rock_rgb, dtype=np.float32)
    c_deep = np.array(biome.water_rgb, dtype=np.float32) * 0.42

    wl = max(0.0, biome.water_level)
    w_sea = np.clip((hi_hm - (wl - 0.04)) / 0.06, 0.0, 1.0)[..., None] if wl > 0 else np.ones((tex_size, tex_size, 1), dtype=np.float32)
    w0 = np.clip((hi_hm - (wl + 0.03)) / 0.10, 0.0, 1.0)[..., None]
    w1 = np.clip((hi_hm - max(0.46, wl + 0.24)) / 0.22, 0.0, 1.0)[..., None]
    w2 = np.clip((hi_hm - 0.84) / 0.14, 0.0, 1.0)[..., None]
    img = (1.0 - w0) * c_low + w0 * c_mid
    img = (1.0 - w1) * img + w1 * c_high
    img = (1.0 - w2) * img + w2 * c_peak

    # Steep cliffs transition cleanly to real rock-face photogrammetry
    slope = np.clip((0.76 - hi_ny) / 0.22, 0.0, 1.0)[..., None]
    img = (1.0 - slope) * img + slope * c_rock
    img = (1.0 - w_sea) * c_deep + w_sea * img

    # Shoreline foam ring + baked cobblestone plaza & trails
    if wl > 0.0 and biome.name not in ("volcanic", "desert"):
        foam = np.exp(-np.square((hi_hm - wl) / 0.018))[..., None]
        c_foam = np.array((232, 244, 248) if biome.name != "cyber" else (110, 245, 255), dtype=np.float32)
        img = (1.0 - 0.55 * foam) * img + (0.55 * foam) * c_foam

    path_mask = np.zeros((tex_size, tex_size), dtype=np.float32)
    if plaza_radius_m > 0.5 or trail_endpoints:
        half = size_m * 0.5
        ty, tx = np.mgrid[0:tex_size, 0:tex_size].astype(np.float32)
        wx = (tx / max(1, tex_size - 1)) * size_m - half
        wz = (ty / max(1, tex_size - 1)) * size_m - half
        if plaza_radius_m > 0.5:
            pr = np.hypot(wx, wz)
            path_mask = np.maximum(path_mask, np.clip((plaza_radius_m - pr) / 1.1, 0.0, 1.0))
        for ex, ez in (trail_endpoints or []):
            seg_len2 = ex * ex + ez * ez
            if seg_len2 < 1e-4:
                continue
            u = np.clip((wx * ex + wz * ez) / seg_len2, 0.0, 1.0)
            dist = np.hypot(wx - u * ex, wz - u * ez)
            path_mask = np.maximum(path_mask, np.clip((1.65 - dist) / 0.7, 0.0, 1.0))
        if wl > 0.0:
            path_mask *= np.clip((hi_hm - (wl + 0.02)) / 0.04, 0.0, 1.0)
        c_path = (
            t_cobble if (t_cobble is not None and biome.name not in ("cyber", "volcanic"))
            else np.array(
                (168, 152, 124) if biome.name not in ("cyber", "volcanic")
                else ((54, 152, 174) if biome.name == "cyber" else (112, 82, 68)),
                dtype=np.float32,
            )
        )
        pm = (path_mask * (0.86 if t_cobble is not None else 0.72))[..., None]
        img = (1.0 - pm) * img + pm * c_path

    # Subtle micro-variation when no photogrammetry maps are active
    if t_grass is None:
        rng = np.random.default_rng(7)
        patch = np.asarray(
            Image.fromarray((_value_noise(64, 64, 10, rng) * 255.0).astype(np.uint8)).resize((tex_size, tex_size), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        fine = np.asarray(
            Image.fromarray((_value_noise(128, 128, 28, rng) * 255.0).astype(np.uint8)).resize((tex_size, tex_size), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        detail = ((patch - 0.5) * 24.0 + (fine - 0.5) * 14.0)[..., None]
        grain = rng.normal(0.0, 5.2, (tex_size, tex_size, 1)).astype(np.float32)
        img = img + detail + grain

    img = np.clip(img, 0.0, 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG", compress_level=6)

    # Matching blended photogrammetry normal map (crisp cobbles, grass blades & cliff strata!)
    norm_png: bytes | None = None
    if t_grass is not None:
        n_grass = _load_tiled_ph_texture("leafy_grass", tex_size, tiles=12, slot="normal")
        n_rock = _load_tiled_ph_texture("rock_face_03", tex_size, tiles=10, slot="normal")
        n_sand = _load_tiled_ph_texture("coast_sand_rocks_02", tex_size, tiles=10, slot="normal")
        n_cobble = _load_tiled_ph_texture("grassy_cobblestone", tex_size, tiles=14, slot="normal")
        flat_n = np.array((128.0, 128.0, 255.0), dtype=np.float32)
        if n_grass is not None:
            nl = n_sand if n_sand is not None else flat_n
            n_img = (1.0 - w0) * nl + w0 * n_grass
            if n_rock is not None:
                n_img = (1.0 - slope) * n_img + slope * n_rock
            if n_cobble is not None and biome.name not in ("cyber", "volcanic"):
                pm_n = (path_mask * 0.90)[..., None]
                n_img = (1.0 - pm_n) * n_img + pm_n * n_cobble
            n_img = (1.0 - w_sea) * flat_n + w_sea * n_img
            nb = io.BytesIO()
            Image.fromarray(np.clip(n_img, 0.0, 255.0).astype(np.uint8)).save(nb, format="PNG", compress_level=6)
            norm_png = nb.getvalue()
    return buf.getvalue(), norm_png


class _MeshBuilder:
    """Lightweight indexed triangle accumulator for fast procedural scatter props."""

    def __init__(self) -> None:
        self.pos: list[np.ndarray] = []
        self.idx: list[np.ndarray] = []
        self._vcount = 0

    def add_box(self, center: tuple[float, float, float], size: tuple[float, float, float], yaw: float = 0.0) -> None:
        sx, sy, sz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        v = np.array([
            [-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz],
            [-sx, -sy, sz], [sx, -sy, sz], [sx, sy, sz], [-sx, sy, sz],
        ], dtype=np.float32)
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
        v = v @ rot.T + np.array(center, dtype=np.float32)
        f = np.array([
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ], dtype=np.uint32) + self._vcount
        self.pos.append(v)
        self.idx.append(f)
        self._vcount += len(v)

    def add_cone(self, base_xyz: tuple[float, float, float], radius: float, height: float, segs: int = 7) -> None:
        bx, by, bz = base_xyz
        angs = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False, dtype=np.float32)
        ring = np.stack([bx + radius * np.cos(angs), np.full(segs, by, np.float32), bz + radius * np.sin(angs)], axis=1)
        apex = np.array([[bx, by + height, bz]], dtype=np.float32)
        ctr = np.array([[bx, by, bz]], dtype=np.float32)
        v = np.concatenate([ring, apex, ctr], axis=0)
        ia = segs; ic = segs + 1
        tris = []
        for i in range(segs):
            ni = (i + 1) % segs
            tris.append([i, ia, ni])
            tris.append([i, ni, ic])
        self.pos.append(v)
        self.idx.append(np.array(tris, dtype=np.uint32) + self._vcount)
        self._vcount += len(v)

    def add_boulder(self, center: tuple[float, float, float], rx: float, ry: float, rz: float, rng: np.random.Generator) -> None:
        # Octahedron subdivided by scaling + organic vertex jitter
        v = np.array([
            [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
        ], dtype=np.float32)
        jitter = rng.uniform(0.78, 1.24, size=v.shape).astype(np.float32)
        v = v * jitter * np.array([rx, ry, rz], dtype=np.float32) + np.array(center, dtype=np.float32)
        f = np.array([
            [0, 2, 4], [4, 2, 1], [1, 2, 5], [5, 2, 0],
            [0, 4, 3], [4, 1, 3], [1, 5, 3], [5, 0, 3],
        ], dtype=np.uint32) + self._vcount
        self.pos.append(v)
        self.idx.append(f)
        self._vcount += len(v)

    def finalize(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if not self.pos:
            return None
        pos = np.concatenate(self.pos, axis=0).astype(np.float32)
        idx = np.concatenate(self.idx, axis=0).astype(np.uint32)
        nrm = _compute_normals(pos, idx)
        return pos, nrm, idx


def _write_glb(out_path: Path, meshes: list[dict[str, Any]]) -> Path:
    """Write a compliant binary glTF 2.0 `.glb` file using pure Python stdlib."""
    buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    gltf_meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []

    def _pad4() -> None:
        rem = len(buf) % 4
        if rem:
            buf.extend(b"\x00" * (4 - rem))

    def _push_bytes(raw: bytes, target: int | None = None) -> int:
        _pad4()
        off = len(buf)
        buf.extend(raw)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    def _push_acc(arr: np.ndarray, comp_type: int, acc_type: str, target: int, with_minmax: bool = False) -> int:
        bv_idx = _push_bytes(arr.tobytes(), target=target)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if with_minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        idx = len(accessors)
        accessors.append(acc)
        return idx

    for m in meshes:
        pos = np.ascontiguousarray(m["pos"], dtype=np.float32)
        nrm = np.ascontiguousarray(m["nrm"], dtype=np.float32)
        idx = np.ascontiguousarray(m["idx"].reshape(-1), dtype=np.uint32)
        attrs: dict[str, int] = {
            "POSITION": _push_acc(pos, 5126, "VEC3", 34962, with_minmax=True),
            "NORMAL": _push_acc(nrm, 5126, "VEC3", 34962),
        }
        if m.get("uv") is not None:
            uv = np.ascontiguousarray(m["uv"], dtype=np.float32)
            attrs["TEXCOORD_0"] = _push_acc(uv, 5126, "VEC2", 34962)
        ind_acc = _push_acc(idx, 5125, "SCALAR", 34963)

        pbr: dict[str, Any] = {
            "baseColorFactor": [float(x) for x in m.get("color", (1.0, 1.0, 1.0, 1.0))],
            "metallicFactor": float(m.get("metallic", 0.0)),
            "roughnessFactor": float(m.get("roughness", 0.85)),
        }
        if m.get("png_bytes") is not None:
            img_bv = _push_bytes(m["png_bytes"])
            img_i = len(images)
            images.append({"bufferView": img_bv, "mimeType": "image/png"})
            tex_i = len(textures)
            textures.append({"source": img_i})
            pbr["baseColorTexture"] = {"index": tex_i}
        mat_def: dict[str, Any] = {
            "name": m["name"] + "_mat",
            "pbrMetallicRoughness": pbr,
            "doubleSided": bool(m.get("double_sided", False)),
        }
        if m.get("normal_png_bytes") is not None:
            n_bv = _push_bytes(m["normal_png_bytes"])
            n_img_i = len(images)
            images.append({"bufferView": n_bv, "mimeType": "image/png"})
            n_tex_i = len(textures)
            textures.append({"source": n_img_i})
            mat_def["normalTexture"] = {"index": n_tex_i, "scale": float(m.get("normal_scale", 0.85))}
        if m.get("alpha_mode"):
            mat_def["alphaMode"] = m["alpha_mode"]
        mat_i = len(materials)
        materials.append(mat_def)
        gm_i = len(gltf_meshes)
        gltf_meshes.append({"name": m["name"], "primitives": [{"attributes": attrs, "indices": ind_acc, "material": mat_i}]})
        nodes.append({"name": m["name"], "mesh": gm_i})

    _pad4()
    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "prometheus.gintools.world_gen"},
        "scene": 0,
        "scenes": [{"name": "World", "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": gltf_meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(buf)}],
    }
    if images:
        doc["images"] = images
    if textures:
        doc["textures"] = textures

    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "
    total_len = 12 + 8 + len(json_bytes) + 8 + len(buf)
    out = bytearray()
    out.extend(struct.pack("<III", 0x46546C67, 2, total_len))
    out.extend(struct.pack("<II", len(json_bytes), 0x4E4F534A))
    out.extend(json_bytes)
    out.extend(struct.pack("<II", len(buf), 0x004E4942))
    out.extend(buf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(out))
    return out_path


def _biome_building_styles(biome_name: str, count: int) -> list[str]:
    table = {
        "island": ["cottage", "watchtower", "temple"],
        "temperate": ["cottage", "watchtower", "temple", "cottage"],
        "forest": ["cottage", "watchtower", "cottage"],
        "alpine": ["watchtower", "temple", "cottage"],
        "desert": ["temple", "watchtower", "cottage"],
        "volcanic": ["watchtower", "temple"],
        "cyber": ["outpost", "outpost", "watchtower"],
    }
    seq = table.get(biome_name, ["cottage", "watchtower"])
    return [seq[i % len(seq)] for i in range(max(0, count))]


def generate_world_glb(
    out_glb: str | Path,
    *,
    biome: str = "island",
    seed: int = 42,
    size_m: float = 64.0,
    grid_res: int = 96,
    tex_size: int = 512,
    pad_frac: float = 0.16,
    building_count: int = 3,
    extra_trails: list[tuple[float, float]] | None = None,
    extra_pads: list[tuple[float, float, float]] | None = None,
    ruins: bool = True,
    scatter_trees: bool = True,
) -> dict[str, Any]:
    """Generate a textured, eroded procedural 3D world `.glb` with modular buildings + `.world.json` sidecar."""
    from gintools.building_gen import ArchMeshBuilder, BIOME_ARCH_PALETTES, add_building_to_builders

    t0 = time.perf_counter()
    b_key = biome.strip().lower()
    if b_key not in BIOMES:
        raise ValueError(f"Unsupported biome {biome!r}; expected one of {sorted(BIOMES)}")
    bs = BIOMES[b_key]
    res = max(24, min(256, int(grid_res)))
    half = float(size_m) * 0.5
    rng = np.random.default_rng(int(seed) + 101)

    hm = build_heightmap(res, bs, seed=seed, pad_frac=pad_frac)
    ys, xs = np.mgrid[0:res, 0:res].astype(np.float32)
    wx = (xs / (res - 1)) * size_m - half
    wz = (ys / (res - 1)) * size_m - half

    # Helper to sample normalized & world height at (x, z)
    def sample_h(x: float, z: float) -> tuple[float, float]:
        fx = max(0.0, min(res - 1.001, (x + half) / size_m * (res - 1)))
        fz = max(0.0, min(res - 1.001, (z + half) / size_m * (res - 1)))
        xi, zi = int(fx), int(fz)
        tx, tz = fx - xi, fz - zi
        h00, h10 = hm[zi, xi], hm[zi, xi + 1]
        h01, h11 = hm[zi + 1, xi], hm[zi + 1, xi + 1]
        h_n = float((h00 + (h10 - h00) * tx) * (1.0 - tz) + (h01 + (h11 - h01) * tx) * tz)
        return h_n, h_n * bs.max_height_m

    # Place modular buildings around a settlement ring BEFORE finalizing normals/albedo!
    pad_r = half * pad_frac * 1.15
    occupied: list[tuple[float, float, float]] = [(0.0, 0.0, pad_r * 0.72)]
    buildings_meta: list[dict[str, Any]] = []
    trail_endpoints: list[tuple[float, float]] = []
    wall_mb, roof_mb, trim_mb = ArchMeshBuilder(), ArchMeshBuilder(), ArchMeshBuilder()
    b_styles = _biome_building_styles(bs.name, building_count if size_m >= 24.0 else 0)
    b_scale = max(0.65, min(1.25, size_m / 64.0))

    # Flatten external CC0 building foundation discs & add cobble trails straight to their doorways!
    for fx, fz, fr in (extra_pads or []):
        _flatten_disc(hm, float(fx), float(fz), size_m, float(fr))
        occupied.append((float(fx), float(fz), float(fr) + 1.0))
    for tx, tz in (extra_trails or []):
        trail_endpoints.append((float(tx), float(tz)))

    for bi, b_style in enumerate(b_styles):
        base_ang = (2.0 * math.pi * bi) / max(1, len(b_styles)) + float(rng.uniform(-0.28, 0.28))
        placed = False
        for r_mult in (2.15, 2.55, 1.85, 2.95):
            rad_ring = min(half * 0.66, pad_r * r_mult)
            px = math.cos(base_ang) * rad_ring
            pz = math.sin(base_ang) * rad_ring
            hn, _hy = sample_h(px, pz)
            if hn < bs.water_level + 0.08:
                continue
            foot_r = 4.2 * b_scale
            if any(math.hypot(px - ox, pz - oz) < (foot_r + orad) for ox, oz, orad in occupied):
                continue
            # Flatten a crisp foundation disc directly under this building
            flat_hn = max(bs.water_level + 0.08, _flatten_disc(hm, px, pz, size_m, foot_r))
            hy = flat_hn * bs.max_height_m
            # Face inward toward the central spawn plaza!
            yaw = math.atan2(-px, -pz)
            add_building_to_builders(wall_mb, roof_mb, trim_mb, b_style, (px, hy, pz), yaw=yaw, scale=b_scale)
            occupied.append((px, pz, foot_r + 1.0))
            trail_endpoints.append((px, pz))
            buildings_meta.append({
                "style": b_style, "x": round(px, 2), "y": round(hy, 2), "z": round(pz, 2),
                "yaw_deg": round(math.degrees(yaw), 1), "scale": round(b_scale, 2),
            })
            placed = True
            break
        if not placed:
            continue

    # Now build final terrain mesh, normals & baked albedo (including trails!)
    wy = hm * bs.max_height_m
    pos = np.stack([wx, wy, wz], axis=-1).reshape(-1, 3)
    uv = np.stack([xs / (res - 1), ys / (res - 1)], axis=-1).reshape(-1, 2)

    rr = np.arange(res - 1, dtype=np.uint32)[:, None]
    cc = np.arange(res - 1, dtype=np.uint32)[None, :]
    a = rr * res + cc
    b = a + 1
    c = a + res
    d = c + 1
    t1 = np.stack([a, c, b], axis=-1).reshape(-1, 3)
    t2 = np.stack([b, c, d], axis=-1).reshape(-1, 3)
    idx = np.concatenate([t1, t2], axis=0)
    nrm = _compute_normals(pos, idx)
    nrm_y = nrm[:, 1].reshape(res, res)

    albedo_png, normal_png = _bake_biome_albedo(
        hm, nrm_y, bs, tex_size=tex_size,
        size_m=size_m, plaza_radius_m=pad_r * 0.72, trail_endpoints=trail_endpoints,
    )
    meshes: list[dict[str, Any]] = [{
        "name": "Terrain",
        "pos": pos,
        "nrm": nrm,
        "uv": uv,
        "idx": idx,
        "png_bytes": albedo_png,
        "normal_png_bytes": normal_png,
        "normal_scale": 0.90,
        "color": (1.0, 1.0, 1.0, 1.0),
        "roughness": 0.88,
        "metallic": 0.0,
    }]

    # Optional translucent water / lava plane
    water_y = bs.water_level * bs.max_height_m
    if bs.water_level > 0.0:
        wpos = np.array([
            [-half, water_y, -half], [half, water_y, -half],
            [half, water_y, half], [-half, water_y, half],
        ], dtype=np.float32)
        wnrm = np.array([[0, 1, 0]] * 4, dtype=np.float32)
        widx = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.uint32)
        wc = tuple(c / 255.0 for c in bs.water_rgb) + (0.78 if bs.name != "volcanic" else 1.0,)
        meshes.append({
            "name": "Water" if bs.name != "volcanic" else "Lava",
            "pos": wpos, "nrm": wnrm, "idx": widx,
            "color": wc,
            "roughness": 0.14 if bs.name != "volcanic" else 0.42,
            "metallic": 0.12,
            "alpha_mode": "BLEND" if bs.name != "volcanic" else None,
            "double_sided": True,
        })

    # Add modular building meshes with biome-matched architectural colors
    arch_pal = BIOME_ARCH_PALETTES.get(bs.name, BIOME_ARCH_PALETTES["temperate"])
    for bname, bmb, brgb, brough, bmetal in (
        ("Building_Walls", wall_mb, arch_pal[0], 0.85, 0.02),
        ("Building_Roofs", roof_mb, arch_pal[1], 0.55 if bs.name != "cyber" else 0.22, 0.05 if bs.name != "cyber" else 0.65),
        ("Building_Trim", trim_mb, arch_pal[2], 0.82, 0.08),
    ):
        fin = bmb.finalize()
        if fin is not None:
            meshes.append({
                "name": bname, "pos": fin[0], "nrm": fin[1], "idx": fin[2],
                "color": tuple(c / 255.0 for c in brgb) + (1.0,),
                "roughness": brough, "metallic": bmetal,
            })

    # Scatter props with Poisson-like min-distance checks (no tree inside buildings or overlapping!)
    foliage_mb = _MeshBuilder()
    stone_mb = _MeshBuilder()
    tree_placed = 0
    for _ in range((bs.tree_count * 7) if scatter_trees else 0):
        if tree_placed >= bs.tree_count:
            break
        px = float(rng.uniform(-half * 0.86, half * 0.86))
        pz = float(rng.uniform(-half * 0.86, half * 0.86))
        if math.hypot(px, pz) < pad_r:
            continue
        hn, hy = sample_h(px, pz)
        if hn < bs.water_level + 0.06 or hn > 0.82:
            continue
        sc = float(rng.uniform(0.75, 1.45))
        t_rad = 1.65 * sc
        if any(math.hypot(px - ox, pz - oz) < (t_rad + orad) for ox, oz, orad in occupied):
            continue
        if bs.tree_style == "pine":
            # Layered alpine spruce: sturdy trunk + 3 tiered drooping bough whorls
            stone_mb.add_box((px, hy + 0.9 * sc, pz), (0.30 * sc, 2.0 * sc, 0.30 * sc), float(rng.uniform(0, 3.14)))
            foliage_mb.add_cone((px, hy + 1.05 * sc, pz), 1.48 * sc, 2.05 * sc, segs=8)
            foliage_mb.add_cone((px, hy + 2.15 * sc, pz), 1.15 * sc, 1.85 * sc, segs=8)
            foliage_mb.add_cone((px, hy + 3.15 * sc, pz), 0.78 * sc, 1.55 * sc, segs=8)
        elif bs.tree_style == "broadleaf":
            # Branching organic broadleaf: trunk + 3 angled limbs + multi-cluster layered canopy
            trunk_h = 2.05 * sc
            stone_mb.add_box((px, hy + trunk_h * 0.45, pz), (0.34 * sc, trunk_h, 0.34 * sc), float(rng.uniform(0, 3.14)))
            foliage_mb.add_boulder((px, hy + trunk_h + 0.85 * sc, pz), 1.20 * sc, 0.92 * sc, 1.20 * sc, rng)
            base_a = float(rng.uniform(0, 2.0 * math.pi))
            for li in range(3):
                la = base_a + li * (2.0 * math.pi / 3.0) + float(rng.uniform(-0.25, 0.25))
                ox = math.cos(la) * 0.78 * sc
                oz = math.sin(la) * 0.78 * sc
                stone_mb.add_box((px + ox * 0.55, hy + trunk_h * 0.78, pz + oz * 0.55), (0.18 * sc, 0.95 * sc, 0.18 * sc), la)
                foliage_mb.add_boulder(
                    (px + ox, hy + trunk_h + float(rng.uniform(0.35, 0.85)) * sc, pz + oz),
                    0.82 * sc, 0.68 * sc, 0.82 * sc, rng,
                )
        elif bs.tree_style == "cactus":
            foliage_mb.add_box((px, hy + 1.0 * sc, pz), (0.42 * sc, 2.2 * sc, 0.42 * sc), float(rng.uniform(0, 3.14)))
            foliage_mb.add_box((px + 0.42 * sc, hy + 1.25 * sc, pz), (0.55 * sc, 0.32 * sc, 0.32 * sc))
            foliage_mb.add_box((px + 0.56 * sc, hy + 1.55 * sc, pz), (0.28 * sc, 0.75 * sc, 0.28 * sc))
        elif bs.tree_style == "spire":
            foliage_mb.add_cone((px, hy - 0.1, pz), 0.75 * sc, 3.4 * sc, segs=5)
        else:  # cyber monolith
            foliage_mb.add_box((px, hy + 1.8 * sc, pz), (0.65 * sc, 3.8 * sc, 0.65 * sc), float(rng.uniform(0, 3.14)))
        occupied.append((px, pz, t_rad * 0.8))
        tree_placed += 1

    rocks_placed = 0
    for _ in range((bs.rock_count * 7) if scatter_trees else 0):
        if rocks_placed >= bs.rock_count:
            break
        px = float(rng.uniform(-half * 0.9, half * 0.9))
        pz = float(rng.uniform(-half * 0.9, half * 0.9))
        if math.hypot(px, pz) < pad_r * 0.95:
            continue
        hn, hy = sample_h(px, pz)
        if hn < bs.water_level + 0.02:
            continue
        sc = float(rng.uniform(0.55, 1.55))
        r_rad = 0.95 * sc
        if any(math.hypot(px - ox, pz - oz) < (r_rad + orad) for ox, oz, orad in occupied):
            continue
        stone_mb.add_boulder((px, hy + 0.18 * sc, pz), 0.95 * sc, 0.58 * sc, 0.85 * sc, rng)
        occupied.append((px, pz, r_rad * 0.7))
        rocks_placed += 1

    # Ring of standing-stone ruins / pillars framing the flat spawn plaza (disabled for clean CC0 villages!)
    ruins_placed = bs.ruin_count if ruins else 0
    for i in range(ruins_placed):
        ang = (2.0 * math.pi * i) / max(1, bs.ruin_count)
        px = math.cos(ang) * pad_r * 0.92
        pz = math.sin(ang) * pad_r * 0.92
        _, hy = sample_h(px, pz)
        h_pil = float(rng.uniform(2.2, 4.2))
        stone_mb.add_box((px, hy + h_pil * 0.5 - 0.15, pz), (0.85, h_pil, 0.85), -ang)

    fol = foliage_mb.finalize()
    if fol is not None:
        meshes.append({
            "name": "Props_Foliage",
            "pos": fol[0], "nrm": fol[1], "idx": fol[2],
            "color": tuple(c / 255.0 for c in bs.foliage_rgb) + (1.0,),
            "roughness": 0.78 if bs.name != "cyber" else 0.25,
            "metallic": 0.0 if bs.name != "cyber" else 0.55,
        })
    stn = stone_mb.finalize()
    if stn is not None:
        meshes.append({
            "name": "Props_Stone",
            "pos": stn[0], "nrm": stn[1], "idx": stn[2],
            "color": tuple(c / 255.0 for c in bs.stone_rgb) + (1.0,),
            "roughness": 0.9,
            "metallic": 0.05,
        })

    out_p = Path(out_glb).expanduser().resolve()
    _write_glb(out_p, meshes)

    _, spawn_y = sample_h(0.0, 0.0)
    tot_tris = sum(int(m["idx"].shape[0]) for m in meshes)
    meta = {
        "ok": True,
        "glb": str(out_p),
        "biome": bs.name,
        "seed": int(seed),
        "size_m": float(size_m),
        "grid_res": res,
        "max_height_m": bs.max_height_m,
        "water_level_m": round(water_y, 3) if bs.water_level > 0 else None,
        "pad_radius_m": round(pad_r, 2),
        "spawn_xyz": [0.0, round(spawn_y, 3), 0.0],
        "buildings": len(buildings_meta),
        "building_list": buildings_meta,
        "trees": tree_placed,
        "rocks": rocks_placed,
        "ruins": ruins_placed,
        "meshes": len(meshes),
        "triangles": tot_tris,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }
    out_p.with_suffix(".world.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate a textured procedural 3D game world `.glb` (zero Blender).")
    ap.add_argument("--biome", default="island", choices=sorted(BIOMES), help="World biome preset")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    ap.add_argument("--size", type=float, default=64.0, help="World width/depth in meters (default: 64)")
    ap.add_argument("--res", type=int, default=96, help="Heightmap grid resolution (default: 96)")
    ap.add_argument("--buildings", type=int, default=3, help="Procedural modular buildings around plaza (default: 3)")
    ap.add_argument("--out", default="/tmp/world.glb", help="Output .glb path")
    ap.add_argument("--inspect", default="", help="Optional 4-view contact sheet path via in-house 3D engine")
    args = ap.parse_args(argv)

    rep = generate_world_glb(
        args.out, biome=args.biome, seed=args.seed, size_m=args.size,
        grid_res=args.res, building_count=args.buildings,
    )
    if args.inspect:
        from gintools.world_inspect import inspect_world_glb

        ir = inspect_world_glb(args.out, args.inspect)
        rep["inspect_sheet"] = ir["sheet"]
        rep["inspect_backend"] = ir["backend"]
        rep["inspect_ms"] = ir["elapsed_ms"]
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
