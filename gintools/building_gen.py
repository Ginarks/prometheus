"""Pure-Python Procedural Modular Building Generator (`gintools/building_gen.py`).

Generates crisp multi-material architectural `.glb` structures (zero Blender, **< 15 ms** each!):
  - `cottage`    — stone foundation, walls, pitched gable roof, chimney, door, windows, steps
  - `watchtower` — flared plinth, tall shaft, crenellated parapet, conical/hip roof, arrow slits
  - `temple`     — stepped plinth, colonnade pillars, entablature, pitched pediment, central altar
  - `outpost`    — sci-fi chamfered bunker, reinforced ribs, neon roof trim, antenna, airlock

Reusable both standalone (`python3 -m gintools.building_gen --style cottage --out /tmp/cottage.glb`)
and directly inside `gintools/world_gen.py` (`add_building_to_builders(...)`) to populate worlds!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

STYLES = ("cottage", "watchtower", "temple", "outpost")

# Per-biome architectural palettes: (wall_rgb, roof_rgb, trim_rgb)
BIOME_ARCH_PALETTES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
    "temperate": ((214, 198, 172), (146, 68, 48), (110, 82, 56)),
    "alpine": ((176, 178, 184), (74, 86, 108), (104, 82, 62)),
    "island": ((226, 214, 184), (178, 92, 52), (124, 92, 60)),
    "desert": ((212, 182, 134), (176, 128, 78), (138, 104, 68)),
    "volcanic": ((82, 74, 74), (208, 78, 30), (54, 48, 48)),
    "forest": ((166, 138, 104), (62, 104, 58), (92, 68, 46)),
    "cyber": ((56, 66, 94), (36, 212, 218), (240, 108, 178)),
}


class ArchMeshBuilder:
    """Fast indexed triangle builder for crisp architectural boxes, gables, pyramids & pillars."""

    def __init__(self) -> None:
        self.pos: list[np.ndarray] = []
        self.nrm: list[np.ndarray] = []
        self.idx: list[np.ndarray] = []
        self._voff = 0

    def _xform_append(
        self,
        verts: np.ndarray,
        tris: np.ndarray,
        origin: tuple[float, float, float],
        yaw: float = 0.0,
    ) -> None:
        if abs(yaw) > 1e-6:
            c, s = math.cos(yaw), math.sin(yaw)
            rx = verts[:, 0] * c - verts[:, 2] * s
            rz = verts[:, 0] * s + verts[:, 2] * c
            verts = np.stack([rx, verts[:, 1], rz], axis=-1)
        verts = verts + np.array(origin, dtype=np.float32)
        # Flat face normals for razor-sharp architectural edges!
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)
        fverts = np.stack([v0, v1, v2], axis=1).reshape(-1, 3).astype(np.float32)
        fnrms = np.repeat(fn, 3, axis=0).astype(np.float32)
        fidx = (np.arange(len(tris) * 3, dtype=np.uint32).reshape(-1, 3)) + self._voff
        self.pos.append(fverts)
        self.nrm.append(fnrms)
        self.idx.append(fidx)
        self._voff += len(fverts)

    def add_local_box(
        self,
        local_center: tuple[float, float, float],
        size: tuple[float, float, float],
        origin: tuple[float, float, float],
        yaw: float = 0.0,
    ) -> None:
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        cx, cy, cz = local_center
        v = np.array([
            [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
        ], dtype=np.float32)
        # CCW outward-facing box faces
        t = np.array([
            [4, 5, 6], [4, 6, 7],  # +Z
            [1, 0, 3], [1, 3, 2],  # -Z
            [5, 1, 2], [5, 2, 6],  # +X
            [0, 4, 7], [0, 7, 3],  # -X
            [7, 6, 2], [7, 2, 3],  # +Y
            [0, 1, 5], [0, 5, 4],  # -Y
        ], dtype=np.uint32)
        self._xform_append(v, t, origin, yaw)

    def add_local_gable_roof(
        self,
        base_y: float,
        width_x: float,
        depth_z: float,
        ridge_h: float,
        origin: tuple[float, float, float],
        yaw: float = 0.0,
    ) -> None:
        hx, hz = width_x * 0.5, depth_z * 0.5
        v = np.array([
            [-hx, base_y, -hz], [hx, base_y, -hz], [0.0, base_y + ridge_h, -hz],
            [-hx, base_y, hz], [hx, base_y, hz], [0.0, base_y + ridge_h, hz],
        ], dtype=np.float32)
        t = np.array([
            [0, 2, 1],            # back gable
            [3, 4, 5],            # front gable
            [0, 3, 5], [0, 5, 2], # left slope
            [1, 2, 5], [1, 5, 4], # right slope
            [0, 1, 4], [0, 4, 3], # underside
        ], dtype=np.uint32)
        self._xform_append(v, t, origin, yaw)

    def add_local_pyramid_roof(
        self,
        base_y: float,
        radius: float,
        height: float,
        origin: tuple[float, float, float],
        yaw: float = 0.0,
        segs: int = 8,
    ) -> None:
        ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False, dtype=np.float32)
        ring = np.stack([np.cos(ang) * radius, np.full_like(ang, base_y), np.sin(ang) * radius], axis=-1)
        apex = np.array([[0.0, base_y + height, 0.0]], dtype=np.float32)
        ctr = np.array([[0.0, base_y, 0.0]], dtype=np.float32)
        v = np.concatenate([ring, apex, ctr], axis=0)
        tris = []
        for i in range(segs):
            j = (i + 1) % segs
            tris.append([j, i, segs])
            tris.append([i, j, segs + 1])
        self._xform_append(v, np.array(tris, dtype=np.uint32), origin, yaw)

    def add_local_pillar(
        self,
        local_xz: tuple[float, float],
        y0: float,
        y1: float,
        radius: float,
        origin: tuple[float, float, float],
        yaw: float = 0.0,
        segs: int = 8,
    ) -> None:
        px, pz = local_xz
        ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False, dtype=np.float32)
        bot = np.stack([px + np.cos(ang) * radius, np.full_like(ang, y0), pz + np.sin(ang) * radius], axis=-1)
        top = np.stack([px + np.cos(ang) * radius, np.full_like(ang, y1), pz + np.sin(ang) * radius], axis=-1)
        v = np.concatenate([bot, top], axis=0)
        tris = []
        for i in range(segs):
            j = (i + 1) % segs
            tris.append([i, j, segs + j])
            tris.append([i, segs + j, segs + i])
        self._xform_append(v, np.array(tris, dtype=np.uint32), origin, yaw)

    def finalize(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if not self.pos:
            return None
        return (
            np.concatenate(self.pos, axis=0),
            np.concatenate(self.nrm, axis=0),
            np.concatenate(self.idx, axis=0),
        )


def add_building_to_builders(
    wall_mb: ArchMeshBuilder,
    roof_mb: ArchMeshBuilder,
    trim_mb: ArchMeshBuilder,
    style: str,
    origin: tuple[float, float, float],
    *,
    yaw: float = 0.0,
    scale: float = 1.0,
) -> float:
    """Append a multi-part procedural building facing local `+Z` and return its footprint radius."""
    st = style.strip().lower()
    s = max(0.4, float(scale))

    if st == "watchtower":
        # Flared stone base + tall shaft + overhanging timber deck + battlements + pointed roof
        trim_mb.add_local_box((0.0, 0.35 * s, 0.0), (3.4 * s, 1.3 * s, 3.4 * s), origin, yaw)
        wall_mb.add_local_box((0.0, 3.6 * s, 0.0), (2.5 * s, 5.4 * s, 2.5 * s), origin, yaw)
        trim_mb.add_local_box((0.0, 6.45 * s, 0.0), (3.2 * s, 0.45 * s, 3.2 * s), origin, yaw)
        # Crenellations around parapet
        for sx in (-1.25 * s, 0.0, 1.25 * s):
            for sz in (-1.25 * s, 1.25 * s):
                wall_mb.add_local_box((sx, 7.0 * s, sz), (0.55 * s, 0.72 * s, 0.55 * s), origin, yaw)
        for sz in (-0.0,):
            for sx in (-1.25 * s, 1.25 * s):
                wall_mb.add_local_box((sx, 7.0 * s, sz), (0.55 * s, 0.72 * s, 0.55 * s), origin, yaw)
        # Door + entry step + arrow-slit windows
        trim_mb.add_local_box((0.0, 1.15 * s, 1.32 * s), (0.95 * s, 1.85 * s, 0.22 * s), origin, yaw)
        trim_mb.add_local_box((0.0, 0.12 * s, 1.9 * s), (1.3 * s, 0.4 * s, 0.7 * s), origin, yaw)
        for wy in (3.3 * s, 4.9 * s):
            trim_mb.add_local_box((0.0, wy, 1.28 * s), (0.28 * s, 0.82 * s, 0.18 * s), origin, yaw)
            trim_mb.add_local_box((0.0, wy, -1.28 * s), (0.28 * s, 0.82 * s, 0.18 * s), origin, yaw)
        roof_mb.add_local_pyramid_roof(7.15 * s, 2.25 * s, 2.65 * s, origin, yaw, segs=8)
        return 2.6 * s

    if st == "temple":
        # Stepped plinth + colonnade + entablature + triangular pediment + inner sanctuary altar
        trim_mb.add_local_box((0.0, 0.05 * s, 0.0), (5.8 * s, 0.75 * s, 6.8 * s), origin, yaw)
        trim_mb.add_local_box((0.0, 0.60 * s, 0.0), (5.0 * s, 0.45 * s, 6.0 * s), origin, yaw)
        # Perimeter pillars
        for px in (-2.0 * s, 0.0, 2.0 * s):
            for pz in (-2.4 * s, 2.4 * s):
                if px == 0.0 and pz > 0:
                    continue  # open grand entrance
                wall_mb.add_local_pillar((px, pz), 0.82 * s, 3.6 * s, 0.28 * s, origin, yaw, segs=8)
        for pz in (-0.8 * s, 0.8 * s):
            wall_mb.add_local_pillar((-2.0 * s, pz), 0.82 * s, 3.6 * s, 0.28 * s, origin, yaw, segs=8)
            wall_mb.add_local_pillar((2.0 * s, pz), 0.82 * s, 3.6 * s, 0.28 * s, origin, yaw, segs=8)
        # Entablature & pediment roof
        wall_mb.add_local_box((0.0, 3.85 * s, 0.0), (5.1 * s, 0.55 * s, 6.1 * s), origin, yaw)
        roof_mb.add_local_gable_roof(4.12 * s, 5.55 * s, 6.55 * s, 1.45 * s, origin, yaw)
        # Altar plinth inside
        roof_mb.add_local_box((0.0, 1.25 * s, -0.7 * s), (1.0 * s, 0.9 * s, 0.9 * s), origin, yaw)
        return 4.4 * s

    if st == "outpost":
        # Sci-fi bunker with structural ribs, airlock porch, glowing roof trim & comms antenna
        trim_mb.add_local_box((0.0, 0.12 * s, 0.0), (5.0 * s, 0.7 * s, 4.4 * s), origin, yaw)
        wall_mb.add_local_box((0.0, 1.75 * s, 0.0), (4.3 * s, 2.7 * s, 3.6 * s), origin, yaw)
        # Structural exoskeleton ribs
        for rx in (-1.8 * s, 0.0, 1.8 * s):
            trim_mb.add_local_box((rx, 1.85 * s, 0.0), (0.34 * s, 3.0 * s, 3.95 * s), origin, yaw)
        # Roof cap + glowing cyan trim strips + comms mast
        roof_mb.add_local_box((0.0, 3.16 * s, 0.0), (4.65 * s, 0.22 * s, 3.9 * s), origin, yaw)
        roof_mb.add_local_box((0.0, 1.7 * s, 1.88 * s), (1.25 * s, 0.20 * s, 0.16 * s), origin, yaw)
        trim_mb.add_local_box((0.0, 1.05 * s, 2.02 * s), (1.4 * s, 1.75 * s, 0.55 * s), origin, yaw)
        roof_mb.add_local_box((-1.3 * s, 4.65 * s, -0.9 * s), (0.14 * s, 2.8 * s, 0.14 * s), origin, yaw)
        roof_mb.add_local_box((-1.3 * s, 5.95 * s, -0.9 * s), (0.42 * s, 0.42 * s, 0.42 * s), origin, yaw)
        # Side visor windows
        for wx in (-1.2 * s, 1.2 * s):
            roof_mb.add_local_box((wx, 2.15 * s, 1.84 * s), (0.9 * s, 0.42 * s, 0.14 * s), origin, yaw)
        return 3.6 * s

    # Default: detailed `cottage` (quoins, timber beams, recessed warm windows, ridge beam, lantern post!)
    trim_mb.add_local_box((0.0, 0.08 * s, 0.0), (4.65 * s, 0.72 * s, 3.85 * s), origin, yaw)
    wall_mb.add_local_box((0.0, 1.65 * s, 0.0), (4.1 * s, 2.55 * s, 3.3 * s), origin, yaw)
    # Corner timber/stone quoins for crisp silhouette breakup
    for qx in (-2.04 * s, 2.04 * s):
        for qz in (-1.64 * s, 1.64 * s):
            trim_mb.add_local_box((qx, 1.65 * s, qz), (0.28 * s, 2.65 * s, 0.28 * s), origin, yaw)
    # Horizontal mid-band timber beam
    trim_mb.add_local_box((0.0, 2.86 * s, 0.0), (4.3 * s, 0.20 * s, 3.5 * s), origin, yaw)
    roof_mb.add_local_gable_roof(2.86 * s, 5.05 * s, 4.28 * s, 1.92 * s, origin, yaw)
    # Roof ridge beam + chimney with cap
    trim_mb.add_local_box((0.0, 4.78 * s, 0.0), (0.24 * s, 0.18 * s, 4.38 * s), origin, yaw)
    trim_mb.add_local_box((1.25 * s, 3.85 * s, -0.75 * s), (0.62 * s, 1.95 * s, 0.62 * s), origin, yaw)
    trim_mb.add_local_box((1.25 * s, 4.86 * s, -0.75 * s), (0.78 * s, 0.16 * s, 0.78 * s), origin, yaw)
    # Framed doorway + stone step + overhanging porch awning + side lantern post
    trim_mb.add_local_box((0.0, 1.08 * s, 1.72 * s), (1.10 * s, 1.78 * s, 0.18 * s), origin, yaw)
    trim_mb.add_local_box((0.0, 1.04 * s, 1.78 * s), (0.82 * s, 1.56 * s, 0.12 * s), origin, yaw)
    trim_mb.add_local_box((0.0, 0.24 * s, 2.04 * s), (1.45 * s, 0.36 * s, 0.62 * s), origin, yaw)
    roof_mb.add_local_box((0.0, 2.08 * s, 2.04 * s), (1.50 * s, 0.14 * s, 0.66 * s), origin, yaw)
    trim_mb.add_local_box((1.05 * s, 0.95 * s, 2.32 * s), (0.12 * s, 1.85 * s, 0.12 * s), origin, yaw)
    roof_mb.add_local_box((1.05 * s, 1.88 * s, 2.32 * s), (0.28 * s, 0.32 * s, 0.28 * s), origin, yaw)
    # Framed windows with recessed sills front/back/sides
    for wx in (-1.28 * s, 1.28 * s):
        for wz_s in (1.0, -1.0):
            trim_mb.add_local_box((wx, 1.68 * s, wz_s * 1.69 * s), (0.80 * s, 0.80 * s, 0.14 * s), origin, yaw)
            trim_mb.add_local_box((wx, 1.25 * s, wz_s * 1.74 * s), (0.94 * s, 0.12 * s, 0.22 * s), origin, yaw)
            roof_mb.add_local_box((wx, 1.68 * s, wz_s * 1.73 * s), (0.58 * s, 0.58 * s, 0.10 * s), origin, yaw)
    for wx_s in (-1.0, 1.0):
        trim_mb.add_local_box((wx_s * 2.08 * s, 1.68 * s, 0.0), (0.14 * s, 0.80 * s, 0.80 * s), origin, yaw)
        roof_mb.add_local_box((wx_s * 2.12 * s, 1.68 * s, 0.0), (0.10 * s, 0.58 * s, 0.58 * s), origin, yaw)
    return 3.4 * s


def generate_building_glb(
    out_glb: str | Path,
    *,
    style: str = "cottage",
    biome: str = "temperate",
    scale: float = 1.0,
) -> dict[str, Any]:
    """Generate a standalone multi-material architectural `.glb`."""
    from gintools.world_gen import _write_glb

    t0 = time.perf_counter()
    st = style.strip().lower()
    if st not in STYLES:
        raise ValueError(f"Unsupported style {style!r}; expected one of {STYLES}")
    pal = BIOME_ARCH_PALETTES.get(biome.strip().lower(), BIOME_ARCH_PALETTES["temperate"])
    w_mb, r_mb, t_mb = ArchMeshBuilder(), ArchMeshBuilder(), ArchMeshBuilder()
    rad = add_building_to_builders(w_mb, r_mb, t_mb, st, (0.0, 0.0, 0.0), yaw=0.0, scale=scale)

    meshes: list[dict[str, Any]] = []
    for name, mb, rgb, rough, metal in (
        ("Building_Walls", w_mb, pal[0], 0.85, 0.02),
        ("Building_Roofs", r_mb, pal[1], 0.55 if biome != "cyber" else 0.22, 0.05 if biome != "cyber" else 0.65),
        ("Building_Trim", t_mb, pal[2], 0.82, 0.08),
    ):
        fin = mb.finalize()
        if fin is not None:
            meshes.append({
                "name": name, "pos": fin[0], "nrm": fin[1], "idx": fin[2],
                "color": tuple(c / 255.0 for c in rgb) + (1.0,),
                "roughness": rough, "metallic": metal,
            })

    out_p = _write_glb(Path(out_glb).expanduser().resolve(), meshes)
    return {
        "ok": True,
        "glb": str(out_p),
        "style": st,
        "biome": biome,
        "footprint_radius_m": round(rad, 2),
        "triangles": sum(int(m["idx"].shape[0]) for m in meshes),
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate a procedural modular building GLB (zero Blender).")
    ap.add_argument("--style", default="cottage", choices=STYLES, help="Building archetype")
    ap.add_argument("--biome", default="temperate", choices=sorted(BIOME_ARCH_PALETTES), help="Color palette")
    ap.add_argument("--scale", type=float, default=1.0, help="Uniform scale multiplier")
    ap.add_argument("--out", default="/tmp/building.glb", help="Output .glb path")
    args = ap.parse_args(argv)
    print(json.dumps(generate_building_glb(args.out, style=args.style, biome=args.biome, scale=args.scale), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
