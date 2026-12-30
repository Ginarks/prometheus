"""Physically Distinct Fabric PBR & Drape Presets (`gintools/fabric_presets.py`).

Inspired by `NoxLoveYa/fluid-fabric/src/render/fabric/look.ts` (GPL-3.0 reference architecture,
clean-room NumPy/PIL implementation for glTF/Blender/Three.js/Godot/Unity):
  - `linen`   : classic cross-weave woven fabric (matte, balanced drape)
  - `knit`    : chunky ribbed sweater knit (soft high roughness, grazing fuzz, deep ribs)
  - `nylon`   : sleek micro-sheen technical weave (subtle satin highlight, tight stretch)
  - `lace`    : delicate floral/eyelet open weave with alpha cutout & crisp thread ridges
  - `fishnet` : geometric diamond cord lattice with real open holes & rounded cord normals
  - `latex`   : smooth high-gloss elastomeric sheet (low roughness, strong specular, zero weave)

Returns glTF-ready `(albedo_img, normal_img, mr_img, meta)` plus matching cloth-solver params!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FabricSpec:
    name: str
    roughness_range: tuple[float, float]  # (dry/matte at sheen=0, glossy at sheen=1)
    specular: float
    fuzz: tuple[float, float]             # (strength, roughness) grazing softness
    depth: float                          # crossing-thread AO shadow depth
    fibre: float                          # yarn twist / micro-fibre noise strength
    roundness: float                      # thread ridge curvature height
    has_alpha: bool = False               # True for lace / fishnet cutout
    stretch_compliance: float = 0.25      # 0 = crisp/rigid, 1 = very stretchy
    bend_stiffness: float = 0.45          # 0 = silky fluid, 1 = structured/stiff


# Direct physically-informed textile presets (`linen` + 5 `fluid-fabric` archetypes)
FABRIC_PRESETS: dict[str, FabricSpec] = {
    "linen": FabricSpec("linen", (0.86, 0.68), 0.42, (0.35, 0.72), 0.28, 0.35, 0.72, False, 0.14, 0.55),
    "knit": FabricSpec("knit", (0.95, 0.60), 0.50, (1.00, 0.70), 0.40, 0.40, 1.00, False, 0.48, 0.38),
    "nylon": FabricSpec("nylon", (0.70, 0.50), 0.60, (0.22, 0.42), 0.20, 0.08, 0.75, False, 0.62, 0.22),
    "lace": FabricSpec("lace", (0.70, 0.35), 0.55, (0.25, 0.50), 0.24, 0.30, 0.90, True, 0.34, 0.30),
    "fishnet": FabricSpec("fishnet", (0.52, 0.20), 1.00, (0.25, 0.50), 0.25, 0.60, 1.00, True, 0.78, 0.18),
    "latex": FabricSpec("latex", (0.42, 0.22), 1.00, (0.00, 1.00), 0.00, 0.00, 0.00, False, 0.68, 0.42),
}


def get_fabric_spec(name: str) -> FabricSpec:
    return FABRIC_PRESETS.get(name.strip().lower(), FABRIC_PRESETS["linen"])


def bake_fabric_pbr_maps(
    fabric: str = "linen",
    base_rgb: tuple[int, int, int] = (46, 76, 62),
    *,
    sheen: float = 0.30,
    size: int = 256,
    seed: int = 31,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Bake seamless `(albedo, normal, metallic_roughness, meta)` PBR maps for any fabric preset."""
    from PIL import Image

    spec = get_fabric_spec(fabric)
    sh = float(np.clip(sheen, 0.0, 1.0))
    col = np.asarray(base_rgb, dtype=np.float64) / 255.0
    u = np.linspace(0.0, 1.0, size, endpoint=False)[None, :]
    v = np.linspace(0.0, 1.0, size)[:, None]
    rng = np.random.default_rng(seed)

    base_rough = spec.roughness_range[0] * (1.0 - sh) + spec.roughness_range[1] * sh
    alpha = np.ones((size, size), dtype=np.float64)

    if spec.name == "latex":
        height = 0.02 * np.sin(2.0 * np.pi * 2.0 * u) * np.sin(2.0 * np.pi * 2.0 * v)
        ao = np.ones((size, size), dtype=np.float64)
        rough = np.full((size, size), base_rough, dtype=np.float64)
    elif spec.name == "fishnet":
        # Crisp diagonal diamond cord lattice with real open holes
        d1 = np.abs(np.sin(np.pi * 10.0 * (u + v)))
        d2 = np.abs(np.sin(np.pi * 10.0 * (u - v)))
        cord = np.maximum(np.clip(1.0 - d1 / 0.22, 0.0, 1.0), np.clip(1.0 - d2 / 0.22, 0.0, 1.0))
        height = (cord ** 0.65) * spec.roundness
        alpha = np.clip(cord * 1.4, 0.0, 1.0)
        ao = 1.0 - spec.depth * (1.0 - cord)
        rough = np.clip(base_rough + 0.08 * (1.0 - cord), 0.15, 0.95)
    elif spec.name == "lace":
        # Delicate floral eyelet lace pattern with scalloped open gaps
        p1 = 0.5 + 0.5 * np.cos(2.0 * np.pi * 8.0 * u) * np.cos(2.0 * np.pi * 8.0 * v)
        p2 = 0.5 + 0.5 * np.sin(2.0 * np.pi * 16.0 * (u + v * 0.5)) * np.cos(2.0 * np.pi * 16.0 * (v - u * 0.5))
        thread = np.clip(0.62 * p1 + 0.38 * p2, 0.0, 1.0)
        alpha = np.clip((thread - 0.32) / 0.22, 0.0, 1.0)
        height = (thread ** 0.75) * spec.roundness
        ao = 1.0 - spec.depth * (1.0 - thread)
        rough = np.clip(base_rough + 0.12 * (1.0 - thread), 0.25, 0.95)
    elif spec.name == "knit":
        # Chunky vertical rib sweater knit + soft yarn twist grain
        rib = 0.5 + 0.5 * np.cos(2.0 * np.pi * 24.0 * u)
        loop = 0.5 + 0.5 * np.sin(2.0 * np.pi * 48.0 * (v + 0.018 * np.sin(2.0 * np.pi * 24.0 * u)))
        height = (0.68 * rib + 0.32 * loop) * spec.roundness
        ao = 1.0 - spec.depth * (1.0 - height)
        rough = np.clip(base_rough + 0.08 * (1.0 - rib), 0.45, 0.98)
    elif spec.name == "nylon":
        # Fine micro-twill satin weave
        twill = 0.5 + 0.5 * np.sin(2.0 * np.pi * (48.0 * u + 24.0 * v))
        weft = 0.5 + 0.5 * np.sin(2.0 * np.pi * 56.0 * v)
        height = (0.60 * twill + 0.40 * weft) * spec.roundness * 0.65
        ao = 1.0 - spec.depth * (1.0 - height)
        rough = np.clip(base_rough - 0.06 * twill, 0.28, 0.85)
    else:  # linen / classic cross-weave
        warp = 0.5 + 0.5 * np.sin(2.0 * np.pi * 52.0 * u)
        weft = 0.5 + 0.5 * np.sin(2.0 * np.pi * 52.0 * v)
        height = (0.50 * warp + 0.50 * weft) * spec.roundness
        ao = 1.0 - spec.depth * (1.0 - height)
        rough = np.clip(base_rough + 0.06 * (1.0 - height), 0.55, 0.96)

    if spec.fibre > 0.01:
        grain = 1.0 - spec.fibre * 0.14 * rng.random((size, size))
        ao = np.clip(ao * grain, 0.45, 1.0)
        height = height + spec.fibre * 0.06 * rng.random((size, size))

    # Grounded hem/pleat shading
    pleat_ao = 0.90 + 0.10 * (0.5 + 0.5 * np.cos(2.0 * np.pi * 8.0 * u)) * (0.3 + 0.7 * v)
    rgb = np.clip(col[None, None, :] * (ao * pleat_ao)[..., None], 0.0, 1.0)
    if spec.has_alpha:
        rgba = np.empty((size, size, 4), dtype=np.uint8)
        rgba[:, :, :3] = (rgb * 255.0).astype(np.uint8)
        rgba[:, :, 3] = np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)
        albedo_img = Image.fromarray(rgba, mode="RGBA")
    else:
        albedo_img = Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")

    # Tangent-space normal map derived from crossing-thread height field
    dh_du = np.gradient(height, axis=1) * 4.5
    dh_dv = np.gradient(height, axis=0) * 4.5
    nx, ny, nz = -dh_du, dh_dv, np.ones_like(height)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    n_rgb = np.stack([(nx / nlen) * 0.5 + 0.5, (ny / nlen) * 0.5 + 0.5, (nz / nlen) * 0.5 + 0.5], axis=-1)
    normal_img = Image.fromarray(np.clip(n_rgb * 255.0, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # glTF metallicRoughness (`G` = roughness, `B` = metallic=0)
    mr = np.zeros((size, size, 3), dtype=np.uint8)
    mr[:, :, 1] = np.clip(rough * 255.0, 0, 255).astype(np.uint8)
    mr_img = Image.fromarray(mr, mode="RGB")

    meta = asdict(spec)
    meta["sheen"] = sh
    meta["base_roughness"] = round(base_rough, 3)
    return albedo_img, normal_img, mr_img, meta
