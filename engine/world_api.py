"""Programmable World Builder API for Prometheus (`engine/world_api.py`).

Lets Prometheus (or users) write tiny, deterministic Python world scripts that compile
directly into game-ready `.glb` + `.world.json` + `.scene.json` scenes, run `world_inspect`
QA heatmaps (~90ms), and open immediately in `~/.gintools/world-view`!

Example:
    from engine.world_api import WorldBuilder
    w = WorldBuilder(biome="island", seed=42, size_m=64, buildings=3)
    w.spawn_creature("wolf", x=-1.5, z=0.4, yaw_deg=28, material="fur")
    w.spawn_creature("slime", x=1.4, z=0.8, material="gel")
    rep = w.build("/tmp/level1.glb", inspect_qa=True)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


class WorldBuilder:
    """High-level scene scripting facade reusing world_gen, creature_gen, scene_compose & world_inspect."""

    def __init__(
        self,
        *,
        biome: str = "island",
        seed: int = 42,
        size_m: float = 64.0,
        grid_res: int = 96,
        tex_size: int = 512,
        buildings: int = 3,
        ruins: bool = True,
        scatter_trees: bool = True,
    ) -> None:
        self.biome = biome
        self.seed = int(seed)
        self.size_m = float(size_m)
        self.grid_res = int(grid_res)
        self.tex_size = int(tex_size)
        self.buildings = int(buildings)
        self.ruins = bool(ruins)
        self.scatter_trees = bool(scatter_trees)
        self._actors: list[dict[str, Any]] = []
        self._generated_creatures: list[dict[str, Any]] = []
        self._trail_targets: list[tuple[float, float]] = []
        self._flat_pads: list[tuple[float, float, float]] = []

    def _resolve_scale(self, alias: str, glb_p: Path, scale: float | None, height_m: float | None, fallback_scale: float) -> float:
        from gintools.world_packs import compute_metric_scale, get_default_height_m

        if height_m is not None:
            return compute_metric_scale(glb_p, float(height_m))
        if scale is not None:
            return float(scale)
        tgt = get_default_height_m(alias)
        return compute_metric_scale(glb_p, tgt) if tgt is not None else float(fallback_scale)

    def spawn_cc0_building(
        self,
        style: str,
        *,
        name: str | None = None,
        x: float = 0.0,
        z: float = -12.0,
        yaw_deg: float | None = None,
        scale: float | None = None,
        height_m: float | None = None,
        pad_radius_m: float = 5.2,
    ) -> "WorldBuilder":
        """Place an artist-sculpted CC0 KayKit building (auto-scaled to real meters + pad + trail!)."""
        import math

        from gintools.world_packs import resolve_cc0_asset

        p = resolve_cc0_asset("building", style)
        if p is None:
            raise FileNotFoundError(f"CC0 building '{style}' not installed in assets/library/world_packs/kaykit/glb")
        ang = math.degrees(math.atan2(-float(x), -float(z))) if yaw_deg is None else float(yaw_deg)
        eff_scale = self._resolve_scale(style, p, scale, height_m, 4.2)
        nm = str(name or f"bldg_{style}_{len(self._actors)}")
        self._actors.append({"name": nm, "glb": str(p), "x": float(x), "z": float(z), "yaw_deg": ang, "scale": eff_scale})
        self._trail_targets.append((float(x), float(z)))
        if pad_radius_m > 0.5:
            self._flat_pads.append((float(x), float(z), float(pad_radius_m)))
        return self

    def spawn_cc0_nature(
        self,
        prop: str,
        *,
        name: str | None = None,
        x: float = 0.0,
        z: float = 0.0,
        yaw_deg: float = 0.0,
        scale: float | None = None,
        height_m: float | None = None,
    ) -> "WorldBuilder":
        """Place a CC0 nature/prop asset (auto-scaled to real-world meters next to a 1.70m human!)."""
        from gintools.world_packs import resolve_cc0_asset

        p = resolve_cc0_asset("nature", prop)
        if p is None:
            raise FileNotFoundError(f"CC0 nature prop '{prop}' not installed")
        eff_scale = self._resolve_scale(prop, p, scale, height_m, 1.0)
        nm = str(name or f"nat_{prop}_{len(self._actors)}")
        self._actors.append({"name": nm, "glb": str(p), "x": float(x), "z": float(z), "yaw_deg": float(yaw_deg), "scale": eff_scale})
        return self

    def spawn_cc0_creature(
        self,
        species: str,
        *,
        name: str | None = None,
        x: float = 0.0,
        z: float = 0.0,
        yaw_deg: float = 0.0,
        scale: float | None = None,
        height_m: float | None = None,
    ) -> "WorldBuilder":
        """Place a rigged creature (auto-scaled to real-world meters next to a 1.70m human!)."""
        from gintools.world_packs import resolve_cc0_asset

        p = resolve_cc0_asset("creature", species)
        if p is None:
            raise FileNotFoundError(f"CC0 creature '{species}' not installed in assets/library/world_packs/mesh2motion/glb")
        eff_scale = self._resolve_scale(species, p, scale, height_m, 1.0)
        nm = str(name or f"cc0_{species}_{len(self._actors)}")
        self._actors.append({"name": nm, "glb": str(p), "x": float(x), "z": float(z), "yaw_deg": float(yaw_deg), "scale": eff_scale})
        return self

    def spawn_actor(
        self,
        name: str,
        glb_path: str | Path,
        *,
        x: float = 0.0,
        z: float = 0.0,
        yaw_deg: float = 0.0,
        scale: float = 1.0,
    ) -> "WorldBuilder":
        self._actors.append({
            "name": str(name),
            "glb": str(Path(glb_path).expanduser().resolve()),
            "x": float(x),
            "z": float(z),
            "yaw_deg": float(yaw_deg),
            "scale": float(scale),
        })
        return self

    def spawn_creature(
        self,
        kind: str,
        *,
        name: str | None = None,
        x: float = 0.0,
        z: float = 0.0,
        yaw_deg: float = 0.0,
        scale: float = 1.0,
        material: str = "natural",
    ) -> "WorldBuilder":
        nm = str(name or f"{kind}_{len(self._generated_creatures)}")
        self._generated_creatures.append({
            "name": nm,
            "kind": str(kind),
            "x": float(x),
            "z": float(z),
            "yaw_deg": float(yaw_deg),
            "scale": float(scale),
            "material": str(material),
        })
        return self

    def build(
        self,
        out_glb: str | Path,
        *,
        inspect_qa: bool = False,
        inspect_showcase: bool = False,
    ) -> dict[str, Any]:
        """Compile terrain + buildings + creatures + actors into a single playable `.glb`."""
        from gintools.creature_gen import generate_creature_glb
        from gintools.scene_compose import compose_scene_glb
        from gintools.world_gen import generate_world_glb
        from gintools.world_inspect import audit_world_glb, inspect_world_glb

        out_p = Path(out_glb).expanduser().resolve()
        work_dir = out_p.parent / f".{out_p.stem}_parts"
        world_p = work_dir / f"{out_p.stem}_world.glb" if (self._actors or self._generated_creatures) else out_p

        wrep = generate_world_glb(
            world_p,
            biome=self.biome,
            seed=self.seed,
            size_m=self.size_m,
            grid_res=self.grid_res,
            tex_size=self.tex_size,
            building_count=self.buildings,
            extra_trails=self._trail_targets or None,
            extra_pads=self._flat_pads or None,
            ruins=self.ruins,
            scatter_trees=self.scatter_trees,
        )

        placements = list(self._actors)
        for cg in self._generated_creatures:
            cp = work_dir / f"{cg['name']}.glb"
            generate_creature_glb(cp, kind=cg["kind"], scale=cg["scale"], material=cg["material"])
            placements.append({
                "name": cg["name"],
                "glb": str(cp),
                "x": cg["x"],
                "z": cg["z"],
                "yaw_deg": cg["yaw_deg"],
                "scale": 1.0,
            })

        if placements:
            rep = compose_scene_glb(world_p, placements, out_p)
            rep["world"] = wrep
        else:
            rep = wrep

        rep["audit"] = audit_world_glb(out_p)
        if inspect_qa:
            qa_p = out_p.with_name(f"{out_p.stem}_qa.jpg")
            srep = inspect_world_glb(out_p, qa_p, mode="qa")
            rep["qa_sheet"] = srep["sheet"]
        if inspect_showcase:
            sh_p = out_p.with_name(f"{out_p.stem}_sheet.jpg")
            srep = inspect_world_glb(out_p, sh_p, mode="showcase")
            rep["sheet"] = srep["sheet"]
        return rep
