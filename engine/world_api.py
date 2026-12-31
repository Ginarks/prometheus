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
        buildings: int = 3,
    ) -> None:
        self.biome = biome
        self.seed = int(seed)
        self.size_m = float(size_m)
        self.grid_res = int(grid_res)
        self.buildings = int(buildings)
        self._actors: list[dict[str, Any]] = []
        self._generated_creatures: list[dict[str, Any]] = []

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
            building_count=self.buildings,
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
