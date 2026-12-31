"""Local CC0 World, Building, Nature & Creature Pack Loader (`gintools/world_packs.py`).

Bridges artist-sculpted CC0 `.glb` packs stored under `assets/library/world_packs/` (gitignored)
into `engine/world_api.py`, `gintools/scene_compose.py`, and `gintools/world_inspect.py` —
giving worlds & non-human creatures the **same artist-sculpted quality bar** as our MPFB2 human studio!

Installed packs supported out of the box:
  - `kaykit` (KayKit Medieval Hexagon Pack, CC0 1.0): castles, taverns, homes, towers, churches,
    markets, blacksmiths, windmills, wells, trees, and rocks.
  - `mesh2motion` (Mesh2Motion CC0 1.0): sculpted wolf, fox, dragon, eagle, horse, and deer.
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_WORLD_PACKS_ROOT = Path(
    os.environ.get("GIN_WORLD_PACKS", "/home/ginarks/.gintools/assets/library/world_packs")
)

_KAYKIT_BUILDINGS: dict[str, str] = {
    "castle": "building_castle_blue.glb",
    "tavern": "building_tavern_blue.glb",
    "church": "building_church_blue.glb",
    "home": "building_home_A_blue.glb",
    "home_a": "building_home_A_blue.glb",
    "home_b": "building_home_B_blue.glb",
    "cottage": "building_home_A_blue.glb",
    "tower": "building_tower_A_blue.glb",
    "watchtower": "building_tower_A_blue.glb",
    "market": "building_market_blue.glb",
    "blacksmith": "building_blacksmith_blue.glb",
    "windmill": "building_windmill_blue.glb",
    "well": "building_well_blue.glb",
}

_KAYKIT_NATURE: dict[str, str] = {
    "tree": "tree_single_A.glb",
    "tree_a": "tree_single_A.glb",
    "tree_b": "tree_single_B.glb",
    "trees_large": "trees_A_large.glb",
    "trees_a": "trees_A_large.glb",
    "trees_b": "trees_B_large.glb",
    "rock": "rock_single_A.glb",
    "rock_a": "rock_single_A.glb",
    "rock_b": "rock_single_B.glb",
}

_POLYHAVEN_NATURE: dict[str, str] = {
    "rock_moss": "rock_moss_set_02.glb",
    "rock_ph": "rock_moss_set_02.glb",
    "island_tree": "island_tree_02.glb",
    "island_tree_lod": "island_tree_02_lod.glb",
    "tree_ph": "island_tree_02.glb",
    "tree_small": "tree_small_02.glb",
    "tree_small_lod": "tree_small_02_lod.glb",
    "barrel": "wine_barrel_01.glb",
    "wine_barrel": "wine_barrel_01.glb",
    "oil_drum": "Barrel_01.glb",
    "crate": "wooden_crate_01.glb",
    "lantern": "Lantern_01.glb",
    "chest": "treasure_chest.glb",
}

_M2M_CREATURES: dict[str, str] = {
    "wolf": "real-wolf.glb",
    "fox": "fox.glb",
    "dragon": "dragon.glb",
    "eagle": "eagle.glb",
    "flyer": "eagle.glb",
    "horse": "horse.glb",
    "deer": "deer.glb",
}

_HERO_CREATURES: dict[str, str] = {
    "direwolf": "hero_direwolf.glb",
    "hero_wolf": "hero_direwolf.glb",
    "hy3d_wolf": "hero_direwolf.glb",
    "hero_dragon": "hero_dragon.glb",
    "hy3d_dragon": "hero_dragon.glb",
}


def resolve_cc0_asset(category: str, name: str, *, root: Path | None = None) -> Path | None:
    """Resolve an installed CC0 `.glb` asset by category (`building`|`nature`|`creature`) & alias."""
    base = root if root is not None else DEFAULT_WORLD_PACKS_ROOT
    cat = (category or "").strip().lower()
    key = (name or "").strip().lower()
    if cat in ("building", "buildings", "bldg"):
        fname = _KAYKIT_BUILDINGS.get(key)
        p = base / "kaykit" / "glb" / fname if fname else None
    elif cat in ("nature", "tree", "prop"):
        ph_name = _POLYHAVEN_NATURE.get(key)
        if ph_name:
            p = base / "polyhaven" / "glb" / ph_name
        else:
            fname = _KAYKIT_NATURE.get(key)
            p = base / "kaykit" / "glb" / fname if fname else None
    elif cat in ("creature", "animal", "mob"):
        hname = _HERO_CREATURES.get(key)
        if hname:
            p = base / "hero_creatures" / hname
        else:
            fname = _M2M_CREATURES.get(key)
            p = base / "mesh2motion" / "glb" / fname if fname else None
    else:
        return None
    return p if (p is not None and p.is_file()) else None


def list_installed_cc0_assets(*, root: Path | None = None) -> dict[str, dict[str, str]]:
    """Return `{category: {alias: str(path)}}` for every installed CC0 world/creature asset."""
    out: dict[str, dict[str, str]] = {"buildings": {}, "nature": {}, "creatures": {}}
    for k in _KAYKIT_BUILDINGS:
        p = resolve_cc0_asset("building", k, root=root)
        if p is not None:
            out["buildings"][k] = str(p)
    for k in (*_KAYKIT_NATURE, *_POLYHAVEN_NATURE):
        p = resolve_cc0_asset("nature", k, root=root)
        if p is not None:
            out["nature"][k] = str(p)
    for k in (*_M2M_CREATURES, *_HERO_CREATURES):
        p = resolve_cc0_asset("creature", k, root=root)
        if p is not None:
            out["creatures"][k] = str(p)
    return out
