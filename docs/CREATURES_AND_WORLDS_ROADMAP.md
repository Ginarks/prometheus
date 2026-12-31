# Next-Gen Creatures, Non-Humans & Worlds — Architecture Roadmap

Why our **Human Studio** (`studio_character.py` + `web_studio.py` + `term_studio.py` + `studio_inspect.py`) works so well on local hardware — and how we replicate that exact quality bar for **creatures, architecture, foliage, and playable worlds**:

---

## 1. Core Principle: Parametric Bases + Modular Layers + Live QA

Raw boxes (`creature_gen.py` v1 / `building_gen.py` v1) are fast **blockout proxies** for testing composition, grounding, collision, and cameras. To reach **Human Studio visual quality** on limited local hardware (no giant cloud asset packs):

| Pillar | Human Studio (proven!) | Next-Gen Creature Studio | Next-Gen World Builder |
|---|---|---|---|
| **Base Geometry** | MPFB2 sculpted 53-bone base | **Catmull-Clark metaball / lofted SDF bases** + optional **Hunyuan3D** / CC0 packs (`assets/library/`) | Eroded multi-octave heightmap + **layered architectural kits** (extruded walls, recessed frames, arches, shingle roofs) |
| **Rigging & Anim** | 53-bone LBS + UAL retarget | Shared **archetype armatures** (`quadruped`, `winged`, `biped_monster`, `serpent`) + smooth weight transfer + procedural gait clips | Hinged doors, windmills, fluttering banners, water ripples |
| **Customization** | 26–27 morph sliders + hair/clothes/FX | **Morph sliders**: `bulk`, `snout`, `ears`, `horns`, `wingspan`, `tail_len`, `crest`, `spires` | **Biome DNA**: `erosion`, `water_lvl`, `tree_density`, `village_style`, `time_of_day` |
| **Surface / PBR** | Skin + hair cards + nets/fluids | Procedural **UV-baked fur/scales/stone/moss/chitin** + alpha-cutout wing membranes & fur cards | **Splat-blended PBR** (albedo + roughness + normal) + **L-system branching trees** with alpha leaf cards |
| **Inspection & QA** | `studio_inspect.py` + `character_qa.py` | `creature_inspect` (silhouettes, limb fold check, gait contact sheet) | `world_inspect.py` (`walkmap`, `contours`, `Play Hero`, `Free-Cam`, actor `Δground`) |

---

## 2. Phased Upgrade Plan (Highest Leverage First)

### Phase A — Smooth Sculpted Creature Bases + Real Skinning
- Build `gintools/creature_rig.py` using Blender headless (`--background`) or pure-Python Catmull-Clark lofted tubes:
  1. **Quadruped (`wolf` / `horse` / `panther`):** sculpted ribcage → tapered waist → haunches → hocked legs → neck → tapered snout → ears → tufted tail, **16–20 bone LBS skeleton** + `Idle`, `Walk`, `Run`, `Bite` clips.
  2. **Winged (`dragon` / `griffin` / `eagle`):** articulated 2-segment wings with stretched membrane + folding clip (`Soar`, `Flap`, `Perch`).
  3. **Biped Monster (`golem` / `orc` / `mech`):** beveled stone/metal plates with recessed joints & glowing emissive seams (reusing `DATA_TRANSFER` skinning from our existing rig pipeline!).
- **Hybrid Hunyuan3D / CC0 Path (already in repo!):** feed `Hunyuan3D-2` or CC0 animated animal packs from `assets/library/` through the exact same auto-rigger & `world_inspect` pipeline (`developerz-ai/ts23d` & `infinigen` patterns mined in `data/stones/world_stone/`).

### Phase B — Organic Architecture & Branching Foliage
- **L-System Trees:** curved tapered trunks splitting into 3–5 primary branches topped with layered alpha-cutout leaf cards (replacing cones & icosahedrons) — instant 5× realism jump for almost zero tris!
- **Modular WFC Building Kit:** separate GLB pieces (`wall_plain`, `wall_window`, `wall_door`, `corner_pillar`, `roof_gable`, `stairs`, `fence`, `lantern_post`, `dock`) assembled from simple grammar/WFC rules with real recessed depth, window glow, and wooden trim.
- **Better Lighting & Sky:** horizon gradient sky dome + directional sun shadow approximation + subtle atmospheric distance fog in `gpu_renderer.py` (huge depth boost in `Play Hero` and `Free-Cam`!).

### Phase C — Programmable World API (for Prometheus!)
Expose a tiny deterministic Python SDK (`engine/world_api.py`) so **Prometheus can write short world scripts** and immediately verify them with `world_inspect --mode qa` + `world-view`:
```python
world = WorldBuilder(biome="island", seed=42, size_m=80)
world.add_building("temple", x=0, z=-14, face="spawn")
world.add_building("cottage", x=12, z=6, face="spawn")
world.connect_road("spawn", "temple")
world.spawn_actor("hero", "/tmp/hero.glb", x=0, z=0)
world.spawn_actor("wolf", "/tmp/wolf.glb", x=-1.6, z=0.4)
world.export("/tmp/level1.glb")
```
This gives Prometheus the exact loop he excels at: **Write code → Compile GLB (~150ms) → Inspect QA heatmaps (~90ms) → Fix issues → Let you play inside `~/.gintools/world-view`!**
