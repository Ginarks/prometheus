# 3D Studio Pipeline & In-House Engine (`prometheus`)

This guide documents **Prometheus's native 3D character pipeline**, the **in-house GPU EGL / CPU 3D engine**, and **WebGL Studio v5** (`gintools/studio_*.py`, `gintools/cli_viewer.py`, `gintools/gpu_renderer.py`, `gintools/web_studio.py`).

> **Quickest commands (run from `~/.gintools`, or inside Prometheus REPL):**
> - **Inside Prometheus REPL (`Alt+P` / `/k @3d`):**
>   - `/3d char male | /tmp/hero.glb` *(native tool: `[tool] studio_char`)*
>   - `/3d world island | /tmp/world.glb | seed=42,buildings=3,inspect=1` *(native tool: `[tool] gen_world`, eroded terrain + buildings + trails in ~145ms!)*
>   - `/3d world-check /tmp/world.glb | /tmp/world_qa.jpg` *(dedicated **world QA & aerial inspector** — walkability %, water %, pad flatness, clearance, actor grounding)*
>   - `/3d building watchtower | /tmp/tower.glb` *(modular architecture: `cottage|watchtower|temple|outpost`)*
>   - `/3d creature wolf | /tmp/wolf.glb` *(rigged animated creatures: `wolf|flyer|slime|golem`)*
>   - `/3d compose /tmp/world.glb | $LAST_3D@0,0@yaw=0 | /tmp/scene.glb | inspect=1` *(native tool: `[tool] scene_compose`, grounds rigged actors + merges animations!)*
>   - `/3d inspect $LAST_3D | /tmp/check.jpg | clip=walk` *(native tool: `[tool] inspect_3d`, auto-updates `$LAST_PREVIEW`)*
>   - `/3d watch $LAST_3D` *(opens in-place **Kitty Live 3D overlay** / side-pane watcher — ~400 FPS GPU EGL!)*
>   - `/3d edit $LAST_3D` *(full zero-browser **7-tab 640px Terminal 3D Studio** — Body/Face/Look/Layers/Hair/Anim/Presets, `b` Big View, `d` Ghost `A|B`, `x` NPC randomizer!)*
>   - `/3d studio $LAST_3D` *(launches WebGL Studio v5 detached)*
> - **Build a rigged character (CLI):** `python3 -m gintools.studio_character --gender male --out /tmp/hero.glb`
> - **Inspect a character in-house (~0.8s, zero Blender / zero browser):** `python3 -m gintools.studio_inspect /tmp/hero.glb --out /tmp/check.jpg --clip walk`
- **Inspect a world or scene QA sheet (`walkability` + `contours` + `grounding`, ~90ms!):** `python3 -m gintools.world_inspect /tmp/world.glb --mode qa --out /tmp/world_qa.jpg`
- **Interactive terminal World Inspector (zero character sliders!):** `~/.gintools/world-view /tmp/world.glb` *(or `~/.gintools/view`, which auto-routes worlds cleanly)*
> - **Full Terminal 3D Studio (zero browser):** `python3 -m gintools.term_studio /tmp/hero.glb`
> - **Live terminal popup watcher (Kitty in-place / ANSI fallback):** `python3 -m gintools.live_watch /tmp/hero.glb --raw-rgb`
> - **Open terminal 3D viewer:** `~/.gintools/view /tmp/hero.glb`
> - **Open WebGL Studio v5 (live sculpting, outfits, presets, export):** `python3 -m gintools.web_studio /tmp/hero.glb`

---

## 1. Architecture Overview

```mermaid
flowchart LR
  A["studio_character.py<br/>(MPFB2 + optional Hunyuan3D)"] --> B["Rigged 53-Bone GLB<br/>(26–27 Morphs + UAL Clips)"]
  B --> C["character_qa.py<br/>(PASS/WARN/FAIL Audit)"]
  B --> D["studio_inspect.py<br/>(In-House GPU EGL / CPU)"]
  B --> E["cli_viewer.py<br/>(Terminal 3D Viewer)"]
  B --> F["web_studio.py<br/>(WebGL Studio v5)"]
  F --> G["data/studio_presets/<br/>(JSON v2 + 3D Thumbnails)"]
  F --> H["Export GLB<br/>(Game-Ready Binary)"]
  D --> G
```

Every layer is **local-first** and reuses shared modules instead of duplicating logic:

| Module | Role |
|---|---|
| `gintools/studio_female_base.py` / `gintools/studio_male_base.py` | MPFB2 parametric 53-bone `game_engine` bases with 26–27 morphs, morph-synced hair/beards/brows/lashes, rigid eye socket tracking, and built-in wardrobes. |
| `gintools/studio_character.py` | One-command CLI wrapping base build, optional `--image` (Hunyuan3D) / `--custom-ref` morph transfer, UAL animation retarget, `export_mhclo_to_glb`, `fit_and_rig_glb_to_body` (with anatomical `GARMENT_REGION_BONES` masking + Laplacian weight smoothing), and `character_qa`. |
| `gintools/character_qa.py` | Automated glTF/GLB auditor checking mesh count, joint count, morph targets, animation clips, and texture sanity (`PASS` / `WARN` / `FAIL`). |
| `gintools/gpu_renderer.py` | Native **EGL OpenGL 3.3 Core** skinned-mesh renderer (up to 128-bone LBS, 64 TBO morphs, mipmapped textures, PBR roughness/metallic specular, tangentless `dFdx`/`dFdy` normal mapping, `alphaMode: "MASK"`/`BLEND` foliage cutouts, sky dome, world fog & **texture-backed color+depth post-process pass** with `u_inv_vp` / `u_pulse_origin`!). |
| `gintools/shaders.py` | Programmable **GLSL 3.30 Style Shader Manager** (`default`, `pixel`, `cel`, `crt`, `wave` audio/pulse-reactive sonar, **`echo` true 3D depth-buffer echolocation**, `cyber`, `noir`) + `register_shader` / `load_shader_file` / `create_shader_template` / `validate_shader` / `compute_wav_rms`. Hot-swappable live with `[x]` (`world-view`, `[g]` sonar stomp!) or `[k]` (`term_studio`). |
| `gintools/term_links.py` | Clickable **OSC 8 terminal hyperlinks** (`file://...`) wired into `engine/conv_vars.py` (`$LAST_3D`, `$LAST_PREVIEW`, `$LAST_IMG`) and `engine/worker.py` `BackgroundTaskManager` logs (plain-text fallback when piped/dumb). |
| `gintools/cli_viewer.py` | GLB scene loader, animation pose evaluator, vectorized **CPU fallback** renderer, Kitty/half-block terminal emitter, and `~/.gintools/view` interactive viewer. |
| `gintools/studio_inspect.py` | **Character-focused** 4-panel turnaround + animation contact sheets, preset previewing, `--ansi` terminal previews, and 256×256 preset thumbnails (~0.8s GPU EGL). Delegates world/scene GLBs cleanly to `world_inspect.py`. |
| `gintools/world_inspect.py` | **Dedicated World & Composed-Scene Inspector/QA** (`audit_world_glb`, `inspect_world_glb`): walkability %, steep %, water %, spawn pad flatness (`std`), obstacle clearance, per-actor `ground_delta_m`, aerial `WORLD` sheets & 4-panel `COMPOSED` Director's Sheets. |
| `gintools/world_gen.py` | Pure NumPy + Pillow + stdlib procedural terrain/biome/village `.glb` generator (`temperate`, `alpine`, `island`, `desert`, `volcanic`, `forest`, `cyber`) with Sebastian Lague **hydraulic erosion**, shoreline foam, **baked plaza + cobble trails**, flattened building pads, Poisson prop scatter, and `.world.json` sidecar (~145ms, zero Blender). |
| `gintools/building_gen.py` | Pure-Python procedural modular building `.glb` generator (`cottage`, `watchtower`, `temple`, `outpost`) with biome-matched walls/roofs/trim palettes (<15ms, zero Blender). |
| `gintools/creature_gen.py` | Pure-Python smooth organic **rigged & animated** non-human creature `.glb` generator (`wolf`, `flyer`, `slime`, `golem`) with shared Studio FX materials (`natural`, `gel`, `slime`, `chrome`, `holo`, `emissive`, `stone`) and `Walk_Loop` & `Idle_Loop` clips (<5ms, zero Blender). |
| `gintools/creature_rig.py` | Universal **Hunyuan3D / sculpted creature auto-rigger**: takes any static `.glb`/`.obj`, cleans topology (`remove_doubles` + consistent normals), auto-orients head/tail to CC0 Mesh2Motion armatures (`quadruped`/`dragon`/`bird`), binds smooth Bone Heat weights (`ARMATURE_AUTO` + side-safe 4-bone fallback), and attaches real CC0 clips (`Idle_Loop`, `Walk_Loop`, `Run_Loop`, `Howl`, `Fly_Flap`, `Roar`, `Glide`). |
| `gintools/world_packs.py` | Loader for artist-sculpted **CC0 1.0** world & creature `.glb` packs stored under gitignored `assets/library/world_packs/` (**KayKit**, **Mesh2Motion**, **Poly Haven**, **Hunyuan3D `hero_creatures`**) + unified **`REAL_HEIGHT_M`** metric auto-scaler (`1 unit = 1.0 m`, human hero = `1.70 m`). |
| `gintools/web_world_studio.py` | Interactive Three.js **WebGL World Studio** — live 44-asset metric catalog browser, click-to-spawn & ground, Transform Gizmo (`Move/Rot/Scale`), **live GLSL shader switcher (incl. `echo` 3D depth-buffer vibrations!)**, Play Hero (`WASD` + `[G]` echo ping), atmosphere moods, in-house Engine Check modal & `.glb` export. |
| `gintools/polyhaven_catalog.py` | Live zero-key **CC0 1.0** API client for **Poly Haven** & **ambientCG** — searches thousands of photogrammetry PBR textures (`albedo`/`normal`/`rough`) & 3D scanned models, packing `.gltf` → self-contained `.glb` into gitignored `assets/library/world_packs/polyhaven/`. |
| `gintools/world_catalog.py` | Searchable local 3D asset database (`scan` / `search` / `list` -> `catalog.json` + optional GPU EGL thumbnails) tracking license, tris, bounds, `has_textures`, and animation clips across all installed world packs. |
| `scripts/build_cc0_creatures.py` | Headless Blender builder baking natural multi-tone fur/feather coats onto untextured CC0 meshes, binding Mesh2Motion CC0 armatures, and packing real `Idle`/`Walk`/`Run`/`Howl`/`Fly_Flap`/`Roar`/`Glide` clips into self-contained `.glb`s. |
| `engine/world_api.py` | Deterministic `WorldBuilder` Python SDK so Prometheus can script full worlds (terrain, CC0 KayKit buildings with auto-trails/pads, CC0 Mesh2Motion creatures, procedural FX creatures, rigged actors), compile `.glb`, and run `world_inspect --mode qa` in one call. |
| `gintools/scene_compose.py` | Pure-Python glTF 2.0 scene composer grounding one or more rigged/animated character or prop `.glb`s onto a world's `Terrain` mesh (`Actor_<name>` wrappers preserving LBS skinning & morphs, merging same-named clips across casts, writing `.scene.json` sidecar in ~85–125ms). |
| `gintools/web_studio.py` | Interactive Three.js WebGL Studio v5 with live CC0 asset browser (`.thumb` previews), Hunyuan3D Image→GLB, multi-bone & body-surface binding, lossless `Move ↔ 🔒 Lock` skeleton sharing, hair/body/tear/fluid brushes, seamless nets/lace, named Preset Library, live in-house **Engine Check**, and `GLTFExporter` game-ready `.glb` export. |

---

## 2. Core Workflows

### A. Build & Audit a Character (1 Command)
```bash
# List available gender presets, morphs, clips & local CC0 assets
python3 -m gintools.studio_character --list-presets
python3 -m gintools.studio_character --list-assets

# Build an animated male or female studio character (+ .studio.json QA sidecar)
python3 -m gintools.studio_character --gender male --out /tmp/hero.glb
python3 -m gintools.studio_character --gender female --out /tmp/heroine.glb

# Optionally match silhouette from a concept image (Hunyuan3D -> custom_fit morph)
python3 -m gintools.studio_character --gender male --image concept.png --out /tmp/hero.glb
```

### B. Fast In-House 3D Engine Check (Zero Blender, Zero Browser)
```bash
# 4-panel turnaround + Walk mid-stride contact sheet + QA audit badge
python3 -m gintools.studio_inspect /tmp/hero.glb --out /tmp/check.jpg --clip walk

# Preview a saved Studio Preset JSON v2 directly in-engine
python3 -m gintools.studio_inspect /tmp/hero.glb --preset data/studio_presets/hero_tuxedo.json --out /tmp/check.jpg

# Preview inline in the terminal (Kitty graphics or ANSI half-blocks)
python3 -m gintools.studio_inspect /tmp/hero.glb --ansi
```
*Inside WebGL Studio v5, click **`Engine Check`** in the top bar to run this exact check live against the active preset and view the 4-panel sheet + QA summary in-place.*

### C. WebGL Studio v5 (`web_studio.py`)
```bash
python3 -m gintools.web_studio /tmp/hero.glb
# Optional: --no-browser (prints localhost URL only)
```
- **Live Asset Browser:** browses local CC0 `.mhclo` packs (`assets/library/packs/`, gitignored) with real 256×256 `.thumb` previews, auto-rigging & caching into `/tmp/studio_asset_cache/`.
- **Hunyuan3D Image → Live GLB:** runs local `scripts/hunyuan3d_cli.py`, auto-fits to the rig, applies optional **Weight Region** masking (`full|jacket|torso|pants|dress|arms|cape`), and smooths weights to 4 normalized influences per vertex.
- **Wearable Lock & Edit Loop:**
  - Newly attached suits automatically share the body's live 53-bone `THREE.Skeleton` instance (`🔒 <name>`) and receive synced body morphs (`transferBodyMorphs`) + **Visible Layers** + **Surface & FX** registration.
  - Click **`Move`** to temporarily detach onto an upright Gizmo socket (`↗ <name>`), adjust Move/Rotate/Scale, then click **`🔒 Lock`** to reapply the exact offset onto the preserved 53-bone rest geometry with zero weight loss.
  - Click **`🎨`** to edit color, tint, roughness, metalness, thickness (mm), seamless fishnets/lace, tear brush, fluid brush, and water/gel/wet/chrome/holo FX.
- **Preset JSON v2 & Named Library:** **`Export JSON`** / **`Import JSON`** preserve sliders, hair, beard, skin, eyes, hand grips, lighting, backdrop, per-garment `garment_styles`, and live-attached assets (automatically reloading and re-styling them). Named saves persist to gitignored `data/studio_presets/` with real in-house 3D engine thumbnails.
- **Game-Ready Export:** **`Export GLB`** writes the visible dressed character, active hair/beard, locked suits/props, socketed weapons/helmets, and live materials into a single binary `prometheus_character.glb` via `GLTFExporter`.

### D. WebGL Studio v5 Keybinds (`?` for in-app cheatsheet)

| Key | Action |
|---|---|
| `1`–`5` | Tools: Orbit, Hair Sculpt, Body Sculpt, Garment Tear, Fluids |
| `Tab` | Cycle HUD Tabs (`Body → Face → Hair → Sculpt → Layers`) |
| `Space` / `[` `]` | Play/Pause animation · Previous/Next clip |
| `R` / `Shift+1`–`6` | Reset camera to Full Body · Jump to camera view (`Full..Back`) |
| `O` / `H` | Toggle Turntable orbit · Hide/Show HUD panel |
| `G` / `Shift+G` | Gizmo Move · Cycle Move/Rotate/Scale/Off |
| `E` | Run live **In-House 3D Engine Check** |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / Redo sculpt |
| `Ctrl+S` / `Ctrl+E` / `P` | Export JSON preset · Export GLB · PNG snapshot |
| `?` / `Esc` | Open shortcuts cheatsheet · Close modal / return to Orbit |

---

## 3. Keeping Documentation & Code Map in Harmony

After adding or reorganizing modules, regenerate the PageRank symbol/import map so both humans and Prometheus stay aligned:

```bash
python3 -m gintools.mapgen .    # writes docs/CODEMAP.md (also `/codemap --regen` in REPL)
```

Runtime caches and user-local libraries remain gitignored:
- `assets/` — local CC0 packs & downloaded models
- `data/studio_presets/` — saved named Preset JSON v2 files and `.png` thumbnails
- `/tmp/studio_asset_cache/` — on-demand rigged `.glb` cache and engine check sheets

---

### E. Procedural 3D Terrain & Biome Worlds (`world_gen.py`)
```bash
# CLI: generates textured .glb + .world.json sidecar in ~85ms (zero Blender!)
python3 -m gintools.world_gen --biome island --seed 42 --size 64 --res 96 --out /tmp/island.glb

# Aerial 4-panel turnaround + Overview contact sheet via in-house GPU EGL/CPU engine
python3 -m gintools.studio_inspect /tmp/island.glb --out /tmp/island.jpg

# Inside Prometheus REPL (auto-records $LAST_3D and $LAST_PREVIEW!)
/3d world alpine | /tmp/alpine.glb | seed=7,size=64,res=96,inspect=1
```
Supported biomes: `temperate`, `alpine`, `island`, `desert`, `volcanic`, `forest`, `cyber`. Both `gpu_renderer.py` and `cli_viewer.py` automatically frame wide horizontal footprints (`horiz > 1.8 * height`) and scale clip planes dynamically (`znear`/`zfar`) while keeping character framing unchanged.

### F. Live Scene Composition (`scene_compose.py`)
```bash
# Ground 1 or more rigged animated characters on any world GLB + render Director's Sheet
python3 -m gintools.scene_compose /tmp/world.glb \
  --actor /tmp/hero.glb@-0.95,0@yaw=22 \
  --actor /tmp/companion.glb@0.95,-0.25@yaw=-26 \
  --out /tmp/scene.glb --inspect /tmp/scene.jpg

# Inside Prometheus REPL (auto-records $LAST_3D and $LAST_PREVIEW!)
/3d compose /tmp/world.glb | /tmp/hero.glb@0,0@yaw=0 | /tmp/scene.glb | inspect=1
```
Same-named animation clips targeting disjoint skeletons (e.g., `Walk_Loop`, `Idle_Loop`) are merged cleanly so entire casts animate together in sync, and `studio_inspect.py` switches automatically to a 4-panel `COMPOSED` Director's Sheet (`Cast Close`, `Cast Walk_Loop`, `Courtyard`, `World Overview`).

---

## 4. Roadmap Toward Full Game Creation

1. ~~**Tighten Prometheus Loop:**~~ wired `studio_inspect`, `studio_character`, `live_watch`, and `term_studio` into Prometheus's REPL, palette, and tools (`v81`–`v84b`).
2. ~~**Terrain & Map Generation:**~~ built pure-NumPy/Pillow `gintools/world_gen.py` + aerial `studio_inspect` + `/3d world` & `[tool] gen_world` (`v85`).
3. ~~**Live Scene Composition:**~~ built pure-Python `gintools/scene_compose.py` + focus camera + `COMPOSED` Director's Sheet + `/3d compose` & `[tool] scene_compose` (`v86`).
4. ~~**World/Character Separation, Philosopher's Stone & Track #3:**~~ sailed `data/stones/world_stone/` (790 commits across 9 repos), split `gintools/world_inspect.py`, added hydraulic erosion + shoreline foam + trails + Poisson scatter + `gintools/building_gen.py` (`cottage`/`watchtower`/`temple`/`outpost`) + `gintools/creature_gen.py` (`wolf`/`flyer`/`slime`/`golem`) (`v87`).
