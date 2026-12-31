# Native Rust 3D Engine & Studio Sidecar (`prom-3d` + `prom-render`)

Prometheus renders and audits 3D GLB assets natively in Rust on Vulkan (`wgpu 27`), streaming crisp Kitty graphics frames directly inside your terminal with zero Python overhead — while bridging seamlessly into optional Blender / Hunyuan3D / WebGL authoring studios when needed.

---

## 1. Native Rust 3D Capabilities (`prom` CLI + Agent Tools)

### World Terrain & Biome Generation (`prom world`, tool `gen_world`)
- Biomes: `island`, `temperate`, `alpine`, `desert`, `volcanic`, `forest`, `cyber` (`1.0 unit = 1.0 m`, metric `"Terrain"` root + `.world.json` sidecar).
- Includes hydraulic erosion, shoreline foam, plaza pads, and cobble trails.
```bash
prom world --biome island --seed 42 --size 64 --res 96 --out /tmp/island.glb
```

### Multi-Actor Composition & QA (`prom compose`, `prom audit`)
- Grounds one or more rigged/animated `.glb` actors cleanly onto `"Terrain"` with yaw offsets, merging disjoint clips cleanly.
- Audits vertex/joint counts, walkability, pad flatness, and grounding deltas:
```bash
prom compose /tmp/island.glb --actor /tmp/hero.glb@0,0@yaw=0 --out /tmp/scene.glb
prom audit /tmp/scene.glb --json
```

### Headless `wgpu 27` Vulkan Renderer & 8 WGSL Shaders (`prom render`, `prom view`)
All 8 post-process modes are semantically validated with `naga 27`:
`default` · `echo` (depth acoustic sonar) · `wave` (chromatic dispersion) · `cel` (Sobel ink + toon bands) · `pixel` (4×4 Bayer dithering) · `crt` (scanlines + aperture triad) · `noir` (silver-halide vignette) · `cyber` (neon depth glow)

```bash
prom render /tmp/scene.glb --shader cel --out /tmp/check.png
prom view /tmp/scene.glb --shader echo --compact
```
*Inside `prom live`: `/view <path.glb> [shader]` spawns a detached non-blocking `prom view` terminal window (`hyprctl`/kitty/foot/ghostty/alacritty); `/preview <png|glb>` previews inline in Kitty/half-block ANSI; `/see <png|glb>` sends 4-panel Vulkan renders straight to multimodal vision.*

### Terminal Display Protocol Support (`prom-3d::kitty`)
- **Kitty POSIX SHM (`t=s`)**: sub-millisecond local zero-copy RGBA transfer.
- **Double-buffered zlib (`o=z`, `C=1`)**: flicker-free updates via `\x1b[?2026h` synchronized frames.
- **Row-diffed 24-bit ANSI fallback**: works over SSH or any truecolor terminal.

---

## 2. Optional Studio Sidecar (`/3d char`, `/3d studio`, `/3d world-studio`)

For heavy Blender MPFB2 rigging, Hunyuan3D Image-to-GLB generation, or interactive Three.js sculpt/garment editing, `prom` invokes the preserved Studio modules under `~/.gintools/.venv`:

- `/3d char <male|female> | <out.glb>` -> `gintools.studio_character`
- `/3d studio <file.glb>` -> `gintools.web_studio` (WebGL Studio v5)
- `/3d world-studio <file.glb>` -> `gintools.world_studio` (WebGL World Studio)
- `prom-py` (`_prom_rs.so`) accelerates pose/render/link/var operations inside those Python tools with zero GIL overhead.
