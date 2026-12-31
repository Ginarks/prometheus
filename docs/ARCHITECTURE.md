# `prometheus-rs` — Cohesive Rust Core & 3D Engine Revamp

Replacing ~97k LOC of organic Python sprawl with a **2-layer cohesive architecture**:
1. **Native Rust Workspace (`prom-core`, `prom-3d`, `prom-cli`)**:
   - Sub-15 ms cold start, zero GIL, `tokio` async background jobs + VRAM semaphore lock
   - SIMD (`glam`) + multi-core (`rayon`) GLB 2.0 parsing, auditing, scene composition, hydraulic erosion & pose evaluation
   - Direct Vulkan (`wgpu 27`) rendering + compute shader pipeline (Phase 2)
   - `ratatui` / Kitty / OSC 8 TUI agent CLI + SQLite/tantivy memory & `tree-sitter` repo-mapping (Phase 3)
2. **Thin Isolated Python/Blender ML Bridge**:
   - Invoked strictly as leaf subprocesses for PyTorch/ROCm (`hunyuan3d_cli.py`) and Blender `bpy` (`studio_character.py`, `creature_rig.py`).

## Compatibility Contracts Preserved 100%
- **Binary GLB 2.0** + `Terrain` grid bilinear height sampling + `Actor_<name>` wrapper nodes
- **`.world.json` & `.scene.json` sidecar schemas** (exact keys, units: `1.0 unit = 1.0 meter`, human hero `1.70 m`)
- **All 7 `BiomeSpec` presets** (`temperate`, `alpine`, `island`, `desert`, `volcanic`, `forest`, `cyber`)
- **Conversation Lego Bricks (`conv_vars`)**: exact security denylist, `$VAR` expansion, `LAST_IMG`/`LAST_3D`/`LAST_PREVIEW`
- **Background Tasks**: `/tmp/gin_tasks/task-N.log`, GPU lock serialization, OSC 8 `file://` hyperlinks

## Phases
- **Phase 0**: Clean Cargo workspace + frozen contracts (**done**)
- **Phase 1**: `prom-core` (`conv_vars`, `links`, async `BackgroundTaskManager`) + `prom-3d` (GLB parse/audit/compose, hydraulic-eroded worlds, `glam` skeletal pose eval, Kitty emitter) + `prom` benchmark CLI (**building now!**)
- **Phase 2**: Native `wgpu 27` Vulkan 3D Renderer + 8 programmable WGSL/GLSL shaders (`default`, `pixel`, `cel`, `crt`, `wave`, `echo` depth-buffer vibrations, `cyber`, `noir`)
- **Phase 3**: Native `prom` agent REPL (`tokio` SSE streaming, MCP bridge, `tree-sitter` codemap, Argon2/AES-GCM vault)
