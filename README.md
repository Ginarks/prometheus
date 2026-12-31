# Prometheus (`prom`)

**Local-first, zero-GIL Rust coding & creative cockpit** — combining an extendable multi-window streaming agent TUI, orthogonal local/TEE routing (`Dory 2.0` + price-ranked `NanoGPT`), LearnHarness pedagogical Knowledge Graph + FSRS memory, Wayland/Hyprland Computer-Use (`CUA`), zero-knowledge E2EE vault sync, and a native `wgpu 27` Vulkan 3D engine with Kitty SHM rendering.

> [!NOTE]
> **Rust is now the primary Prometheus runtime (`main`).**  
> The earlier Python CLI/agent/REPL implementation (`gin` / `cli.py`) is archived cleanly on the **`legacy-python`** branch (`v101-python-final` tag in `~/.gintools`). Only optional heavy Blender/Hunyuan3D/WebGL authoring sidecars (`/3d char|studio|world-studio`) and `power_tune.sh` remain invoked as isolated leaf subprocesses when used.

---

## Quick Start

### 1. Native Host Install (Linux / macOS)
```bash
./install.sh     # builds release binary, symlinks ~/.local/bin/prom, initializes data dir
prom             # launches dual-pane live TUI (auto-resumes settings & local/TEE route)
```

Manual offline build & test:
```bash
cargo build --offline --release -p prom-cli
cargo test --offline --workspace
```

### 2. Zero-Trust Containerized Run (Docker / Podman)
Run `prom` with no host root/SSH/desktop access using [docker-compose.yml](docker-compose.yml):
```bash
# Workspace-only isolated container
docker compose run --rm prom-safe

# Opt-in AMD ROCm GPU passthrough (/dev/kfd + /dev/dri)
docker compose run --rm prom-rocm
```

### 3. Essential Entrypoints
```bash
prom live --layout wide                  # 3-column Main | Workers | Inspector
prom live --layout quad --resume latest  # 2x2 cockpit + resume last session
prom live --mode offline --lane dory-uncensored
prom live --mode online -p "Audit this crate" --dry-run-cua --no-osd
prom dash                                # Unified Command Center dashboard
prom view /tmp/world.glb --shader echo   # Detached Kitty/ANSI Vulkan 3D viewer
prom serve --lane dory-uncensored --slots 8
prom bench-harness                       # Offline harness & LearnHarness self-bench
```

---

## Workspace Architecture (7 Crates)

| Crate | Responsibility |
|---|---|
| [`prom-core`](crates/prom-core/src/lib.rs) | Orthogonal routing, GGUF parser + LocalMaxxer `--moe-cache-fit`, cross-platform GPU backend detection (`ROCm`/`CUDA`/`Vulkan`/`Metal`/`CPU`), LearnHarness Knowledge Graph + FSRS (`kg.rs`), PageRank repo map + `read_sym`/`refs`, FTS5 `memory.db`/`notes.db`/`inventory.db`, RO `traces.db`, Mullvad/Tor `.onion` guard, `GINVLT01` E2EE vault, `SandboxMode` (`bwrap`/`docker`/`podman`), hooks, `UndoStack`, `conv_vars`, `BackgroundTaskManager` |
| [`prom-agent`](crates/prom-agent/src/lib.rs) | Async SSE agent loop, 25 native tools (incl. 3-tier fuzzy `edit_file`, doom-loop breaker, observation masking, surgical `read_sym`/`refs`), immutable KV-cache `msgs[0]`, dynamic `[MEMORY & STATE]` + failure pattern hints, stdio MCP client (`mcp.rs`), LSP diagnostics (`lsp.rs`), NanoGPT catalog/balance/web/scrape/rerank/image APIs |
| [`prom-cli`](crates/prom-cli/src/main.rs) | `prom` binary: unified `tui_theme.rs` pill UI across `live` (`live_tui.rs`, `live_cmds.rs`, `keybinds.rs`), `dash`, `view`, `vault`, `consolidate`, `power`, `route`, `swarm-plan`, `models`, `remote-models`, `serve`, `cua`, `bench-harness`, `heartbeat-daemon`, `world`, `compose`, `render`, `audit` |
| [`prom-3d`](crates/prom-3d/src/lib.rs) | Binary GLB 2.0 parser/auditor, hydraulic-eroded multi-biome terrain generator, lossless scene composition, `glam` skeletal pose eval, pure-Rust PNG encoder, Kitty SHM (`t=s`) / zlib (`o=z`) / RLE ANSI emitters |
| [`prom-render`](crates/prom-render/src/lib.rs) | Headless `wgpu 27` Vulkan renderer with GPU skeletal skinning & 8 WGSL shaders (`default`, `pixel`, `cel`, `crt`, `wave`, `echo`, `cyber`, `noir`) validated via `naga 27` |
| [`prom-cua`](crates/prom-cua/src/lib.rs) | Wayland/Hyprland (`grim`, `hyprctl`, `ydotool`, `wtype`) + X11 Computer-Use, Set-of-Marks (`A1..D3`) grids, safety gating (`DryRun`/`ReadOnly`/`AllowInput`), `/tmp/prom_osd.json` & desktop toasts |
| [`prom-py`](crates/prom-py/src/lib.rs) | PyO3 ABI3 extension (`_prom_rs.so`) exposing Rust core/3D/render primitives back to optional Studio Python tooling |

---

## Key Capabilities

- **Extendable Multi-Window Cockpit (`prom live`)**: Cycle `split` → `focus` → `wide` (3-pane) → `quad` (2×2) via `Alt+L` / `F8` / `/layout`, swap keyboard focus into the 8-tab Inspector (`Ctrl+W`: `Workers`, `Models`, `Plan`, `Files`, `Macros`, `Sessions`, `CUA`, `Events`), resize dynamically (`Alt+-`/`Alt+=`), toggle bottom strip (`<Space>b`), and trigger Command Palette (`Alt+P` / `Ctrl+G` / `<Space><Space>`) or `/1..4` action chips (`Alt+1..4`).
- **Vim + Emacs Input Parity**: Full cross-line Vim buffer cursor & motions (`h/j/k/l`, `w/W/b/B/e/E/ge`, counts, `f/t/F/T/;`, `%`, operators, `v`/`V` visual yank/`@file#L...`), `:` Ex commands + `/` find with multi-arg `Tab` completion, plus Emacs multiline editing (`Ctrl+R` reverse search, bracketed paste, `Ctrl+Z` undo).
- **Privacy & Hardware Intelligence**: Fail-closed `mullvad` / `tor` (`.onion`) enforcement, automatic non-TEE `$HOME`/key/memory scrubbing, hardware/GGUF auto-sizing (`--n-cpu-moe` & LocalMaxxer `--moe-cache-fit`), and per-turn `/sandbox` isolation across `bwrap`, `docker`, `docker-offline`, `podman`, and `podman-offline`.
- **Cross-Machine Portability**: Resolves `PROM_DATA_DIR` → XDG `$XDG_DATA_HOME/prometheus` → `~/.gintools/data` read-compatibly, detects AMD ROCm / NVIDIA CUDA / Vulkan / Apple Metal / CPU automatically, and probes `llama-server --help` flags safely.

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Crate boundaries, KV-cache & safety invariants, and Python sidecar contract
- [docs/COMMANDS.md](docs/COMMANDS.md) — Complete `/` commands, `:` Ex aliases, Vim/Emacs/Ctrl+W keybinds, and CLI subcommands
- [docs/PRIVACY_AND_SANDBOX.md](docs/PRIVACY_AND_SANDBOX.md) — TEE/Tor/Mullvad privacy, `GINVLT01` E2EE vault, `/sandbox`, Docker & Podman
- [docs/STUDIO_3D.md](docs/STUDIO_3D.md) — `prom-3d` / `prom-render` Vulkan pipeline, 8 WGSL shaders, Kitty viewer & Python Studio sidecar
- [docs/CODEMAP.md](docs/CODEMAP.md) — Auto-generated workspace file/symbol index (`python3 scripts/gen_codemap.py`)
