# prometheus (`gin`) — Archived Legacy Python Edition

> [!IMPORTANT]
> **Superseded by `prometheus-rs` (`prom`) on `main`**  
> The primary Prometheus CLI, multi-window live TUI, agent runtime, CUA, vault, and Vulkan 3D renderer are now native Rust (`prom`, `/home/ginarks/prometheus-rs`).  
> This Python tree is preserved cleanly on the **`legacy-python`** branch (`v101-python-final`). Only the heavy 3D/Blender/WebGL Studio pipelines (`gintools/studio_*`, `gintools/web_*`) and `scripts/power_tune.sh` remain active as optional subprocess sidecars for `prom`.

**A local-first AI coding & creative terminal assistant — 100% offline by default, with opt-in VPN-guarded hybrid/online routing and bounded symbolic memory.**  
Built around `llama.cpp` (`llama-server`), Ollama, or LM Studio on `:8080`, with static KV-cache-friendly prompts, fail-closed remote privacy guards, offline memory consolidation, and inline 2D/3D/voice workflows.

> [!WARNING]
> **Use Responsibly**  
> `prometheus` can execute shell commands, edit files, and browse the web. Keep `--autonomy cautious` around important repositories, or isolate unattended runs with `--worktree` / `--bwrap`. Provided AS-IS under the [MIT License](LICENSE).

---

## Hardware Tiering & Live `:8080` Adoption

`prometheus` (`--setup-models` / `/model setup`) sizes local MoE/dense GGUF defaults to your detected GPU VRAM and system RAM:

| Hardware Tier | Default Recommendation | Context & Flags |
|---|---|---|
| **30–47 GiB RAM** *(or hybrid mid-VRAM)* | `OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF` (`IQ4_XS` / `Q4_K_M`) | `24k–32k ctx` with MoE CPU/GPU offload |
| **>= 48 GiB RAM** *(Flagship 95B-A7B MoE)* | `nokeepai/Mistral-5-Nano-95B-A7B-Unbound-GGUF:MXFP4_MOE` | `-c 32768` (`32k ctx`), `--moe-cache-fit --fit-target 5120 --load-mode none --alias mistral-5-nano` |
| **Live External `:8080`** | Adopted automatically via `/v1/models` & `/props` | Displayed in banner & `gin --doctor`; never killed on `/quit` or tier switch (managed PIDs only) |

---

## Quick Start

Requires **Python 3.11+**.

```bash
# 1-line zero-clone install (Linux / macOS)
curl -fsSL https://raw.githubusercontent.com/Ginarks/prometheus/main/install.sh | bash
```

Or clone and configure `.env` manually:

```bash
git clone https://github.com/Ginarks/prometheus.git && cd prometheus
./scripts/setup.sh          # or on Windows: powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
cp -n .env.example .env     # optional manual customization
```

**Recommended launch & first checks:**

```bash
# Check Python, GPU/VRAM, live :8080 model, Whisper STT, traces.db, and memory.db
gin --doctor

# Start interactive session (or launch with `python cli.py`)
gin

# Zero-LLM 8-track Interactive Dojo ("vimtutor for prometheus" with live drills & skill tree)
gin --tutor                 # or inside REPL: /tutor [1-8|topic|map|drill|next]
```

**Inside the REPL:**
```text
/online offline                     # Verify 100% local mode (default)
/reasoning auto                     # Dynamic thinking gear: low on chat/xs/wrap_up, high on caveman/xl//do
/model scan                         # Discover local GGUFs & link to configured llama-server binary
/help                               # Grouped overview (Plan & Exec, Routing & Gears, Memory & Consolidation, Modes & Media, Session)
/help reasoning                     # Usage, aliases (/think), valid values, examples, and current active value
/help --search cache                # Search all registered commands & descriptions
/do Fix failing @parser.py#L1-L40   # Plan + execute with inline file slice (alias: /go)
/do --for 20m --worktree Add tests  # Worktree-isolated execution + timed polish loop
/consolidate --dry-run              # Preview offline distillation & duplicate memory merges cleanly
```

*(Note on Windows PowerShell: `gin` is a built-in PowerShell alias for `Get-ComputerInfo`; run `prometheus` directly or add `Remove-Item Alias:gin -Force -ErrorAction SilentlyContinue` to `$PROFILE`.)*

---

## Key Features & Everyday Commands

- **Zero-Friction `/do` & `/go` Autonomy:** Both `/do` and `/go` share one unified modifier parser (`--for <dur>`, `--deadline HH:MM`, `--max-cycles N`, `--swarm`, `--waves`, `--race`, `--seq`, `--worktree`) plus inline `@file#L10-L40` snippet expansion and automatic workspace alignment.
  - **Offline (`offline`):** Executes steps locally on Mistral 5 Nano and triggers Best-of-3 worktree/mirror swarm rescue automatically if a step is blocked or fails 3×.
  - **Hybrid / Online (`auto` / `hybrid` / `online`):** Automatically parallelizes disjoint multi-step waves onto cheap remote swarm workers (opt out per run with `--seq` or globally with `/swarm hybrid off`), while keeping the Officer Judge, Planner, and plain steps local (`$0`). Combining `--swarm --for 20m` hands off into the polish loop when time remains.
- **Model Discovery, Linking & Live Visibility (`/model`):** `/model scan` and `/model link` discover local GGUFs across `models/` and `~/.cache/llama.cpp/`, automatically resolving the custom `~/dev/llama.cpp` server binary with MoE offload flags (`--no-mmproj --moe-cache-fit --fit-target 5120 --load-mode none --alias mistral-5-nano`), and display the active configured/live `:8080` model in the banner, header, and dock.
- **Conversation-Scoped Lego-Brick Variables (`/var`, `[tool] var`):** Set reusable per-session bricks like `STYLE="stylized hand-painted fantasy, warm matte albedo"`, `PALETTE=...`, `REF=...`, or `BASE=assets/hero.glb` once and expand `$STYLE`/`${BASE}` across native tools (`/3d`, `/img`, `graft_glb`, `see`, `read`) and shell commands (injected safely via subprocess `env`, with strict denylist blocking `PATH`/`LD_*`/`GIN_*`/`*_KEY`/`*_PROXY`). `$LAST_IMG`, `$LAST_3D`, `$LAST_PREVIEW`, and `$LAST_SNAP` auto-update after asset builds, persist across `/resume`, clear on `/new` and `--incognito`, and inject into turn context without mutating `msgs[0]` (KV-cache safe).
- **Game-Inspired UX — 100%-Coverage Command Palette (`Alt+P` / `Ctrl+G` / `Space Space` / `/k`) & Universal `/1`–`/4` Action Chips:** Press `Alt+P`, `Ctrl+G`, or Vim `Space Space` (or `/k [@category|query]` / `:k`) to fuzzy-search **380+ indexed entries** covering live session items (`$LAST_3D`, `$VAR`s, pins), 126 curated workflows, all 62 commands, 271 subcommands, 41 settings, and all 8 Dojo tracks—filter by domain with `@3d`, `@vision`, `@privacy`, `@settings`, etc. Across all 5 command groups, philosophy-aware contextual `[next] /1..4` chips bind automatically—trigger them via `/1`..`/4`, `Alt+1`..`Alt+4` (Insert), or Vim `<Space>1`..`<Space>4` (all customizable via `/keybind`).
- **Structured Help, Teaching Lens & Context-Aware Tab Completion:** `/help`, `/help <command>` (`/think` -> `/reasoning`), `/help --search <term>`, `/teach [off|brief|deep|status|<file|topic>]` (composable teaching overlay + post-`/do` debrief), `/codemap` (AST module/dependency map in `docs/CODEMAP.md`), plus floating `Tab` completion with inline hints across commands, nested `@` quickfiles (e.g. `@router` -> `@engine/router.py`), virtual `@chat`/`@last`/`@clipboard`, `img:`/`refs:`, and trailing pipe/flag modifiers.
- **Adaptive Online Context & Price-Ranked Catalog (`/online`):** `/online models [lane]` ranks verified NanoGPT models by price with live context limits; `online` mode dynamically expands the session context budget up to a `96k` soft cap (`ONLINE_SOFT_CTX_CAP`), while `hybrid` stays bounded to local `n_ctx` so local steps never overflow.
- **Reasoning Effort Gears (`/reasoning`, `GIN_REASONING_EFFORT`):** `auto` (default), `low`, `high`, `max`, `off` with HTTP 400/422 graceful fallback for endpoints without `reasoning_effort` and server-compatible sampling defaults.
- **Linux Watt Sweet Spot (`/power`, `gin --power`):** `/power status` (alias `/watt`) shows live `amdgpu` PPT cap/watts/temps and Ryzen `amd-pstate-epp` state; `/power eco` (`212W` cap + `POWER_SAVING` + `balance_power`), `/power overnight` (`boost=off`), `/power auto`, and `/power persist` (systemd boot service snippet) streamline local power limits cleanly.
- **Amnesic Incognito Mode (`gin --incognito`, `/incognito [on|off|status]`):** Quick private scratch sessions (`--ephemeral` / `--amnesic`, aliases `/amnesic` / `/private`) with blank context: skips `PROMETHEUS.md`, `AGENTS.md`, `.prometheus/lessons.md`, `memory.db`, `traces.db`, `.cli_history`, `settings.json`, `sessions/`, and vault unlock/seal, isolating temporary plan/events files into an auto-deleted scratch directory.
- **Privacy, Hybrid Swarm & Opt-in Escalation (`/online`, `/swarm`, `gin --setup-online`):**
  - `offline` *(default)* — zero remote calls.
  - `auto` / `hybrid` — local chat & `caveman` edits (`$0`), escalating hard `xl` / `/swarm` tasks over Mullvad/Tor (`require_vpn` fail-closed). Configure swarm workers with `/swarm hybrid [on|off]` and `/swarm model [slug|auto]` (`GIN_HYBRID_SWARM`, `GIN_REMOTE_MODEL_SWARM`).
  - `tee` / `remote` — pins hardware-attested `TEE/*` enclaves or routes all tiers remotely; non-TEE endpoints strip secrets and retrieved memories (`remote_memory=tee`).
- **Telemetry & Preflight (`gin --doctor`, `data/events.jsonl`):** Every LLM call records resolved `backend`, `model`, `tier`, and `reasoning_effort` in `data/events.jsonl`, alongside full worker tracebacks on task errors.
- **Vim Mode, Multiline Paste Dock, `:` Commands, `/` Find & Keybinds:** The bottom prompt expands dynamically (1–6 rows) on multiline paste or `Alt+Enter` / `Shift+Enter`, ignores empty/whitespace clipboard pastes, and reverts a wrong paste in one keystroke with `Ctrl+Z` / `Ctrl+_` (or `Ctrl+U` to clear). In `/vim on`, press `Esc` for Normal (`u` undoes paste, `dd`/`cc` clear the prompt, `:` opens `[CMD]` with `:help`, `:q`, `:set`, `:map`; `/` & `?` open `[FIND]` across color-preserved chat/file scrollback with `n`/`N` navigation; `v`/`V` selects lines into `@chat#L...` or `@file#L...`). Customize any binding across `normal`, `visual`, `insert`, or `leader` persistently via `/keybind set <mode> <key> <action|/cmd>` (or `:nmap` / `:map`).
- **Creative, 3D Multi-ROI + Tube-Graft, Vision & Voice:**
  - `/img` (local `sd-cli`/ComfyUI or online NanoGPT generate, `edit`, `rmbg`, `layerize`).
  - `/3d` (Hunyuan3D-2.1 + headless Blender + MPFB2 `.glb` with 1-word presets and automatic turnaround previews):
    - **`human` preset (Studio Parametric Base + AI Paint):** builds an all-quad, 53-bone rigged MPFB2 human base with perfect 5-finger hands & facial loops (0 GB VRAM, `<1s`; install once with `/3d setup-human`), paints AI PBR textures directly onto MPFB2's anatomical UV map via `hy3dpaint --mesh --keep-uv` (skips the 3.5-min SDF stage), and attaches optional hair/armor onto the skeleton (`hair:<glb>` or auto-isolated online).
    - **`hero` / `hero+hands` presets (Multi-ROI Full-Body & 3D Tube-Graft):** `hero` runs Option A++ (`octree:480`, `faces:70000`, `--face-focus`, `--hand-focus`, ROI UV boost, constant-VRAM stream baking, tiled RealESRGAN); `hero+hands` adds 3D wrist tube-grafting (`engine/mesh_graft.py` / `/3d graft` / `graft_glb`) for 5-finger hands without slicing long hair.
    - **`prop` / `draft` presets & Hard-Surface Sockets (`assemble_glb` / `/3d assemble`):** fast object generation and modular armor/helmet/cape/weapon socket snapping with grounded `+Y` feet and optional `anim:<preset>`.
  - **Studio 3D Pipeline, In-House Engine & WebGL Studio v5 (`docs/STUDIO_3D.md`):**
    - `python3 -m gintools.studio_character --gender <male|female> --out /tmp/hero.glb` — unified 1-command builder (53-bone `game_engine` rig, 26–27 morphs, optional `--image` Hunyuan3D / `--custom-ref`, UAL retarget, `character_qa` sidecar, `--list-assets`).
    - `python3 -m gintools.studio_inspect /tmp/hero.glb --out /tmp/check.jpg --clip walk` — zero-Blender, zero-browser **in-house GPU EGL / CPU 3D engine** 4-view turnaround + animation contact sheet + QA badge (~0.8s GPU, optional `--preset` and `--ansi`).
    - `python3 -m gintools.web_studio /tmp/hero.glb` — interactive WebGL Studio v5 (CC0 Asset Browser w/ PNG thumbnails, Hunyuan3D Image→GLB w/ region weight masking, lossless `Move ↔ 🔒 Lock` skeleton sharing, hair/body/tear/fluid brushes, Preset JSON v2 + named Preset Library w/ 3D thumbnails, live in-house **Engine Check**, and `Export GLB`).
    - `~/.gintools/view /tmp/hero.glb` — in-house terminal 3D viewer (`cli_viewer.py` + `gpu_renderer.py`).
  - `/see` (adaptive vision across `fast`, `auto`, `detailed`, `ocr`, `ui`, `3d`, `diff`, and instant 0-LLM `meta` with blank-canvas detection; direct `.glb/.obj/.stl` inspection with `zoom:face|hands|hand_l|hand_r|feet`, 2D `crop:...`, side-by-side `compare:<other>`, and automatic local Ollama / remote NanoGPT VL fallback), `/preview @path#L10-L40`, `/voice` (`pywhispercpp` / PipeWire), `/vault` (E2EE `scrypt` + `AES-256-GCM` additive sync), `/worktree`, and `/bwrap`.

---

## Memory, Context & KV-Cache Architecture

Prometheus splits memory and learning across three strict, cache-preserving layers without coupling to external PyTorch/GPU training code:

1. **Immutable `msgs[0]` System Prefix, Phase Prompts & KV Cache-Hit Tracking:**  
   `msgs[0]` is composed cleanly from phase-scoped `PromptSegment` blocks (overridable via `.prometheus/prompts/<phase>.md`) plus static repo instructions (`PROMETHEUS.md`, `AGENTS.md`, `.prometheus/instructions.md`, and `.prometheus/lessons.md`). It is never mutated between turns, preserving `llama-server` LCP KV-cache reuse across multi-turn chat and `/do` steps; `/context` reports live KV cache-hit ratios across both `llama-server` and remote OpenAI/Anthropic usage. Live FTS5 recalls go into the current user turn (`msgs[1]` / user message), and `tool_patterns` in `data/memory.db` auto-prunes to a bounded ceiling (`<= 3,000` rows).
2. **Append-Only `/do` State Card (`verified_trajectories` + `memories`):**  
   Step execution in `/do` injects bounded top-k `verified_trajectories` (past fail -> edit -> pass episodes from `GIN_TRACES_DB`) and FTS5 `memories` into the per-step `msgs[1]` state card. `[pattern]` warnings are capped (`<= 240` chars, suppressing stale `edit fails` noise), and retrieved memories are scrubbed before non-TEE remote calls.
3. **Offline Symbolic Consolidation (`/consolidate` / `--consolidate` / opt-in `/quit`):**  
   - Queries **only local `:8080`** (refuses non-local URLs, never falls back to remote/TEE).  
   - Reads `verified_trajectories WHERE verified = 1` strictly read-only (`?mode=ro`) from `traces.db`, tracking watermarks locally in `data/memory.db`'s `consolidation_state` table and recording pass coverage in `data/consolidation_coverage.jsonl`.  
   - Collapses exact duplicates deterministically and flattens transitive merge chains before bounded LLM distillation (`<= 24` candidates, `12,000`-char prompt, `max_tokens=1536`, rules `<= 220` chars, cap `12` in `.prometheus/lessons.md`), committing memory merges transactionally after a hot SQLite backup.  
   - On interactive TTY `/quit` when local `:8080` is up and items are pending, prompts `[y/N]` once (defaulting to **No**).

---

## Modular Wizards & Manual `.env` Overrides

- `gin --setup-models` — benchmark GPU VRAM / RAM and configure optimal local GGUF (`--need coding|uncensored|general`).
- `gin --setup-whisper` — download multilingual Whisper `ggml-base.bin` and wire `pywhispercpp` for `/voice`.
- `gin --setup-online` — configure Mullvad/Tor-guarded NanoGPT routing.
- `gin --setup-vault` — configure passphrase-encrypted E2EE local + remote git vault.
- See [.env.example](.env.example) and [docs/PRIVACY_AND_ONLINE_GUIDE.md](docs/PRIVACY_AND_ONLINE_GUIDE.md) for manual `GIN_LLM_URL`, `GIN_LLM_CMD`, `GIN_MODEL_*`, `GIN_REASONING_EFFORT`, and `GIN_TRACES_DB` configuration.

---

## Troubleshooting & Recovery

- **Check stack & live `:8080` first:** `gin --doctor` shows GPU VRAM, live advertised `:8080` model/context (`mistral-5-nano`, `n_ctx`), `traces.db` pending count, and `memory.db` row counts.
- **Inspect live routing & errors:** `tail -n 20 data/events.jsonl` shows resolved `backend`, `model`, `tier`, `reasoning_effort`, and full worker tracebacks.
- **Restore pre-merge `memory.db` backups:** Every `memories` merge inside `--consolidate` / `/consolidate` creates a hot SQLite backup (`sqlite3.Connection.backup`) under `data/backups/memory.db.bak.<UTC>` before committing. To restore, close `gin` and copy a snapshot back over `data/memory.db`.
- **`traces.db` safety:** `prometheus` reads `traces.db` strictly with `?mode=ro` during consolidation and `/do` recall, never altering `plastic` tables or SQLite pragmas.
- **Slow local consolidation timeouts:** `request_local_consolidation` uses a `180s` read timeout paired with a `3s` `/health` probe, reporting `Local LLM generation timed out` rather than falsely claiming `:8080` is unreachable (try `/consolidate --limit 5` on large backlogs).

---

## Running Tests

```bash
.venv/bin/python -m unittest discover -s tests -p "test_v2_*.py" -v
```
