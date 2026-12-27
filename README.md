# prometheus (`gin`)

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

# Zero-LLM 6-lesson interactive walkthrough ("vimtutor for prometheus")
gin --tutor                 # or inside REPL: /tutor [1-6|topic]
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
- **Structured Help & Context-Aware Tab Completion:** `/help`, `/help <command>` (`/think` -> `/reasoning`), `/help --search <term>`, plus `Tab` completion with inline hints across `/reasoning`, `/online` (`offline|auto|tee|remote`), `/swarm` (`status|waves|race|hybrid|model`), `/consolidate` (`--dry-run|--repo|--limit`), `/settings <key> <value>`, `/help`, `/tutor`, and `@path`.
- **Reasoning Effort Gears (`/reasoning`, `GIN_REASONING_EFFORT`):** `auto` (default), `low`, `high`, `max`, `off` with HTTP 400/422 graceful fallback for endpoints without `reasoning_effort` and server-compatible sampling defaults.
- **Linux Watt Sweet Spot (`/power`, `gin --power`):** `/power status` (alias `/watt`) shows live `amdgpu` PPT cap/watts/temps and Ryzen `amd-pstate-epp` state; `/power eco` (`212W` cap + `POWER_SAVING` + `balance_power`), `/power overnight` (`boost=off`), `/power auto`, and `/power persist` (systemd boot service snippet) streamline local power limits cleanly.
- **Amnesic Incognito Mode (`gin --incognito`, `/incognito [on|off|status]`):** Quick private scratch sessions (`--ephemeral` / `--amnesic`, aliases `/amnesic` / `/private`) with blank context: skips `PROMETHEUS.md`, `AGENTS.md`, `.prometheus/lessons.md`, `memory.db`, `traces.db`, `.cli_history`, `settings.json`, `sessions/`, and vault unlock/seal, isolating temporary plan/events files into an auto-deleted scratch directory.
- **Privacy, Hybrid Swarm & Opt-in Escalation (`/online`, `/swarm`, `gin --setup-online`):**
  - `offline` *(default)* — zero remote calls.
  - `auto` / `hybrid` — local chat & `caveman` edits (`$0`), escalating hard `xl` / `/swarm` tasks over Mullvad/Tor (`require_vpn` fail-closed). Configure swarm workers with `/swarm hybrid [on|off]` and `/swarm model [slug|auto]` (`GIN_HYBRID_SWARM`, `GIN_REMOTE_MODEL_SWARM`).
  - `tee` / `remote` — pins hardware-attested `TEE/*` enclaves or routes all tiers remotely; non-TEE endpoints strip secrets and retrieved memories (`remote_memory=tee`).
- **Telemetry & Preflight (`gin --doctor`, `data/events.jsonl`):** Every LLM call records resolved `backend`, `model`, `tier`, and `reasoning_effort` in `data/events.jsonl`, alongside full worker tracebacks on task errors.
- **Vim Mode, Multiline Paste Dock, `:` Commands, `/` Find & Keybinds:** The bottom prompt expands dynamically (1–6 rows) on multiline paste or `Alt+Enter` / `Shift+Enter`, ignores empty/whitespace clipboard pastes, and reverts a wrong paste in one keystroke with `Ctrl+Z` / `Ctrl+_` (or `Ctrl+U` to clear). In `/vim on`, press `Esc` for Normal (`u` undoes paste, `dd`/`cc` clear the prompt, `:` opens `[CMD]` with `:help`, `:q`, `:set`, `:map`; `/` & `?` open `[FIND]` across color-preserved chat/file scrollback with `n`/`N` navigation; `v`/`V` selects lines into `@chat#L...` or `@file#L...`). Customize any binding across `normal`, `visual`, `insert`, or `leader` persistently via `/keybind set <mode> <key> <action|/cmd>` (or `:nmap` / `:map`).
- **Creative, Vision & Voice:** `/img`, `/3d` (Hunyuan3D / Blender `.glb`), `/see` (uses local stdlib Ollama HTTP VLM fallback on `GIN_OLLAMA_URL` when `llama-server` runs with `--no-mmproj`, or NanoGPT remote VLM when online), `/preview @path#L10-L40`, `/voice` (`pywhispercpp` / PipeWire), `/vault` (E2EE `scrypt` + `AES-256-GCM` additive sync), `/worktree`, and `/bwrap`.

---

## Memory, Context & KV-Cache Architecture

Prometheus splits memory and learning across three strict, cache-preserving layers without coupling to external PyTorch/GPU training code:

1. **Immutable `msgs[0]` System Prefix (KV-Cache Stability):**  
   `msgs[0]` holds only the static prompt + repo instructions (`PROMETHEUS.md`, `AGENTS.md`, `.prometheus/instructions.md`, and `.prometheus/lessons.md`). It is never mutated between turns, preserving `llama-server` LCP KV-cache reuse across multi-turn chat and `/do` steps. Live FTS5 recalls go into the current user turn (`msgs[1]` / user message), and `tool_patterns` in `data/memory.db` auto-prunes to a bounded ceiling (`<= 3,000` rows).
2. **Append-Only `/do` State Card (`verified_trajectories` + `memories`):**  
   Step execution in `/do` injects bounded top-k `verified_trajectories` (past fail -> fix -> pass episodes from `GIN_TRACES_DB`) and FTS5 `memories` into the per-step `msgs[1]` state card. `[pattern]` warnings are capped (`<= 240` chars, suppressing stale `edit fails` noise), and retrieved memories are scrubbed before non-TEE remote calls.
3. **Offline Symbolic Consolidation (`/consolidate` / `--consolidate` / opt-in `/quit`):**  
   - Queries **only local `:8080`** (refuses non-local URLs, never falls back to remote/TEE).  
   - Reads `verified_trajectories WHERE verified = 1` strictly read-only (`?mode=ro`) from `traces.db`, tracking watermarks locally in `data/memory.db`'s `consolidation_state` table.  
   - Pre-filters duplicate `memories` deterministically in Python (`<= 24` candidates, bounded `12,000`-char prompt, `max_tokens=1536`), distills generalizable rules (`<= 220` chars, cap `12` in `.prometheus/lessons.md`), and merges duplicate memories transactionally.  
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
