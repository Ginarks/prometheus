# prometheus (`gin`)

**A local-first AI coding & creative assistant in your terminal — 100% offline by default, with opt-in VPN-guarded hybrid/online mode.**  
Works with **Ollama**, **LM Studio**, or **`llama.cpp`** — engineered so small local models (even on limited VRAM or CPU-only) finish real coding tasks, generate images & 3D models, and show previews right inside your terminal without cloud APIs, while letting you opt into Mullvad/Tor-guarded remote escalation whenever you choose.

> [!WARNING]
> **Use Responsibly**
> `prometheus` can run shell commands, edit files, and browse the web using local (including unrestricted) models. You are responsible for what your agent executes. Keep default `--autonomy cautious` around important repos, or use `--worktree` / `--bwrap` for unattended runs. Provided AS-IS under the [MIT License](LICENSE).

---

## Get Started in 30 Seconds

Requires **Python 3.11+**. The installer sets up a virtual environment, auto-detects any local AI server, models, or creative tools on your machine, and gives you the global `gin` (or `prometheus`) command.

**1-line zero-clone install (Linux / macOS):**
```bash
curl -fsSL https://raw.githubusercontent.com/Ginarks/prometheus/main/install.sh | bash
```
*(Add `-s -- --models` to auto-download the best GGUF for your GPU/RAM, `-s -- --whisper` for voice STT, `-s -- --vault` for E2EE memory sync, or `-s -- --all` for everything including VPN/remote setup.)*

**Replicate the full stack on any machine (modular 1-command wizards):**
```bash
gin --setup-models   # Pick & download best local GGUF for your GPU/RAM (supports 30B-A3B MoE on 64GB CPUs)
gin --setup-whisper  # Download Whisper model + auto-install pywhispercpp for offline /voice
gin --setup-online   # Optional VPN-guarded (Mullvad/Tor) remote/hybrid API wizard
gin --setup-vault    # Optional E2EE passphrase vault + private Git sync (via `gh` or SSH deploy key)
```

**Or via `uv` / `pipx`:**
```bash
uv tool install git+https://github.com/Ginarks/prometheus.git   # or: pipx install git+https://github.com/Ginarks/prometheus.git
gin --setup && gin
```
*(No local model yet? Run `gin --setup-models` — it measures your GPU/RAM, picks the optimal model, downloads it, and writes `.env` automatically — or run `gin --setup-online` for remote API mode.)*

**Or clone & auto-configure manually (Linux / macOS):**
```bash
git clone https://github.com/Ginarks/prometheus.git && cd prometheus
./scripts/setup.sh
gin
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/Ginarks/prometheus.git; cd prometheus
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
prometheus   # (or `gin`; in PowerShell `gin` is a built-in alias for Get-ComputerInfo unless removed in $PROFILE)
```
*(Add `-Models`, `-Whisper`, `-Online`, or `-Vault` to `setup.ps1` for optional auto-downloads/wizards. Set `Remove-Item Alias:gin -Force -ErrorAction SilentlyContinue` in `$PROFILE` if you want bare `gin` in PowerShell.)*

**Android (Termux):**
```bash
pkg install -y python git openssl-tool termux-api
curl -fsSL https://raw.githubusercontent.com/Ginarks/prometheus/main/install.sh | bash -s -- --online --vault
```
*(Detects active Mullvad/Android `tun0`/`wg0` VPN interfaces + `termux-api` voice, TTS, clipboard & file open automatically.)*

Need to re-scan newly downloaded models later? Run `gin --setup`, check health with `gin --doctor`, or follow the full privacy & cloud/sync walkthrough in [docs/PRIVACY_AND_ONLINE_GUIDE.md](docs/PRIVACY_AND_ONLINE_GUIDE.md).

---

## What Makes It Different

- **Built for small local models:** Automatically maps your codebase, breaks big requests into small steps, edits files safely, and verifies changes with your project's tests.
- **Zero-headache hardware tuning & auto-setup:** Measures your GPU VRAM, RAM, and CPU cores to pick, download, and configure the best local GGUF (`gin --setup-models` or `/model setup`), uses fast 3B-active MoE models on 32–64GB CPU-only laptops, splits MoE layers cleanly (`--prefer gpu|balanced|cpu|cpu-only`), and auto-detects Ollama/LM Studio/`llama.cpp`.
- **Safe by default:** Asks before running risky commands, isolates big tasks on separate git branches (`--worktree`), and lets you roll back any turn with `/undo`.
- **Shows images & chunks right in the terminal:** Generate 2D images (`/img`) or 3D models (`/3d` via Hunyuan3D / Blender) and view them inline (`/preview @img.png`), or inspect specific file chunks (`/preview @file.py#L10-L40`, `/view @file.py#L10-L40`).
- **Talk to it hands-free:** Speak commands with `/voice` — auto-installs prebuilt `pywhispercpp` when needed (`gin --setup-whisper`), switches mics with `/voice mic`, and streams speech live into the editable prompt bar (`-l auto`).
- **Opt-in VPN-guarded hybrid / online mode:** Keep everything 100% local (`offline`, default) or run `gin --setup-online` (`/online hybrid` / `/online online`) to route `xl` / Swarm / `/see` / `/img` through NanoGPT only when Mullvad VPN or Tor is verified active — see [docs/PRIVACY_AND_ONLINE_GUIDE.md](docs/PRIVACY_AND_ONLINE_GUIDE.md).
- **Remembers your setup:** All settings (`/settings`) and past conversations (`/resume`) save automatically across restarts.
- **Opt-in verified episodic logging:** Enable `GIN_TRACES=1` (and optional `GIN_TRACES_DB=/path/to/traces.db`) to record secret-scrubbed failure → fix → pass trajectories into a dedicated `verified_trajectories` SQLite table.

---

## Everyday Commands

Run `gin`, then type naturally — or use quick slash commands (press `Tab` to autocomplete, or run `/help` anytime):

| Task | Command |
|---|---|
| **Code & plan** | `/do <goal>` *(plan+finish)* · `/swarm` · `/plan` · `/exec` · `/diff` · `/undo` |
| **Attach & inspect** | `@path/to/file.py`, `@image.png`, `/view @file#L10-L40`, `/preview @file#L10-L40` |
| **Images & 3D** | `/img <prompt>` · `/3d <prompt>` · `/see <image>` · `/preview` · `/open` |
| **Voice dictation** | `/voice` *(`/voice mic` picks input mic; streams live; `Alt+V`)* |
| **Sessions & Context** | `/history` · `/resume` · `/compact` · `/context` (`/cost`) · `/pin` (`/add`/`/drop`) · `/new` |
| **Models & hardware** | `/model` (`setup`, `suggest`, `/fast`, `/best`, `/auto`) · `/online` · `/prefer` · `/doctor` |
| **E2EE Memory Vault** | `/vault` (`setup`, `init`, `sync`, `lock`, `unlock`) — encrypted cross-device memory & notes |
| **Settings & Vim mode** | `/settings` *(or `/settings <key> <val>`)* · `/vim on` *(`v`/`y` or `yy` copies to clipboard)* |
| **Project rules & plugins** | Drop `PROMETHEUS.md` / `AGENTS.md` or `.prometheus/hooks.json` · `/mcp` · `/bg` |

**Ultra-lazy 1-letter shortcuts:** `/s` status · `/d` diff · `/p` preview · `/o` open · `/v` voice · `/c` commit · `/m` model · `/e` exec · `/w` swarm · `/r` resume · `/h` help · `/q` quit.

*(Want to do something in one command? Type `/do <goal>` or `/w <goal>`.)* *(With `/vim on`, press `Esc` for Vim motions or `Space` leader shortcuts.)*

---

## Customizing & Manually Changing Models

Prometheus picks and configures optimal models automatically (`gin --setup-models` or `/model setup [coding|uncensored|general]`, or `/model suggest` to preview recommendations without downloading), **and every layer can be overridden manually** at any time:

### 1. Switch Local Tiers or Endpoints in Chat (Runtime)
- `/model` — inspect active route, backend (`managed` vs external URL), and local tier paths (`xs` / `caveman` / `xl`).
- `/fast` (`/xs`), `/caveman`, `/best` (`/xl`), or `/auto` — lock a tier manually or return to automatic difficulty routing.
- `/prefer gpu|balanced|cpu|cpu-only` — change GPU/CPU offload balance on the fly (saved via `/settings`).
- `/settings model` — view persistent model defaults (`route_mode`, `prefer_device`, `spec_mode`, `chat_timeout`, `ctx_compact_pct`, `extra_tools`).

### 2. Manually Point `.env` to Your Own GGUF or Server
Edit `.env` directly (`./.env` in a cloned repo — run `gin --doctor` to see the active config path if installed globally; or `cp .env.example .env`) and restart `gin` (or run `/setup` inside chat to reload `.env`):
- **Use Ollama or LM Studio (external server):**
  ```env
  GIN_LLM_URL=http://127.0.0.1:11434   # Ollama (:11434) or LM Studio (:1234)
  ```
- **Use a specific local `.gguf` with `llama-server`:**
  ```env
  GIN_LLM_CMD=llama-server --jinja -m /path/to/your-model.gguf --port 8080 -c 32768 -ngl 99
  # Optional GPU/CPU offload override (default | gpu | balanced | cpu | cpu-only):
  GIN_COMPUTE_MODE=balanced
  GIN_LLM_CTX=32768
  ```
- **Assign different GGUFs per complexity tier (optional):**
  ```env
  GIN_MODEL_FAST=/path/to/small-fast.gguf
  GIN_MODEL_BALANCED=/path/to/medium-coder.gguf
  GIN_MODEL_BEST=/path/to/large-reasoning.gguf
  GIN_VISION_PROJECTOR=/path/to/mmproj-BF16.gguf   # needed for /see
  ```
  *(Re-run `gin --setup --refresh` anytime you add or move `.gguf` files to re-scan automatically.)*

### 3. Manually Override Remote / Hybrid Models
- Inside chat: run `/online models [coding|uncensored|tee]` to list live slugs, then `/online model <exact-slug>` (or `Tab` autocomplete after `/online model `), `/settings remote_model <exact-slug>`, or `/online model default` to return to the lane default.
- In `.env`: set `GIN_REMOTE_MODEL_XL=...`, `GIN_REMOTE_MODEL_CAVEMAN=...`, or point `GIN_REMOTE_URL` to any OpenAI-compatible remote `/v1` endpoint.

For hardware wattage/speed benchmarking, see [scripts/bench_power.py](scripts/bench_power.py).

---

## Tests & Stability

- **Automated Test Suite:** `python3 -m unittest discover -s tests -p "test_v2_*.py" -v` (**258/258** tests passing).
- **Verified Features:** Hardware-matched auto GGUF setup (`--setup-models`, including 30B-A3B MoE on 32–64GB CPU laptops), multi-step autonomous plans & parallel worktree swarm waves/racing with live per-agent `t/s` telemetry, VPN-guarded `hybrid`/`online` routing (LLM, `/see`, `/img`) + secret/memory scrubbing, zero-knowledge E2EE local + remote memory vault (`/vault init|sync|lock` with additive union merge & `keyctl` per-boot caching), PipeWire + `pywhispercpp` Whisper streaming STT, HTML/JS DOM + ES export semantic diagnostics, local `PROMETHEUS.md` + hooks, Text/Image-to-3D `.glb` generation, and interactive terminal previews/Vim clipboard yank.
