# prometheus (`gintools` v5)

A lightweight, **zero-API, privacy-first CLI coding assistant** designed so **small & low-VRAM local models** (`llama.cpp` `llama-server`, Ollama, LM Studio) reliably complete real multi-step software tasks without choking on tight context windows, VRAM limits, or tool-syntax drift.

> [!WARNING]
> **Responsible Use & Agent Governance**
> This runtime gives a local LLM real shell, filesystem, and web capabilities, and works well with unrestricted / abliterated local weights. **You are solely responsible for governing what your agent executes.**
> - Keep `--autonomy cautious` (default) when working in sensitive repositories or unfamiliar tasks, and review every `[run]` confirmation carefully.
> - Use `--worktree` (isolated git branch/worktree) and `--bwrap` (read-only Linux filesystem sandbox) whenever running unattended `/exec loop` jobs.
> - Do **not** use or configure agents built with this software for illegal, harmful, unauthorized, or malicious activity. Provided AS-IS under the [MIT License](LICENSE) with no warranty or liability.

---

## Why `prometheus` Works on Small Local Models

Most CLI coding agents assume 100k–200k frontier cloud APIs and lose track of signatures, invent broken diffs, or loop indefinitely on an 8k–32k local model. `prometheus` is engineered around local-model constraints:

- **Stateless-per-Step Execution + Shared `CONTRACT:`** — Breaks goals into atomic steps ([engine/plan_ops.py](engine/plan_ops.py)), locking shared module signatures upfront so downstream tests always match earlier modules.
- **Git-Aware Multi-Language Repo & Import-Graph Map + `[tool] read_sym` / `[tool] refs`** — Extracts AST/regex symbol maps with `@L` line spans and import-graph ranking across Python, JS/TS, Rust, Go, and Shell ([engine/context.py](engine/context.py)), plus surgical `[tool] read_sym` and AST `[tool] refs` caller lookup.
- **Dual Native `tool_calls` + Syntax Rescue** — Streams OpenAI `tools`/`delta.tool_calls` (`--jinja`) with automatic HTTP 400 fallback ([engine/chat_client.py](engine/chat_client.py)), plus XML/bracket normalization ([engine/tool_norm.py](engine/tool_norm.py)).
- **Surgical Multi-Hunk `[edit]` + Targeted Verification (`--auto-test`, Compiler/Traceback Auto-Context)** — Whitespace/indentation normalized atomic multi-hunk `[edit]` (`[find]/[replace]` pairs) with instant `.py`/`.json` syntax + duplicate-definition checks ([engine/fs_ops.py](engine/fs_ops.py)), post-edit hints and `--auto-test` execution across `unittest`/`pytest`, `go test`, `cargo test`, and `node --test`/`vitest`/`jest` (`discover_related_tests`), and automatic source-line snippets around Python, TS/JS, Rust, and Go errors ([engine/step_diag.py](engine/step_diag.py)).
- **Dynamic VRAM & GGUF `--n-cpu-moe` Auto-Sizing (`--prefer`)** — Reads live dedicated VRAM, GGUF tensor offsets (`_inspect_gguf_tensor_bytes`, excluding CPU-resident PLE embeddings), and KV cache estimates ([engine/hardware.py](engine/hardware.py)) to auto-tune `llama-server` without OOMs, or run pure `cpu-only` (`-dev none -ngl 0`).
- **Lossless Prompt-Lookup Speculation (`--spec`)** — Accelerates repeated code/edit generation via `llama.cpp` `ngram-mod` (`--spec-type ngram-mod`) with zero extra VRAM/RAM and cleans up orphaned `llama-server` listeners on port conflicts ([engine/server.py](engine/server.py)).
- **Brownfield Safety (`--worktree`, `--bwrap` + `/undo`)** — Run unattended tasks inside a detached `git worktree` ([engine/worktree.py](engine/worktree.py)), sandbox shell commands with bubblewrap `--bwrap` ([engine/sandbox.py](engine/sandbox.py)), or revert the last step/turn with `/undo` ([engine/snapshots.py](engine/snapshots.py)).
- **Zero-API Tools, Tor Privacy & Yazi-Style Inline Visuals** — Keyless web research routed over Tor (`socks5h`), SQLite FTS5 notes/memory/inventory, media/PDF/EPUB reading, multimodal `[tool] see`, `[tool] gen_img` / `[tool] gen_3d` (with built-in headless Blender `.glb`/`.stl`/`.obj` export + preview render and `GIN_IMG_CMD` / `GIN_COMFY_URL` / `GIN_3D_CMD` adapters that yield LLM VRAM cleanly), **Yazi-style inline terminal image previews** (`/preview` via Kitty Graphics, iTerm2 OSC 1337, Sixel, `chafa`, or 24-bit half-block ANSI), and **auto-persisted `/settings`**.

---

## 30-Second Quickstart (Zero-Config Auto-Setup)

Requires **Python 3.11+**. Run one command—it builds `.venv`, installs global `gin` and `prometheus` commands, auto-detects any local LLM server (`llama-server`, Ollama `:11434`, LM Studio `:1234`), GGUF models, `mmproj`, `sd-cli` / ComfyUI, `Hunyuan3D-2.1`, Blender, and Piper voices into `.env`, and prints a preflight check:

**Linux / macOS:**
```bash
git clone https://github.com/Ginarks/prometheus.git && cd prometheus
./scripts/setup.sh
gin                  # or: prometheus
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/Ginarks/prometheus.git; cd prometheus
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
gin                  # or: prometheus
```

Customize interactively anytime (`./scripts/setup.sh --configure`), re-scan new models (`gin --setup`), or inspect health (`gin --doctor`). Legacy `GIN_LLAMA_*`, `GINTOOLS_*`, `GIN_PREFER_DEVICE`, and `GIN_HUNYUAN3D_DIR` env vars remain supported alongside the unified `GIN_LLM_*` / `GIN_COMPUTE_MODE` / `GIN_WEB_PROXY` / `GIN_3D_REPO_DIR` names in [.env.example](.env.example).

### Connect a Local Model (Manual Override)
1. **External server (Ollama, LM Studio, or pre-started `llama-server`):**
   Point `GIN_LLM_URL` in `.env` (e.g. `http://127.0.0.1:11434` for Ollama) and leave `GIN_LLM_CMD` unset — `prometheus` auto-adopts the running model via `/v1/models`.
2. **Managed `llama-server` (`xs` / `caveman` / `xl` tiers):**
   Set `GIN_LLM_CMD` (with `--jinja` for native `tool_calls`) in `.env`. If you start `gin` without `.env`, it offers a 1-keypress auto-detect on launch.

---

## Key Commands & Flags

Inside `gin>`:

| Command | Action |
|---|---|
| `/img <prompt> [\| out.png]` | Generate 2D image via `sd-cli` / ComfyUI & preview inline |
| `/3d <prompt> [\| out.glb]` | Text/Image → textured `.glb` + 2×2 studio turnaround `.preview.png` |
| `/see <img_path> [\| question]` | Preview inline & inspect image via local vision |
| `/preview [path\|auto\|kitty\|iterm2\|sixel\|blocks\|off]` | Yazi-style inline terminal preview or set preview protocol |
| `/open [path]` | Open latest generated preview/image (or specified file) in desktop viewer |
| `/voice [max_seconds]` | Record speech with auto-silence stop & transcribe via `whisper.cpp` |
| `/settings [group\|key val]` | View/set all 24 granular knobs (`ui\|model\|exec\|voice`), `save`, `reset` |
| `/vim [on\|off] \| /keymap` | Enable modal Vim editing + `,s` `,d` `,p` `,o` `,v` `,u` `,c` `,m` shortcuts |
| `/s /d /p /o /v /c /m /e /r` | Lazy 1-letter aliases (`status/diff/preview/open/voice/commit/model/exec/resume`) |
| `/history \| /resume [id] \| /compact` | List/resume saved conversations or compact older context |
| `/mcp [status\|tools\|reload]` | Manage stdlib stdio MCP plugin servers from `config.toml` |
| `/diff [path] \| /commit [msg]` | Colored git diff viewer & draft/commit changes safely |
| `/plan <goal>` | Generate a `CONTRACT:` + atomic step checklist |
| `/exec [loop] [N]` | Execute next step (or loop until done, max `N` cycles) |
| `/worktree [start\|diff\|apply\|drop]` | Run safely in an isolated detached git worktree |
| `/sandbox [bwrap\|off\|status]` | Sandbox shell commands with bubblewrap (Linux) |
| `/undo [list\|N]` | Revert files modified/created in the last step/turn |
| `/autonomy <cautious\|autonomous\|unleashed>` | Set shell approval gate strictness |
| `/prefer [default\|gpu\|balanced\|cpu\|cpu-only]` | Auto-size `--n-cpu-moe` from live VRAM or force 100% CPU |
| `/spec [default\|ngram\|ngram-strict\|ngram-cache\|off]` | Toggle lossless prompt-lookup speculative decoding |
| `/auto-test [on\|off\|status]` | Toggle automatic targeted test runs after Python edits |
| `/model \| /fast \| /caveman \| /best \| /auto` | Switch or lock model tier (`fast`=`xs`, `caveman`, `best`=`xl`, or `auto`) |
| `/status` / `/health` / `/doctor` / `/setup` | Dashboard / server health / preflight report / auto-detect stack |
| `/bg start\|stop\|attach` | Launch or attach to the detached headless heartbeat daemon |

CLI flags: `--cwd <dir>`, `--resume [id]`, `--worktree`, `--bwrap`, `--autonomy <mode>`, `--prefer <mode>`, `--spec <mode>`, `--auto-test`, `--setup`, `--doctor`, `--headless`, `--attach`, `--status`.

*(Tip: mention `@path/to/file.py` or `@screenshot.png` in any chat prompt to attach code lines or preview & inspect visuals inline automatically.)*

---

## Hardware & Wattage Benchmarking

Measure real prefill/decode `t/s`, VRAM, GPU board Watts (`hwmon` / `nvidia-smi`), and CPU package RAPL Watts across `/prefer` modes using [scripts/bench_power.py](scripts/bench_power.py):

```bash
sudo python3 scripts/bench_power.py --modes cpu-only,cpu,balanced,gpu --json-out /tmp/bench.json
```
*(Run without `sudo` to sample GPU Watts + `t/s` without RAPL CPU Watts, or pass `--dry-run` for offline checks.)*

---

## Verified Local Benchmarks & Tests

- **Deterministic Unit & Eval Suite:** `python3 -m unittest discover -s tests -p "test_v2_*.py" -v` (**125/125** tests passing, full Linux & Windows CI green).
- **Live Coding Stress Benchmarks (`Qwen4-35B-A3B` local `llama-server`):**
  - **Greenfield (3/3 packages):** `kvhttp` (`29` tests), `dagrun` (`30` tests), `taskflow` (`64` tests) — all completed `12/12` steps unattended (`123/123` passing tests).
  - **Brownfield inside `--worktree` (3/3 repos with injected bugs + new features):** `kvhttp-bf` (`39` tests), `dagrun-bf` (`36` tests), `taskflow-bf` (`72` tests) — patches applied cleanly back to origin repos (`147/147` passing tests).
- **Hardware Power & Speed Profile (`Swift-Qwen4-35B-A3B-UD-IQ4_XS` + `ngram`, 16 GiB AMD GPU + Ryzen 7 9700X, 8,090–8,430 token cold prompts):**
  - **`gpu` (`--n-cpu-moe 14`, `14.35 GiB` VRAM):** `1,583–1,716 t/s` prefill, **`44.2 t/s`** prose / **`79.0 t/s`** repeat (`5.9 J/tok` compute energy — best overall speed & electricity cost per task).
  - **`balanced` (`--n-cpu-moe 17`, `13.14 GiB` VRAM):** `1,448–1,579 t/s` prefill, `41.3` / `75.8 t/s` (`7.1 J/tok`).
  - **`cpu` (`--n-cpu-moe 34`, `6.68 GiB` VRAM):** `1,015–1,074 t/s` prefill, `35.7` / `46.0 t/s` (`9.0 J/tok`, `9+ GiB` VRAM left free).
  - **`cpu-only` (`-dev none -ngl 0 -t 8`, `1.05 GiB` VRAM):** `124 t/s` prefill, `18.1` / `22.0 t/s` (`19.6 J/tok`, GPU at `~31–34 W` idle).

---

## Creative Asset Pipeline (`[tool] gen_img`, `[tool] gen_3d`)

- **AI Text/Image → Textured 3D (`Hunyuan3D-2.1` + `sd-cli`):** When `GIN_3D_CMD` points to [scripts/hunyuan3d_cli.py](scripts/hunyuan3d_cli.py), `[tool] gen_3d "<prompt>" | out.glb` automatically synthesizes an isolated studio concept PNG (using `GIN_IMG_CMD` / `GIN_COMFY_URL`) if no `| img:ref.png` is supplied, runs sequential shape diffusion + multiview PBR painting (`Hunyuan3D-2.1`), converts to textured `.glb`, and renders `out.preview.png` via Blender—all inside a single `yield_server_vram` pause/reload cycle.
- **Headless CAD / Procedural Blender (`script:` / `blender:`):** Prefix with `script:custom.py`, `blender:<prompt>`, pass a `.py` path, or omit `GIN_3D_CMD` to route directly to headless `blender` for exact procedural/parametric `.glb`/`.stl`/`.obj` geometry and `512×512` studio preview rendering for `[tool] see`.
- **Yazi-Style Inline Terminal Previews & Permanent `/settings`:** `/img`, `/3d`, `/see`, and `/preview` automatically render previews right inside the terminal (auto-detecting Kitty Graphics, iTerm2 OSC 1337, Sixel via `chafa`, or crisp pure-Python 24-bit half-block `▀` ANSI art), while `/prefer`, `/autonomy`, `/spec`, `/auto-test`, `/preview`, `/cwd`, `/thoughts`, `/verbose`, and routing mode auto-save across restarts in `data/settings.json`.
