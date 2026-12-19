# prometheus (`gin`)

**A fast, 100% local AI coding & creative assistant in your terminal.**  
Works with **Ollama**, **LM Studio**, or **`llama.cpp`** — engineered so small local models (even on limited VRAM or CPU-only) finish real coding tasks, generate images & 3D models, and show previews right inside your terminal without cloud APIs.

> [!WARNING]
> **Use Responsibly**
> `prometheus` can run shell commands, edit files, and browse the web using local (including unrestricted) models. You are responsible for what your agent executes. Keep default `--autonomy cautious` around important repos, or use `--worktree` / `--bwrap` for unattended runs. Provided AS-IS under the [MIT License](LICENSE).

---

## Get Started in 30 Seconds

Requires **Python 3.11+**. The installer sets up a virtual environment, auto-detects any local AI server, models, or creative tools on your machine, and gives you the global `gin` (or `prometheus`) command.

**1-line global install (`uv` or `pipx`):**
```bash
uv tool install git+https://github.com/Ginarks/prometheus.git   # or: pipx install git+https://github.com/Ginarks/prometheus.git
gin --setup && gin
```

**Or clone & auto-configure (Linux / macOS):**
```bash
git clone https://github.com/Ginarks/prometheus.git && cd prometheus
./scripts/setup.sh
gin
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/Ginarks/prometheus.git; cd prometheus
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
gin
```

Need to re-scan newly downloaded models later? Run `gin --setup` or check system health with `gin --doctor`.

---

## What Makes It Different

- **Built for small local models:** Automatically maps your codebase, breaks big requests into small steps, edits files safely, and verifies changes with your project's tests.
- **Zero-headache hardware tuning:** Measures your free VRAM to split heavy models cleanly across GPU and CPU (`--prefer gpu|balanced|cpu|cpu-only`), or runs CPU-only.
- **Safe by default:** Asks before running risky commands, isolates big tasks on separate git branches (`--worktree`), and lets you roll back any turn with `/undo`.
- **Shows images right in the terminal:** Generate 2D images (`/img`) or 3D models (`/3d` via Hunyuan3D / Blender) and view them inline (`/preview`), or mention `@file.py` / `@screenshot.png` directly in chat.
- **Talk to it hands-free:** Speak commands with `/voice` — it detects silence and submits automatically when you stop talking (powered locally by `whisper.cpp`).
- **Remembers your setup:** All settings (`/settings`) and past conversations (`/resume`) save automatically across restarts.

---

## Everyday Commands

Run `gin`, then type naturally — or use quick slash commands (press `Tab` to autocomplete, or run `/help` anytime):

| Task | Command |
|---|---|
| **Code & plan** | `/do <goal>` *(plan+finish)* · `/swarm` · `/plan` · `/exec` · `/diff` · `/undo` |
| **Attach files/images** | Mention `@path/to/file.py` or `@image.png` anywhere in chat |
| **Images & 3D** | `/img <prompt>` · `/3d <prompt>` · `/see <image>` · `/preview` · `/open` |
| **Voice dictation** | `/voice` *(auto-stops when you finish speaking)* |
| **Sessions** | `/history` · `/resume` · `/compact` · `/new` · `/clear` |
| **Models & hardware** | `/model` (`/fast`, `/best`, `/auto`) · `/prefer` · `/doctor` |
| **Settings & Vim mode** | `/settings` *(or `/settings <key> <val>`)* · `/vim on` |
| **Project rules & plugins** | Drop `PROMETHEUS.md` / `AGENTS.md` or `.prometheus/hooks.json` · `/mcp` · `/bg` |

**Ultra-lazy 1-letter shortcuts:** `/s` status · `/d` diff · `/p` preview · `/o` open · `/v` voice · `/c` commit · `/m` model · `/e` exec · `/w` swarm · `/r` resume · `/h` help · `/q` quit.

*(Want to do something in one command? Type `/do <goal>` or `/w <goal>`.)* *(With `/vim on`, press `Esc` for Vim motions or `Space` leader shortcuts.)*

---

## Connecting Your Own Model

- **Ollama or LM Studio:** Just start Ollama / LM Studio before running `gin`. If `--setup` didn't already configure it, set `GIN_LLM_URL=http://127.0.0.1:11434` (Ollama) or `1234` (LM Studio) in `.env`.
- **`llama.cpp` (`llama-server`):** `--setup` finds your GGUF files automatically, or set `GIN_LLM_CMD` in [.env.example](.env.example).

For hardware wattage/speed benchmarking, see [scripts/bench_power.py](scripts/bench_power.py).

---

## Tests & Stability

- **Automated Test Suite:** `python3 -m unittest discover -s tests -p "test_v2_*.py" -v` (**154/154** tests passing).
- **Verified Features:** Multi-step autonomous plans & parallel worktree swarm waves/racing, HTML/JS DOM + ES export semantic diagnostics, local `PROMETHEUS.md` + `PreToolUse`/`PostToolUse` hooks, Text/Image-to-3D `.glb` generation, and interactive terminal previews.
