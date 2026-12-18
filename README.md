# gintools

A lightweight, **zero-API, privacy-first CLI coding assistant** designed specifically so **small & low-VRAM local models** (`llama.cpp` `llama-server`, Ollama, LM Studio) reliably finish real multi-step software tasks without choking on small context windows or tool-syntax drift.

---

## Why `gintools` Works on Small Local Models

Most CLI coding agents assume 100k–200k frontier cloud APIs and lose track of file signatures, invent broken diffs, or loop indefinitely when pointed at an 8k–24k local model. `gintools` builds the runtime around small-model constraints:

- **Stateless-per-Step Execution + Shared `CONTRACT:`** — Breaks goals into atomic steps ([engine/plan_ops.py](engine/plan_ops.py)), locking shared module signatures upfront so step 10 tests match step 2 code.
- **Git-Aware Multi-Language Repo Map** — Extracts AST/signature maps across Python, JS/TS, Rust, Go, and Shell ([engine/context.py](engine/context.py)), prioritizing files matching the active step and `git status` / `git diff --stat`.
- **Dual Native `tool_calls` + Syntax Rescue** — Streams OpenAI `tools`/`delta.tool_calls` (`--jinja`) with automatic HTTP 400 fallback ([engine/chat_client.py](engine/chat_client.py)), plus aggressive XML/bracket normalization ([engine/tool_norm.py](engine/tool_norm.py)).
- **Surgical `[edit]` + Instant Syntax Validation** — Whitespace, indentation, and blank-line normalized matching with nearest-line diagnostics plus immediate `.py` / `.json` syntax validation on write/edit ([engine/fs_ops.py](engine/fs_ops.py)).
- **Brownfield Safety (`--worktree`, `--bwrap` + `/undo`)** — Run unattended tasks inside an isolated detached `git worktree` ([engine/worktree.py](engine/worktree.py)), sandbox shell commands with bubblewrap `--bwrap` ([engine/sandbox.py](engine/sandbox.py)), or revert the last step/turn with `/undo` ([engine/snapshots.py](engine/snapshots.py)).
- **Verification & Adaptive Recovery** — Prevents premature step completion while tests fail (`pending_test_fix`), detects stagnant edit loops, recursively splits oversized steps, and triggers circuit-breaker replanning ([engine/executor.py](engine/executor.py)).
- **Zero-API Tools & Tor Privacy** — Keyless web research (DDG, Wikipedia, MDN, PyPI, npm, GitHub, StackExchange, ArXiv, HN) over Tor (`socks5h`), SQLite FTS5 notes/memory/inventory, media/PDF/EPUB reading, and an async split-dock TUI ([ui/async_term.py](ui/async_term.py)).

---

## Quickstart

Requires **Python 3.11+** and `rich` (`>=13.0`).

**Linux / macOS:**
```bash
git clone https://github.com/Ginarks/prometheus.git && cd prometheus
./scripts/setup.sh
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/Ginarks/prometheus.git; cd prometheus
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

Or run manually without the setup scripts:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env
python3 cli.py --autonomy cautious --cwd /path/to/your/project
```

Both setup scripts also install a global `gin` shortcut (`~/.local/bin/gin` on Linux/macOS, `%USERPROFILE%\.local\bin\gin.cmd` on Windows) so you can simply `cd` into any project directory and run:
```bash
gin
```

To customize the agent name, prompt label, default autonomy, loop caps, or server settings interactively at any time:
```bash
./scripts/setup.sh --configure          # Linux / macOS
powershell -File .\scripts\setup.ps1 -Configure   # Windows
```
You can also set overrides in `.env` or an optional `config.toml` (`[agent]` / `[limits]` tables).

### Connect a Local Model
1. **External OpenAI-compatible server (Ollama, LM Studio, or pre-started `llama-server`):**
   Point `GIN_LLAMA_SERVER_URL` in `.env` (e.g. `http://127.0.0.1:11434` for Ollama) and leave `GIN_LLAMA_CMD` unset — `gintools` auto-adopts the running model via `/v1/models`.
2. **Managed `llama-server` (`xs` / `caveman` / `xl` tiers):**
   Set `GIN_LLAMA_CMD` (with `--jinja` for native `tool_calls`) and optional per-tier paths in `.env`. See [.env.example](.env.example).

---

## Key Commands

Inside `gin>`:

| Command | Action |
|---|---|
| `/plan <goal>` | Generate a `CONTRACT:` + atomic step checklist |
| `/exec [loop] [N]` | Execute next step (or loop until done, max `N` cycles) |
| `/worktree [start\|diff\|apply\|drop]` | Run safely in an isolated detached git worktree |
| `/sandbox [bwrap\|off\|status]` | Sandbox shell commands with bubblewrap (Linux) |
| `/undo [list\|N]` | Revert files modified/created in the last step/turn |
| `/autonomy <cautious\|autonomous\|unleashed>` | Set shell approval gate strictness |
| `/status` / `/health` | Live status dashboard / server health check |
| `/bg start\|stop\|attach` | Launch or attach to the detached headless heartbeat daemon |
| `/q3` / `/q4` / `/caveman` / `/auto` | Lock or restore routing tier |
| `/prefer [default\|balanced\|gpu\|cpu\|cpu-only]` | Auto-size `--n-cpu-moe` or force 100% CPU (`-dev none -ngl 0`) |
| `/spec [ngram\|ngram-cache\|off\|default]` | Toggle lossless prompt-lookup speculative decoding |

CLI flags: `--cwd <dir>`, `--worktree`, `--bwrap`, `--autonomy <mode>`, `--prefer <mode>`, `--spec <mode>`, `--headless`, `--attach`, `--status`.

---

## Verified Local Benchmarks & Tests

- **Deterministic v2/v4 Unit & Eval Suite:** `python3 -m unittest discover -s tests -p "test_v2_*.py" -v` (`88` tests passing).
- **Live Stress Benchmarks (`Qwen4-35B-A3B` local `llama-server`):**
  - **Greenfield (3/3 packages):** `kvhttp` (`29` tests), `dagrun` (`30` tests), `taskflow` (`64` tests) — all completed `12/12` steps unattended (`123/123` passing tests).
  - **Brownfield inside `--worktree` (3/3 existing repos with injected bugs + new features):** `kvhttp-bf` (`39` tests), `dagrun-bf` (`36` tests), `taskflow-bf` (`72` tests) — patches applied cleanly back to origin repos (`147/147` passing tests).
