# `prometheus-rs` Architecture

`prometheus-rs` replaces the legacy Python agent/CLI/TUI (`legacy-python` branch) with a **7-crate native Rust workspace**, keeping heavy Blender, MPFB2, Hunyuan3D, WebGL authoring, and host sysfs power shell wrappers as explicit leaf subprocesses.

---

## Crate Stack

```
                       +-------------------------------+
                       |          prom-cli             |
                       | live / dash / view / cli cmds |
                       +---------------+---------------+
                                       |
          +----------------------------+----------------------------+
          |                            |                            |
          v                            v                            v
+-------------------+        +-------------------+        +-------------------+
|    prom-agent     |        |     prom-cua      |        |   prom-render     |
| SSE, tools, MCP,  |        | Wayland/X11, SoM, |        | wgpu 27 Vulkan,   |
| LSP, fuzzy edit,  |        | Hyprland, OSD     |        | 8 WGSL shaders    |
| doom-loop, mask   |        +---------+---------+        +---------+---------+
+---------+---------+                  |                            |
          |                            |                            |
          v                            v                            v
+-----------------------------------------------------------------------------+
|                                  prom-core                                  |
| router, GGUF/LocalMaxxer, kg+FSRS, repomap, memory/notes/inv/traces DBs,    |
| vault (GINVLT01), remote_guard (Tor/Mullvad), macros, system/sandbox/hooks  |
+--------------------------------------+--------------------------------------+
                                       ^
                                       |
                             +---------+---------+
                             |      prom-3d      |  <--- prom-py (_prom_rs.so)
                             | GLB, world, pose, |       PyO3 ABI3 bridge
                             | Kitty SHM / ANSI  |
                             +-------------------+
```

---

## Key Runtime Invariants

### 1. Immutable KV-Cache Prefix (`prom-agent`)
- `AgentRuntime::build_immutable_system_prompt` constructs a static `msgs[0]` from `PROMETHEUS.md`, `AGENTS.md`, `.prometheus/instructions.md`, and the bounded PageRank repo map ([repomap.rs](crates/prom-core/src/repomap.rs)).
- Volatile per-turn state — recalled FTS5 memories, due LearnHarness KG cards (`due_now`), tool failure signature warnings (`tool_patterns`), and `@file` / `refs:` slices — is injected cleanly into `[MEMORY & STATE]` on the user turn so local `llama-server` KV prefix caches remain hot.

### 2. Token-Lean Toolboxes & Harness Guards (`prom-agent`)
- `builtin_tool_schemas_for(ToolboxKit)` trims tool schemas dynamically (`Min`, `Code`, `Web`, `ThreeD`, `Cua`, `All`, `Auto`):
  - `Code` includes `read_file`, `write_file`, `edit_file`, `grep_search`, `list_files`, `diag`, `read_sym`, and `refs`.
  - Minimal/chat flows stay well under KV schema budgets.
- `edit_file` uses 3-tier fuzzy matching (`exact` -> whitespace-normalized -> token/indentation-normalized) before failing, captures pre-edit snapshots in `UndoStack`, tracks ok/fail signatures in `tool_patterns`, detects doom-loops (`A-B-A-B` / repeated failures / `fix-then-break`), runs anti-reward-hacking `audit_test_weakening` (`test-guard`) inside `diag` & `/swarm-wt`, compresses noisy CLI compiler output (`compress_cli_output`), and performs 1-shot auto-compaction + retry on context-window overflow.
- Secret scrubbing (`mask_before_truncate` + `scrub_sensitive_text`) masks PEM keys, URL userinfo, `Bearer`, `sk-`, GitHub/AWS/JWT tokens, and `.env`-loaded API keys **before** truncation, and injected `[MEMORY & STATE]` blocks carry explicit untrusted-reference framing.

### 3. Orthogonal Routing, LocalMaxxer & Hardware Auto-Detection (`prom-core`)
- `(Lane, Tier, OnlineMode)` resolves `xs`/`caveman`/`xl` across `Coding`, `Cyber`, `Finance`, `Dory`, and `DoryUncensored` (`router.rs`).
- Cross-platform backend detection checks `PROM_LLAMA_DEVICE`, `/sys/class/drm` (`ROCm` + `renderD*`), `nvidia-smi` (`CUDA`), `vulkaninfo` (`Vulkan`), Apple `Metal`, and `CPU` fallback.
- Binary GGUF v2/v3 layout inspection (`gguf.rs`) computes safe `--n-cpu-moe` offload counts, and `llama-server --help` probing enables `--moe-cache-fit`, `--flash-attn`, `--kv-unified`, and `--cache-type-k q8_0` only when supported by the installed binary.

### 4. Privacy & Sandboxing Boundaries (`prom-core`, `prom-agent`)
- **Non-TEE Cloud Scrubbing**: Endpoints without TEE enclave assurance automatically enable `strip_local_memories` and redact `$HOME` and API credentials before transmission.
- **VPN Fail-Closed Guard**: `VpnMode::Mullvad` / `VpnMode::Tor` verifies live `mullvad status` or Tor SOCKS5 (`127.0.0.1:9050`) and routes `.onion` endpoints cleanly over `socks5h://`.
- **Loopback Consolidation**: `/consolidate` refuses non-loopback URLs, enforcing local-only distillation of `traces.db` + `memory.db` into `.prometheus/lessons.md`.
- **E2EE Vault (`GINVLT01`)**: `scrypt` (`N=32768`, `r=8`, `p=1`) + gzip + AES-256-GCM with Linux `keyctl` `@u` keyring caching, additive union merges, and rolling snapshots.
- **OS / Container Isolation (`SandboxMode`)**: Shell commands route cleanly through `bwrap`, `docker`, `docker-offline` (`--network none`), `podman`, or `podman-offline` (`--cap-drop ALL --security-opt no-new-privileges`).

### 5. LearnHarness Knowledge Graph & FSRS (`prom-core::kg`)
- Persistent SQLite pedagogical graph tracking concept mastery, prerequisite/dependency edges, mental-model propositions (`held` / `corrected` / `rejected`), and FSRS spaced-repetition intervals, exposed to `/teach session`, `/tutor`, and the agent `teach_kg` tool.

---

## Intentional Python Leaf Boundaries

Heavy 3D GUI/Blender ecosystems and host-specific sysfs scripts remain isolated subprocesses invoked only on demand:
- `/3d char`, `/3d studio`, `/3d world-studio` -> `~/.gintools/.venv/bin/python -m gintools.{studio_character,web_studio,world_studio}`
- `/power` sysfs tuning -> `~/.gintools/scripts/power_tune.sh` (or pure-Rust sysfs read fallback in `system.rs`)

Legacy Python CLI/REPL/agent code (`cli.py`, `engine/*`, `ui/*`) is archived cleanly on the `legacy-python` branch and is never imported by `prom`.

---

## Code Map Maintenance

```bash
python3 scripts/gen_codemap.py
```
Regenerates [CODEMAP.md](CODEMAP.md) across every crate module and top-level Rust symbol.
