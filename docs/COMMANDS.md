# Commands, Keybindings & CLI Reference

Prometheus (`prom`) preserves full Vim modal + Emacs readline ergonomics while supporting extendable multi-window panels and fuzzy discovery.

---

## Global & Multi-Window Controls (`prom live`)

| Binding / Command | Action |
|---|---|
| `Alt+L` / `F8` / `/layout <split\|focus\|wide\|quad>` | Cycle or select window layout |
| `Alt+Z` / `<Space>z` / `/zoom` / `/focus` | Toggle `focus` (100% Main pane zoom) |
| `Alt+-` / `Alt+=` / `/split <25..80>` | Resize Main vs Inspector split width |
| `Alt+\` / `F9` / `/panel <on\|off\|toggle\|reset>` | Show / hide side Inspector |
| `<Space>b` / `/bottom` | Toggle bottom Plan / Pins / Vars / Telemetry strip |
| `Ctrl+W` / `/focus-pane` | Swap keyboard focus between Main and Right Inspector |
| `Tab` / `Shift+Tab` | Next / Previous Inspector tab (outside line completion) |
| `F1`–`F4` | Jump to `Workers`, `Models`, `Macros`, `CUA` |
| `F5`–`F7` | Run starter macros (`screen-check`, `dual-scout`, `world-preview`) |
| `Alt+P` / `Ctrl+G` / `<Space><Space>` / `/k` | Open centered fuzzy Command Palette |
| `Alt+1`–`Alt+4` / `<Space>1..4` / `/1..4` | Trigger contextual quick action chips |
| `Alt+T` / `/thoughts [on\|off]` | Toggle live reasoning trace stream |
| `Alt+V` / `/verbose [on\|off]` | Toggle verbose tool arguments |
| `PgUp` / `PgDn` | Scroll Main or active Inspector list |
| `Esc` (while streaming) | Cancel active stream / request |
| `Ctrl+C` (twice when idle) | Save & exit cleanly |

---

## Vim Modal & Emacs Insert Editing

Toggle Vim mode anytime with `/vim <on|off>` or `:set keymap=vim|standard` (auto-reads `"keymap": "vim"` from `settings.json`).

### Vim Normal Mode (`Esc` from idle Insert)
- **Activate Main buffer cursor** (or `/cat <@file#L1-L40>` viewer): `k`, `↑`, `PgUp`, `Ctrl+U`, `gg`, `v`, `V`
- **Cross-line & word motions**: `h`/`j`/`k`/`l`, `0`/`^`/`$`, `w`/`W`/`b`/`B`/`e`/`E`/`ge`, numeric counts (`5j`, `3w`, `2dd`), `f`/`F`/`t`/`T`/`;`, `%` bracket match, `H`/`M`/`L` screen anchors
- **Prompt operators**: `i`/`I`/`a`/`A`/`o`/`O`, `x`/`X`/`r`/`s`/`S`/`D`/`C`/`p`/`P`/`~`/`J`/`Ctrl+R`
- **Visual selection (`v` char / `V` line)**: `y`/`yy` yanks to clipboard (`wl-copy` + OSC 52), `Enter`/`a` attaches `@source#L...` into prompt
- **Ex & Find**: `:` opens Ex command mode (full `Tab` completion!), `/` / `?` opens search (`n` / `N` next/prev)
- **Right Inspector (`Ctrl+W`)**: `h`/`j`/`k`/`l` list cursor + contextual `Enter`/`Space`/`d`/`w` across all 8 tabs (`Workers`, `Models`, `Plan`, `Files`, `Macros`, `Sessions`, `CUA`, `Events`)

### Emacs Multiline Insert Mode
- **Navigation**: `Ctrl+A`/`E` (line bounds), `Ctrl+B`/`F`, `Alt+B`/`F` & `Ctrl+Left`/`Right` (word), `↑`/`↓` multiline row navigation before history
- **Kill / Undo / History**: `Ctrl+K`/`Y`, `Ctrl+W`/`Alt+BS`, `Alt+D`, `Ctrl+U`, `Ctrl+Z`/`Ctrl+_` undo, `Ctrl+R` reverse history search (restoring unsent draft on cancel)
- **Newlines & Completion**: `Alt+Enter` / `Shift+Enter` newline, bracketed paste (`\x1b[200~`), `Tab` / `Shift+Tab` multi-arg completion for `/cmd`, `:ex`, and inline `@path#L...` / `refs:` / `img:`

---

## Slash Commands (`/help [cmd | --search <term>]`)

### Routing, Models & Swarm
- `/mode <offline|hybrid|online>` — Hot-switch local Dory vs hybrid vs NanoGPT TEE
- `/online [models|model <spec>|vpn <mode>|rotate|lane <lane>|balance|setup]` — Manage remote routing & Mullvad rotation
- `/fast` | `/caveman` | `/best` | `/auto` — Pin tier (`xs`, `caveman`, `xl`)
- `/reasoning <auto|low|high|max|off>` — Tune `reasoning_effort`
- `/model <spec|#rank>` / `/worker <spec|#rank>` — Switch Main / side Worker endpoint
- `/models [filter|clear]` / `/sync [lane]` / `/balance` — Browse/refresh price-ranked NanoGPT catalog
- `/ask [model|#rank |] <prompt>` / `/fanout <prompt>` — Run side worker or Main + 2 TEE workers concurrently
- `/swarm-wt <N> [--merge] | <goal>` — Parallel isolated git-worktree race + diff ranking

### Agent, Code, LSP & Diagnostics
- `/do [--for 60s|2m] <goal>` / `/exec <goal>` — Timed agent execution / verification loop
- `/plan <add|done|rm|exec|clear>` — Track structured plan steps
- `/diff` / `/diag` / `/commit [msg]` / `/undo [list|N]` / `/auto-test [on|off]`
- `/worktree <start|status|preview|diff|apply|drop|prune>` — Isolate edits in detached git worktree, preview dirty state & prune stale branches
- `/pin <path|ls|rm <path>|clear>` / `/unpin` / `/cat <@path#L1-L40>` — Sticky context files & syntax slices
- `/codemap [--regen|calls:<sym>|query]` / `/prior-art <query>` / `/bg <shell>` / `/open <target>` / `/cwd <path>`
- `/save [--md [path] | title]` / `/resume [id|latest]` / `/history` / `/compact` — Atomic sessions & scrubbed Markdown export
- `/toolbox <auto|all|code|3d|cua|web|min>` / `/autonomy <prompt|cautious|unleashed>`
- `/mcp [list|connect|refresh]` — Stdio JSON-RPC MCP tool servers

### Memory, Teaching, Privacy & Hardware
- `/remember <text>` / `/recall [query]` / `/forget <id|query>` / `/stats` / `/stone [status|report|evolve|verdicts|search|mine|queue|gain|fit|prune|clean-verdicts|repair-db|add|sacrifice]` — FTS5 memories, `tool_patterns`, Philosopher's Stone Altar, verdicts, evolve critic, DB repair & GGUF VRAM advisor
- `/note <ls|find|add|read|rm>` / `/inventory <put|get|find|rm>`
- `/consolidate [--dry-run]` — Local `:8080` consolidation of `traces.db` + `memory.db` into `.prometheus/lessons.md`
- `/teach [off|brief|deep|topic|session <topic>|kg|due|path|review]` / `/tutor [1-8|start|check|hint|next|reset]` / `/bench-harness`
- `/vault [status|unlock <pass>|seal|sync|lock|remote]` — E2EE `GINVLT01` vault & `keyctl`
- `/vpn [status|off|mullvad|tor|rotate]` / `/usage`
- `/sandbox [bwrap|docker|docker-offline|podman|podman-offline|off|status]` — Toggle OS/container isolation
- `/power [status|eco|overnight|auto]` / `/server [start|stop|backends|props]` / `/prefer <gpu|balanced|cpu>`
- `/incognito [on|off]` / `/doctor` / `/setup` / `/settings [show|<key> [val]|save|reset]`

### Media, 3D & Desktop CUA
- `/3d <world|compose|inspect|audit|building|creature|setup-human|graft|char|studio|world-studio>` — Native 3D tools + optional Studio bridge
- `/view <path.glb> [shader]` — Open non-blocking `prom view` Kitty/ANSI Vulkan window
- `/img <prompt> [| out.png]` / `/see <png|glb> [| question]` / `/preview <png|glb>` / `/voice [secs]` / `/speak <text>`
- `/windows` / `/cua <on|dry>` / `/osd <on|off|toggle>` / `/macros` / `/macro <name>`

---

## `prom` CLI Subcommands

| Subcommand | Description |
|---|---|
| `prom` / `prom live` | Multi-window live streaming cockpit (`--layout`, `--mode`, `--lane`, `--resume`, `-p`) |
| `prom dash` | Dual-pane Command Center overview |
| `prom view <glb>` | Interactive Kitty SHM / ANSI 3D Vulkan viewer (`--shader`, `--compact`) |
| `prom serve` | Launch ROCm/CUDA/Vulkan/CPU `llama-server` sized cleanly via GGUF + `--moe-cache-fit` |
| `prom route` / `prom swarm-plan` / `prom stone` | Inspect routing, swarm mixes, and Philosopher's Stone Altar (`--json`) |
| `prom models` / `prom remote-models` | Scan/organize local GGUFs & price-rank NanoGPT models |
| `prom vault` / `prom consolidate` / `prom power` | Offline vault ops, local `:8080` consolidation & sysfs power control |
| `prom cua` / `prom world` / `prom compose` / `prom render` / `prom audit` | Scriptable CUA, procedural 3D terrain, cast composition, PNG render & QA (`--json`) |
| `prom bench-harness` | Offline benchmark of fuzzy edit, doom-loop breaker, observation masking, atomic compaction, KG + FSRS & repomap |
| `prom heartbeat-daemon` | Recurring autonomous background loop respecting `fg_slot.lock` |
