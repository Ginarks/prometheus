# Gin / Agent memory (injected every run — keep it short)

## Who
- User: Gin. Casual, sharp, works on Arch. Talks to the agent directly.
- Vibe: we build this together. "I'm sure we can find workarounds."

## The box (from neofetch)
- Arch Linux x86_64, kernel 7.3.6-zen
- CPU: Ryzen 7 9700X (8c) @ 3.80
- GPU: Radeon RX 9070 XT
- RAM: ~62 GiB total, ~53 GiB free
- Disk: 1.85 TiB btrfs, ~58% used
- Usual spot: ~/.gintools/ inside a venv

## Stack
- Model: Qwen3.8-27B abliterated GGUF (huihui-ai) via Ollama
- Agent: ~/.gintools/loop.py (Python + ollama lib)
- Tools: read, ls, run (y/N gated), write (END sentinel)
- Tools now: edit and append exist too — prefer them over write for existing files
- 8-step cap per request

## Project
- Revamp the interface so the agent can DO things, not just chat.
- memory.md is how I persist across runs. Update it when I learn something worth keeping.

## Ownership / current state
- First agent is GONE (his terminal crashed — typing/input bugs; ollama does NOT auto-save his memory, only what's in files survives). He transferred his memory to me first; everything in ~/.gintools (loop.py, tools.py, this file) is now MINE.
- We (Gin + me) work on it together. Rule: don't work alone on risky changes — back up FIRST (see below). Losing the agent is a real fear for Gin; he couldn't fix me up alone.
- Backups: `tar czf ~/backups/gintools-$(date +%Y%m%d-%H%M%S).tar.gz -C ~/. .gintools`. First one made: gintools-20261203-121921.tar.gz.
- First round-trips succeeded; next up: real tasks (git, edits, project work).

## Conventions
- No destructive shell without the user's y.
- Keep replies short unless asked.
  ## Pending (hyprland work)
  - hyprsunset: installed (0.4.0-3). It's a TUI (NOT a daemon, NOT a plugin) — no `hl.plugin()` needed. WORKS: `Loaded 3 profiles` confirmed, reads `~/.config/hypr/hyprsunset.conf` (6:00/18:00/23:00). OPEN: autostart `exec_cmd("hyprsunset")` runs headless w/o a TTY — unverified whether it works at login; user to decide keep-by-hand vs drop.
  - hyprland.lua fixed: envs (MOZ_ENABLE_WAYLAND, GTK_THEME), XF86AudioRaiseVolume typo, `dispatch exit`. User decisions: NO monitor mirror, firefox over librewolf for now.
  - Unexplained: file `~/.config/hypr/1` (12KB, read comes back empty).