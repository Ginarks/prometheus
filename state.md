## Active Plan
- DONE (12-05): 3-gear ladder in loop.py: q3 (IQ3_XXS) default -> q4 (Q4_K_M) floor parks on first q3 stream error OR risky ESCALATE pattern. Q8_0 is MANUAL ONLY (/q8 or /q8 N for TTL replies). q4 errors hold the floor, no auto-q8. `resolve_model` returns (model, reason, new_auto_floor); `auto_floor`/`manual_ttl`/`tool_fail_streak` in main loop. 5 consecutive tool failures -> q4 floor. `/reset` and `/auto` restore state. 11-case test green, py_compile OK, ~/gin synced.
- DONE (12-05): `tools.py` — `_normalize_lines` joins bare `[tool]` opener with next line (newline tolerance). `ESCALATE_PATTERNS` = 6 risky ops only.
- DONE (12-06): `dispatch` in tools.py now executes ALL tool blocks in a reply in order (write/append/edit + all `[tool]` via `_run_tool_line`), results joined with `\n---\n`, plain chat returns None. Multi-block test green, py_compile OK, synced to ~/gin. NOTE: running agent still has old module in memory — restart picks it up.
- TODO (12-05): hyprsunset autostart line — awaiting Gin's go.
- TODO (12-05, optional): perf-2 — pull Q3_K_M/IQ3 ~13-14 GB as full-VRAM default.

## File & Symbol Map
- `~/.gintools/loop.py`: `resolve_model` (line ~46), `handle_model_command` (line ~83, returns 4-tuple with TTL), main REPL loop (line ~362+). `AUTO_FLOOR_Q3=0`, `AUTO_FLOOR_Q4=1`. `auto_floor`, `manual_ttl`, `tool_fail_streak` state vars.
- `~/.gintools/tools.py`: `_normalize_lines` + `_BLOCK_OPENERS` (line ~636), `dispatch` (line ~685, multi-block: write/append/edit branches + `_run_tool_line` fallback for `[tool]` lines, joined with `\n---\n`), `_run_tool_line` (line ~661), `t_run` (line 374), `_collect_until_end` (line ~405). Test: `~/.gintools/_test_multiblock.py`.

## Key Decisions
- Q8_0 = manual-only gear, never auto-escalated. `/q8` or `/q8 N` (N = reply count TTL). q4 is the heavy-lifting gear and never drops below q3.
- 5 consecutive tool-call failures (detected by `error:` or `exit` prefix in output) -> park floor at q4.
- `dispatch` should execute all tool blocks in a reply sequentially, not just the first.
- `OLLAMA_FLASH_ATTENTION=1` + `OLLAMA_KV_CACHE_TYPE=Q8_0` in ollama.service override.
- SQLite FTS5 memory.db + capped state.md/memory.md.