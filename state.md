## Active Plan
- Fix `tools.py` (logged in memory.db as `tools/broken-later`): `t_web` ternary sends `wiki en <q>` to French wiki; triple duplicate defs of `_EpubTextParser`/`_read
- Verify FTS5 recall, sliced `t_read`, `state.md` updates, and `/reset`.
- Verify live `[tool] lookup`, `[tool] web`, and `[tool] match` calls inside `loop.py` and keep `~/gin/` synced.
- Move or remove `loop.py.back` / `loop.py.bak` from `~/.gintools` once verified.

## File & Symbol Map
- `~/.gintools/loop.py`: `_read_optional`, `recall_prompt_memories`, `count_tokens`, `pick_gear`, `trim_history`, `build_system_prompt`, `stream_reply`, main REPL loop (calls `reset_web_budget` per turn).
- `~/.gintools/tools.py`: `_open_db`, `t_remember`, `t_recall`, `t_read`, `t_ls`, `t_run`, `t_write`, `t_append`, `t_edit`, `reset_web_budget`, `_check_query_safety`, `_http_get_json`, `t_lookup`, `t_web`, `parse_book_filename`, `t_match_book`, `dispatch`.

## Key Decisions
- Dynamic `num_ctx` gears `[4096, 16384, 32768]` with `keep_alive="10m"`, preferring `Q4_K_M` for speed/VRAM on RX 9070 XT (15.9 GiB), capping `Q8_0` at `512` `num_predict` (Q4_K_M now `4096`), and handling single `Ctrl+C` (resets dim output and cuts/drops unappended thought stream) vs. double `Ctrl+C` (`< 1.5s`, re-raises `KeyboardInterrupt` to exit `gin`).
- SQLite FTS5 (`memory.db`) for `remember`/`recall`, alongside capped `memory.md` and `state.md`.
- `OLLAMA_FLASH_ATTENTION=1` enabled in `ollama.service` override on RX 9070 XT (15.9 GiB VRAM).
- Online lookups use standard-library HTTP calls (`urllib.request` / `urllib.parse` / `json`) with `BANNED_QUERY_TERMS`, a `160`-char query limit, and a `3`-call per-turn cap (`reset_web_budget()`).

## File & Edit Conventions
- Read slices first (`sed -n 'START,ENDp'`, `grep -n`) before editing.
- Use exact, assert-checked replacements and single-quoted heredocs (`'EOF'`) so shell expansion never alters code.
- Keep edits scoped to the task, and update `state.md` when architecture or defaults change.
- Verify with syntax checks (`python3 -m py_compile`) and `git diff` before committing.
