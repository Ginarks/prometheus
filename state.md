## Active Plan
- DONE (12-05): `tools.py` verified — dedup (single defs of `_EpubTextParser`/`_read_pdf_lines`/`_parse_read_arg`), `t_web` wiki ternary fixed, `py_compile` OK, no `.back`/`.bak` left.
- DONE (12-05): `~/gin/` re-synced (loop.py, tools.py, memory.db, memory.md, state.md all `cmp` clean).
- DONE (12-05): live book path verified in-loop — read sliced a real PDF (*L'apprenti-épouvanteur*, `~/Documents/books/fantasy/`), `lookup isbn` worked. Books root is `~/Documents/books`, not `~/books`.
- DONE (12-05): `/reset` tested by Gin (wipes non-memory-saved stuff, drops to lower gear). No more open plan items — system is in a stable state.
[END]

## File & Symbol Map
[END]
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
