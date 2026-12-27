"""Interactive zero-LLM walkthrough lessons (`/tutor` and `cli.py --tutor`)."""

from __future__ import annotations

from dataclasses import dataclass
import io
import os
import sys
from typing import Callable, TextIO


@dataclass(frozen=True)
class TutorLesson:
    """One self-contained interactive walkthrough lesson."""

    num: int
    slug: str
    title: str
    bullets: tuple[str, ...]
    try_cmds: tuple[str, ...]


TUTOR_LESSONS: tuple[TutorLesson, ...] = (
    TutorLesson(
        num=1,
        slug="gears",
        title="Status Bar, Models & Gears",
        bullets=(
            "Banner, header, and dock show the configured/live :8080 model (`mistral-5-nano · 32k ctx`) + active gear (`reason:auto`).",
            "`/model scan` and `/model link` discover local GGUFs (`models/`, `~/.cache/llama.cpp/`) and wire custom `~/dev/llama.cpp` flags.",
            "`/reasoning` (`auto`, `low`, `high`, `max`, `off`; alias `/think`): in `auto`, chat/`xs`/`wrap_up` run `low`; `caveman`/`xl`/`/do` run `high`.",
            "Press `Tab` for an interactive completion popup above the dock (nested `@` quickfiles like `@router`, `@chat`/`@last`, pipe flags); multiline paste expands the box (`Alt+Enter` newline, `Ctrl+Z` undoes wrong paste, `Ctrl+U` clears).",
            "In `/vim on`, `:` enters `[CMD]` (`:help`, `:q`, `:map`), `/` enters `[FIND]` (`n`/`N` in color-preserved scrollback), `u`/`dd`/`cc` undo/clear, and `/keybind` customizes any key.",
        ),
        try_cmds=("/model scan", "/reasoning auto", "/vim on"),
    ),
    TutorLesson(
        num=2,
        slug="routing",
        title="Routing & Privacy",
        bullets=(
            "`/online offline` (default) guarantees zero outbound calls — chat, `/do`, and swarms stay 100% local.",
            "`/online auto` (`hybrid`) keeps chat & `caveman` edits local (`$0`) while escalating hard `xl` & swarm soldiers over Mullvad/Tor.",
            "Hybrid Swarm (`/swarm hybrid on`, `/swarm model <slug>`) bursts swarm soldiers onto cheap remote models while Officer Judge & Planner stay `$0` local.",
            "`/online tee` pins hardware-attested `TEE/*` enclaves (`remote_memory=tee`); `/online models` ranks live models by price and auto-scales online context up to `96k` (while `hybrid` stays local-safe).",
        ),
        try_cmds=("/online offline", "/online auto", "/swarm hybrid status"),
    ),
    TutorLesson(
        num=3,
        slug="cache",
        title="Seamless /do, Swarms & Cache",
        bullets=(
            "`/do <goal>` (alias `/go`) handles plan + execute + tests + lint in one shot, with inline `@file#L10-L40` expansion.",
            "Modifiers: `--for 20m` (timed polish loop), `--worktree`, `--swarm`/`--waves`/`--race`, or `--seq` to force sequential.",
            "Auto-swarm: in `hybrid`/`online`, plain `/do` parallelizes disjoint waves automatically (`--seq` opts out); in `offline`, stuck steps auto-trigger Best-of-3 rescue.",
            "`msgs[0]` stays byte-for-byte static across chat and `/do` steps so `llama-server` keeps LCP KV-cache hot (`msgs[1]` carries dynamic state).",
        ),
        try_cmds=("/do Fix @app.py#L1-L20", "/do --for 20m Polish tests", "/swarm status"),
    ),
    TutorLesson(
        num=4,
        slug="memory",
        title="Memory, Vision & Recall",
        bullets=(
            "`/do` injects bounded top-k `verified_trajectories` (past fail -> edit -> pass runs from `GIN_TRACES_DB`) and FTS5 `memories` into `msgs[1]`.",
            "`/see <img_or_glb> | fast|detailed|ocr|ui|3d|diff|meta [| zoom:face|hands]` inspects images & 3D meshes directly (Ollama HTTP VLM locally or remote VLM online).",
            "Set reusable session Lego bricks with `/var STYLE=...` (`$LAST_IMG`/`$LAST_3D`/`$LAST_PREVIEW` auto-update), and use `Alt+P` (`/k`) + `/1`..`/4` contextual quick-actions.",
            "Use `/pin @file#L..`, `/teach [brief|deep|<file>]`, `/codemap`, and `/3d ... | human|hero|hero+hands` (or `/context` to inspect KV cache-hit ratio & spend).",
        ),
        try_cmds=("/palette hands", "/var STYLE=hand-painted fantasy", "/see shot.png | fast"),
    ),
    TutorLesson(
        num=5,
        slug="consolidate",
        title="Offline Consolidation",
        bullets=(
            "`/consolidate --dry-run` previews distilled `.prometheus/lessons.md` rules (`<= 220` chars, cap 12) and duplicate merges.",
            "Consolidation runs strictly against local `:8080`, reads `traces.db` with `?mode=ro`, and tracks watermarks in `consolidation_state`.",
            "Before any `memories` merge, `run_consolidation` writes a hot SQLite backup under `data/backups/`.",
            "Interactive `/quit` checks pending items read-only and prompts `[y/N]` once only when TTY and `:8080` are live.",
        ),
        try_cmds=("/consolidate --dry-run", "/consolidate --limit 5", "/quit"),
    ),
    TutorLesson(
        num=6,
        slug="diagnostics",
        title="Diagnostics & Recovery",
        bullets=(
            "`gin --doctor` (or `/doctor`) checks GPU/VRAM, GGUF/live `:8080` model, Whisper STT, `traces.db`, and `memory.db`.",
            "`data/events.jsonl` logs resolved route (`backend`, `model`, `tier`, `reasoning_effort`) and full worker tracebacks on task errors.",
            "`data/backups/memory.db.bak.*` preserves pre-merge SQLite snapshots; `/undo [N]` and `/worktree diff|apply|drop` roll back edits cleanly.",
            "External `:8080` servers are adopted safely and never terminated on `/quit` or tier switch (only Prometheus-owned PIDs are managed).",
        ),
        try_cmds=("/doctor", "/status", "/help --search backup"),
    ),
)


def resolve_tutor_lesson(topic: str = "") -> tuple[TutorLesson | None, str]:
    """Resolve `1..6` or a topic keyword to a `TutorLesson`, returning `(lesson, error_msg)`."""
    cleaned = (topic or "").strip()
    if not cleaned:
        return TUTOR_LESSONS[0], ""
    if cleaned.isdigit():
        idx = int(cleaned)
        if 1 <= idx <= len(TUTOR_LESSONS):
            return TUTOR_LESSONS[idx - 1], ""
        return None, f"Lesson must be between 1 and {len(TUTOR_LESSONS)} (got {idx})."
    low = cleaned.lower()
    for lesson in TUTOR_LESSONS:
        hay = f"{lesson.slug} {lesson.title} {' '.join(lesson.bullets)}".lower()
        if low in hay:
            return lesson, ""
    return None, f"Unknown tutor topic '{cleaned}'. Choose 1-{len(TUTOR_LESSONS)} or: {', '.join(l.slug for l in TUTOR_LESSONS)}."


def render_tutor_lesson(
    lesson: TutorLesson,
    *,
    total: int = len(TUTOR_LESSONS),
    interactive: bool = False,
) -> str:
    """Format one zero-LLM `/tutor` lesson card."""
    lines = [
        f"=== [tutor {lesson.num}/{total}] {lesson.title} ({lesson.slug}) ===",
    ]
    for bullet in lesson.bullets:
        lines.append(f"  * {bullet}")
    lines.append(f"  Try: {' | '.join(lesson.try_cmds)}")
    if interactive:
        lines.append(f"  [n]ext  [p]rev  [1-{total}] jump  [q]uit")
    else:
        lines.append(f"  Run `/tutor <1-{total}>` to jump directly (0 LLM calls).")
    return "\n".join(lines)


def run_tutor(
    topic: str = "",
    *,
    out: TextIO | None = None,
    read_input: Callable[[str], str] | None = None,
    is_tty: bool | None = None,
) -> int:
    """Run the 6-lesson `/tutor` walkthrough interactively on TTY or print once non-interactively."""
    stream = out if out is not None else sys.stdout
    lesson, err = resolve_tutor_lesson(topic)
    if lesson is None:
        stream.write(f"  [tutor] {err}\n")
        stream.flush()
        return 1

    if is_tty is None:
        try:
            in_tty = bool(sys.stdin is not None and sys.stdin.isatty())
            out_tty = bool(stream is not None and callable(getattr(stream, "isatty", None)) and stream.isatty())
            eff_tty = in_tty and out_tty
        except Exception:
            eff_tty = False
    else:
        eff_tty = bool(is_tty)

    # Explicit non-TTY / piped test runs print the single requested lesson and return immediately.
    if not eff_tty and read_input is None:
        stream.write(render_tutor_lesson(lesson, interactive=False) + "\n")
        stream.flush()
        return 0

    reader = read_input if read_input is not None else input
    cur = lesson.num
    total = len(TUTOR_LESSONS)
    while True:
        cur_lesson = TUTOR_LESSONS[cur - 1]
        stream.write(render_tutor_lesson(cur_lesson, total=total, interactive=True) + "\n")
        stream.flush()
        try:
            raw = reader(f"[tutor {cur}/{total}] (n/p/1-{total}/q)> ")
        except (EOFError, KeyboardInterrupt):
            stream.write("\n")
            stream.flush()
            return 0
        cmd = (raw or "").strip().lower()
        if cmd in ("q", "quit", "exit"):
            return 0
        if cmd in ("", "n", "next", ">"):
            if cur >= total:
                stream.write(f"  [tutor] Already at last lesson ({total}/{total}); press `p` for prev or `q` to quit.\n")
                stream.flush()
            else:
                cur += 1
            continue
        if cmd in ("p", "prev", "back", "<"):
            if cur <= 1:
                stream.write(f"  [tutor] Already at first lesson (1/{total}); press `n` for next or `q` to quit.\n")
                stream.flush()
            else:
                cur -= 1
            continue
        target, t_err = resolve_tutor_lesson(cmd)
        if target is not None:
            cur = target.num
        else:
            stream.write(f"  [tutor] {t_err}\n")
            stream.flush()
