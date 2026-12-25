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
        title="Status Bar & Gears",
        bullets=(
            "The startup banner & status dock show the live :8080 model (e.g. mistral-5-nano · 32k ctx) and active gear.",
            "`reason:<gear>` reflects `/reasoning` (`auto`, `low`, `high`, `max`, `off`; alias `/think`).",
            "In `auto` mode: plain chat, `xs`, and `wrap_up` run `low`; `caveman`, `xl`, and `/do` steps run `high`.",
            "Hardware auto-tiering picks `Qwen4-35B-A3B` on 30–47 GiB RAM and `Mistral-5-Nano-95B-A7B` on >=48 GiB.",
            "In `/vim on`, `:` enters `[CMD]` (`:help`, `:q`, `:map`), `/` enters `[FIND]` (`?` back, `n`/`N` next), and `/keybind` customizes any key.",
        ),
        try_cmds=("/reasoning auto", "/reasoning low", "/model"),
    ),
    TutorLesson(
        num=2,
        slug="routing",
        title="Routing & Privacy",
        bullets=(
            "`/online offline` (default) guarantees zero outbound LLM calls — everything stays local.",
            "`/online auto` (`hybrid`) keeps casual chat & standard edits local while escalating hard `xl`/swarm tasks.",
            "`/online tee` pins `remote_lane=tee` and `remote_memory=tee` (hardware-attested enclaves only).",
            "`/online remote` (`online`) routes all tiers remotely; non-TEE endpoints strip secrets and retrieved memories.",
        ),
        try_cmds=("/online offline", "/online tee", "/online status"),
    ),
    TutorLesson(
        num=3,
        slug="cache",
        title="Execution & Cache Hygiene",
        bullets=(
            "Use plain messages for quick Q&A and `/do <goal>` (or `/plan` -> `/exec loop`) for multi-step code edits.",
            "`msgs[0]` stays byte-for-byte static across chat and `/do` steps so `llama-server` keeps LCP KV-cache hot.",
            "Dynamic repo memories and FTS5 recalls append into the current user turn (`msgs[1]`), never rewriting `msgs[0]`.",
            "Use `/undo [N]` or `/worktree start` for instant rollback and branch isolation on risky refactors.",
        ),
        try_cmds=("/context", "/do Run tests cleanly", "/undo list"),
    ),
    TutorLesson(
        num=4,
        slug="memory",
        title="Memory & Recall",
        bullets=(
            "`/do` injects bounded top-k `verified_trajectories` (past fail -> edit -> pass runs) and FTS5 `memories` into `msgs[1]`.",
            "`verified_trajectories` come from `GIN_TRACES_DB` (read-only) only when a fix verified the previously failing command.",
            "`[pattern]` warnings in turns are strictly bounded (`<= 240` chars) and suppress stale `edit fails` noise.",
            "Long-lived `tool_patterns` in `data/memory.db` auto-prune cleanly to a bounded ceiling (`<= 3,000` rows).",
        ),
        try_cmds=("/pin ls", "/doctor", "/context"),
    ),
    TutorLesson(
        num=5,
        slug="consolidate",
        title="Offline Consolidation",
        bullets=(
            "`/consolidate --dry-run` previews distilled `.prometheus/lessons.md` rules (`<= 220` chars, cap 12) and duplicate merges.",
            "Consolidation runs strictly against local `:8080`, reads `traces.db` with `?mode=ro`, and tracks watermarks in `consolidation_state`.",
            "Before any `memories` merge, `run_consolidation` writes a hot SQLite backup under `data/backups/`.",
            "Interactive `/quit` checks pending items read-only and prompts `[y/N]` only when TTY and `:8080` are live.",
        ),
        try_cmds=("/consolidate --dry-run", "/consolidate --limit 5", "/quit"),
    ),
    TutorLesson(
        num=6,
        slug="diagnostics",
        title="Diagnostics & Recovery",
        bullets=(
            "`gin --doctor` (or `/doctor`) checks GPU/VRAM, live `:8080` model, Whisper STT, `traces.db`, and `memory.db`.",
            "`data/events.jsonl` logs resolved route (`backend`, `model`, `tier`, `reasoning_effort`) and any worker tracebacks.",
            "`data/backups/memory.db.bak.*` preserves pre-merge SQLite snapshots; restore by copying over `data/memory.db`.",
            "Slow local passes distinguish generation timeouts (`180s` + `/health`) from offline servers — never killing external `:8080`.",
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
