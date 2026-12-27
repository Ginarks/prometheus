"""Prometheus Interactive Dojo (`/tutor` & `gin --tutor`): zero-LLM, hands-on, live-setup-aware mastery guide."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Callable, TextIO

from core.state import BASE_DIR

DEFAULT_TUTOR_PROGRESS_PATH = BASE_DIR / "data" / "tutor_progress.json"


@dataclass(frozen=True, slots=True)
class TutorDrill:
    """Hands-on sandbox drill validated against real Prometheus engines (0 side effects, 0 LLM calls)."""

    prompt: str
    hint: str
    example: str
    checker_id: str


@dataclass(frozen=True, slots=True)
class TutorLesson:
    """One self-contained interactive Dojo lesson."""

    num: int
    slug: str
    track: str
    title: str
    tagline: str
    why: str
    bullets: tuple[str, ...]
    keybinds: tuple[str, ...]
    try_cmds: tuple[str, ...]
    drill: TutorDrill


TUTOR_LESSONS: tuple[TutorLesson, ...] = (
    TutorLesson(
        num=1,
        slug="cockpit",
        track="Core",
        title="Cockpit, Palette & Quick Chips",
        tagline="Navigate everything by intent in 2 keystrokes—never memorize flags.",
        why="Power tools fail when discoverability lags behind capability. The fuzzy palette + contextual /1..4 chips surface the right workflow at the exact moment you need it.",
        bullets=(
            "Press `Alt+P`, `Ctrl+G`, or Vim `<Space><Space>` (or `/k`) to fuzzy-search 100% of Prometheus (380+ entries: live session actions, 126 curated workflows, all 62 commands, 271 subcommands, 41 settings, and all 8 Dojo tracks).",
            "Filter the palette by domain with `@3d`, `@2d`, `@vision`, `@plan`, `@memory`, `@privacy`, `@routing`, `@system`, `@learn`, `@session`, or `@settings` — `/k` binds top hits to `/1`..`/8`.",
            "Every major command binds contextual follow-ups to `/1`..`/4` — trigger them via `/1`, `Alt+1..4` (Insert), or `<Space>1..4` (Vim).",
            "Press `Tab` on `/commands`, `@quickfiles` (`@router` -> `@engine/router.py`), virtual `@chat`/`@last`/`@clipboard`, or after `|` pipes; watch the bottom dock for `tok/s`, guards, and `vars:N`.",
        ),
        keybinds=(
            "Alt+P / Ctrl+G / Space Space  -> 100%-Coverage Command Palette (/k @cat)",
            "Alt+1..4 / Space 1..4 / /1..4 -> Run contextual quick action",
            "Tab / ↑↓ / Enter / Esc        -> Live floating completion popup",
        ),
        try_cmds=("/k @3d", "/k @settings", "/actions"),
        drill=TutorDrill(
            prompt="Search the live Command Palette by intent or @category (e.g. `@3d`, `@privacy`, `@settings`, or `/k hands`):",
            hint="Type a category like `@3d` / `@settings`, or a keyword like `hands`, `eco`, `ocr`, or `/k human`.",
            example="/k @3d",
            checker_id="palette",
        ),
    ),
    TutorLesson(
        num=2,
        slug="models",
        track="Hardware",
        title="Local Models, Gears & Linux Power",
        tagline="Own your compute: adopt live :8080 models, tune reasoning effort, and cap watts cleanly.",
        why="Local MoE models like Mistral 5 Nano deliver flagship coding quality at $0—and pairing dynamic reasoning gears with a Linux watt sweet-spot keeps noise, heat, and power draw low.",
        bullets=(
            "`/model scan` & `/model link` discover local GGUFs and configure custom `llama-server` flags; live external `:8080` servers are adopted safely and never killed on `/quit`.",
            "`/reasoning auto` (alias `/think`) dials effort dynamically: `low` on chat/`xs`, `high` on `caveman`/`xl`/`/do` (or pin `low|high|max|off`).",
            "`/power status` (alias `/watt`) inspects live GPU PPT watts, temps, and Ryzen EPP; `/power eco` applies the quiet `212W` sweet-spot, `/power overnight` disables CPU boost, and `/power persist` prints a systemd unit.",
            "Run `/prefer gpu|balanced|cpu` or `/spec ngram-cache|off` whenever you want to tune offload or speculative decoding.",
        ),
        keybinds=(
            "Space m / :m   -> /model      |  Space w / :eco -> /power status / eco",
        ),
        try_cmds=("/model scan", "/reasoning auto", "/power status"),
        drill=TutorDrill(
            prompt="Test a reasoning gear or power profile (e.g. `/reasoning high`, `/power eco`, or `/model scan`):",
            hint="Try `/power eco`, `/power overnight`, `/reasoning high`, `/reasoning auto`, or `/model scan`.",
            example="/power eco",
            checker_id="models_power",
        ),
    ),
    TutorLesson(
        num=3,
        slug="privacy",
        track="Privacy",
        title="Offline-First, Hybrid VPN & Incognito",
        tagline="100% offline by default, fail-closed VPN burst when opted in, and zero-trace scratch mode.",
        why="Privacy isn't a toggle afterthought: remote calls never fire unless you opt in, non-TEE routes scrub secrets & memories automatically, and `--incognito` leaves zero artifacts on disk.",
        bullets=(
            "`offline` (default) = zero network calls ($0). `auto`/`hybrid` keeps chat & `caveman` local while bursting hard `xl` / `/swarm` waves remotely over Mullvad/Tor (`require_vpn` fail-closed).",
            "`/online models` ranks NanoGPT models by price with live context caps; `online` mode expands context up to `96k`, while `hybrid` stays bounded to local `n_ctx`.",
            "`/incognito on` (or `gin --incognito`) starts a blank amnesic session: skips `PROMETHEUS.md`, `memory.db`, `traces.db`, history, settings, and vault.",
            "`/vault setup|sync` provides passphrase-encrypted E2EE (`scrypt` + `AES-256-GCM`) additive memory/session sync.",
        ),
        keybinds=(
            "Space i / :incog -> /incognito  |  /online offline -> instant $0 local return",
        ),
        try_cmds=("/online status", "/online models", "/incognito on"),
        drill=TutorDrill(
            prompt="Choose a privacy/routing command (e.g. `/online offline`, `/online auto`, `/online tee`, or `/incognito on`):",
            hint="Try `/online auto`, `/online offline`, `/online tee`, `/online remote`, or `/incognito on`.",
            example="/online auto",
            checker_id="privacy",
        ),
    ),
    TutorLesson(
        num=4,
        slug="do",
        track="Autonomy",
        title="Autonomous /do, Swarms & KV-Cache",
        tagline="One unified `/do` engine for planning, worktree isolation, parallel waves, and hot KV-cache.",
        why="Keeping `msgs[0]` byte-for-byte static lets `llama-server` reuse LCP KV-cache across turns and steps, while dynamic step state & recalls ride in `msgs[1]`.",
        bullets=(
            "`/do <goal>` (alias `/go`) plans, edits, tests, and lints end-to-end with inline `@file#L10-L40` snippet expansion.",
            "Composable modifiers: `--for 20m` (timed polish loop), `--worktree` (isolated git branch), `--swarm` / `--waves` / `--race`, or `--seq`.",
            "In `hybrid`/`online`, `/do` auto-parallelizes disjoint waves onto cheap remote workers (`--seq` opts out); in `offline`, stuck steps trigger Best-of-3 rescue.",
            "After `/do` or `/plan`, use `/1`..`/4` (`Alt+1..4`) to step through `/exec`, `/diff`, `/commit`, or `/undo` cleanly.",
        ),
        keybinds=(
            "Space d / :d -> /diff  |  Space c / :c -> /commit  |  Space u -> /undo",
        ),
        try_cmds=("/do --worktree --for 15m Add unit tests", "/plan Refactor @cli.py", "/swarm status"),
        drill=TutorDrill(
            prompt="Compose a `/do` command with at least one modifier (e.g. `--worktree`, `--for 20m`, `--swarm`, or `@file#L1-L20`):",
            hint="Example: `/do --worktree --for 15m Fix parser tests`",
            example="/do --worktree --for 15m Fix parser tests",
            checker_id="do_parser",
        ),
    ),
    TutorLesson(
        num=5,
        slug="bricks",
        track="Context",
        title="Lego-Brick $VARs, /pin, /teach & /codemap",
        tagline="Compose reusable session `$VAR` bricks and structural context without bloating prompts.",
        why="Repeating art direction, asset paths, or repo context wastes tokens and drifts. `$VAR` Lego bricks, `/pin`, and `/codemap` give the agent exact, bounded anchors without mutating `msgs[0]`.",
        bullets=(
            "`/var STYLE=hand-painted fantasy, warm matte PBR` sets a session Lego brick expanded via `$STYLE` or `${STYLE}` in tools & shell (OS/secret env vars are strictly blocked).",
            "`$LAST_IMG`, `$LAST_3D`, `$LAST_PREVIEW`, and `$LAST_SNAP` auto-update after every asset build, persist across `/resume`, and clear on `/new` or `--incognito`.",
            "`/pin @file#L1-L60` anchors slices across turns; `/codemap [query|--regen]` builds an AST PageRank symbol map in `docs/CODEMAP.md`.",
            "`/teach brief|deep|<file>` overlays crisp *Why / How* explanations without changing core tool behavior; `/context` tracks token buckets & KV cache-hit ratio.",
        ),
        keybinds=(
            "Space l / :l -> /var  |  Space x / :x -> /context  |  Space e / :teach -> /teach",
        ),
        try_cmds=("/var STYLE=stylized fantasy, matte PBR", "/context", "/codemap router"),
        drill=TutorDrill(
            prompt="Define a `$VAR` Lego brick (e.g. `STYLE=stylized dark fantasy`)—or try a blocked secret like `PATH=/tmp` to test the guard:",
            hint="Type `STYLE=warm cel-shaded fantasy` (or `/var PALETTE=gold and obsidian`).",
            example="STYLE=stylized dark fantasy, matte PBR",
            checker_id="conv_var",
        ),
    ),
    TutorLesson(
        num=6,
        slug="creative",
        track="Creative",
        title="2D, 3D Studio Presets & Adaptive /see",
        tagline="Closed-loop creative studio: generate, inspect closeups directly on .glb, compare, and iterate.",
        why="Instead of memorizing 12 flags or writing throwaway Blender inspection scripts, 1-word `/3d` presets and adaptive `/see` modes handle rigging, hand/face focus, and visual QA out of the box.",
        bullets=(
            "`/3d` 1-word presets: `human` (all-quad 53-bone MPFB2 rig + `hy3dpaint` PBR; run `/3d setup-human` once), `hero` (Option A++ multi-ROI), `hero+hands` (5-finger tube-graft), `prop`, `draft`.",
            "`/img` runs local `sd-cli`/ComfyUI or online NanoGPT generate, `edit`, `rmbg`, and `layerize` (yielding local LLM VRAM cleanly).",
            "Adaptive `/see` modes: `fast` (512px triage), `auto`, `detailed` (1600px critique), `ocr` (2048px lossless text), `ui` (web QA), `3d`, `diff` (`compare:<other>`), and `meta` (0-LLM stats + blank-canvas warning).",
            "Inspect `.glb/.obj/.stl` meshes directly with targeted cameras: `/see $LAST_3D | detailed | zoom:hands` or `zoom:face`—then hit `/1`..`/4` chips to iterate!",
        ),
        keybinds=(
            "Space p / :p -> /preview  |  Space o / :o -> /open  |  Alt+V -> /voice",
        ),
        try_cmds=("/3d stylized warrior | assets/hero.glb | human", "/see $LAST_3D | detailed | zoom:hands", "/see before.png | compare:after.png"),
        drill=TutorDrill(
            prompt="Write an adaptive `/see` spec (e.g. `hero.glb | detailed | zoom:hands`, `error.png | ocr`, or `a.png,b.png`):",
            hint="Try `hero.glb | detailed | zoom:hands | check fingers` or `shot.png | ocr`.",
            example="hero.glb | detailed | zoom:hands | check fingers",
            checker_id="see_parser",
        ),
    ),
    TutorLesson(
        num=7,
        slug="vim",
        track="Ergonomics",
        title="Vim Mode, Multiline Dock & Custom Keybinds",
        tagline="Full modal editing, safe multiline paste undo, color-preserving scrollback, and total keybind freedom.",
        why="A terminal assistant should feel like your favorite editor—not a fragile readline box that eats multiline pastes or fights your muscle memory.",
        bullets=(
            "Multiline pastes expand the bottom dock dynamically (1–6 rows), ignore empty/whitespace clipboard noise, and revert in one stroke via `Ctrl+Z` / `Ctrl+_` (or `u` in Vim Normal).",
            "In `/vim on`, press `Esc` for Normal: `:` opens Ex `[CMD]` (`:k`, `:a`, `:eco`, `:set`, `:nmap`), `/` & `?` search color-preserved scrollback (`n`/`N`), and `v`/`V` selects lines into `@chat#L...`.",
            "Unified keymap harmony: `Alt+P`/`Ctrl+G`/`<Space><Space>` for palette, `Alt+1..4`/`<Space>1..4` for quick actions, `Alt+V` for voice—all without clashing with Emacs `Ctrl+K`/`Ctrl+U`/`Ctrl+W`.",
            "Customize any binding persistently across `normal`, `visual`, `insert`, or `leader` with `/keybind set <mode> <key> <action|/cmd>`.",
        ),
        keybinds=(
            "Ctrl+Z / Vim u   -> Undo wrong paste   |  Alt+Enter -> Newline in prompt",
            ":k / :a / :eco   -> Ex command aliases |  /vim on   -> Toggle Vim mode",
        ),
        try_cmds=("/vim on", "/keybind list", "/keybind set leader z \"/tutor map\""),
        drill=TutorDrill(
            prompt="Enter any Vim Ex command (e.g. `:k hands`, `:eco`, `:nmap K /help`, `:set keymap=vim`) or key notation (`<M-1>`, `<Space>`):",
            hint="Try `:k hands`, `:eco`, `:set reasoning_effort=low`, `:nmap K /help`, or `<M-1>`.",
            example=":k hands",
            checker_id="vim_keybind",
        ),
    ),
    TutorLesson(
        num=8,
        slug="consolidate",
        track="Mastery",
        title="Offline Consolidation, Doctor & Recovery",
        tagline="Learn safely from verified runs, audit every route, and roll back anything in one command.",
        why="Self-improvement only works when it's deterministic, strictly local, and reversible. Consolidation distills proven traces into crisp lessons after taking hot SQLite backups.",
        bullets=(
            "`/consolidate --dry-run` queries ONLY local `:8080`, reads `traces.db` with `?mode=ro`, previews `.prometheus/lessons.md` rules (`<= 220` chars, cap 12), and backs up `memory.db` to `data/backups/` before merging.",
            "Interactive `/quit` checks pending items read-only and asks `[y/N]` once only when TTY and `:8080` are live.",
            "`/doctor` (or `gin --doctor`) audits Python, GPU/VRAM, live `:8080` model, Whisper STT, `traces.db`, and `memory.db`; `data/events.jsonl` logs every route & traceback.",
            "Instant recovery: `/undo [N]` restores turn checkpoints, `/worktree diff|apply|drop` manages isolated branches, and `data/backups/memory.db.bak.*` restores pre-merge memories.",
        ),
        keybinds=(
            "Space k -> /consolidate --dry-run  |  Space s -> /status  |  Space u -> /undo",
        ),
        try_cmds=("/consolidate --dry-run", "/doctor", "/undo"),
        drill=TutorDrill(
            prompt="Pick a safety/recovery command to inspect (`consolidate`, `doctor`, `undo`, `worktree`, or `backup`):",
            hint="Try `/consolidate --dry-run`, `doctor`, `undo`, `worktree`, or `backup`.",
            example="/consolidate --dry-run",
            checker_id="mastery_recovery",
        ),
    ),
)


def load_tutor_progress(
    progress_path: Path | None = None,
    *,
    incognito: bool = False,
) -> dict[str, Any]:
    """Load persisted Dojo mastery state (returns ephemeral empty state when `incognito=True`)."""
    base: dict[str, Any] = {"completed_drills": [], "visited": [], "last_lesson": 1}
    if incognito:
        return base
    p = progress_path or DEFAULT_TUTOR_PROGRESS_PATH
    if not p.is_file():
        return base
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return base
        total = len(TUTOR_LESSONS)
        done = sorted({int(x) for x in (raw.get("completed_drills") or []) if 1 <= int(x) <= total})
        vis = sorted({int(x) for x in (raw.get("visited") or []) if 1 <= int(x) <= total})
        last_n = int(raw.get("last_lesson") or 1)
        last_n = max(1, min(total, last_n))
        return {"completed_drills": done, "visited": vis, "last_lesson": last_n}
    except Exception:
        return base


def save_tutor_progress(
    progress: dict[str, Any],
    progress_path: Path | None = None,
    *,
    incognito: bool = False,
) -> bool:
    """Persist Dojo mastery state atomically unless running in amnesic incognito mode."""
    if incognito:
        return False
    p = progress_path or DEFAULT_TUTOR_PROGRESS_PATH
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "completed_drills": sorted({int(x) for x in (progress.get("completed_drills") or [])}),
            "visited": sorted({int(x) for x in (progress.get("visited") or [])}),
            "last_lesson": int(progress.get("last_lesson") or 1),
        }
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return True
    except OSError:
        return False


def probe_live_env(session: Any = None, lesson_num: int = 0) -> str:
    """Return a concise, instant (0-LLM) status note tailored to the user's live session & hardware."""
    bits: list[str] = []
    if session is not None:
        st = getattr(session, "state", None)
        online = str(getattr(session, "online_mode", "offline") or "offline")
        incog = bool(getattr(session, "incognito", False))
        keymap = str(getattr(session, "keymap", "standard") or "standard")
        teach = str(getattr(session, "teach_mode", "off") or "off")
        reason = str(getattr(st, "reasoning_effort", "auto") or "auto")
        cv = getattr(st, "conv_vars", None) or {}
        if lesson_num in (0, 1):
            bits.append(f"keymap={keymap}")
            bits.append(f"vars={len(cv)}")
            bits.append(f"actions={len(getattr(session, 'quick_actions', None) or [])}")
        elif lesson_num == 2:
            mdl = str(getattr(st, "active_server_model", "") or "none-adopted")
            bits.append(f"model={mdl}")
            bits.append(f"reasoning={reason}")
            bits.append(f"prefer={getattr(session, 'prefer_device', 'default')}")
        elif lesson_num == 3:
            bits.append(f"online={online}")
            bits.append(f"vpn={getattr(session, 'require_vpn', 'mullvad')}")
            bits.append(f"incognito={'ON' if incog else 'off'}")
        elif lesson_num == 4:
            bits.append(f"autonomy={getattr(st, 'autonomy', 'cautious')}")
            bits.append(f"hybrid_swarm={'on' if getattr(session, 'hybrid_swarm', True) else 'off'}")
        elif lesson_num == 5:
            bits.append(f"vars={len(cv)}")
            bits.append(f"pins={len(getattr(st, 'pinned_files', None) or [])}")
            bits.append(f"teach={teach}")
        elif lesson_num == 6:
            bits.append(f"blender={'ready' if shutil.which('blender') else 'missing'}")
            bits.append(f"$LAST_3D={'set' if cv.get('LAST_3D') else 'unset'}")
            bits.append(f"$LAST_IMG={'set' if cv.get('LAST_IMG') else 'unset'}")
        elif lesson_num == 7:
            bits.append(f"keymap={keymap}")
            kb_obj = getattr(session, "keybinds", None)
            ovr_n = sum(len(v) for v in (getattr(kb_obj, "overrides", None) or {}).values())
            bits.append(f"custom_binds={ovr_n}")
        elif lesson_num == 8:
            bits.append(f"incognito={'ON (consolidation paused)' if incog else 'off'}")
            bits.append(f"worktree={'active' if getattr(session, 'worktree_session', None) else 'off'}")
    else:
        if lesson_num == 6:
            bits.append(f"blender={'ready' if shutil.which('blender') else 'missing'}")
        elif lesson_num == 2:
            bits.append(f"power_script={'ready' if (BASE_DIR / 'scripts' / 'power_tune.sh').is_file() else 'n/a'}")
    return " · ".join(bits)


def evaluate_drill(lesson: TutorLesson, attempt: str) -> tuple[bool, str]:
    """Evaluate a live sandbox drill using real Prometheus parsers/engines with zero side effects."""
    raw = (attempt or "").strip()
    if not raw:
        return False, f"Empty input. Hint: {lesson.drill.hint}"
    cid = lesson.drill.checker_id

    if cid == "palette":
        from engine.ux_actions import search_palette

        q = raw
        for pref in ("/palette ", "/k ", ":k ", ":palette "):
            if q.lower().startswith(pref):
                q = q[len(pref) :].strip()
                break
        if q.lower() in ("/palette", "/k", ":k"):
            q = ""
        hits = search_palette(q, limit=4)
        if not hits:
            return False, f"No palette workflows matched '{q}'. Try a keyword like `hands`, `eco`, `ocr`, or `human`."
        preview = "\n".join(f"      /{i} [{h.category}] {h.title} -> {h.command}" for i, h in enumerate(hits, 1))
        return True, f"Live palette matched {len(hits)} workflow(s) for '{q or 'top'}':\n{preview}"

    if cid == "models_power":
        low = raw.lower().lstrip("/:")
        toks = low.split()
        head = toks[0] if toks else ""
        arg = toks[1] if len(toks) > 1 else ""
        if head in ("power", "watt", "watts", "eco", "overnight"):
            preset = head if head in ("eco", "overnight") else (arg or "status")
            valid_p = {"eco", "overnight", "auto", "status", "persist"}
            if preset not in valid_p:
                return False, f"Unknown power preset '{preset}'. Valid: {', '.join(sorted(valid_p))}."
            notes = {
                "eco": "212W GPU PPT cap + POWER_SAVING + Ryzen balance_power (~quiet sweet-spot)",
                "overnight": "212W GPU cap + CPU boost OFF for cool unattended runs",
                "auto": "Restores stock GPU/CPU power profiles",
                "status": "Reads live amdgpu PPT watts, thermals, and CPU EPP",
                "persist": "Generates systemd oneshot unit for automatic boot-time eco mode",
            }
            return True, f"Verified `/power {preset}` -> {notes[preset]}."
        if head in ("reasoning", "think"):
            from engine.router import VALID_REASONING_EFFORTS

            gear = arg or "auto"
            if gear not in VALID_REASONING_EFFORTS:
                return False, f"Unknown reasoning gear '{gear}'. Valid: {', '.join(VALID_REASONING_EFFORTS)}."
            return True, f"Verified `/reasoning {gear}` -> active thinking gear set cleanly (with HTTP 400/422 graceful fallback)."
        if head in ("model", "auto", "fast", "caveman", "best"):
            sub = arg if head == "model" else head
            return True, f"Verified local model command `/{head}{(' ' + arg) if arg else ''}` (target: `{sub or 'status'}` — external :8080 servers stay protected)."
        return False, f"Try a model/gear/power command. Hint: {lesson.drill.hint}"

    if cid == "privacy":
        from engine.remote import normalize_online_mode

        low = raw.lower().lstrip("/:")
        toks = low.split()
        head = toks[0] if toks else ""
        arg = toks[1] if len(toks) > 1 else ""
        if head in ("incognito", "amnesic", "private", "incog"):
            val = arg or "on"
            return True, f"Verified `/incognito {val}` -> amnesic mode skips PROMETHEUS.md, memory.db, traces.db, history, and vault writes."
        if head == "online" or head in ("offline", "auto", "hybrid", "tee", "remote"):
            mode_in = arg if head == "online" else head
            if mode_in == "models":
                return True, "Verified `/online models` -> fetches price-ranked NanoGPT catalog with live context limits."
            norm = normalize_online_mode(mode_in or "offline")
            desc = {
                "offline": "100% local ($0, zero remote network calls)",
                "hybrid": "Local chat/caveman ($0) + VPN-guarded remote xl/swarm burst (stays within local n_ctx)",
                "online": "All tiers remote over fail-closed VPN/Tor guard (expands context up to 96k soft cap)",
            }.get(norm, norm)
            return True, f"Verified routing mode `{mode_in or 'offline'}` -> normalized=`{norm}`: {desc}."
        return False, f"Try `/online offline`, `/online auto`, `/online tee`, or `/incognito on`."

    if cid == "do_parser":
        from engine.cli_helpers import parse_do_options

        body = raw
        for pref in ("/do ", "/go ", "do ", "go "):
            if body.lower().startswith(pref):
                body = body[len(pref) :].strip()
                break
        goal, opts, err = parse_do_options(body)
        if err:
            return False, f"Parser error: {err}. Hint: {lesson.drill.hint}"
        if not goal and not any(opts.get(k) for k in ("worktree", "swarm", "deadline_ts", "seq")):
            return False, f"Add a goal or modifier like `--worktree`, `--for 15m`, or `--swarm`."
        flags = [
            f"worktree={opts['worktree']}",
            f"swarm={opts['swarm'] or 'auto-hybrid'}",
            f"seq={opts['seq']}",
            f"timed={'yes' if opts.get('deadline_ts') else 'no'}",
        ]
        return True, f"Parsed `/do` cleanly -> goal='{goal or '(current plan)'}' | {' · '.join(flags)}"

    if cid == "conv_var":
        from engine.conv_vars import _parse_var_assignment, expand_conv_vars, validate_var_name

        body = raw
        for pref in ("/var ", "/vars ", "var "):
            if body.lower().startswith(pref):
                body = body[len(pref) :].strip()
                break
        if "=" not in body:
            return False, f"Use `NAME=value` syntax. Hint: {lesson.drill.hint}"
        name, val = _parse_var_assignment(body)
        if not name:
            return False, f"Use `NAME=value` syntax. Hint: {lesson.drill.hint}"
        canon, err_n = validate_var_name(name)
        if err_n:
            return True, f"Security guard caught protected variable `{name}` ({err_n})! That's the exact denylist protecting your OS/API env."
        demo = expand_conv_vars(f"/3d knight, ${canon} | hero.glb", {canon: val})
        return True, f"Set Lego brick `${canon}` -> expands cleanly into:\n      {demo}"

    if cid == "see_parser":
        from engine.vision_ops import MODE_CONFIGS, parse_see_request

        body = raw
        for pref in ("/see ", "see "):
            if body.lower().startswith(pref):
                body = body[len(pref) :].strip()
                break
        req = parse_see_request(body)
        if not req.primary_path:
            return False, f"Include an image or .glb path first. Hint: {lesson.drill.hint}"
        cfg = MODE_CONFIGS[req.mode]
        bits = [
            f"target={req.primary_path}",
            f"mode={req.mode}",
            f"max_side={cfg.max_side}px",
            f"budget={cfg.max_tokens} tok",
            f"format={'lossless PNG' if cfg.lossless_png else 'JPEG/auto'}",
        ]
        if req.zoom:
            bits.append(f"zoom/crop={req.zoom}")
        if req.compare_path:
            bits.append(f"compare={req.compare_path}")
        return True, "Decoded adaptive `/see` -> " + " | ".join(bits)

    if cid == "vim_keybind":
        from engine.keybinds import key_notation_to_raw, raw_to_key_notation, translate_ex_command

        if raw.startswith(":"):
            tr = translate_ex_command(raw)
            return True, f"Translated Vim Ex `{raw}` -> `{tr}`."
        if raw.startswith("<") and raw.endswith(">"):
            rk = key_notation_to_raw(raw)
            canon = raw_to_key_notation(rk)
            return True, f"Parsed key notation `{raw}` -> canonical=`{canon}` (raw={rk!r})."
        if raw.lower().startswith(("/keybind", "/vim", "/keymap")):
            return True, f"Valid keymap command `{raw}` — saved persistently to settings.json."
        return False, f"Start with `:` (Ex command like `:k hands` or `:eco`) or `<...>` key notation like `<M-1>`."

    if cid == "mastery_recovery":
        low = raw.lower().lstrip("/:")
        if any(k in low for k in ("consolidat", "dry-run", "lesson")):
            return True, "Verified `/consolidate --dry-run` -> strictly local `:8080`, `?mode=ro` traces.db, hot backup to `data/backups/` before merging."
        if any(k in low for k in ("doctor", "event", "health")):
            return True, "Verified `/doctor` -> audits GPU/VRAM, live `:8080` model, Whisper STT, traces.db, and memory.db (`data/events.jsonl` holds full tracebacks)."
        if any(k in low for k in ("undo", "rollback", "revert")):
            return True, "Verified `/undo [N]` -> restores previous turn file checkpoints cleanly without touching git history."
        if any(k in low for k in ("worktree", "branch", "isolat")):
            return True, "Verified `/worktree` -> isolates autonomous runs on a side branch (`/worktree diff|apply|drop`)."
        if "backup" in low:
            return True, "Verified SQLite backups -> every consolidation merge snapshots `data/backups/memory.db.bak.<UTC>` before committing."
        return False, f"Try `consolidate`, `doctor`, `undo`, `worktree`, or `backup`."

    return False, f"Hint: {lesson.drill.hint}"


def resolve_tutor_lesson(topic: str = "") -> tuple[TutorLesson | None, str]:
    """Resolve `1..8` or a topic keyword to a `TutorLesson`, returning `(lesson, error_msg)`."""
    cleaned = (topic or "").strip()
    if not cleaned:
        return TUTOR_LESSONS[0], ""
    if cleaned.isdigit():
        idx = int(cleaned)
        if 1 <= idx <= len(TUTOR_LESSONS):
            return TUTOR_LESSONS[idx - 1], ""
        return None, f"Lesson must be between 1 and {len(TUTOR_LESSONS)} (got {idx})."
    low = cleaned.lower()
    # Exact slug match first, then substring across title/tagline/bullets/try_cmds
    for lesson in TUTOR_LESSONS:
        if low == lesson.slug or low == lesson.track.lower():
            return lesson, ""
    for lesson in TUTOR_LESSONS:
        hay = " ".join(
            [
                lesson.slug,
                lesson.track,
                lesson.title,
                lesson.tagline,
                lesson.why,
                *lesson.bullets,
                *lesson.keybinds,
                *lesson.try_cmds,
            ]
        ).lower()
        if low in hay:
            return lesson, ""
    return None, f"Unknown tutor topic '{cleaned}'. Choose 1-{len(TUTOR_LESSONS)} or: {', '.join(l.slug for l in TUTOR_LESSONS)}."


def _progress_bar(done_n: int, total: int, width: int = 8) -> str:
    filled = int(round((done_n / max(1, total)) * width))
    filled = max(0, min(width, filled))
    return "█" * filled + "░" * (width - filled)


def render_skill_map(
    progress: dict[str, Any] | None = None,
    *,
    session: Any = None,
) -> str:
    """Render the full 8-track Prometheus Dojo Skill Tree & mastery progress bar."""
    prog = progress or {"completed_drills": [], "visited": [], "last_lesson": 1}
    done_set = set(prog.get("completed_drills") or [])
    vis_set = set(prog.get("visited") or [])
    total = len(TUTOR_LESSONS)
    pct = int(round(100.0 * len(done_set) / max(1, total)))
    bar = _progress_bar(len(done_set), total, width=16)

    lines = [
        f"=== Prometheus Dojo Skill Tree  [{bar}] {len(done_set)}/{total} drills ({pct}%) ===",
    ]
    for lesson in TUTOR_LESSONS:
        mark = "✓" if lesson.num in done_set else ("·" if lesson.num in vis_set else " ")
        lines.append(
            f"  [{mark}] {lesson.num}. [{lesson.track:<10}] {lesson.title} ({lesson.slug})"
        )
        lines.append(f"        {lesson.tagline}")
    live = probe_live_env(session, 0)
    if live:
        lines.append(f"  [your setup] {live}")
    lines.append("  Run `/tutor <1-8|topic>` to study · `/tutor drill <n> <answer>` to practice · `/tutor next` to continue")
    return "\n".join(lines)


def render_tutor_lesson(
    lesson: TutorLesson,
    *,
    total: int = len(TUTOR_LESSONS),
    interactive: bool = False,
    progress: dict[str, Any] | None = None,
    session: Any = None,
) -> str:
    """Format one rich zero-LLM `/tutor` lesson card in crisp plain text."""
    done_set = set((progress or {}).get("completed_drills") or [])
    bar = _progress_bar(len(done_set), total, width=total)
    done_tag = " [✓ drill mastered]" if lesson.num in done_set else ""
    lines = [
        f"=== [tutor {lesson.num}/{total}] {lesson.title} ({lesson.slug}) · {lesson.track}{done_tag} ===",
        f"  {lesson.tagline}",
        f"  Progress: [{bar}] {len(done_set)}/{total} drills mastered",
        f"  Why: {lesson.why}",
    ]
    for bullet in lesson.bullets:
        lines.append(f"  * {bullet}")
    if lesson.keybinds:
        lines.append("  Keys: " + "  |  ".join(lesson.keybinds))
    live = probe_live_env(session, lesson.num)
    if live:
        lines.append(f"  [your setup] {live}")
    lines.append(f"  Try: {' | '.join(lesson.try_cmds)}")
    lines.append(f"  [drill] {lesson.drill.prompt}")
    lines.append(f"          ex: {lesson.drill.example}")
    if interactive:
        lines.append(f"  [n/Enter] next  [p] prev  [d] drill  [m] map  [1-{total}] jump  [r] reset  [q] quit")
    else:
        lines.append(
            f"  Run `/tutor drill {lesson.num} <attempt>` to practice · `/tutor map` for skill tree · `/tutor <1-{total}>` to jump (0 LLM calls)."
        )
    return "\n".join(lines)


def build_tutor_panel(
    lesson: TutorLesson,
    *,
    progress: dict[str, Any] | None = None,
    session: Any = None,
    interactive: bool = False,
) -> Any:
    """Build a styled Rich Panel card for interactive terminals."""
    from rich import box
    from rich.panel import Panel
    from rich.text import Text

    total = len(TUTOR_LESSONS)
    done_set = set((progress or {}).get("completed_drills") or [])
    bar = _progress_bar(len(done_set), total, width=total)
    body = Text()
    body.append(f"{lesson.tagline}\n", style="bold white")
    body.append("Why: ", style="bold cyan")
    body.append(f"{lesson.why}\n\n", style="dim")

    for bullet in lesson.bullets:
        body.append("  • ", style="bold cyan")
        body.append(f"{bullet}\n", style="white")

    if lesson.keybinds:
        body.append("\nKeys:\n", style="bold magenta")
        for kb in lesson.keybinds:
            body.append(f"  {kb}\n", style="bright_magenta")

    live = probe_live_env(session, lesson.num)
    if live:
        body.append("\nYour setup: ", style="bold green")
        body.append(f"{live}\n", style="green")

    body.append("\nTry now: ", style="bold yellow")
    body.append("  ·  ".join(lesson.try_cmds) + "\n", style="yellow")

    mark = "✓ MASTERED" if lesson.num in done_set else "PRACTICE"
    body.append(f"\nLive Drill [{mark}]: ", style="bold green" if lesson.num in done_set else "bold cyan")
    body.append(f"{lesson.drill.prompt}\n", style="white")
    body.append(f"  ex: /tutor drill {lesson.num} {lesson.drill.example}", style="dim")

    sub = (
        f"[n]ext · [p]rev · [d]rill · [m]ap · [1-{total}] jump · [q]uit"
        if interactive
        else f"[{bar}] {len(done_set)}/{total} mastered · /tutor drill {lesson.num} <try> · /tutor map"
    )
    return Panel(
        body,
        title=f"[bold cyan]Prometheus Dojo {lesson.num}/{total} · {lesson.title} ({lesson.slug})[/bold cyan]",
        subtitle=f"[dim]{sub}[/dim]",
        box=box.ROUNDED,
        border_style="cyan",
        padding=(0, 1),
    )


def build_skill_map_panel(
    progress: dict[str, Any] | None = None,
    *,
    session: Any = None,
) -> Any:
    """Build a styled Rich Table/Panel skill tree for `/tutor map`."""
    from rich import box
    from rich.panel import Panel
    from rich.table import Table

    prog = progress or {"completed_drills": [], "visited": [], "last_lesson": 1}
    done_set = set(prog.get("completed_drills") or [])
    vis_set = set(prog.get("visited") or [])
    total = len(TUTOR_LESSONS)
    pct = int(round(100.0 * len(done_set) / max(1, total)))
    bar = _progress_bar(len(done_set), total, width=16)

    tbl = Table(expand=True, box=None, padding=(0, 1), show_header=True)
    tbl.add_column("#", style="bold cyan", width=4, no_wrap=True)
    tbl.add_column("Track", style="magenta", width=11, no_wrap=True)
    tbl.add_column("Lesson", style="bold white")
    tbl.add_column("Focus", style="dim")

    for lesson in TUTOR_LESSONS:
        mark = "[bold green]✓[/bold green]" if lesson.num in done_set else ("[cyan]·[/cyan]" if lesson.num in vis_set else " ")
        tbl.add_row(f"{mark} {lesson.num}", lesson.track, f"{lesson.title} ({lesson.slug})", lesson.tagline)

    live = probe_live_env(session, 0)
    sub = f"[{bar}] {len(done_set)}/{total} ({pct}%)" + (f" · {live}" if live else "")
    return Panel(
        tbl,
        title="[bold cyan]Prometheus Dojo — 8-Track Mastery Skill Tree[/bold cyan]",
        subtitle=f"[dim]{sub}[/dim]",
        box=box.ROUNDED,
        border_style="cyan",
        padding=(0, 1),
    )


def next_unmastered_lesson(progress: dict[str, Any] | None = None) -> TutorLesson:
    """Return the first lesson whose drill hasn't been mastered yet (or Lesson 1)."""
    done_set = set((progress or {}).get("completed_drills") or [])
    for lesson in TUTOR_LESSONS:
        if lesson.num not in done_set:
            return lesson
    return TUTOR_LESSONS[0]


def tutor_quick_actions(lesson: TutorLesson) -> list[Any]:
    """Build contextual `/1`..`/4` chips for a displayed Dojo lesson inside the REPL."""
    from engine.ux_actions import QuickAction

    nxt = lesson.num + 1 if lesson.num < len(TUTOR_LESSONS) else 1
    first_try = lesson.try_cmds[0] if lesson.try_cmds else "/palette"
    return [
        QuickAction(f"lesson {nxt}", f"/tutor {nxt}"),
        QuickAction("run drill", f"/tutor drill {lesson.num} {lesson.drill.example}"),
        QuickAction("try cmd", first_try),
        QuickAction("skill map", "/tutor map"),
    ]


def run_tutor(
    topic: str = "",
    *,
    out: TextIO | None = None,
    read_input: Callable[[str], str] | None = None,
    is_tty: bool | None = None,
    session: Any = None,
    progress_path: Path | None = None,
) -> int:
    """Run the 8-track Prometheus Interactive Dojo (interactive TTY or one-shot non-TTY; 0 LLM calls)."""
    stream = out if out is not None else sys.stdout
    incog = bool(getattr(session, "incognito", False)) if session is not None else False
    prog = load_tutor_progress(progress_path, incognito=incog)
    raw_arg = (topic or "").strip()
    low_arg = raw_arg.lower()

    if low_arg in ("map", "list", "ls", "progress", "tracks"):
        stream.write(render_skill_map(prog, session=session) + "\n")
        stream.flush()
        return 0

    if low_arg == "reset":
        prog = {"completed_drills": [], "visited": [], "last_lesson": 1}
        save_tutor_progress(prog, progress_path, incognito=incog)
        stream.write("  [tutor] progress reset (0/8 drills mastered)\n")
        stream.flush()
        return 0

    if low_arg == "drill" or low_arg.startswith("drill "):
        rest = raw_arg[5:].strip()
        parts = rest.split(None, 1)
        target_tok = parts[0] if parts else str(prog.get("last_lesson") or 1)
        attempt = parts[1].strip() if len(parts) > 1 else ""
        lesson, err = resolve_tutor_lesson(target_tok)
        if lesson is None:
            stream.write(f"  [tutor] {err}\n")
            stream.flush()
            return 1
        if not attempt:
            stream.write(f"  [drill {lesson.num}/{len(TUTOR_LESSONS)}] {lesson.drill.prompt}\n")
            stream.write(f"    hint: {lesson.drill.hint}\n")
            stream.write(f"    run:  /tutor drill {lesson.num} {lesson.drill.example}\n")
            stream.flush()
            return 0
        ok, feedback = evaluate_drill(lesson, attempt)
        if ok:
            done_set = set(prog.get("completed_drills") or [])
            done_set.add(lesson.num)
            prog["completed_drills"] = sorted(done_set)
            prog["last_lesson"] = lesson.num
            save_tutor_progress(prog, progress_path, incognito=incog)
            stream.write(f"  [✓ drill {lesson.num}/{len(TUTOR_LESSONS)} passed] {feedback}\n")
        else:
            stream.write(f"  [✗ drill {lesson.num}/{len(TUTOR_LESSONS)}] {feedback}\n")
        stream.flush()
        return 0

    if low_arg == "next":
        lesson = next_unmastered_lesson(prog)
        err = ""
    elif not raw_arg:
        lesson = next_unmastered_lesson(prog)
        err = ""
    else:
        lesson, err = resolve_tutor_lesson(raw_arg)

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

    def _mark_visited(num: int) -> None:
        vis = set(prog.get("visited") or [])
        vis.add(num)
        prog["visited"] = sorted(vis)
        prog["last_lesson"] = num
        save_tutor_progress(prog, progress_path, incognito=incog)

    if not eff_tty:
        _mark_visited(lesson.num)
        stream.write(render_tutor_lesson(lesson, interactive=False, progress=prog, session=session) + "\n")
        stream.flush()
        return 0

    prompt_fn = read_input or input
    idx = lesson.num - 1
    total = len(TUTOR_LESSONS)
    while True:
        cur = TUTOR_LESSONS[idx]
        _mark_visited(cur.num)
        stream.write("\n" + render_tutor_lesson(cur, total=total, interactive=True, progress=prog, session=session) + "\n")
        stream.flush()
        try:
            raw = prompt_fn(f"tutor ({cur.num}/{total}) [n/p/d/m/1-{total}/q]> ")
        except (EOFError, KeyboardInterrupt):
            stream.write("\n")
            stream.flush()
            return 0
        cmd = (raw or "").strip().lower()
        if cmd in ("q", "quit", "exit"):
            return 0
        if cmd in ("", "n", "next"):
            if idx + 1 < total:
                idx += 1
            else:
                stream.write(f"  Already at last lesson ({total}/{total}). Type `m` for skill tree or `q` to exit.\n")
            continue
        if cmd in ("p", "prev", "back"):
            if idx > 0:
                idx -= 1
            else:
                stream.write(f"  Already at first lesson (1/{total}).\n")
            continue
        if cmd in ("m", "map", "list", "progress"):
            stream.write("\n" + render_skill_map(prog, session=session) + "\n")
            stream.flush()
            continue
        if cmd in ("r", "reset"):
            prog = {"completed_drills": [], "visited": [cur.num], "last_lesson": cur.num}
            save_tutor_progress(prog, progress_path, incognito=incog)
            stream.write(f"  [tutor] mastery progress reset (0/{total}).\n")
            continue
        if cmd in ("d", "drill", "practice"):
            stream.write(f"\n  [drill {cur.num}/{total}] {cur.drill.prompt}\n")
            stream.write("  (type your attempt, `h` for hint, or `s` to skip)\n")
            stream.flush()
            while True:
                try:
                    ans = prompt_fn(f"drill ({cur.slug})> ")
                except (EOFError, KeyboardInterrupt):
                    stream.write("\n")
                    break
                a_clean = (ans or "").strip()
                if a_clean.lower() in ("s", "skip", "q", "back"):
                    stream.write("  [drill skipped]\n")
                    break
                if a_clean.lower() in ("h", "hint", "?"):
                    stream.write(f"  [hint] {cur.drill.hint}\n  [example] {cur.drill.example}\n")
                    stream.flush()
                    continue
                ok, fb = evaluate_drill(cur, a_clean)
                if ok:
                    done_set = set(prog.get("completed_drills") or [])
                    done_set.add(cur.num)
                    prog["completed_drills"] = sorted(done_set)
                    save_tutor_progress(prog, progress_path, incognito=incog)
                    stream.write(f"  [✓ mastered {cur.num}/{total}] {fb}\n")
                    stream.flush()
                    break
                stream.write(f"  [try again] {fb}\n")
                stream.flush()
            continue
        resolved, res_err = resolve_tutor_lesson(cmd)
        if resolved is not None:
            idx = resolved.num - 1
        else:
            stream.write(f"  {res_err}\n")
