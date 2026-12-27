"""Game-inspired UX helpers: contextual `/1`..`/4` action chips and fuzzy intent command palette."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True, slots=True)
class QuickAction:
    """One contextual follow-up action bound to `/1`, `/2`, `/3`, `/4`."""

    label: str
    command: str
    hint: str = ""


@dataclass(frozen=True, slots=True)
class PaletteEntry:
    """One intent-first entry in the fuzzy command palette (`/palette`, `/k`, `Ctrl+G`, `Alt+P`)."""

    title: str
    command: str
    category: str
    keywords: str = ""
    run_immediately: bool = False


# Curated high-frequency workflows grouped by user intent so users never have to memorize flags.
PALETTE_WORKFLOWS: tuple[PaletteEntry, ...] = (
    # 3D & Creative
    PaletteEntry(
        title="Create rigged 3D human character (MPFB2 + AI paint)",
        command="/3d <character prompt> | assets/hero.glb | human",
        category="3D",
        keywords="3d human character rigged hands face mpfb2 tpose apose avatar",
    ),
    PaletteEntry(
        title="Create HQ full-body 3D hero (multi-ROI + 5-finger hands)",
        command="/3d <hero prompt> | assets/hero.glb | hero+hands",
        category="3D",
        keywords="3d hero armor knight graft hands high quality multi-roi",
    ),
    PaletteEntry(
        title="Create 3D prop / weapon / object",
        command="/3d <prop prompt> | assets/prop.glb | prop",
        category="3D",
        keywords="3d prop weapon sword object furniture glb",
    ),
    PaletteEntry(
        title="Fast 3D draft preview",
        command="/3d <prompt> | assets/draft.glb | draft",
        category="3D",
        keywords="3d draft quick fast preview",
    ),
    PaletteEntry(
        title="One-time MPFB2 human studio setup",
        command="/3d setup-human",
        category="3D",
        keywords="3d setup mpfb2 blender install human",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Generate 2D concept image",
        command="/img <prompt> | assets/concept.png",
        category="2D",
        keywords="img image concept art texture sprite skybox tile",
    ),
    PaletteEntry(
        title="Remove image background cleanly (rmbg)",
        command="/img rmbg $LAST_IMG | assets/cutout.png",
        category="2D",
        keywords="img rmbg cutout transparent alpha background",
    ),
    # Adaptive Vision (/see)
    PaletteEntry(
        title="Inspect latest 3D hands closeup",
        command="/see $LAST_3D | detailed | zoom:hands | check fingers and wrists",
        category="Vision",
        keywords="see 3d hands fingers wrist closeup zoom inspect",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Inspect latest 3D face closeup",
        command="/see $LAST_3D | detailed | zoom:face | check face, eyes, and neck seam",
        category="Vision",
        keywords="see 3d face head eyes neck closeup zoom inspect",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Fast vision check on latest preview",
        command="/see $LAST_PREVIEW | fast",
        category="Vision",
        keywords="see fast quick preview check sanity",
        run_immediately=True,
    ),
    PaletteEntry(
        title="OCR exact text / error log from screenshot",
        command="/see <screenshot.png> | ocr",
        category="Vision",
        keywords="see ocr text transcribe error screenshot code",
    ),
    PaletteEntry(
        title="Audit web/UI screenshot for layout bugs",
        command="/see <screenshot.png> | ui",
        category="Vision",
        keywords="see ui web layout audit screenshot overlap blank",
    ),
    PaletteEntry(
        title="Compare two images or 3D renders side-by-side",
        command="/see <before.png> | compare:<after.png> | what changed?",
        category="Vision",
        keywords="see diff compare before after side by side",
    ),
    PaletteEntry(
        title="Instant 0-LLM image metadata & blank check",
        command="/see $LAST_PREVIEW | meta",
        category="Vision",
        keywords="see meta stats blank dimensions alpha instant",
        run_immediately=True,
    ),
    # Lego Bricks & Context
    PaletteEntry(
        title="Set reusable $STYLE art-direction Lego brick",
        command="/var STYLE=",
        category="Context",
        keywords="var lego brick style art direction consistent palette env",
    ),
    PaletteEntry(
        title="List active conversation $VAR Lego bricks",
        command="/var",
        category="Context",
        keywords="var list env bricks last_3d last_img",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Inspect token budget & KV cache hit ratio",
        command="/context",
        category="Context",
        keywords="context tokens cost budget kv cache compact",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Generate / view AST codebase map",
        command="/codemap",
        category="Context",
        keywords="codemap mapgen architecture modules graph",
        run_immediately=True,
    ),
    # Coding, Planning & Swarm
    PaletteEntry(
        title="Plan & execute a goal end-to-end (/do)",
        command="/do ",
        category="Code",
        keywords="do go plan execute autonomous build fix",
    ),
    PaletteEntry(
        title="Run /do in isolated git worktree with timer",
        command="/do --worktree --for 20m ",
        category="Code",
        keywords="do worktree timer polish loop isolated safe",
    ),
    PaletteEntry(
        title="Parallel swarm execution (/swarm)",
        command="/swarm ",
        category="Code",
        keywords="swarm parallel waves race multi agent",
    ),
    PaletteEntry(
        title="Toggle Teaching Lens (brief / deep / off)",
        command="/teach brief",
        category="Learn",
        keywords="teach learn explain coach mentor brief deep",
        run_immediately=True,
    ),
    # Hardware, Power & Privacy
    PaletteEntry(
        title="Apply Linux 212W Eco Power sweet-spot",
        command="/power eco",
        category="System",
        keywords="power eco watt gpu cpu quiet efficiency",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Check live GPU/CPU wattage & thermals",
        command="/power status",
        category="System",
        keywords="power watt status temperature gpu cpu",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Toggle Amnesic Incognito mode (zero trace)",
        command="/incognito on",
        category="Privacy",
        keywords="incognito amnesic private scratch ephemeral no history",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Switch online routing (offline / auto / remote)",
        command="/online status",
        category="Privacy",
        keywords="online offline hybrid remote nanogpt vpn mullvad tee",
        run_immediately=True,
    ),
    PaletteEntry(
        title="List price-ranked online models",
        command="/online models",
        category="Privacy",
        keywords="online models price cheap nanogpt catalog context",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Run stack health check (/doctor)",
        command="/doctor",
        category="System",
        keywords="doctor health check gpu model whisper traces memory",
        run_immediately=True,
    ),
)


def _display_ref(path: str, var_fallback: str) -> str:
    clean = (path or "").strip()
    if clean and " " not in clean:
        return clean
    return var_fallback


def actions_for_3d(glb_path: str = "", preview_path: str = "") -> list[QuickAction]:
    """Build contextual `/1`..`/4` chips right after a `/3d` build completes."""
    glb_ref = _display_ref(glb_path, "$LAST_3D")
    prev_ref = _display_ref(preview_path, "$LAST_PREVIEW")
    return [
        QuickAction("zoom face", f"/see {glb_ref} | detailed | zoom:face | check face, eyes, and neck seam"),
        QuickAction("zoom hands", f"/see {glb_ref} | detailed | zoom:hands | check finger separation and wrist seam"),
        QuickAction("3d critique", f"/see {glb_ref} | 3d"),
        QuickAction("open preview", f"/open {prev_ref}"),
    ]


def actions_for_img(img_path: str = "") -> list[QuickAction]:
    """Build contextual `/1`..`/4` chips right after a `/img` generation/edit completes."""
    ref = _display_ref(img_path, "$LAST_IMG")
    stem = Path(img_path).stem if img_path else "asset"
    return [
        QuickAction("3d human", f"/3d character from reference | assets/{stem}_human.glb | img:{ref} | human"),
        QuickAction("3d prop", f"/3d object from reference | assets/{stem}.glb | img:{ref} | prop"),
        QuickAction("rmbg cutout", f"/img rmbg {ref} | assets/{stem}_cutout.png"),
        QuickAction("fast see", f"/see {ref} | fast"),
    ]


def actions_for_see(target_path: str = "", *, mode: str = "auto") -> list[QuickAction]:
    """Build contextual `/1`..`/4` chips right after `/see` finishes."""
    ref = _display_ref(target_path, "$LAST_PREVIEW")
    is_mesh = Path(target_path).suffix.lower() in (".glb", ".gltf", ".obj", ".stl") if target_path else False
    if is_mesh:
        return [
            QuickAction("zoom hands", f"/see {ref} | detailed | zoom:hands"),
            QuickAction("zoom face", f"/see {ref} | detailed | zoom:face"),
            QuickAction("full 3d", f"/see {ref} | 3d"),
            QuickAction("open preview", "/open $LAST_PREVIEW"),
        ]
    out: list[QuickAction] = []
    if mode != "detailed":
        out.append(QuickAction("detailed", f"/see {ref} | detailed"))
    if mode != "ocr":
        out.append(QuickAction("ocr text", f"/see {ref} | ocr"))
    if mode != "meta":
        out.append(QuickAction("meta stats", f"/see {ref} | meta"))
    out.append(QuickAction("open file", f"/open {ref}"))
    return out[:4]


def actions_for_plan() -> list[QuickAction]:
    """Build contextual `/1`..`/4` chips right after `/plan` creates a plan."""
    return [
        QuickAction("exec next", "/exec"),
        QuickAction("exec loop", "/exec loop"),
        QuickAction("swarm", "/swarm"),
        QuickAction("cancel plan", "/cancel"),
    ]


def actions_for_diff() -> list[QuickAction]:
    """Build contextual `/1`..`/4` chips right after `/diff`."""
    return [
        QuickAction("commit", "/commit"),
        QuickAction("undo last", "/undo"),
        QuickAction("status", "/status"),
        QuickAction("context", "/context"),
    ]


def actions_for_do() -> list[QuickAction]:
    """Build contextual `/1`..`/4` chips right after `/do` finishes."""
    return [
        QuickAction("show diff", "/diff"),
        QuickAction("commit", "/commit"),
        QuickAction("undo last", "/undo"),
        QuickAction("status", "/status"),
    ]


def set_session_actions(session: Any, actions: Sequence[QuickAction]) -> list[QuickAction]:
    """Store up to 9 contextual actions on `session.quick_actions` and return the saved list."""
    clean = [a for a in actions if a.label.strip() and a.command.strip()][:9]
    try:
        session.quick_actions = clean
    except Exception:
        pass
    return clean


def format_action_bar(actions: Sequence[QuickAction]) -> str:
    """Format a compact 1-line game-style quick-action strip (`[next] /1 ... · /2 ...`)."""
    if not actions:
        return ""
    chips = [f"/{idx} {act.label}" for idx, act in enumerate(actions[:6], 1)]
    return "  [next] " + " · ".join(chips)


def emit_session_actions(session: Any, actions: Sequence[QuickAction]) -> list[QuickAction]:
    """Save contextual actions on `session` and print the compact `/1..4` chip bar."""
    saved = set_session_actions(session, actions)
    bar = format_action_bar(saved)
    if bar and hasattr(session, "_println"):
        session._println(bar)
    return saved


def resolve_quick_action(session: Any, slot_token: str) -> QuickAction | None:
    """Resolve `/1`..`/9` or `'1'`..`'9'` against `session.quick_actions`."""
    raw = (slot_token or "").strip().lstrip("/")
    if not raw.isdigit():
        return None
    idx = int(raw)
    actions: list[QuickAction] = list(getattr(session, "quick_actions", None) or [])
    if 1 <= idx <= len(actions):
        return actions[idx - 1]
    return None


def _all_palette_entries() -> list[PaletteEntry]:
    """Combine curated intent workflows with all registered slash commands from cmd_registry."""
    from engine.cmd_registry import SLASH_CMD_SPECS

    entries: list[PaletteEntry] = list(PALETTE_WORKFLOWS)
    seen_cmds = {e.command.strip().lower() for e in entries}
    for spec in SLASH_CMD_SPECS:
        cmd = spec.name
        if cmd.lower() in seen_cmds:
            continue
        seen_cmds.add(cmd.lower())
        desc = (spec.help_desc or spec.summary or "").strip()
        kw = " ".join([spec.name, spec.group, *spec.aliases, *spec.subcommands, desc])
        entries.append(
            PaletteEntry(
                title=f"{cmd} — {desc}" if desc else cmd,
                command=cmd,
                category=spec.group or "Cmd",
                keywords=kw,
                run_immediately=(not spec.subcommands and spec.name in ("/status", "/diff", "/doctor", "/context", "/clear", "/new", "/compact")),
            )
        )
    return entries


def search_palette(query: str = "", *, limit: int = 8) -> list[PaletteEntry]:
    """Fuzzy multi-token search across curated intent workflows and all slash commands."""
    entries = _all_palette_entries()
    q = (query or "").strip().lower()
    if not q:
        return list(PALETTE_WORKFLOWS[: max(1, limit)])

    tokens = [t for t in q.split() if t]
    scored: list[tuple[int, int, PaletteEntry]] = []
    for idx, ent in enumerate(entries):
        title_l = ent.title.lower()
        cmd_l = ent.command.lower()
        cat_l = ent.category.lower()
        kw_l = ent.keywords.lower()
        hay = f"{title_l} {cmd_l} {cat_l} {kw_l}"

        score = 0
        matched_all = True
        for tok in tokens:
            if tok in cmd_l:
                score += 40
            elif tok in title_l:
                score += 32
            elif tok in cat_l:
                score += 24
            elif tok in kw_l:
                score += 18
            else:
                # Subsequence fuzzy match (e.g. "zmh" -> "zoom:hands")
                pos = 0
                for ch in tok:
                    nxt = hay.find(ch, pos)
                    if nxt == -1:
                        matched_all = False
                        break
                    pos = nxt + 1
                if matched_all:
                    score += 6
        if not matched_all or score <= 0:
            continue
        # Slightly boost curated workflows over generic command rows.
        if idx < len(PALETTE_WORKFLOWS):
            score += 10
        scored.append((score, -idx, ent))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [ent for _, _, ent in scored[: max(1, limit)]]


def complete_palette_with_hints(query: str = "", *, limit: int = 10) -> list[tuple[str, str]]:
    """Return `(command, "[Cat] Title")` pairs for live floating TUI completion under `/k` / `/palette`."""
    hits = search_palette(query, limit=limit)
    out: list[tuple[str, str]] = []
    for ent in hits:
        hint = f"[{ent.category}] {ent.title}"
        if len(hint) > 54:
            hint = hint[:51] + "..."
        out.append((ent.command, hint))
    return out
