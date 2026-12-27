"""Game-inspired UX helpers: philosophy-aware contextual `/1`..`/4` action chips and fuzzy intent palette."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True, slots=True)
class QuickAction:
    """One contextual follow-up action bound to `/1`..`/9` (also `Alt+1..4` and Vim `<Space>1..4`)."""

    label: str
    command: str
    hint: str = ""


@dataclass(frozen=True, slots=True)
class PaletteEntry:
    """One intent-first entry in the fuzzy command palette (`/palette`, `/k`, `Alt+P`, `Ctrl+G`, `Space Space`)."""

    title: str
    command: str
    category: str
    keywords: str = ""
    run_immediately: bool = False


# Curated intent workflows aligned with Prometheus's 5 command groups and local-first philosophy.
PALETTE_WORKFLOWS: tuple[PaletteEntry, ...] = (
    # Plan & Exec
    PaletteEntry(
        title="Plan & execute a goal end-to-end (/do)",
        command="/do ",
        category="Plan",
        keywords="do go plan execute autonomous build fix",
    ),
    PaletteEntry(
        title="Run /do in isolated git worktree with timer",
        command="/do --worktree --for 20m ",
        category="Plan",
        keywords="do worktree timer polish loop isolated safe branch",
    ),
    PaletteEntry(
        title="Parallel swarm execution (/swarm)",
        command="/swarm ",
        category="Plan",
        keywords="swarm parallel waves race multi agent",
    ),
    PaletteEntry(
        title="Inspect git diff or commit changes",
        command="/diff",
        category="Plan",
        keywords="diff git status changes review patch commit",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Rollback last turn checkpoint (/undo)",
        command="/undo",
        category="Plan",
        keywords="undo rollback revert checkpoint restore",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Manage isolated git worktree sandbox",
        command="/worktree status",
        category="Plan",
        keywords="worktree sandbox branch isolate diff apply drop",
        run_immediately=True,
    ),
    # Modes & Media (3D, 2D, Vision, Voice)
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
    PaletteEntry(
        title="Record voice prompt via local Whisper STT (Alt+V)",
        command="/voice",
        category="Media",
        keywords="voice speech stt whisper mic dictate audio",
        run_immediately=True,
    ),
    # Memory, Context & Lego Bricks
    PaletteEntry(
        title="Set reusable $STYLE art-direction Lego brick",
        command="/var STYLE=",
        category="Memory",
        keywords="var lego brick style art direction consistent palette env",
    ),
    PaletteEntry(
        title="List active conversation $VAR Lego bricks",
        command="/var",
        category="Memory",
        keywords="var list env bricks last_3d last_img",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Inspect token budget & KV cache hit ratio",
        command="/context",
        category="Memory",
        keywords="context tokens cost budget kv cache compact",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Preview offline local memory consolidation (--dry-run)",
        command="/consolidate --dry-run",
        category="Memory",
        keywords="consolidate lessons memory distill traces local offline",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Generate / view AST codebase map",
        command="/codemap",
        category="Memory",
        keywords="codemap mapgen architecture modules graph",
        run_immediately=True,
    ),
    PaletteEntry(
        title="E2EE passphrase vault status / sync",
        command="/vault status",
        category="Memory",
        keywords="vault encrypt sync backup e2ee passphrase",
        run_immediately=True,
    ),
    # Routing, Gears, Hardware & Privacy
    PaletteEntry(
        title="Return to 100% offline local mode ($0)",
        command="/online offline",
        category="Privacy",
        keywords="online offline local private zero cost",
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
        title="List price-ranked online models & context caps",
        command="/online models",
        category="Privacy",
        keywords="online models price cheap nanogpt catalog context",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Scan & link local GGUF models (/model scan)",
        command="/model scan",
        category="Routing",
        keywords="model gguf scan link llama-server mistral qwen local",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Adjust reasoning gear (auto / low / high / max / off)",
        command="/reasoning auto",
        category="Routing",
        keywords="reasoning think gear low high max off auto",
        run_immediately=True,
    ),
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
        title="Disable Amnesic Incognito (return to normal session)",
        command="/incognito off",
        category="Privacy",
        keywords="incognito off normal persistent exit private",
        run_immediately=True,
    ),
    # Session, Learning & Keybinds
    PaletteEntry(
        title="Open Prometheus Interactive Dojo (8-track skill tree & drills)",
        command="/tutor map",
        category="Learn",
        keywords="tutor dojo learn guide skill tree drill practice walkthrough",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Toggle Teaching Lens (brief / deep / off)",
        command="/teach brief",
        category="Learn",
        keywords="teach learn explain coach mentor brief deep",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Customize Vim / Insert / Leader keybindings",
        command="/keybind list",
        category="Session",
        keywords="keybind map bind vim shortcut leader alt ctrl",
        run_immediately=True,
    ),
    PaletteEntry(
        title="Toggle Vim modal editing (/vim)",
        command="/vim",
        category="Session",
        keywords="vim modal normal visual insert keymap",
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
    glb_ref = _display_ref(glb_path, "$LAST_3D")
    prev_ref = _display_ref(preview_path, "$LAST_PREVIEW")
    return [
        QuickAction("zoom face", f"/see {glb_ref} | detailed | zoom:face | check face, eyes, and neck seam"),
        QuickAction("zoom hands", f"/see {glb_ref} | detailed | zoom:hands | check finger separation and wrist seam"),
        QuickAction("3d critique", f"/see {glb_ref} | 3d"),
        QuickAction("open preview", f"/open {prev_ref}"),
    ]


def actions_for_img(img_path: str = "") -> list[QuickAction]:
    ref = _display_ref(img_path, "$LAST_IMG")
    stem = Path(img_path).stem if img_path else "asset"
    return [
        QuickAction("3d human", f"/3d character from reference | assets/{stem}_human.glb | img:{ref} | human"),
        QuickAction("3d prop", f"/3d object from reference | assets/{stem}.glb | img:{ref} | prop"),
        QuickAction("rmbg cutout", f"/img rmbg {ref} | assets/{stem}_cutout.png"),
        QuickAction("fast see", f"/see {ref} | fast"),
    ]


def actions_for_see(target_path: str = "", *, mode: str = "auto") -> list[QuickAction]:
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
    return [
        QuickAction("exec next", "/exec"),
        QuickAction("exec loop", "/exec loop"),
        QuickAction("swarm", "/swarm"),
        QuickAction("cancel plan", "/cancel"),
    ]


def actions_for_diff() -> list[QuickAction]:
    return [
        QuickAction("commit", "/commit"),
        QuickAction("undo last", "/undo"),
        QuickAction("status", "/status"),
        QuickAction("context", "/context"),
    ]


def actions_for_do() -> list[QuickAction]:
    return [
        QuickAction("show diff", "/diff"),
        QuickAction("commit", "/commit"),
        QuickAction("undo last", "/undo"),
        QuickAction("status", "/status"),
    ]


def build_contextual_actions(session: Any, kind: str, **ctx: Any) -> list[QuickAction]:
    """Philosophy-aware contextual `/1`..`/4` action generator covering all 5 Prometheus command groups."""
    k = (kind or "").strip().lower()
    incog = bool(getattr(session, "incognito", False))
    online_mode = str(getattr(session, "online_mode", "offline") or "offline").strip().lower()
    cv = getattr(getattr(session, "state", None), "conv_vars", None) or {}
    last_3d = str(cv.get("LAST_3D") or "")
    last_prev = str(cv.get("LAST_PREVIEW") or "")

    if k == "3d":
        return actions_for_3d(str(ctx.get("glb_path") or last_3d), str(ctx.get("preview_path") or last_prev))
    if k == "img":
        return actions_for_img(str(ctx.get("img_path") or cv.get("LAST_IMG") or ""))
    if k == "see":
        return actions_for_see(str(ctx.get("target_path") or ""), mode=str(ctx.get("mode") or "auto"))
    if k == "plan":
        return actions_for_plan()
    if k in ("do", "exec", "swarm"):
        return actions_for_do()
    if k == "diff":
        return actions_for_diff()
    if k == "commit":
        return [
            QuickAction("status", "/status"),
            QuickAction("diff", "/diff"),
            QuickAction("context", "/context"),
            QuickAction("palette", "/palette"),
        ]
    if k == "undo":
        return [
            QuickAction("show diff", "/diff"),
            QuickAction("status", "/status"),
            QuickAction("plan", "/plan"),
            QuickAction("palette", "/palette"),
        ]
    if k == "worktree":
        return [
            QuickAction("wt diff", "/worktree diff"),
            QuickAction("wt apply", "/worktree apply"),
            QuickAction("wt drop", "/worktree drop"),
            QuickAction("status", "/status"),
        ]
    if k == "online":
        if online_mode == "offline":
            return [
                QuickAction("auto (VPN)", "/online auto"),
                QuickAction("models", "/online models"),
                QuickAction("context", "/context"),
                QuickAction("doctor", "/doctor"),
            ]
        return [
            QuickAction("offline $0", "/online offline"),
            QuickAction("models", "/online models"),
            QuickAction("context", "/context"),
            QuickAction("status", "/status"),
        ]
    if k == "model":
        return [
            QuickAction("model scan", "/model scan"),
            QuickAction("auto tier", "/model auto"),
            QuickAction("best tier", "/model best"),
            QuickAction("doctor", "/doctor"),
        ]
    if k == "reasoning":
        return [
            QuickAction("auto", "/reasoning auto"),
            QuickAction("low", "/reasoning low"),
            QuickAction("high", "/reasoning high"),
            QuickAction("max", "/reasoning max"),
        ]
    if k == "power":
        return [
            QuickAction("eco 212W", "/power eco"),
            QuickAction("overnight", "/power overnight"),
            QuickAction("auto", "/power auto"),
            QuickAction("watt status", "/power status"),
        ]
    if k == "incognito":
        if incog:
            return [
                QuickAction("incognito off", "/incognito off"),
                QuickAction("status", "/status"),
                QuickAction("new scratch", "/new"),
                QuickAction("palette", "/palette"),
            ]
        return [
            QuickAction("incognito on", "/incognito on"),
            QuickAction("status", "/status"),
            QuickAction("context", "/context"),
            QuickAction("palette", "/palette"),
        ]
    if k == "context":
        out = [
            QuickAction("compact", "/compact"),
            QuickAction("pinned", "/pin ls"),
            QuickAction("vars", "/var"),
        ]
        if not incog:
            out.append(QuickAction("consolidate", "/consolidate --dry-run"))
        else:
            out.append(QuickAction("incognito off", "/incognito off"))
        return out
    if k == "consolidate":
        if bool(ctx.get("dry_run")):
            return [
                QuickAction("apply now", "/consolidate"),
                QuickAction("context", "/context"),
                QuickAction("doctor", "/doctor"),
                QuickAction("status", "/status"),
            ]
        return [
            QuickAction("context", "/context"),
            QuickAction("doctor", "/doctor"),
            QuickAction("status", "/status"),
            QuickAction("palette", "/palette"),
        ]
    if k == "var":
        out = [QuickAction("list vars", "/var")]
        if last_3d:
            out.append(QuickAction("see $LAST_3D", "/see $LAST_3D | fast"))
        elif last_prev:
            out.append(QuickAction("see preview", "/see $LAST_PREVIEW | fast"))
        else:
            out.append(QuickAction("set $STYLE", "/var STYLE="))
        out.append(QuickAction("status", "/status"))
        out.append(QuickAction("clear vars", "/var clear"))
        return out
    if k == "pin":
        return [
            QuickAction("list pins", "/pin ls"),
            QuickAction("context", "/context"),
            QuickAction("codemap", "/codemap"),
            QuickAction("clear pins", "/pin clear"),
        ]
    if k == "codemap":
        return [
            QuickAction("regen map", "/codemap --regen"),
            QuickAction("teach brief", "/teach brief"),
            QuickAction("context", "/context"),
            QuickAction("status", "/status"),
        ]
    if k == "teach":
        t_mode = str(getattr(session, "teach_mode", "off") or "off").strip().lower()
        return [
            QuickAction("teach deep" if t_mode == "brief" else "teach brief", "/teach deep" if t_mode == "brief" else "/teach brief"),
            QuickAction("teach off", "/teach off"),
            QuickAction("codemap", "/codemap"),
            QuickAction("tutor", "/tutor"),
        ]
    if k == "history":
        return [
            QuickAction("resume latest", "/resume latest"),
            QuickAction("status", "/status"),
            QuickAction("new chat", "/new"),
            QuickAction("palette", "/palette"),
        ]
    if k == "doctor":
        out = [
            QuickAction("model scan", "/model scan"),
            QuickAction("watt status", "/power status"),
        ]
        if not incog:
            out.append(QuickAction("consolidate", "/consolidate --dry-run"))
        else:
            out.append(QuickAction("incognito off", "/incognito off"))
        out.append(QuickAction("status", "/status"))
        return out
    if k == "vault":
        return [
            QuickAction("vault status", "/vault status"),
            QuickAction("vault sync", "/vault sync"),
            QuickAction("status", "/status"),
            QuickAction("palette", "/palette"),
        ]
    if k == "keybind":
        return [
            QuickAction("vim toggle", "/vim"),
            QuickAction("list binds", "/keybind list"),
            QuickAction("actions", "/keybind actions"),
            QuickAction("palette", "/palette"),
        ]
    # Sensible default chips (e.g. /status when empty)
    default_out = [
        QuickAction("palette", "/palette"),
        QuickAction("context", "/context"),
        QuickAction("diff", "/diff"),
    ]
    if last_3d:
        default_out.insert(0, QuickAction("zoom hands", "/see $LAST_3D | detailed | zoom:hands"))
    else:
        default_out.append(QuickAction("doctor", "/doctor"))
    return default_out[:4]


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


def bind_contextual_actions(session: Any, kind: str, *, announce: bool = True, **ctx: Any) -> list[QuickAction]:
    """Compute philosophy-aware contextual actions for `kind`, store them on `session`, and optionally print `[next]`."""
    actions = build_contextual_actions(session, kind, **ctx)
    if announce:
        return emit_session_actions(session, actions)
    return set_session_actions(session, actions)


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


def search_palette(query: str = "", *, limit: int = 8, session: Any = None) -> list[PaletteEntry]:
    """Fuzzy multi-token search across curated workflows & commands, subtly tuned to live session state."""
    entries = _all_palette_entries()
    incog = bool(getattr(session, "incognito", False)) if session is not None else False
    online_mode = str(getattr(session, "online_mode", "offline") or "offline").strip().lower() if session is not None else "offline"
    cv = (getattr(getattr(session, "state", None), "conv_vars", None) or {}) if session is not None else {}
    has_3d = bool(cv.get("LAST_3D"))

    q = (query or "").strip().lower()
    if not q:
        ranked: list[tuple[int, int, PaletteEntry]] = []
        for idx, ent in enumerate(PALETTE_WORKFLOWS):
            bonus = 0
            if incog and ent.command == "/incognito off":
                bonus += 40
            elif not incog and ent.command == "/incognito off":
                bonus -= 20
            if incog and ent.command.startswith(("/consolidate", "/vault")):
                bonus -= 30
            if online_mode != "offline" and ent.command == "/online offline":
                bonus += 25
            if has_3d and "$LAST_3D" in ent.command:
                bonus += 30
            ranked.append((bonus, -idx, ent))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [ent for _, _, ent in ranked[: max(1, limit)]]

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
        if idx < len(PALETTE_WORKFLOWS):
            score += 10
        if incog and ent.command == "/incognito off":
            score += 8
        elif incog and ent.command.startswith(("/consolidate", "/vault")):
            score -= 8
        if has_3d and "$LAST_3D" in ent.command:
            score += 6
        scored.append((score, -idx, ent))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [ent for _, _, ent in scored[: max(1, limit)]]


def complete_palette_with_hints(query: str = "", *, limit: int = 10, session: Any = None) -> list[tuple[str, str]]:
    """Return `(command, "[Cat] Title")` pairs for live floating TUI completion under `/k` / `/palette`."""
    hits = search_palette(query, limit=limit, session=session)
    out: list[tuple[str, str]] = []
    for ent in hits:
        hint = f"[{ent.category}] {ent.title}"
        if len(hint) > 54:
            hint = hint[:51] + "..."
        out.append((ent.command, hint))
    return out
