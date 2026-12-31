"""Universal 100%-coverage fuzzy Command Palette covering every command, subcommand, setting, 3D/vision mode, and Dojo lesson."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class PaletteEntry:
    """One intent-first searchable entry in the fuzzy command palette (`Alt+P`, `Ctrl+G`, `Space Space`, `/k`)."""

    title: str
    command: str
    category: str
    keywords: str = ""
    run_immediately: bool = False
    tier: int = 1  # 0=live session, 1=curated recipe, 2=auto command/subcommand/setting


PALETTE_CATEGORIES: tuple[str, ...] = (
    "Plan",
    "3D",
    "2D",
    "Vision",
    "Memory",
    "Privacy",
    "Routing",
    "System",
    "Learn",
    "Session",
    "Settings",
)

# Tier 1: Rich curated intent workflows across all 11 categories (ranked ahead of raw auto-indexed subcommands).
PALETTE_WORKFLOWS: tuple[PaletteEntry, ...] = (
    # ── Plan & Exec ──
    PaletteEntry("Plan & execute a goal end-to-end (/do)", "/do ", "Plan", "do go plan execute autonomous build fix"),
    PaletteEntry("Run /do in isolated git worktree with timer", "/do --worktree --for 20m ", "Plan", "do worktree timer polish loop isolated safe branch"),
    PaletteEntry("Run /do with parallel swarm waves", "/do --swarm ", "Plan", "do swarm parallel waves multi agent fast"),
    PaletteEntry("Run /do Best-of-N candidate race", "/do --race ", "Plan", "do race best of n parallel judge winner"),
    PaletteEntry("Create multi-step plan without executing", "/plan ", "Plan", "plan split steps blueprint"),
    PaletteEntry("Execute next plan step (/exec)", "/exec", "Plan", "exec step next run", True),
    PaletteEntry("Execute all remaining plan steps (/exec loop)", "/exec loop", "Plan", "exec loop finish all until done", True),
    PaletteEntry("Parallel swarm execution (/swarm)", "/swarm ", "Plan", "swarm parallel waves race multi agent"),
    PaletteEntry("Check swarm hardware slots & status", "/swarm status", "Plan", "swarm status ram vram slots", True),
    PaletteEntry("Toggle hybrid remote swarm bursting", "/swarm hybrid on", "Plan", "swarm hybrid remote workers burst", True),
    PaletteEntry("Cancel active background task (/cancel)", "/cancel", "Plan", "cancel stop abort task", True),
    PaletteEntry("Show git diff & workspace status (/diff)", "/diff", "Plan", "diff git status changes review patch", True),
    PaletteEntry("Stage & commit changes with smart message", "/commit", "Plan", "commit git stage save", True),
    PaletteEntry("Rollback last turn checkpoint (/undo)", "/undo", "Plan", "undo rollback revert checkpoint restore", True),
    PaletteEntry("List available undo checkpoints", "/undo list", "Plan", "undo list checkpoints history", True),
    PaletteEntry("Start isolated git worktree sandbox", "/worktree start", "Plan", "worktree start sandbox branch isolate", True),
    PaletteEntry("Show git worktree diff / apply / drop", "/worktree status", "Plan", "worktree status diff apply drop", True),
    PaletteEntry("Change active working directory (/cwd)", "/cwd ", "Plan", "cwd cd directory folder workspace"),
    PaletteEntry("View file lines without LLM call (/view)", "/view @", "Plan", "view read file lines scroll viewer"),
    PaletteEntry("View AST PageRank codebase map (/codemap)", "/codemap", "Plan", "codemap mapgen architecture modules symbols", True),
    PaletteEntry("Regenerate docs/CODEMAP.md (/codemap --regen)", "/codemap --regen", "Plan", "codemap regen write mapgen docs", True),

    # ── 3D Studio ──
    PaletteEntry("Create rigged 3D human character (MPFB2 + AI paint)", "/3d <character prompt> | assets/hero.glb | human", "3D", "3d human character rigged hands face mpfb2 tpose apose avatar"),
    PaletteEntry("Create HQ full-body 3D hero (multi-ROI + 5-finger hands)", "/3d <hero prompt> | assets/hero.glb | hero+hands", "3D", "3d hero armor knight graft hands high quality multi-roi"),
    PaletteEntry("Create HQ armored/stylized 3D hero (Option A++)", "/3d <hero prompt> | assets/hero.glb | hero", "3D", "3d hero full body face-focus hand-focus multi-roi"),
    PaletteEntry("Create 3D prop / weapon / object", "/3d <prop prompt> | assets/prop.glb | prop", "3D", "3d prop weapon sword object furniture glb"),
    PaletteEntry("Fast 3D draft preview", "/3d <prompt> | assets/draft.glb | draft", "3D", "3d draft quick fast preview"),
    PaletteEntry("One-time MPFB2 human studio setup", "/3d setup-human", "3D", "3d setup mpfb2 blender install human", True),
    PaletteEntry("In-house 3D engine 4-view check & QA (~0.8s GPU EGL)", "/3d inspect $LAST_3D | /tmp/check.jpg | clip=walk", "3D", "3d inspect check engine egl qa turnaround sheet", True),
    PaletteEntry("Open WebGL Studio v5 for character editing", "/3d studio $LAST_3D", "3D", "3d studio webgl sculpt outfits presets export glb", True),
    PaletteEntry("Open WebGL World Studio (terrain sculpt + shaders + 44-asset catalog)", "/3d world-studio $LAST_3D", "3D", "3d world-studio webgl terrain sculpt echo wave catalog export glb", True),
    PaletteEntry("Live Kitty 3D overlay watching $LAST_3D build", "/3d watch $LAST_3D", "3D", "3d watch live kitty popup overlay turntable monitor", True),
    PaletteEntry("Open full Terminal 3D Studio editor (zero browser!)", "/3d edit $LAST_3D", "3D", "3d edit tui terminal studio kitty sliders compare randomize", True),
    PaletteEntry("Build 53-bone animated Studio character (male/female)", "/3d char male | /tmp/hero.glb", "3D", "3d char studio character male female rigged morphs", True),
    PaletteEntry("Generate procedural 3D terrain/biome world (<0.2s)", "/3d world island | /tmp/world.glb | seed=42,inspect=1", "3D", "3d world terrain map biome island alpine desert volcanic forest cyber", True),
    PaletteEntry("Place rigged characters on a generated world GLB", "/3d compose /tmp/world.glb | $LAST_3D@0,0@yaw=0 | /tmp/scene.glb | inspect=1", "3D", "3d compose scene place actor hero ground world", True),
    PaletteEntry("World & scene QA check (walkability/water/grounding)", "/3d world-check $LAST_3D | /tmp/world_qa.jpg", "3D", "3d world-check inspect terrain walkability grounding audit", True),
    PaletteEntry("Generate modular building GLB (cottage/watchtower/temple/outpost)", "/3d building watchtower | /tmp/tower.glb", "3D", "3d building architecture house tower temple outpost", True),
    PaletteEntry("Generate rigged animated creature GLB (wolf/flyer/slime/golem)", "/3d creature wolf | /tmp/wolf.glb", "3D", "3d creature monster animal wolf flyer slime golem rigged", True),
    PaletteEntry("3D tube-graft hands/head onto existing .glb", "/3d graft <base.glb> | <out.glb> | hand_l:<l.glb> hand_r:<r.glb>", "3D", "3d graft tube hands head seam blend"),
    PaletteEntry("Assemble modular .glb armor/weapon sockets", "/3d assemble <base.glb> | <out.glb> | helmet:<h.glb> weapon:<w.glb>", "3D", "3d assemble sockets helmet cape weapon shield armor"),
    PaletteEntry("Create rigged 3D human with custom hair .glb", "/3d <character> | assets/hero.glb | human | hair:<hair.glb>", "3D", "3d human hair attachment rig"),
    PaletteEntry("Create 3D asset with cyclic hover/spin animation", "/3d <prompt> | assets/prop.glb | prop | anim:hover", "3D", "3d anim hover spin bob sway recoil glb"),
    PaletteEntry("Create T-pose 3D human character", "/3d <character> | assets/hero.glb | human | pose:t", "3D", "3d tpose t-pose pose rigging"),

    # ── 2D Images & Preview ──
    PaletteEntry("Generate 2D concept art / illustration", "/img <prompt> | assets/concept.png", "2D", "img image concept art texture illustration"),
    PaletteEntry("Edit or repose an existing 2D image", "/img edit <src.png> | <instruction> | assets/edited.png", "2D", "img edit repose modify style"),
    PaletteEntry("Remove image background cleanly (rmbg)", "/img rmbg $LAST_IMG | assets/cutout.png", "2D", "img rmbg cutout transparent alpha background"),
    PaletteEntry("Split image into layered RGBA parts (layerize)", "/img layerize <src.png> | assets/layers/ | parts:head,hair,body", "2D", "img layerize split layers parts divide"),
    PaletteEntry("Generate seamless tileable texture", "/img <material prompt> | assets/tile.png | tile", "2D", "img tile seamless texture material pbr"),
    PaletteEntry("Generate 360 skybox / environment texture", "/img <sky prompt> | assets/sky.png | skybox", "2D", "img skybox environment hdri"),
    PaletteEntry("Generate game sprite sheet / icon", "/img <sprite prompt> | assets/sprite.png | sprite", "2D", "img sprite pixel game icon"),
    PaletteEntry("Show inline terminal image/code preview", "/preview", "2D", "preview inline image kitty blocks", True),
    PaletteEntry("Set inline preview graphics mode (kitty/blocks/off)", "/preview kitty", "2D", "preview kitty sixel iterm2 blocks off", True),
    PaletteEntry("Open files, @quickfiles, globs, folders, or URLs", "/open @", "2D", "open viewer xdg-open preview asset files folder url", False),

    # ── Adaptive Vision (/see) ──
    PaletteEntry("Inspect latest 3D hands closeup", "/see $LAST_3D | detailed | zoom:hands | check fingers and wrists", "Vision", "see 3d hands fingers wrist closeup zoom inspect", True),
    PaletteEntry("Inspect latest 3D face closeup", "/see $LAST_3D | detailed | zoom:face | check face, eyes, and neck seam", "Vision", "see 3d face head eyes neck closeup zoom inspect", True),
    PaletteEntry("Inspect full 3D turnaround critique", "/see $LAST_3D | 3d", "Vision", "see 3d turnaround silhouette proportions lighting", True),
    PaletteEntry("Fast vision sanity check on latest preview", "/see $LAST_PREVIEW | fast", "Vision", "see fast quick preview check sanity", True),
    PaletteEntry("Deep detailed visual critique (1600px)", "/see <image.png> | detailed", "Vision", "see detailed deep critique hd defects"),
    PaletteEntry("OCR exact text / code / error log from image", "/see <screenshot.png> | ocr", "Vision", "see ocr text transcribe error screenshot code"),
    PaletteEntry("Audit web/UI screenshot for layout bugs", "/see <screenshot.png> | ui", "Vision", "see ui web layout audit screenshot overlap blank"),
    PaletteEntry("Compare two images or 3D renders side-by-side", "/see <before.png> | compare:<after.png> | what changed?", "Vision", "see diff compare before after side by side"),
    PaletteEntry("Instant 0-LLM image metadata & blank check", "/see $LAST_PREVIEW | meta", "Vision", "see meta stats blank dimensions alpha instant", True),

    # ── Memory, Context & Lego Bricks ──
    PaletteEntry("Set reusable $STYLE art-direction Lego brick", "/var STYLE=", "Memory", "var lego brick style art direction consistent palette env"),
    PaletteEntry("List active conversation $VAR Lego bricks", "/var", "Memory", "var list env bricks last_3d last_img", True),
    PaletteEntry("Clear all conversation $VAR Lego bricks", "/var clear", "Memory", "var clear reset bricks", True),
    PaletteEntry("Pin a file or line slice into every turn (/pin)", "/pin @", "Memory", "pin file context slice anchor"),
    PaletteEntry("List pinned files (/pin ls)", "/pin ls", "Memory", "pin list active files", True),
    PaletteEntry("Inspect token budget, KV cache & cost (/context)", "/context", "Memory", "context tokens cost budget kv cache", True),
    PaletteEntry("Compact older chat turns to free context", "/compact", "Memory", "compact summarize free tokens window", True),
    PaletteEntry("Preview offline local memory consolidation", "/consolidate --dry-run", "Memory", "consolidate lessons memory distill traces dry-run", True),
    PaletteEntry("Apply offline local memory consolidation", "/consolidate", "Memory", "consolidate apply lessons merge backup", True),
    PaletteEntry("Check E2EE encrypted vault status", "/vault status", "Memory", "vault status e2ee encrypt passphrase", True),
    PaletteEntry("Setup E2EE passphrase vault wizard", "/vault setup", "Memory", "vault setup init e2ee encrypt", True),
    PaletteEntry("Sync E2EE encrypted vault with remote", "/vault sync", "Memory", "vault sync push pull additive backup", True),

    # ── Privacy & Online Routing ──
    PaletteEntry("Return to 100% offline local mode ($0)", "/online offline", "Privacy", "online offline local private zero cost", True),
    PaletteEntry("Enable hybrid VPN burst mode (/online auto)", "/online auto", "Privacy", "online auto hybrid vpn mullvad burst", True),
    PaletteEntry("Pin hardware-attested TEE enclave routing", "/online tee", "Privacy", "online tee confidential enclave attested", True),
    PaletteEntry("Route all tiers remotely over VPN (/online remote)", "/online remote", "Privacy", "online remote cloud 96k context", True),
    PaletteEntry("Inspect online routing, VPN & balance status", "/online status", "Privacy", "online status vpn mullvad tor balance", True),
    PaletteEntry("List price-ranked online models & context caps", "/online models", "Privacy", "online models price cheap nanogpt catalog context", True),
    PaletteEntry("Check NanoGPT account balance", "/online balance", "Privacy", "online balance usd credit spend", True),
    PaletteEntry("Rotate Mullvad VPN relay now", "/online rotate", "Privacy", "online rotate vpn mullvad relay ip", True),
    PaletteEntry("Enable Amnesic Incognito mode (zero trace)", "/incognito on", "Privacy", "incognito amnesic private scratch ephemeral no history", True),
    PaletteEntry("Disable Amnesic Incognito (normal session)", "/incognito off", "Privacy", "incognito off normal persistent exit private", True),
    PaletteEntry("Enable OS bubblewrap filesystem sandbox", "/sandbox bwrap", "Privacy", "sandbox bwrap bubblewrap isolate security", True),
    PaletteEntry("Disable OS bubblewrap sandbox", "/sandbox off", "Privacy", "sandbox off disable", True),

    # ── Routing, Models & Gears ──
    PaletteEntry("Show or switch modular Toolboxes (/toolbox)", "/toolbox", "Routing", "toolbox tools kit coding 3d vision memory research save tokens", True),
    PaletteEntry("Switch to lean coding Toolbox (save tokens)", "/toolbox coding", "Routing", "toolbox coding lean tokens schema", True),
    PaletteEntry("Switch to research / prior-art Toolbox", "/toolbox research", "Routing", "toolbox research prior art philosopher stone stackoverflow github", True),
    PaletteEntry("Search Philosopher's Stone corpus (/prior-art)", "/prior-art", "Plan", "prior art philosopher stone harness commits offline", True),
    PaletteEntry("Switch to 3D + Vision Toolbox", "/toolbox creative_3d,vision", "Routing", "toolbox 3d vision creative assets", True),
    PaletteEntry("Scan & discover local GGUF models", "/model scan", "Routing", "model gguf scan discover local llama-server", True),
    PaletteEntry("Link discovered GGUF to llama-server", "/model link", "Routing", "model link bind gguf mistral qwen", True),
    PaletteEntry("Run hardware-tiered model setup wizard", "/model setup", "Routing", "model setup wizard benchmark vram ram", True),
    PaletteEntry("Switch model routing to auto tier", "/model auto", "Routing", "model auto tier routing", True),
    PaletteEntry("Pin strongest reasoning model tier (/best)", "/model best", "Routing", "model best xl deep strong", True),
    PaletteEntry("Set dynamic reasoning gear (/reasoning auto)", "/reasoning auto", "Routing", "reasoning think auto gear", True),
    PaletteEntry("Set high reasoning effort (/reasoning high)", "/reasoning high", "Routing", "reasoning think high deep", True),
    PaletteEntry("Set low fast reasoning effort (/reasoning low)", "/reasoning low", "Routing", "reasoning think low fast", True),
    PaletteEntry("Tune GPU/CPU offload device (/prefer)", "/prefer status", "Routing", "prefer gpu cpu balanced offload device", True),
    PaletteEntry("Configure n-gram speculative decoding (/spec)", "/spec ngram-cache", "Routing", "spec ngram cache speculative speed", True),

    # ── System, Power, Voice & Daemons ──
    PaletteEntry("Apply Linux 212W Eco Power sweet-spot", "/power eco", "System", "power eco watt gpu cpu quiet efficiency", True),
    PaletteEntry("Apply Overnight Power mode (CPU boost off)", "/power overnight", "System", "power overnight cool quiet boost off", True),
    PaletteEntry("Restore stock GPU/CPU power limits", "/power auto", "System", "power auto stock full performance", True),
    PaletteEntry("Check live GPU/CPU wattage & thermals", "/power status", "System", "power watt status temperature gpu cpu", True),
    PaletteEntry("Print systemd boot service for eco power", "/power persist", "System", "power persist systemd service boot", True),
    PaletteEntry("Run full stack health check (/doctor)", "/doctor", "System", "doctor health check gpu model whisper traces memory", True),
    PaletteEntry("Refresh .env & re-scan tools (/setup refresh)", "/setup refresh", "System", "setup refresh reload env", True),
    PaletteEntry("Set cautious autonomy (ask before edits/shell)", "/autonomy cautious", "System", "autonomy cautious safe confirm approval", True),
    PaletteEntry("Set autonomous mode (auto-allow safe dev cmds)", "/autonomy autonomous", "System", "autonomy autonomous fast dev", True),
    PaletteEntry("Set unleashed autonomy (zero prompts — sandbox!)", "/autonomy unleashed", "System", "autonomy unleashed yolo full", True),
    PaletteEntry("Toggle auto-test after edits (/auto-test)", "/auto-test on", "System", "auto-test test tdd verify", True),
    PaletteEntry("Record voice prompt via Whisper STT (Alt+V)", "/voice", "System", "voice speech stt whisper mic dictate audio", True),
    PaletteEntry("List or switch capture microphone (/voice mic)", "/voice mic", "System", "voice mic microphone pipewire source audio", True),
    PaletteEntry("Download/setup local Whisper STT model", "/voice setup", "System", "voice setup whisper install download", True),
    PaletteEntry("Check / start background heartbeat daemon", "/bg status", "System", "bg heartbeat daemon background overnight", True),
    PaletteEntry("Inspect or reload MCP servers & tools", "/mcp tools", "System", "mcp servers tools plugins reload", True),

    # ── Learn & Dojo ──
    PaletteEntry("Open Prometheus Interactive Dojo (Skill Tree)", "/tutor map", "Learn", "tutor dojo learn guide skill tree drill practice", True),
    PaletteEntry("Resume next unmastered Dojo lesson", "/tutor next", "Learn", "tutor next lesson continue", True),
    PaletteEntry("Launch interactive vimtutor-style Dojo loop", "/tutor interactive", "Learn", "tutor interactive loop hands-on practice", True),
    PaletteEntry("Run a hands-on Dojo drill in-place", "/tutor drill ", "Learn", "tutor drill practice quiz test"),
    PaletteEntry("Enable Teaching Lens — brief mode", "/teach brief", "Learn", "teach learn explain coach brief why how", True),
    PaletteEntry("Enable Teaching Lens — deep walkthroughs", "/teach deep", "Learn", "teach deep architecture tradeoffs socratic", True),
    PaletteEntry("Disable Teaching Lens", "/teach off", "Learn", "teach off concise direct", True),
    PaletteEntry("Ask Teaching Lens to explain a file or topic", "/teach ", "Learn", "teach explain file module concept"),

    # ── Session, Vim & Keybinds ──
    PaletteEntry("Show live session dashboard (/status)", "/status", "Session", "status dashboard plan server events", True),
    PaletteEntry("Browse saved conversations (/history)", "/history", "Session", "history saved chats sessions list", True),
    PaletteEntry("Resume latest saved conversation", "/resume latest", "Session", "resume latest restore chat session", True),
    PaletteEntry("Toggle Vim modal editing (/vim on)", "/vim on", "Session", "vim modal normal visual insert keymap", True),
    PaletteEntry("Switch to Standard Emacs/readline editing", "/vim off", "Session", "vim off standard emacs keymap", True),
    PaletteEntry("List all Normal/Visual/Insert/Leader keybinds", "/keybind list", "Session", "keybind map bind vim shortcut leader alt ctrl", True),
    PaletteEntry("List bindable built-in keybind actions", "/keybind actions", "Session", "keybind actions builtins list", True),
    PaletteEntry("Bind a custom key (/keybind set ...)", "/keybind set leader ", "Session", "keybind set map customize shortcut"),
    PaletteEntry("Show active contextual /1..4 quick actions", "/actions", "Session", "actions next quick chips slots", True),
    PaletteEntry("Inspect all permanent settings (/settings)", "/settings all", "Session", "settings config preferences json", True),
    PaletteEntry("Toggle model thought/reasoning trace display", "/thoughts", "Session", "thoughts thinking trace show hide", True),
    PaletteEntry("Toggle verbose tool output (/verbose)", "/verbose", "Session", "verbose debug logs tools", True),
    PaletteEntry("Start a fresh conversation (/new)", "/new", "Session", "new reset fresh conversation clear history", True),
    PaletteEntry("Clear terminal scrollback feed (/clear)", "/clear", "Session", "clear screen scrollback", True),
    PaletteEntry("Show grouped command overview (/help)", "/help", "Session", "help commands overview docs", True),
    PaletteEntry("Search all commands & descriptions", "/help --search ", "Session", "help search find command"),
    PaletteEntry("Quit Prometheus cleanly (/quit)", "/quit", "Session", "quit exit bye close", True),
)

_GROUP_TO_CAT: dict[str, str] = {
    "Plan & Exec": "Plan",
    "Routing & Gears": "Routing",
    "Memory & Consolidation": "Memory",
    "Modes & Media": "System",
    "Session": "Session",
}

_CMD_TO_CAT: dict[str, str] = {
    "/3d": "3D",
    "/img": "2D",
    "/preview": "2D",
    "/open": "2D",
    "/see": "Vision",
    "/online": "Privacy",
    "/incognito": "Privacy",
    "/sandbox": "Privacy",
    "/power": "System",
    "/tutor": "Learn",
    "/teach": "Learn",
    "/settings": "Settings",
}

_AUTO_CACHE: list[PaletteEntry] | None = None


def _build_auto_registry_entries() -> list[PaletteEntry]:
    """Auto-index every command, subcommand, setting key, and Dojo lesson from single-source registries."""
    global _AUTO_CACHE
    if _AUTO_CACHE is not None:
        return list(_AUTO_CACHE)

    from core.settings import SETTINGS_GROUPS
    from engine.cmd_registry import SLASH_CMD_SPECS, SUBCOMMAND_HINTS
    from engine.tutor import TUTOR_LESSONS

    entries: list[PaletteEntry] = []
    seen_cmds: set[str] = {e.command.strip().lower() for e in PALETTE_WORKFLOWS}

    def _add(entry: PaletteEntry) -> None:
        key = entry.command.strip().lower()
        if key not in seen_cmds:
            seen_cmds.add(key)
            entries.append(entry)

    # 1. Index all 8 Interactive Dojo lessons first so they keep their rich titles & keywords
    for lesson in TUTOR_LESSONS:
        _add(
            PaletteEntry(
                title=f"Dojo {lesson.num}/8: {lesson.title}",
                command=f"/tutor {lesson.num}",
                category="Learn",
                keywords=f"tutor dojo lesson {lesson.num} {lesson.slug} {lesson.track} {lesson.tagline}",
                run_immediately=True,
                tier=2,
            )
        )

    # 2. Index every SETTINGS_GROUPS group & key under `Settings`
    for grp, keys in SETTINGS_GROUPS.items():
        _add(
            PaletteEntry(
                title=f"Settings group: {grp} ({len(keys)} options)",
                command=f"/settings {grp}",
                category="Settings",
                keywords=f"settings {grp} {' '.join(keys)}",
                run_immediately=True,
                tier=2,
            )
        )
        for k in keys:
            _add(
                PaletteEntry(
                    title=f"Setting [{grp}]: {k}",
                    command=f"/settings {k} ",
                    category="Settings",
                    keywords=f"settings {grp} {k} config preference",
                    run_immediately=False,
                    tier=2,
                )
            )

    # 3. Every registered slash command + every subcommand/modifier
    for spec in SLASH_CMD_SPECS:
        cat = _CMD_TO_CAT.get(spec.name, _GROUP_TO_CAT.get(spec.group, "Session"))
        desc = (spec.help_desc or spec.summary or "").strip()
        kw = " ".join([spec.name, spec.group, *spec.aliases, *spec.subcommands, desc])
        _add(
            PaletteEntry(
                title=f"{spec.name} — {desc}" if desc else spec.name,
                command=spec.name,
                category=cat,
                keywords=kw,
                run_immediately=(not spec.subcommands),
                tier=2,
            )
        )
        hints = SUBCOMMAND_HINTS.get(spec.name, {})
        for sub in spec.subcommands:
            sub_clean = str(sub).strip()
            if not sub_clean:
                continue
            hint = str(hints.get(sub_clean, "") or "").strip()
            if spec.name == "/3d":
                if sub_clean in ("setup-human", "graft", "assemble"):
                    cmd = f"/3d {sub_clean}" if sub_clean == "setup-human" else f"/3d {sub_clean} "
                elif sub_clean.endswith(":"):
                    cmd = f"/3d <prompt> | assets/out.glb | {sub_clean}"
                else:
                    cmd = f"/3d <prompt> | assets/out.glb | {sub_clean}"
                title = f"/3d {sub_clean}" + (f" — {hint}" if hint else " (3D modifier)")
            elif spec.name == "/see":
                cmd = f"/see <path> | {sub_clean}"
                title = f"/see {sub_clean}" + (f" — {hint}" if hint else " (vision mode/zoom)")
            elif spec.name == "/img":
                if sub_clean in ("edit", "layerize", "rmbg"):
                    cmd = f"/img {sub_clean} <src.png> | "
                else:
                    cmd = f"/img <prompt> | assets/out.png | {sub_clean}"
                title = f"/img {sub_clean}" + (f" — {hint}" if hint else " (2D mode)")
            elif spec.name == "/do":
                cmd = f"/do {sub_clean} "
                title = f"/do {sub_clean}" + (f" — {hint}" if hint else " (/do modifier)")
            elif spec.name == "/settings":
                if sub_clean in SETTINGS_GROUPS or sub_clean in ("all", "save", "reset"):
                    cmd = f"/settings {sub_clean}"
                    title = f"/settings {sub_clean}" + (f" — {hint}" if hint else " (settings group)")
                else:
                    cmd = f"/settings {sub_clean} "
                    title = f"Setting: {sub_clean}" + (f" — {hint}" if hint else "")
            else:
                cmd = f"{spec.name} {sub_clean}"
                title = f"{spec.name} {sub_clean}" + (f" — {hint}" if hint else "")
            _add(
                PaletteEntry(
                    title=title,
                    command=cmd,
                    category="Settings" if spec.name == "/settings" else cat,
                    keywords=f"{spec.name} {sub_clean} {hint} {spec.group} {' '.join(spec.aliases)}",
                    run_immediately=("<" not in cmd and not cmd.endswith((" ", ":", "="))),
                    tier=2,
                )
            )

    _AUTO_CACHE = entries
    return list(_AUTO_CACHE)


def _build_dynamic_session_entries(session: Any) -> list[PaletteEntry]:
    """Synthesize live, session-specific actions from active $VARs, pins, worktree, and modes."""
    if session is None:
        return []
    out: list[PaletteEntry] = []
    st = getattr(session, "state", None)
    cv = (getattr(st, "conv_vars", None) or {}) if st is not None else {}
    pins = list((getattr(st, "pinned_files", None) or [])) if st is not None else []
    incog = bool(getattr(session, "incognito", False))
    online_mode = str(getattr(session, "online_mode", "offline") or "offline").strip().lower()

    if incog:
        out.append(
            PaletteEntry(
                title="Live: Disable Incognito (return to persistent session)",
                command="/incognito off",
                category="Privacy",
                keywords="incognito off live exit private",
                run_immediately=True,
                tier=0,
            )
        )
    if online_mode != "offline":
        out.append(
            PaletteEntry(
                title=f"Live: Return to offline $0 (currently {online_mode})",
                command="/online offline",
                category="Privacy",
                keywords="online offline local zero cost live",
                run_immediately=True,
                tier=0,
            )
        )
    if cv.get("LAST_3D"):
        name3d = Path(str(cv["LAST_3D"])).name
        out.append(
            PaletteEntry(
                title=f"Live: Zoom hands on $LAST_3D ({name3d})",
                command="/see $LAST_3D | detailed | zoom:hands",
                category="Vision",
                keywords=f"live see 3d hands closeup {name3d} last_3d",
                run_immediately=True,
                tier=0,
            )
        )
        out.append(
            PaletteEntry(
                title=f"Live: Zoom face on $LAST_3D ({name3d})",
                command="/see $LAST_3D | detailed | zoom:face",
                category="Vision",
                keywords=f"live see 3d face closeup {name3d} last_3d",
                run_immediately=True,
                tier=0,
            )
        )
    if cv.get("LAST_IMG"):
        name_img = Path(str(cv["LAST_IMG"])).name
        out.append(
            PaletteEntry(
                title=f"Live: Turn $LAST_IMG ({name_img}) into rigged 3D human",
                command="/3d character from reference | assets/hero.glb | img:$LAST_IMG | human",
                category="3D",
                keywords=f"live 3d human img {name_img} last_img",
                run_immediately=False,
                tier=0,
            )
        )
    for k in sorted(k for k in cv if not k.startswith("LAST_"))[:4]:
        out.append(
            PaletteEntry(
                title=f"Live: Unset ${k} Lego brick",
                command=f"/var unset {k}",
                category="Memory",
                keywords=f"live var unset brick {k}",
                run_immediately=True,
                tier=0,
            )
        )
    for ref in pins[:4]:
        out.append(
            PaletteEntry(
                title=f"Live: Drop pinned @{ref}",
                command=f"/pin drop {ref}",
                category="Memory",
                keywords=f"live pin drop unpin {ref}",
                run_immediately=True,
                tier=0,
            )
        )
    if getattr(session, "worktree_session", None) is not None:
        out.append(
            PaletteEntry(
                title="Live: Inspect active worktree diff",
                command="/worktree diff",
                category="Plan",
                keywords="live worktree diff sandbox",
                run_immediately=True,
                tier=0,
            )
        )
    return out


def all_palette_entries(*, session: Any = None) -> list[PaletteEntry]:
    """Return the complete deduplicated catalog: live session items + curated recipes + auto-indexed commands/settings."""
    dyn = _build_dynamic_session_entries(session)
    auto = _build_auto_registry_entries()
    seen: set[str] = set()
    merged: list[PaletteEntry] = []
    for ent in (*dyn, *PALETTE_WORKFLOWS, *auto):
        key = ent.command.strip().lower()
        if key not in seen:
            seen.add(key)
            merged.append(ent)
    return merged


def palette_category_counts(*, session: Any = None) -> dict[str, int]:
    """Count total indexed palette entries per category."""
    counts: dict[str, int] = {c: 0 for c in PALETTE_CATEGORIES}
    for ent in all_palette_entries(session=session):
        counts[ent.category] = counts.get(ent.category, 0) + 1
    return counts


def _extract_category_filter(query: str) -> tuple[str, str]:
    """Extract optional `@category` or `cat:<name>` token from `query`, returning `(cat_lower, remaining_query)`."""
    toks = (query or "").strip().split()
    cat_names = {c.lower(): c for c in PALETTE_CATEGORIES}
    chosen_cat = ""
    rest: list[str] = []
    for tok in toks:
        low = tok.lower()
        if low.startswith("@") and low[1:] in cat_names:
            chosen_cat = cat_names[low[1:]].lower()
            continue
        if low.startswith("cat:") and low[4:] in cat_names:
            chosen_cat = cat_names[low[4:]].lower()
            continue
        rest.append(tok)
    return chosen_cat, " ".join(rest).strip()


def search_palette(query: str = "", *, limit: int = 10, session: Any = None) -> list[PaletteEntry]:
    """Fuzzy multi-token search across 100% of Prometheus (supports `@3d`, `@privacy`, `@settings`, etc.)."""
    entries = all_palette_entries(session=session)
    incog = bool(getattr(session, "incognito", False)) if session is not None else False
    online_mode = str(getattr(session, "online_mode", "offline") or "offline").strip().lower() if session is not None else "offline"
    cv = (getattr(getattr(session, "state", None), "conv_vars", None) or {}) if session is not None else {}
    has_3d = bool(cv.get("LAST_3D"))

    cat_filter, clean_q = _extract_category_filter(query)
    if cat_filter:
        entries = [e for e in entries if e.category.lower() == cat_filter]

    q = clean_q.lower()
    if not q:
        ranked: list[tuple[int, int, PaletteEntry]] = []
        for idx, ent in enumerate(entries):
            bonus = 50 if ent.tier == 0 else (20 if ent.tier == 1 else 0)
            if incog and ent.command == "/incognito off":
                bonus += 40
            elif not incog and ent.command == "/incognito off":
                bonus -= 25
            if incog and ent.command.startswith(("/consolidate", "/vault")):
                bonus -= 35
            if online_mode != "offline" and ent.command == "/online offline":
                bonus += 25
            if has_3d and "$LAST_3D" in ent.command:
                bonus += 25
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
            if tok == cat_l:
                score += 46
            elif tok in cmd_l:
                score += 42
            elif tok in title_l:
                score += 34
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
        # Preserve tier priority: live session (0) > curated workflows (1) > auto-indexed subcommands (2)
        if ent.tier == 0:
            score += 22
        elif ent.tier == 1:
            score += 14
        if incog and ent.command == "/incognito off":
            score += 10
        elif incog and ent.command.startswith(("/consolidate", "/vault")):
            score -= 10
        if has_3d and "$LAST_3D" in ent.command:
            score += 6
        scored.append((score, -idx, ent))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [ent for _, _, ent in scored[: max(1, limit)]]


def complete_palette_with_hints(query: str = "", *, limit: int = 14, session: Any = None) -> list[tuple[str, str]]:
    """Return `(command, "[Cat] Title")` pairs for live floating TUI completion under `/k` / `/palette`."""
    hits = search_palette(query, limit=limit, session=session)
    out: list[tuple[str, str]] = []
    for ent in hits:
        hint = f"[{ent.category}] {ent.title}"
        if len(hint) > 56:
            hint = hint[:53] + "..."
        out.append((ent.command, hint))
    return out
