"""Single-source registry for REPL slash commands, aliases, help rows, and Tab completion."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class SlashCmdSpec:
    """Declarative specification for one canonical slash command."""

    name: str
    group: str
    help_cmd: str = ""
    help_desc: str = ""
    usage: str = ""
    summary: str = ""
    examples: tuple[str, ...] = ()
    active_key: str = ""
    subcommands: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    in_autocomplete: bool = True
    show_in_help: bool = True
    async_mode: str = "immediate"  # immediate | sync_guard | worker | route | attach | exit


HELP_GROUP_ORDER: tuple[str, ...] = (
    "Plan & Exec",
    "Routing & Gears",
    "Memory & Consolidation",
    "Modes & Media",
    "Session",
)

SLASH_CMD_SPECS: tuple[SlashCmdSpec, ...] = (
    # --- Plan & Exec ---
    SlashCmdSpec(
        name="/plan",
        group="Plan & Exec",
        help_cmd="/plan [goal] | /do",
        help_desc="Split goal or /do to plan + finish now",
        usage="/plan [goal]  (or paste numbered steps)",
        summary="Show the current plan or create a multi-step plan without executing yet.",
        examples=("/plan Refactor auth module", "/plan"),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/do",
        group="Plan & Exec",
        usage="/do [--for 30m|--deadline HH:MM] [--swarm|--waves|--race|--seq] [--worktree] [goal]",
        summary=(
            "Plan a goal and execute until done (auto-parallelizes multi-step waves in hybrid/online mode, "
            "or --seq to force sequential; supports --for polish & --swarm)."
        ),
        examples=(
            "/do Add unit tests for trace_log.py",
            "/go Fix failing @parser.py test",
            "/do --for 20m Build & polish interactive UI",
            "/go --swarm --worktree Refactor modules",
            "/do --seq Update sequential steps",
        ),
        subcommands=("--for", "--deadline", "--max-cycles", "--swarm", "--waves", "--race", "--seq", "--no-swarm", "--worktree"),
        aliases=("/go",),
        show_in_help=False,
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/exec",
        group="Plan & Exec",
        help_cmd="/exec [loop] | /cancel",
        help_desc="Run steps ('--for 30m'), /swarm, or /cancel",
        usage="/exec [loop|--until-done] [--for 30m|--deadline 23:30]",
        summary="Execute the next step or loop until all plan steps complete.",
        examples=("/exec", "/exec loop", "/exec loop --for 30m"),
        subcommands=("loop", "--until-done", "--for", "--deadline"),
        aliases=("/e", "/step"),
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/swarm",
        group="Plan & Exec",
        usage="/swarm [status|waves [N]|race [N]|hybrid [on|off]|model [slug|auto]|<goal>]",
        summary="Run independent plan steps in parallel worktrees (using local or cheap hybrid remote soldiers).",
        examples=("/swarm Build API & tests", "/swarm hybrid on", "/swarm model deepseek/deepseek-chat", "/w Fix flaky specs"),
        subcommands=("status", "waves", "race", "hybrid", "model"),
        aliases=("/w",),
        show_in_help=False,
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/cancel",
        group="Plan & Exec",
        usage="/cancel",
        summary="Cancel the active background task and clear pending tool approvals.",
        examples=("/cancel", "/stop"),
        aliases=("/stop",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/stop",
        group="Plan & Exec",
        usage="/stop",
        summary="Alias for `/cancel`: stop the active background task.",
        examples=("/stop", "/cancel"),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/diff",
        group="Plan & Exec",
        help_cmd="/diff | /commit [msg]",
        help_desc="Show git diff or stage + commit",
        usage="/diff [args]",
        summary="Display unstaged/staged git diff for the active workspace.",
        examples=("/diff", "/d --stat"),
        aliases=("/d",),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/commit",
        group="Plan & Exec",
        usage="/commit [message]",
        summary="Stage workspace edits and create a git commit.",
        examples=("/commit fix parser bug", "/c"),
        aliases=("/c",),
        show_in_help=False,
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/undo",
        group="Plan & Exec",
        help_cmd="/undo [N] | /worktree",
        help_desc="Restore turn checkpoint or branch sandbox",
        usage="/undo [list|N]",
        summary="List or restore file checkpoints captured before earlier turns.",
        examples=("/undo list", "/undo 1"),
        subcommands=("list",),
        async_mode="sync_guard",
    ),
    SlashCmdSpec(
        name="/worktree",
        group="Plan & Exec",
        usage="/worktree [start|status|diff|apply|drop]",
        summary="Isolate edits inside a detached git worktree branch.",
        examples=("/worktree start", "/worktree diff", "/worktree apply"),
        subcommands=("start", "status", "diff", "apply", "drop"),
        show_in_help=False,
        async_mode="sync_guard",
    ),
    SlashCmdSpec(
        name="/cwd",
        group="Plan & Exec",
        help_cmd="/cwd | /view [@f]",
        help_desc="Switch directory or inspect file chunk",
        usage="/cwd [path]",
        summary="Inspect or change the active working directory.",
        examples=("/cwd ~/dev/plastic", "/cwd"),
        active_key="cwd",
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/view",
        group="Plan & Exec",
        usage="/view @path[#L10-L40]",
        summary="Inspect a file or line range without sending an LLM call.",
        examples=("/view @cli.py#L1-L40",),
        show_in_help=False,
        async_mode="immediate",
    ),
    # --- Routing & Gears ---
    SlashCmdSpec(
        name="/model",
        group="Routing & Gears",
        help_cmd="/model [tier|link]",
        help_desc="Link local GGUF or switch tier (auto|best)",
        usage="/model [auto|fast|caveman|best|scan|link|suggest|setup|<slug>]",
        summary="Inspect local GGUFs, link downloaded models to tiers, or configure hardware-matched GGUFs.",
        examples=("/model", "/model scan", "/model link 1 all", "/model best", "/model setup"),
        active_key="route_mode",
        subcommands=("auto", "fast", "caveman", "best", "scan", "link", "suggest", "setup"),
        aliases=("/m",),
        async_mode="route",
    ),
    SlashCmdSpec(
        name="/auto",
        group="Routing & Gears",
        usage="/auto",
        summary="Switch model routing back to automatic tier selection.",
        examples=("/auto", "/model auto"),
        show_in_help=False,
        async_mode="route",
    ),
    SlashCmdSpec(
        name="/fast",
        group="Routing & Gears",
        usage="/fast [ttl]",
        summary="Pin routing to the fast (`xs`) tier.",
        examples=("/fast", "/fast 3"),
        show_in_help=False,
        async_mode="route",
    ),
    SlashCmdSpec(
        name="/caveman",
        group="Routing & Gears",
        usage="/caveman [ttl]",
        summary="Pin routing to the balanced (`caveman`) coding tier.",
        examples=("/caveman", "/model caveman"),
        show_in_help=False,
        async_mode="route",
    ),
    SlashCmdSpec(
        name="/best",
        group="Routing & Gears",
        usage="/best [ttl]",
        summary="Pin routing to the strongest (`xl`) reasoning tier.",
        examples=("/best", "/best 2"),
        aliases=("/deep", "/q3", "/q4"),
        show_in_help=False,
        async_mode="route",
    ),
    SlashCmdSpec(
        name="/reasoning",
        group="Routing & Gears",
        help_cmd="/reasoning [gear]",
        help_desc="Reasoning gear: auto|low|high|max|off (/think)",
        usage="/reasoning [auto|low|high|max|off|status]",
        summary="Set reasoning_effort gear; auto maps low on chat/xs/wrap_up and high on caveman/xl//do.",
        examples=("/reasoning low", "/reasoning auto", "/think high"),
        active_key="reasoning_effort",
        subcommands=("auto", "low", "high", "max", "off", "status"),
        aliases=("/think",),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/online",
        group="Routing & Gears",
        help_cmd="/online [mode|lane]",
        help_desc="offline|auto|tee|remote, VPN guard & models",
        usage="/online [offline|auto|hybrid|tee|remote|online|status|models|model|vpn|lane|memory|rotate|balance|key]",
        summary="Inspect or toggle VPN-guarded remote/hybrid routing, lane, memory scrubbing, and balance.",
        examples=("/online offline", "/online auto", "/online tee", "/online models"),
        active_key="online_mode",
        subcommands=(
            "offline",
            "auto",
            "tee",
            "remote",
            "hybrid",
            "online",
            "status",
            "models",
            "model",
            "key",
            "balance",
            "setup",
            "vpn",
            "lane",
            "memory",
            "rotate",
        ),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/prefer",
        group="Routing & Gears",
        help_cmd="/prefer | /spec | /power",
        help_desc="Compute, n-gram spec, or watt cap",
        usage="/prefer [default|balanced|gpu|cpu|cpu-only|status]",
        summary="Tune GPU/CPU offload preference for local llama-server.",
        examples=("/prefer gpu", "/prefer balanced", "/spec ngram", "/power eco"),
        active_key="prefer_device",
        subcommands=("default", "balanced", "gpu", "cpu", "cpu-only", "status"),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/power",
        group="Routing & Gears",
        usage="/power [status|eco|overnight|auto|persist [eco|overnight]]",
        summary="Inspect or switch Linux GPU watt cap + CPU EPP sweet spot (`eco`: 212W + balance_power).",
        examples=("/power", "/power eco", "/power overnight", "/power auto", "/power persist"),
        subcommands=("status", "eco", "overnight", "auto", "persist"),
        aliases=("/watt", "/watts"),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/spec",
        group="Routing & Gears",
        usage="/spec [default|ngram|ngram-strict|ngram-cache|ngram-simple|off|status]",
        summary="Configure lossless prompt-lookup n-gram speculative decoding.",
        examples=("/spec ngram", "/spec off"),
        active_key="spec_mode",
        subcommands=("default", "ngram", "ngram-strict", "ngram-cache", "ngram-simple", "off", "status"),
        show_in_help=False,
        async_mode="immediate",
    ),
    # --- Memory & Consolidation ---
    SlashCmdSpec(
        name="/consolidate",
        group="Memory & Consolidation",
        help_cmd="/consolidate [--dry-run]",
        help_desc="Distill traces -> lessons.md & merge dupes",
        usage="/consolidate [--dry-run] [--repo <path>] [--limit <N>]",
        summary="Run offline Mistral 5 Nano consolidation against read-only traces.db and memory.db.",
        examples=("/consolidate --dry-run", "/consolidate --limit 10"),
        subcommands=("--dry-run", "--repo", "--limit"),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/pin",
        group="Memory & Consolidation",
        help_cmd="/pin | /drop | /var",
        help_desc="Pin @files or set $VAR Lego bricks",
        usage="/pin [ls|drop <name>|clear|@path]",
        summary="Pin durable files/notes into active session context.",
        examples=("/pin @engine/router.py", "/pin ls", "/drop router.py"),
        subcommands=("ls", "drop", "clear"),
        aliases=("/add", "/unpin", "/drop"),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/var",
        group="Memory & Consolidation",
        usage="/var [list | NAME=value | get NAME | unset NAME | clear]",
        summary="Set conversation-scoped Lego-brick variables (e.g. STYLE, PALETTE, BASE) reused via $NAME across tools & shell.",
        examples=("/var STYLE=stylized hand-painted fantasy, warm matte albedo", "/var BASE=assets/hero.glb", "/var list", "/var unset STYLE"),
        subcommands=("list", "set", "get", "unset", "clear"),
        aliases=("/vars",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/vault",
        group="Memory & Consolidation",
        help_cmd="/vault [setup|sync]",
        help_desc="E2EE passphrase vault & additive git sync",
        usage="/vault [status|setup|init|unlock|lock|seal|sync|remote]",
        summary="Manage scrypt + AES-256-GCM encrypted cross-device memory & session vault.",
        examples=("/vault status", "/vault setup", "/vault sync"),
        active_key="vault_enabled",
        subcommands=("status", "setup", "init", "unlock", "lock", "seal", "sync", "remote"),
        show_in_help=True,
        async_mode="immediate",
    ),
    # --- Modes & Media ---
    SlashCmdSpec(
        name="/autonomy",
        group="Modes & Media",
        help_cmd="/autonomy [mode]",
        help_desc="cautious|autonomous|unleashed | /auto-test",
        usage="/autonomy [cautious|autonomous|unleashed]",
        summary="Control tool confirmation policy from prompt-each to unleashed.",
        examples=("/autonomy cautious", "/autonomy unleashed"),
        active_key="autonomy",
        subcommands=("cautious", "autonomous", "unleashed"),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/sandbox",
        group="Modes & Media",
        help_cmd="/sandbox [bwrap|off]",
        help_desc="Toggle OS bubblewrap filesystem sandbox",
        usage="/sandbox [bwrap|off|status]",
        summary="Enable or disable bubblewrap OS filesystem isolation for shell tools.",
        examples=("/sandbox bwrap", "/sandbox off"),
        active_key="sandbox",
        subcommands=("bwrap", "off", "status"),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/auto-test",
        group="Modes & Media",
        usage="/auto-test [on|off|status]",
        summary="Automatically run affected unit tests after Python edits.",
        examples=("/auto-test on", "/auto-test off"),
        active_key="auto_test",
        subcommands=("on", "off", "status"),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/img",
        group="Modes & Media",
        help_cmd="/img | /3d <prompt>",
        help_desc="Generate/edit 2D image or 3D .glb",
        usage="/img <prompt|edit src | instr|layerize src [| out_dir | parts:head,hair,body]|rmbg src> [| path]",
        summary="Generate a 2D image via sd-cli/ComfyUI, or edit/layerize/rmbg an image via NanoGPT when online.",
        examples=("/img brushed brass gear | gear.png", "/img edit portrait.png | strict standing T-pose, matte lighting | tpose.png", "/img layerize hero.png | layers/ | parts:head,hair,body,cape"),
        subcommands=("edit", "layerize", "rmbg", "tile", "skybox", "sprite"),
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/3d",
        group="Modes & Media",
        usage="/3d <prompt|studio <glb>|inspect <glb>|char <m|f> | out.glb|setup-human|graft ...|assemble ...> [| human|hero|hero+hands|prop|draft|img:<ref>|pose:a|pose:t|hair:<glb>]",
        summary="Generate 3D .glb assets, build Studio characters, launch WebGL Studio v5, or inspect via the in-house GPU EGL/CPU engine.",
        examples=(
            "/3d inspect $LAST_3D | /tmp/check.jpg | clip=walk",
            "/3d studio $LAST_3D",
            "/3d char male | /tmp/hero.glb",
            "/3d stylized woman | heroine.glb | img:concept.png | human",
            "/3d armored knight | knight.glb | hero",
            "/3d setup-human",
        ),
        subcommands=("inspect", "world-check", "world-studio", "studio", "edit", "tui", "watch", "world", "building", "creature", "compose", "char", "human", "hero", "hero+hands", "prop", "draft", "setup-human", "graft", "graft:head", "graft:hands", "graft:head,hands", "face-focus", "hand-focus", "octree:480", "octree:512", "split", "split:fast", "reuse-refs", "stitch", "no-stitch", "assemble", "hq", "multiref", "repose", "refs:", "pose:a", "pose:t", "no-rig", "hair:", "critique", "blender:", "anim:bob", "anim:spin", "anim:hover", "anim:sway", "anim:recoil"),
        show_in_help=False,
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/see",
        group="Modes & Media",
        help_cmd="/see | /open <path>",
        help_desc="Inspect image/3D or open file",
        usage="/see <img_or_glb> [| fast|auto|detailed|ocr|ui|3d|diff|meta] [| zoom:face|hands|...] [| compare:<other>] [| <question>]",
        summary="Adaptive visual inspection for images & 3D .glb meshes (fast/detailed/ocr/ui/3d/diff/meta, closeup zoom/crop, side-by-side compare, blank-canvas check).",
        examples=(
            "/see render.png | fast",
            "/see hero.glb | detailed | zoom:hands | check fingers",
            "/see before.png | compare:after.png | what changed?",
            "/see error.png | ocr",
        ),
        subcommands=(
            "fast",
            "auto",
            "detailed",
            "ocr",
            "ui",
            "3d",
            "diff",
            "meta",
            "zoom:face",
            "zoom:hands",
            "zoom:hand_l",
            "zoom:hand_r",
            "zoom:feet",
            "zoom:front",
            "zoom:back",
            "crop:top",
            "crop:bottom",
            "crop:center",
            "compare:",
        ),
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/open",
        group="Modes & Media",
        usage="/open [@path|glob|url ...]",
        summary="Open one or more files, @quickfiles, globs, directories, URLs, or $LAST_* assets in the system viewer.",
        examples=("/open @assets/preview.png", "/open @a.png @b.glb", "/open assets/*.png", "/open ."),
        aliases=("/o",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/preview",
        group="Modes & Media",
        help_cmd="/preview [@path|mode]",
        help_desc="Image/code slice or kitty|blocks|off",
        usage="/preview [@path[#L10-L40]|auto|kitty|iterm2|sixel|blocks|off]",
        summary="Show an inline terminal image/code slice or set terminal graphics protocol.",
        examples=("/preview @cli.py#L1-L25", "/preview kitty"),
        active_key="preview_mode",
        subcommands=("auto", "kitty", "iterm2", "sixel", "blocks", "off"),
        aliases=("/p",),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/voice",
        group="Modes & Media",
        help_cmd="/voice [sec|mic|setup]",
        help_desc="Stream voice STT into editable prompt",
        usage="/voice [seconds|mic [source]|setup]",
        summary="Record microphone speech via pywhispercpp/whisper-cli into the editable prompt.",
        examples=("/voice", "/voice mic", "/voice setup"),
        subcommands=("mic", "setup"),
        aliases=("/v",),
        async_mode="worker",
    ),
    # --- Session ---
    SlashCmdSpec(
        name="/settings",
        group="Session",
        help_cmd="/settings [grp|key val]",
        help_desc="Edit defaults (/vim for modal keys)",
        usage="/settings [all|ui|model|exec|voice|online|vault|<key> <value>|save|reset]",
        summary="Inspect or persist permanent user settings in settings.json.",
        examples=("/settings model", "/settings reasoning_effort low", "/settings keymap vim"),
        subcommands=(
            "all",
            "ui",
            "model",
            "exec",
            "voice",
            "online",
            "vault",
            "save",
            "reset",
            "keymap",
            "preview_mode",
            "auto_preview",
            "preview_max_cols",
            "preview_max_rows",
            "show_thoughts",
            "verbose",
            "default_cwd",
            "auto_save",
            "route_mode",
            "prefer_device",
            "spec_mode",
            "reasoning_effort",
            "chat_timeout",
            "ctx_compact_pct",
            "extra_tools",
            "autonomy",
            "auto_test",
            "diff_critic",
            "static_lint",
            "max_subturns",
            "max_chat_subturns",
            "voice_vad",
            "voice_silence_sec",
            "voice_max_sec",
            "tts_voice",
            "online_mode",
            "require_vpn",
            "remote_provider",
            "remote_lane",
            "remote_memory",
            "remote_model",
        ),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/toolbox",
        group="Routing & Gears",
        usage="/toolbox [auto|all|coding|creative_3d|vision|web|memory|research|swarm|media_extra]",
        summary="Switch active modular Toolbox to expose only the right lean kit of tools and save local KV/context tokens.",
        examples=("/toolbox", "/toolbox coding", "/toolbox research", "/toolbox creative_3d,vision", "/toolbox all"),
        subcommands=("auto", "all", "coding", "creative_3d", "vision", "web", "memory", "research", "swarm", "media_extra"),
        aliases=("/toolboxes",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/prior-art",
        group="Plan & Exec",
        usage="/prior-art <query> [| offline|online|so|gh] [| bucket:<name>] [| limit:<N>]",
        summary="Search local Philosopher's Stone harness corpus ($0 offline) + opt-in VPN-guarded Stack Overflow / GitHub.",
        examples=("/prior-art compaction hysteresis", "/prior-art bucket:mcp_plugins | limit:10", "/prior-art kitty graphics | so"),
        subcommands=("offline", "online", "so", "gh", "bucket:", "repo:", "voted"),
        aliases=("/stone",),
        show_in_help=False,
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/palette",
        group="Session",
        usage="/palette [@category|query]",
        summary="Open 100%-coverage fuzzy command palette (Alt+P / Ctrl+G / Space Space) across all commands, subcommands, settings, and live items.",
        examples=("/palette hands", "/k @3d", "/k @settings", "/k eco"),
        subcommands=("@plan", "@3d", "@2d", "@vision", "@memory", "@privacy", "@routing", "@system", "@learn", "@session", "@settings"),
        aliases=("/k", "/?"),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/actions",
        group="Session",
        usage="/actions [1-9]",
        summary="Show or run contextual quick-action chips (`/1`..`/4`, `Alt+1..4`, Vim `<Space>1..4`).",
        examples=("/actions", "/1", "/2"),
        subcommands=("1", "2", "3", "4"),
        aliases=("/next",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/vim",
        group="Session",
        usage="/vim [on|off|status]",
        summary="Toggle Vim mode (`:` command, `/` find, `i` insert, `<leader>` Space/,).",
        examples=("/vim on", "/vim off"),
        active_key="keymap",
        subcommands=("on", "off", "status"),
        aliases=("/keymap",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/keybind",
        group="Session",
        usage="/keybind [list [mode]|actions|set [<mode>] <key> <action|/cmd>|leader <key>|reset [mode [key]]]",
        summary="Inspect, customize, or reset Vim/Insert/Leader keybindings persistently.",
        examples=("/keybind list", "/keybind set normal K /help", "/keybind set leader k \"/consolidate --dry-run\""),
        subcommands=("list", "actions", "set", "leader", "reset"),
        aliases=("/map", "/bind", "/keys"),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/keymap",
        group="Session",
        usage="/keymap [standard|vim|status]",
        summary="Switch line-editing keymap between standard Emacs/readline and Vim modal keys.",
        examples=("/keymap vim", "/keymap standard"),
        subcommands=("standard", "vim", "status"),
        in_autocomplete=False,
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/status",
        group="Session",
        help_cmd="/status | /bg | /mcp",
        help_desc="Dashboard, background daemon, or /mcp",
        usage="/status",
        summary="Display session dashboard, plan progress, server status, and recent events.",
        examples=("/status", "/s"),
        aliases=("/s",),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/bg",
        group="Session",
        usage="/bg [start|stop|pause|resume|wake|auto|status|attach]",
        summary="Manage the background heartbeat daemon.",
        examples=("/bg status", "/bg start"),
        subcommands=("start", "stop", "pause", "resume", "wake", "auto", "status", "attach"),
        aliases=("/heartbeat",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/attach",
        group="Session",
        usage="/attach",
        summary="Attach a live read-only monitor view to the background heartbeat/plan runner.",
        examples=("/attach", "/watch"),
        aliases=("/watch",),
        in_autocomplete=False,
        show_in_help=False,
        async_mode="attach",
    ),
    SlashCmdSpec(
        name="/doctor",
        group="Session",
        help_cmd="/doctor | /setup",
        help_desc="Stack health check or refresh .env config",
        usage="/doctor",
        summary="Check Python, GPU/VRAM, live :8080 model, Whisper, Traces, and Memory DB.",
        examples=("/doctor", "/setup refresh"),
        aliases=("/health",),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/setup",
        group="Session",
        usage="/setup [refresh]",
        summary="Reload .env or re-scan local servers/GGUFs/tools.",
        examples=("/setup", "/setup refresh"),
        subcommands=("refresh",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/mcp",
        group="Session",
        usage="/mcp [status|tools|reload]",
        summary="Inspect or reload external MCP servers.",
        examples=("/mcp status", "/mcp tools"),
        subcommands=("status", "tools", "reload"),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/thoughts",
        group="Session",
        usage="/thoughts [on|off]",
        summary="Toggle display of model reasoning/thought traces in chat.",
        examples=("/thoughts on", "/thoughts off"),
        subcommands=("on", "off"),
        in_autocomplete=False,
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/verbose",
        group="Session",
        usage="/verbose [on|off]",
        summary="Toggle verbose tool call & execution trace output.",
        examples=("/verbose on", "/verbose off"),
        subcommands=("on", "off"),
        in_autocomplete=False,
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/resume",
        group="Session",
        help_cmd="/resume [id|latest|?]",
        help_desc="Browse & restore saved chats (/history)",
        usage="/resume [session_id|latest|list|?]",
        summary="Restore a saved conversation session.",
        examples=("/resume latest", "/resume list"),
        subcommands=("latest", "list"),
        aliases=("/r", "/history"),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/history",
        group="Session",
        usage="/history",
        summary="List saved conversation sessions with message counts and titles.",
        examples=("/history", "/resume latest"),
        in_autocomplete=False,
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/compact",
        group="Session",
        help_cmd="/compact | /context",
        help_desc="Free context or inspect budget & cost (/cost)",
        usage="/compact",
        summary="Summarize older turns to free context window budget.",
        examples=("/compact", "/context"),
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/context",
        group="Session",
        usage="/context",
        summary="Inspect active context token usage, cache prefix stability, and remote budget.",
        examples=("/context", "/cost"),
        aliases=("/cost",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/help",
        group="Session",
        help_cmd="/help | /tutor | /teach",
        help_desc="Cmd help (--search), /tutor, or /teach lens",
        usage="/help [command|--search <term>]",
        summary="Show grouped command overview, detailed command help, or search registered commands.",
        examples=("/help", "/help reasoning", "/help --search cache", "/think"),
        aliases=("/h",),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/tutor",
        group="Session",
        usage="/tutor [1-8|topic|map|drill <n> <try>|next|interactive|reset]",
        summary="Launch the 8-track zero-LLM Interactive Dojo with live setup probes, hands-on drills, and skill tree.",
        examples=("/tutor", "/tutor map", "/tutor 6", "/tutor drill 6 hero.glb | detailed | zoom:hands"),
        subcommands=(
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "map",
            "drill",
            "next",
            "interactive",
            "reset",
            "cockpit",
            "models",
            "privacy",
            "do",
            "bricks",
            "creative",
            "vim",
            "consolidate",
        ),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/session",
        group="Session",
        usage="/session [new <goal> [graph.json] | resume | teach | check <answer> | repair [note] | status | graph]",
        summary="Persistent step->check->repair teaching loop: one reasoning step at a time, with logged repairs and resumable state.",
        examples=("/session new is-mammal", "/session teach", "/session check because premises"),
        subcommands=("new", "resume", "teach", "check", "repair", "status", "graph"),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/teach",
        group="Session",
        usage="/teach [off|brief|deep|status|<file|topic>]",
        summary="Explain why/how things work cleanly in chat (+ post-/do debrief) or run a one-shot explanation.",
        examples=("/teach brief", "/teach deep", "/teach off", "/teach engine/remote.py"),
        active_key="teach_mode",
        subcommands=("off", "brief", "deep", "status"),
        show_in_help=False,
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/codemap",
        group="Plan & Exec",
        usage="/codemap [query|--regen]",
        summary="Show PageRank codebase symbol map or regenerate docs/CODEMAP.md.",
        examples=("/codemap", "/codemap router", "/codemap --regen"),
        subcommands=("--regen",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/new",
        group="Session",
        help_cmd="/new | /clear | /quit",
        help_desc="Fresh chat | clear | exit (/reset /q)",
        usage="/new",
        summary="Start a fresh conversation with static system prompt intact.",
        examples=("/new",),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/clear",
        group="Session",
        usage="/clear",
        summary="Clear the visible terminal scrollback feed while keeping conversation history intact.",
        examples=("/clear",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/reset",
        group="Session",
        usage="/reset",
        summary="Reset session flags, conversation history, pinned files, $VAR bricks, and quick actions.",
        examples=("/reset", "/new"),
        in_autocomplete=False,
        show_in_help=False,
        async_mode="sync_guard",
    ),
    SlashCmdSpec(
        name="/quit",
        group="Session",
        usage="/quit",
        summary="Exit REPL cleanly (prompts before consolidating if local :8080 has pending work).",
        examples=("/quit", "/q"),
        aliases=("/q", "/exit"),
        show_in_help=False,
        async_mode="exit",
    ),
    SlashCmdSpec(
        name="/incognito",
        group="Session",
        usage="/incognito [on|off|status]",
        summary="Amnesic private mode: blank context (zero memories/lessons/history/vault/traces/settings persistence).",
        examples=("/incognito", "/incognito on", "/incognito off", "/amnesic"),
        active_key="incognito",
        subcommands=("on", "off", "status"),
        aliases=("/amnesic", "/private"),
        show_in_help=False,
        async_mode="immediate",
    ),
)

SLASH_COMMANDS: tuple[str, ...] = tuple(spec.name for spec in SLASH_CMD_SPECS if spec.in_autocomplete)

SUBCOMMAND_OPTIONS: dict[str, tuple[str, ...]] = {
    spec.name: spec.subcommands for spec in SLASH_CMD_SPECS if spec.subcommands
}

SETTING_VALUE_OPTIONS: dict[str, tuple[str, ...]] = {
    "keymap": ("standard", "vim"),
    "preview_mode": ("auto", "kitty", "iterm2", "sixel", "blocks", "off"),
    "auto_preview": ("on", "off"),
    "show_thoughts": ("on", "off"),
    "verbose": ("on", "off"),
    "auto_save": ("on", "off"),
    "route_mode": ("auto", "fast", "caveman", "best"),
    "prefer_device": ("default", "balanced", "gpu", "cpu", "cpu-only"),
    "spec_mode": ("default", "ngram", "ngram-strict", "ngram-cache", "ngram-simple", "off"),
    "reasoning_effort": ("auto", "low", "high", "max", "off"),
    "extra_tools": ("on", "off"),
    "autonomy": ("cautious", "autonomous", "unleashed"),
    "auto_test": ("on", "off"),
    "diff_critic": ("on", "off"),
    "static_lint": ("on", "off"),
    "voice_vad": ("on", "off"),
    "tts_voice": ("auto", "male", "female", "off"),
    "online_mode": ("offline", "hybrid", "online"),
    "require_vpn": ("mullvad", "tor", "off"),
    "remote_provider": ("nanogpt", "custom"),
    "remote_lane": ("coding", "uncensored", "tee"),
    "remote_memory": ("tee", "strip", "allow"),
}

SHORT_ALIAS_MAP: dict[str, str] = {
    "/s": "/status",
    "/d": "/diff",
    "/p": "/preview",
    "/o": "/open",
    "/v": "/voice",
    "/r": "/resume",
    "/c": "/commit",
    "/m": "/model",
    "/e": "/exec",
    "/w": "/swarm",
}

_SPECS_BY_NAME: dict[str, SlashCmdSpec] = {spec.name.lower(): spec for spec in SLASH_CMD_SPECS}

_ALIAS_TO_CANONICAL: dict[str, str] = {**SHORT_ALIAS_MAP}
for _spec in SLASH_CMD_SPECS:
    for _al in _spec.aliases:
        _ALIAS_TO_CANONICAL.setdefault(_al.lower(), _spec.name.lower())

SUBCOMMAND_HINTS: dict[str, dict[str, str]] = {
    "/reasoning": {
        "auto": "low on chat/xs/wrap_up, high on caveman/xl//do",
        "low": "fast low-thinking responses",
        "high": "deeper step-by-step reasoning",
        "max": "maximum reasoning budget",
        "off": "omit reasoning_effort parameter",
        "status": "show active reasoning gear",
    },
    "/online": {
        "offline": "100% local only (default)",
        "auto": "hybrid: local xs/caveman, remote xl/swarm",
        "tee": "pin hardware-attested TEE lane & memory",
        "remote": "route all tiers to NanoGPT (VPN-guarded)",
        "hybrid": "local xs/caveman + remote xl/swarm",
        "online": "full remote routing (VPN-guarded)",
        "status": "show mode, VPN, lane, and budget",
        "models": "list remote model catalog",
        "model": "pin a remote model slug",
    },
    "/consolidate": {
        "--dry-run": "preview lessons/merges without writing",
        "--repo": "scope trajectories to repo path",
        "--limit": "max new trajectories per pass",
    },
    "/tutor": {
        "1": "Status bar & gears",
        "2": "Routing & privacy",
        "3": "Execution & cache hygiene",
        "4": "Memory & recall",
        "5": "Offline consolidation",
        "6": "Diagnostics & recovery",
    },
    "/teach": {
        "off": "direct concise replies only (default)",
        "brief": "add 2-4 line Why / How it works notes in chat + /do debrief",
        "deep": "structured architecture walkthroughs, trade-offs & check prompt",
        "status": "show current teach_mode",
    },
    "/keybind": {
        "list": "show active keybindings per mode",
        "actions": "list built-in action names",
        "set": "bind <mode> <key> <action|/cmd>",
        "leader": "rebind leader prefix key",
        "reset": "restore default bindings",
    },
    "/power": {
        "status": "show GPU watts/temps, CPU EPP, boost",
        "eco": "212W GPU cap + POWER_SAVING + balance_power",
        "overnight": "212W GPU cap + power EPP + boost off",
        "auto": "restore stock 304W + balance_performance",
        "persist": "print systemd boot-service install command",
    },
    "/incognito": {
        "on": "blank amnesic session (zero disk/memory/history reads or writes)",
        "off": "wipe ephemeral chat and restore normal persistent workspace",
        "status": "show current incognito mode status",
    },
}

ROUTE_COMMAND_NAMES: tuple[str, ...] = tuple(
    dict.fromkeys(
        name
        for spec in SLASH_CMD_SPECS
        if spec.async_mode == "route"
        for name in (spec.name, *spec.aliases)
        if name not in SHORT_ALIAS_MAP
    )
)

IMMEDIATE_EXACT_COMMANDS: frozenset[str] = frozenset(
    {"/help", "/h", "/status", "/health", "/plan", "/cancel", "/stop", "/new", "/clear"}
)

WORKER_SYNC_EXCLUDED_COMMANDS: frozenset[str] = frozenset(
    spec.name for spec in SLASH_CMD_SPECS if spec.async_mode == "worker"
)


def expand_short_alias(first_line: str) -> str:
    """Expand 1-letter command aliases like `/s` or `/r latest` to their full name."""
    parts = first_line.split(maxsplit=1)
    if not parts:
        return first_line
    head = parts[0].lower()
    mapped = SHORT_ALIAS_MAP.get(head)
    if not mapped:
        return first_line
    return f"{mapped} {parts[1]}" if len(parts) > 1 else mapped


def is_immediate_command(low: str, immediate_table_keys: Sequence[str] | set[str] | dict[str, object]) -> bool:
    """Return True if normalized lowercase command runs synchronously without blocking on the worker."""
    expanded = expand_short_alias(low).lower()
    if expanded in IMMEDIATE_EXACT_COMMANDS or expanded in ROUTE_COMMAND_NAMES:
        return True
    if any(expanded.startswith(cmd + " ") for cmd in ROUTE_COMMAND_NAMES):
        return True
    sync_cmds = tuple(k for k in immediate_table_keys if k not in WORKER_SYNC_EXCLUDED_COMMANDS)
    return expanded in sync_cmds or any(expanded.startswith(cmd + " ") for cmd in sync_cmds)


def build_help_sections() -> list[tuple[str, list[tuple[str, str]]]]:
    """Return grouped `(group_title, [(help_cmd, help_desc), ...])` sections for `/help`."""
    grouped: dict[str, list[tuple[str, str]]] = {g: [] for g in HELP_GROUP_ORDER}
    for spec in SLASH_CMD_SPECS:
        if spec.show_in_help and spec.help_cmd:
            grouped.setdefault(spec.group, []).append((spec.help_cmd, spec.help_desc))
    return [(g, grouped[g]) for g in HELP_GROUP_ORDER if grouped.get(g)]


HELP_ROWS: tuple[tuple[str, str, str], ...] = tuple(
    (spec.group, spec.help_cmd, spec.help_desc)
    for spec in SLASH_CMD_SPECS
    if spec.show_in_help and spec.help_cmd
)


def _get_setting_values(raw_key: str) -> tuple[str, ...]:
    key = raw_key.lower()
    try:
        from core.settings import SETTING_ALIASES

        key = SETTING_ALIASES.get(key, key)
    except Exception:
        pass
    if key == "remote_model":
        try:
            from engine.remote import list_known_remote_models

            return tuple(list_known_remote_models())
        except Exception:
            return ()
    return SETTING_VALUE_OPTIONS.get(key, ())


def _get_recent_session_ids() -> tuple[str, ...]:
    try:
        from core.sessions import list_chat_sessions

        rows = list_chat_sessions(limit=10)
        return tuple(str(r.get("id") or "").strip() for r in rows if str(r.get("id") or "").strip())
    except Exception:
        return ()


_PATH_SKIP_DIRS = frozenset(
    {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", ".mypy_cache", "dist", "build", ".tox"}
)
_PATH_ARG_COMMANDS = frozenset({"/open", "/preview", "/see", "/cwd", "/view"})
_VIRTUAL_AT_REFS: tuple[tuple[str, str], ...] = (
    ("@chat", "scrollback"),
    ("@last", "last message"),
    ("@clipboard", "clipboard"),
)


def _quickfile_matches(
    base_dir: Path,
    stem: str,
    *,
    dirs_only: bool = False,
    at_prefix: bool = False,
    already: set[str] | None = None,
    limit: int = 30,
    max_depth: int = 4,
) -> list[str]:
    """Find workspace files/dirs across subdirectories by stem prefix/substring for `@` quickfiles."""
    if not base_dir.is_dir():
        return []
    low_stem = (stem or "").strip().lower()
    show_hidden = low_stem.startswith(".")
    seen = set(already or ())
    starts_hits: list[str] = []
    fn_contains_hits: list[str] = []
    path_contains_hits: list[str] = []
    base_depth = len(base_dir.parts)
    visited_dirs = 0
    for dirpath, dirnames, filenames in os.walk(base_dir):
        cur = Path(dirpath)
        depth = len(cur.parts) - base_depth
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in _PATH_SKIP_DIRS and (show_hidden or not d.startswith(".")) and depth < max_depth
        )
        visited_dirs += 1
        if visited_dirs > 250:
            break
        rel_parent = "" if cur == base_dir else cur.relative_to(base_dir).as_posix() + "/"
        if dirs_only:
            for d in dirnames:
                rel_d = f"{rel_parent}{d}/"
                cand = f"@{rel_d}" if at_prefix else rel_d
                if cand in seen:
                    continue
                low_d = d.lower()
                if not low_stem or low_d.startswith(low_stem):
                    starts_hits.append(cand)
                    seen.add(cand)
                elif low_stem in low_d:
                    fn_contains_hits.append(cand)
                    seen.add(cand)
            continue
        for fn in sorted(filenames):
            if not show_hidden and fn.startswith("."):
                continue
            rel_f = f"{rel_parent}{fn}"
            cand = f"@{rel_f}" if at_prefix else rel_f
            if cand in seen:
                continue
            low_fn = fn.lower()
            if not low_stem or low_fn.startswith(low_stem):
                starts_hits.append(cand)
                seen.add(cand)
            elif low_stem in low_fn:
                fn_contains_hits.append(cand)
                seen.add(cand)
            elif not already and low_stem in rel_f.lower():
                path_contains_hits.append(cand)
                seen.add(cand)
        if len(starts_hits) >= limit:
            break
    if starts_hits or fn_contains_hits:
        return (starts_hits + fn_contains_hits)[:limit]
    return path_contains_hits[:limit]


def complete_path_token(
    raw_prefix: str,
    *,
    cwd: str | None = None,
    dirs_only: bool = False,
    at_prefix: bool = False,
    quickfiles: bool = False,
    limit: int = 30,
) -> list[str]:
    """Complete relative/home/absolute paths under `cwd` plus nested `@` quickfile matches."""
    cleaned = (raw_prefix or "").split("#", 1)[0]
    base_dir = Path(cwd).expanduser() if cwd else Path.cwd()
    lead = ""
    if cleaned.startswith("~/"):
        search_str = cleaned[2:]
        scan_root = Path.home()
        lead = "~/"
    elif cleaned.startswith("/"):
        search_str = cleaned[1:]
        scan_root = Path("/")
        lead = "/"
    else:
        search_str = cleaned
        scan_root = base_dir

    if "/" in search_str:
        parent_rel, stem = search_str.rsplit("/", 1)
        scan_dir = scan_root / parent_rel
        rel_dir = f"{lead}{parent_rel}/"
    else:
        stem = search_str
        scan_dir = scan_root
        rel_dir = lead

    dirs_out: list[str] = []
    files_out: list[str] = []
    if scan_dir.is_dir():
        try:
            entries = list(scan_dir.iterdir())
        except OSError:
            entries = []
        show_hidden = stem.startswith(".")
        low_stem = stem.lower()
        # Exact-case prefix hits stay ahead of case-insensitive fallback hits.
        exact_dirs: list[str] = []
        ci_dirs: list[str] = []
        exact_files: list[str] = []
        ci_files: list[str] = []
        for ent in sorted(entries, key=lambda p: p.name.lower()):
            name = ent.name
            if name in _PATH_SKIP_DIRS:
                continue
            if not show_hidden and name.startswith("."):
                continue
            if stem:
                if name.startswith(stem):
                    pass
                elif name.lower().startswith(low_stem):
                    pass
                else:
                    continue
            is_dir = ent.is_dir()
            if dirs_only and not is_dir:
                continue
            item = f"{rel_dir}{name}/" if is_dir else f"{rel_dir}{name}"
            if at_prefix:
                item = "@" + item
            if is_dir:
                (exact_dirs if name.startswith(stem) else ci_dirs).append(item)
            else:
                (exact_files if name.startswith(stem) else ci_files).append(item)
        dirs_out = exact_dirs + ci_dirs
        files_out = exact_files + ci_files

    combined = (dirs_out + files_out)[:limit]
    if (at_prefix or quickfiles) and not lead and "/" not in search_str and len(combined) < limit:
        seen = set(combined)
        extra = _quickfile_matches(
            base_dir,
            stem,
            dirs_only=dirs_only,
            at_prefix=at_prefix,
            already=seen,
            limit=limit - len(combined),
        )
        combined.extend(extra)
    return combined[:limit]


def resolve_cmd_spec(query: str) -> SlashCmdSpec | None:
    """Resolve `/cmd`, bare `cmd`, or any alias (e.g. `/think`, `q`) via `SLASH_CMD_SPECS`."""
    raw = (query or "").strip().lower()
    if not raw:
        return None
    cand = raw if raw.startswith("/") else f"/{raw}"
    canon = _ALIAS_TO_CANONICAL.get(cand, cand)
    spec = _SPECS_BY_NAME.get(canon)
    if spec is not None:
        return spec
    return _SPECS_BY_NAME.get(cand)


def search_cmd_specs(term: str) -> list[SlashCmdSpec]:
    """Case-insensitive keyword search across registered command specs."""
    q = (term or "").strip().lower()
    if not q:
        return [s for s in SLASH_CMD_SPECS if s.in_autocomplete or s.show_in_help]
    out: list[SlashCmdSpec] = []
    seen: set[str] = set()
    for spec in SLASH_CMD_SPECS:
        hay = " ".join(
            [
                spec.name,
                spec.group,
                spec.help_cmd,
                spec.help_desc,
                spec.usage,
                spec.summary,
                " ".join(spec.aliases),
                " ".join(spec.subcommands),
                " ".join(spec.examples),
            ]
        ).lower()
        if q in hay and spec.name not in seen:
            out.append(spec)
            seen.add(spec.name)
    return out


def _read_session_active_value(spec: SlashCmdSpec, session: Any) -> str:
    if session is None or not spec.active_key:
        return ""
    key = spec.active_key
    state = getattr(session, "state", None)
    for src in (state, session):
        if src is not None and hasattr(src, key):
            val = getattr(src, key)
            if isinstance(val, bool):
                return "on" if val else "off"
            if val not in (None, ""):
                return str(val)
    if key == "keymap":
        return str(getattr(session, "keymap", "") or "")
    return ""


def get_cmd_detail(spec: SlashCmdSpec, *, session: Any = None) -> dict[str, Any]:
    """Build single-source detailed help metadata for `spec` with optional live active state."""
    return {
        "name": spec.name,
        "group": spec.group,
        "usage": spec.usage or spec.help_cmd or spec.name,
        "summary": spec.summary or spec.help_desc or "",
        "aliases": tuple(spec.aliases),
        "valid_values": tuple(spec.subcommands),
        "examples": tuple(spec.examples),
        "active_value": _read_session_active_value(spec, session),
    }


def complete_slash_with_hints(
    line_before_cursor: str,
    *,
    resume_ids: Sequence[str] | None = None,
    cwd: str | None = None,
) -> list[tuple[str, str]]:
    """Return `(candidate, short_hint)` pairs for context-aware Tab completion."""
    raw = line_before_cursor or ""
    trailing_ws = bool(raw and raw[-1].isspace())
    cur_tok = "" if (not raw or trailing_ws) else raw.rsplit(maxsplit=1)[-1]
    active_line = raw.rsplit("\n", 1)[-1]
    stripped = active_line.lstrip()
    if stripped.lower().startswith(("/k ", "/palette ", "/? ")):
        try:
            from engine.ux_palette import complete_palette_with_hints

            q_pal = stripped[stripped.find(" ") + 1 :].strip()
            return complete_palette_with_hints(q_pal, limit=14)
        except Exception:
            return []
    if cur_tok.startswith("@"):
        stem = cur_tok[1:]
        v_hits = [
            (ref, h)
            for ref, h in _VIRTUAL_AT_REFS
            if stem and ref[1:].startswith(stem.lower())
        ]
        paths = [(p, "path") for p in complete_path_token(stem, cwd=cwd, at_prefix=True, quickfiles=True)]
        return (paths + v_hits) if not stem else (v_hits + paths)
    if cur_tok.lower().startswith("img:"):
        return [("img:" + p, "image") for p in complete_path_token(cur_tok[4:], cwd=cwd, at_prefix=False, quickfiles=True)]
    if cur_tok.lower().startswith("refs:"):
        return [("refs:" + p, "refs dir") for p in complete_path_token(cur_tok[5:], cwd=cwd, dirs_only=True, at_prefix=False, quickfiles=True)]

    active_line = raw.rsplit("\n", 1)[-1]
    stripped = active_line.lstrip()
    parts = stripped.split(maxsplit=1)
    if len(parts) == 2 or (parts and active_line[-1:].isspace()):
        raw_head = parts[0].lower()
        head = _ALIAS_TO_CANONICAL.get(raw_head, raw_head)
        tail = parts[1] if len(parts) == 2 else ""
        tail_ends_ws = bool(tail and tail[-1].isspace())
        tail_toks = tail.split()

        if head == "/palette":
            try:
                from engine.ux_palette import complete_palette_with_hints

                return complete_palette_with_hints(tail.strip(), limit=14)
            except Exception:
                return []

        # Token 3: `/settings <key> [val_prefix]`
        if head == "/settings" and (
            (len(tail_toks) == 1 and tail_ends_ws)
            or (len(tail_toks) == 2 and not tail_ends_ws)
        ):
            raw_k = tail_toks[0].lower()
            opts = _get_setting_values(raw_k)
            prefix = tail_toks[1].lower() if len(tail_toks) == 2 else ""
            if raw_k in ("remote_model", "remote_swarm_model", "api_model"):
                starts = [o for o in opts if o.lower().startswith(prefix)]
                contains = [o for o in opts if prefix and prefix in o.lower() and o not in starts]
                return [(o, "remote model") for o in (starts + contains)]
            return [(o, raw_k) for o in opts if o.lower().startswith(prefix)]

        # Token 3: `/online <subcmd> [arg_prefix]`
        if head == "/online" and (
            (len(tail_toks) == 1 and tail_ends_ws)
            or (len(tail_toks) == 2 and not tail_ends_ws)
        ):
            sub_c = tail_toks[0].lower()
            arg_prefix = tail_toks[1].lower() if len(tail_toks) == 2 else ""
            if sub_c == "model":
                try:
                    from engine.remote import list_known_remote_models

                    m_list = list_known_remote_models()
                except Exception:
                    m_list = []
                starts = [m for m in m_list if m.lower().startswith(arg_prefix)]
                contains = [m for m in m_list if arg_prefix and arg_prefix in m.lower() and m not in starts]
                return [(m, "model") for m in (starts + contains)]
            online_sub_opts = {
                "models": ("all", "coding", "uncensored", "tee"),
                "vpn": ("mullvad", "tor", "off"),
                "lane": ("coding", "uncensored", "tee"),
                "memory": ("tee", "strip", "allow"),
                "rotate": ("auto", "off", "ch", "se", "nl", "de", "no", "is", "any"),
            }.get(sub_c, ())
            return [(o, f"/online {sub_c}") for o in online_sub_opts if o.startswith(arg_prefix)]

        # Token 3: `/swarm <subcmd> [arg_prefix]`
        if head == "/swarm" and (
            (len(tail_toks) == 1 and tail_ends_ws)
            or (len(tail_toks) == 2 and not tail_ends_ws)
        ):
            sub_c = tail_toks[0].lower()
            arg_prefix = tail_toks[1].lower() if len(tail_toks) == 2 else ""
            if sub_c == "hybrid":
                return [(o, "/swarm hybrid") for o in ("on", "off", "status") if o.startswith(arg_prefix)]
            if sub_c == "model":
                try:
                    from engine.remote import list_known_remote_models

                    m_list = ["auto", *list_known_remote_models()]
                except Exception:
                    m_list = ["auto"]
                starts = [m for m in m_list if m.lower().startswith(arg_prefix)]
                contains = [m for m in m_list if arg_prefix and arg_prefix in m.lower() and m not in starts]
                return [(m, "swarm model") for m in (starts + contains)]
            return []

        # Token 3: `/power persist [eco|overnight]`
        if head == "/power" and (
            (len(tail_toks) == 1 and tail_ends_ws)
            or (len(tail_toks) == 2 and not tail_ends_ws)
        ):
            if tail_toks[0].lower() == "persist":
                arg_prefix = tail_toks[1].lower() if len(tail_toks) == 2 else ""
                return [(o, "boot profile") for o in ("eco", "overnight") if o.startswith(arg_prefix)]
            return []

        # Token 3: `/pin drop <name|index|all>` or `/consolidate --repo <dir>` or `/vault remote <scheme>`
        if (len(tail_toks) == 1 and tail_ends_ws) or (len(tail_toks) == 2 and not tail_ends_ws):
            sub_c = tail_toks[0].lower()
            arg_prefix = tail_toks[1] if len(tail_toks) == 2 else ""
            if head == "/pin" and sub_c in ("drop", "rm", "del", "unpin"):
                opts = [("all", "drop all pinned")] if "all".startswith(arg_prefix.lower()) else []
                opts.extend(
                    (p, "path")
                    for p in complete_path_token(arg_prefix.lstrip("@"), cwd=cwd, quickfiles=True)
                )
                return opts
            if head == "/consolidate" and sub_c == "--repo":
                return [(p, "repo dir") for p in complete_path_token(arg_prefix, cwd=cwd, dirs_only=True, quickfiles=True)]
            if head == "/vault" and sub_c == "remote":
                return [(s, "remote uri") for s in ("git:", "dir:", "sftp:", "https://") if s.startswith(arg_prefix.lower())]

        # Token 3: `/keybind <subcmd> [mode_prefix]`
        if head == "/keybind" and (
            (len(tail_toks) == 1 and tail_ends_ws)
            or (len(tail_toks) == 2 and not tail_ends_ws)
        ):
            sub_c = tail_toks[0].lower()
            arg_prefix = tail_toks[1].lower() if len(tail_toks) == 2 else ""
            if sub_c in ("list", "ls", "show", "set", "map", "bind", "reset", "unmap", "unbind"):
                return [(m, "keybind mode") for m in ("normal", "visual", "insert", "leader") if m.startswith(arg_prefix)]
            return []

        # Token 3: `/voice mic [source_prefix]`
        if head == "/voice" and (
            (len(tail_toks) == 1 and tail_ends_ws)
            or (len(tail_toks) == 2 and not tail_ends_ws)
        ):
            sub_c = tail_toks[0].lower()
            arg_prefix = tail_toks[1].lower() if len(tail_toks) == 2 else ""
            if sub_c in ("mic", "mics", "source", "sources"):
                try:
                    from engine.media_ops import list_audio_sources

                    _def_s, all_srcs = list_audio_sources()
                    mics = [s for s in all_srcs if not str(s.get("name", "")).endswith(".monitor")]
                except Exception:
                    mics = []
                starts = [s for s in mics if s["name"].lower().startswith(arg_prefix)]
                contains = [
                    s
                    for s in mics
                    if arg_prefix
                    and (arg_prefix in s["name"].lower() or arg_prefix in str(s.get("desc", "")).lower())
                    and s not in starts
                ]
                out_mics: list[tuple[str, str]] = []
                seen_n: set[str] = set()
                for s in starts + contains:
                    n = s["name"]
                    if n not in seen_n:
                        seen_n.add(n)
                        out_mics.append((n, str(s.get("desc") or "mic")[:32]))
                return out_mics
            return []

        # Multi-token trailing pipe/flag completions (`/3d hero | spl`, `/do fix --sw`, `/img edit path`)
        if (len(tail_toks) >= 2 and tail_ends_ws) or len(tail_toks) >= 2:
            last_tok = "" if tail_ends_ws else tail_toks[-1]
            prev_tok = tail_toks[-1] if tail_ends_ws else (tail_toks[-2] if len(tail_toks) >= 2 else "")
            if head == "/see" and (prev_tok == "|" or "|" in tail):
                if last_tok.lower().startswith("compare:"):
                    pref_c = last_tok.split(":", 1)[1]
                    return [(f"compare:{p}", "compare image/3d") for p in complete_path_token(pref_c, cwd=cwd, quickfiles=True)]
                if last_tok or prev_tok == "|":
                    opts_see = SUBCOMMAND_OPTIONS.get("/see", ())
                    matched_see = [(o, "/see mode/modifier") for o in opts_see if o.startswith(last_tok.lower())]
                    if matched_see:
                        return matched_see
            if head == "/3d" and (prev_tok == "|" or "|" in tail):
                if last_tok or prev_tok == "|":
                    opts_3d = SUBCOMMAND_OPTIONS.get("/3d", ())
                    matched_3d = [(o, "/3d modifier") for o in opts_3d if o.startswith(last_tok.lower())]
                    if matched_3d:
                        return matched_3d
                    if prev_tok in ("assemble", "graft", "|"):
                        return [(p, "asset/path") for p in complete_path_token(last_tok, cwd=cwd, quickfiles=True)]
            if head == "/img" and (
                tail_toks[0].lower() in ("edit", "layerize", "rmbg") and len(tail_toks) <= 2 and (tail_ends_ws or len(tail_toks) == 2)
            ):
                return [(p, "image") for p in complete_path_token(last_tok, cwd=cwd, quickfiles=True)]
            if head in ("/do", "/exec", "/consolidate") and last_tok.startswith("-"):
                opts_f = SUBCOMMAND_OPTIONS.get(head, ())
                hints_f = SUBCOMMAND_HINTS.get(head, {})
                return [(o, hints_f.get(o, "")) for o in opts_f if o.startswith(last_tok.lower())]

        if head == "/open":
            prefix = "" if (not tail_toks or tail_ends_ws) else tail_toks[-1]
            at_pref = prefix.startswith("@")
            return [
                (p, "file/dir")
                for p in complete_path_token(prefix.lstrip("@"), cwd=cwd, at_prefix=at_pref, quickfiles=True)
            ]

        if head in _PATH_ARG_COMMANDS and ((not tail_toks) or len(tail_toks) == 1):
            prefix = tail_toks[0] if (tail_toks and not tail_ends_ws) else ""
            if tail_toks and tail_ends_ws:
                return []
            if head == "/cwd":
                return [(p, "dir") for p in complete_path_token(prefix, cwd=cwd, dirs_only=True, quickfiles=bool(prefix))]
            if head == "/preview":
                modes = [(o, "protocol") for o in SUBCOMMAND_OPTIONS.get("/preview", ()) if o.startswith(prefix.lower())]
                paths = [(p, "path") for p in complete_path_token(prefix, cwd=cwd, quickfiles=bool(prefix))]
                seen_p: set[str] = set()
                merged: list[tuple[str, str]] = []
                for item, h in modes + paths:
                    if item not in seen_p:
                        seen_p.add(item)
                        merged.append((item, h))
                return merged
            return [(p, "path") for p in complete_path_token(prefix, cwd=cwd, quickfiles=True)]

        if (tail_toks and tail_ends_ws) or len(tail_toks) >= 2:
            return []
        prefix = tail_toks[0] if tail_toks else ""
        if head in ("/pin", "/codemap"):
            opts_p = [(o, SUBCOMMAND_HINTS.get(head, {}).get(o, "subcmd")) for o in SUBCOMMAND_OPTIONS.get(head, ()) if o.startswith(prefix.lower())]
            at_pref = head == "/pin"
            clean_p = prefix.lstrip("@")
            paths_p = [(p, "path") for p in complete_path_token(clean_p, cwd=cwd, at_prefix=at_pref, quickfiles=True)]
            seen_kp: set[str] = set()
            merged_kp: list[tuple[str, str]] = []
            for item, h in opts_p + paths_p:
                if item not in seen_kp:
                    seen_kp.add(item)
                    merged_kp.append((item, h))
            return merged_kp
        if head == "/teach":
            opts_t = [(o, SUBCOMMAND_HINTS.get("/teach", {}).get(o, "")) for o in SUBCOMMAND_OPTIONS.get("/teach", ()) if o.startswith(prefix.lower())]
            paths_t = [(p, "file") for p in complete_path_token(prefix.lstrip("@"), cwd=cwd, quickfiles=bool(prefix))]
            seen_t: set[str] = set()
            merged_t: list[tuple[str, str]] = []
            for item, h in opts_t + paths_t:
                if item not in seen_t:
                    seen_t.add(item)
                    merged_t.append((item, h))
            return merged_t
        if head == "/help":
            low_p = prefix.lower()
            if low_p.startswith("-"):
                return [("--search", "search help topics")] if "--search".startswith(low_p) else []
            out_h: list[tuple[str, str]] = []
            for sp in SLASH_CMD_SPECS:
                if not sp.in_autocomplete:
                    continue
                if not low_p:
                    out_h.append((sp.name, sp.summary or sp.help_desc))
                elif low_p.startswith("/") and sp.name.startswith(low_p):
                    out_h.append((sp.name, sp.summary or sp.help_desc))
                elif not low_p.startswith("/") and sp.name.lstrip("/").startswith(low_p):
                    out_h.append((sp.name.lstrip("/"), sp.summary or sp.help_desc))
            return out_h
        if head == "/resume":
            base = list(SUBCOMMAND_OPTIONS.get("/resume", ("latest", "list")))
            dyn = list(resume_ids) if resume_ids is not None else list(_get_recent_session_ids())
            combined = tuple(dict.fromkeys(base + dyn))
            return [(o, "session") for o in combined if o.startswith(prefix)]
        opts = SUBCOMMAND_OPTIONS.get(head, ())
        hints_map = SUBCOMMAND_HINTS.get(head, {})
        if head == "/model":
            if prefix.startswith(("~/", "/", "./", "../")):
                return [(p, "gguf/path") for p in complete_path_token(prefix, cwd=cwd)]
            try:
                from engine.remote import list_known_remote_models

                remote_m = [m for m in list_known_remote_models() if not prefix or prefix.lower() in m.lower()]
            except Exception:
                remote_m = []
            local_opts = [(o, "tier/mode") for o in opts if o.startswith(prefix.lower())]
            rem_opts = [(m, "remote") for m in remote_m]
            path_opts = (
                [(p, "path") for p in complete_path_token(prefix, cwd=cwd, quickfiles=True) if p.endswith(("/", ".gguf"))]
                if prefix
                else []
            )
            seen_m: set[str] = set()
            merged_m: list[tuple[str, str]] = []
            for it, h in local_opts + path_opts + rem_opts:
                if it not in seen_m:
                    seen_m.add(it)
                    merged_m.append((it, h))
            return merged_m
        if head == "/settings":
            out_s: list[tuple[str, str]] = []
            for o in opts:
                if o.startswith(prefix.lower()):
                    vals = SETTING_VALUE_OPTIONS.get(o, ())
                    hint = "|".join(vals[:4]) if vals else "group/key"
                    out_s.append((o, hint))
            return out_s
        return [(o, hints_map.get(o, "")) for o in opts if o.lower().startswith(prefix.lower())]
    if stripped.startswith("/"):
        low_cmd = stripped.lower()
        primary = [
            (spec.name, spec.summary or spec.help_desc)
            for spec in SLASH_CMD_SPECS
            if spec.in_autocomplete and spec.name.startswith(low_cmd)
        ]
        seen_names = {n for n, _ in primary}
        if len(low_cmd) >= 2:
            for spec in SLASH_CMD_SPECS:
                for al in spec.aliases:
                    if len(al) > 2 and al.startswith(low_cmd) and al not in seen_names:
                        seen_names.add(al)
                        primary.append((al, f"alias -> {spec.name}"))
        return primary
    return []


def complete_slash_line(
    line_before_cursor: str,
    *,
    resume_ids: Sequence[str] | None = None,
    cwd: str | None = None,
) -> list[str]:
    """Return Tab-completion candidates for `/commands`, `@path` attachments, path args, `/settings`, and `/resume`."""
    return [item for item, _hint in complete_slash_with_hints(line_before_cursor, resume_ids=resume_ids, cwd=cwd)]
