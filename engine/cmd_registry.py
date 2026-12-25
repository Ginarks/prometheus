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
    subcommands: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    in_autocomplete: bool = True
    show_in_help: bool = True
    async_mode: str = "immediate"  # immediate | sync_guard | worker | route | attach | exit


HELP_GROUP_ORDER: tuple[str, ...] = (
    "Plan & Exec",
    "Code & Git",
    "Model & Runtime",
    "Media & Voice",
    "Tools & Settings",
    "Session",
)

SLASH_CMD_SPECS: tuple[SlashCmdSpec, ...] = (
    # --- Plan & Exec ---
    SlashCmdSpec(
        name="/plan",
        group="Plan & Exec",
        help_cmd="/plan [goal] | /do",
        help_desc="Split goal or /do to plan + finish now",
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/do",
        group="Plan & Exec",
        aliases=("/go",),
        show_in_help=False,
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/exec",
        group="Plan & Exec",
        help_cmd="/exec [loop] | /swarm",
        help_desc="Run steps ('--for 30m') or swarm",
        subcommands=("loop", "--until-done", "--for", "--deadline"),
        aliases=("/e", "/step"),
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/swarm",
        group="Plan & Exec",
        subcommands=("status", "waves", "race"),
        show_in_help=False,
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/cancel",
        group="Plan & Exec",
        help_cmd="/cancel",
        help_desc="Cancel task & clear approvals (/stop)",
        aliases=("/stop",),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/stop",
        group="Plan & Exec",
        show_in_help=False,
        async_mode="immediate",
    ),
    # --- Code & Git ---
    SlashCmdSpec(
        name="/diff",
        group="Code & Git",
        help_cmd="/diff | /commit [msg]",
        help_desc="Show git diff or stage + commit",
        aliases=("/d",),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/commit",
        group="Code & Git",
        aliases=("/c",),
        show_in_help=False,
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/undo",
        group="Code & Git",
        help_cmd="/undo [list|N]",
        help_desc="Restore checkpoint from an earlier turn",
        subcommands=("list",),
        async_mode="sync_guard",
    ),
    SlashCmdSpec(
        name="/worktree",
        group="Code & Git",
        help_cmd="/worktree [cmd]",
        help_desc="Branch sandbox: start|diff|apply|drop",
        subcommands=("start", "status", "diff", "apply", "drop"),
        async_mode="sync_guard",
    ),
    SlashCmdSpec(
        name="/cwd",
        group="Code & Git",
        help_cmd="/cwd | /view | /pin @f",
        help_desc="Switch dir, view file, or pin @file",
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/view",
        group="Code & Git",
        show_in_help=False,
        async_mode="immediate",
    ),
    # --- Model & Runtime ---
    SlashCmdSpec(
        name="/model",
        group="Model & Runtime",
        help_cmd="/model [tier] | /online",
        help_desc="Switch local tier or remote/hybrid mode",
        subcommands=("auto", "fast", "caveman", "best", "suggest", "setup"),
        aliases=("/m",),
        async_mode="route",
    ),
    SlashCmdSpec(
        name="/auto",
        group="Model & Runtime",
        show_in_help=False,
        async_mode="route",
    ),
    SlashCmdSpec(
        name="/fast",
        group="Model & Runtime",
        show_in_help=False,
        async_mode="route",
    ),
    SlashCmdSpec(
        name="/caveman",
        group="Model & Runtime",
        show_in_help=False,
        async_mode="route",
    ),
    SlashCmdSpec(
        name="/best",
        group="Model & Runtime",
        aliases=("/deep", "/q3", "/q4"),
        show_in_help=False,
        async_mode="route",
    ),
    SlashCmdSpec(
        name="/prefer",
        group="Model & Runtime",
        help_cmd="/prefer | /spec [mode]",
        help_desc="Compute (gpu|cpu|cpu-only) or /spec",
        subcommands=("default", "balanced", "gpu", "cpu", "cpu-only", "status"),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/spec",
        group="Model & Runtime",
        subcommands=("default", "ngram", "ngram-strict", "ngram-cache", "ngram-simple", "off", "status"),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/reasoning",
        group="Model & Runtime",
        subcommands=("auto", "low", "high", "max", "off", "status"),
        aliases=("/think",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/autonomy",
        group="Model & Runtime",
        help_cmd="/autonomy [mode]",
        help_desc="Policy: cautious|autonomous|unleashed",
        subcommands=("cautious", "autonomous", "unleashed"),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/sandbox",
        group="Model & Runtime",
        help_cmd="/sandbox [bwrap|off]",
        help_desc="Toggle OS bubblewrap filesystem sandbox",
        subcommands=("bwrap", "off", "status"),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/auto-test",
        group="Model & Runtime",
        help_cmd="/auto-test [on|off]",
        help_desc="Auto-run pytest after edits",
        subcommands=("on", "off", "status"),
        async_mode="immediate",
    ),
    # --- Media & Voice ---
    SlashCmdSpec(
        name="/img",
        group="Media & Voice",
        help_cmd="/img <prompt> [| path]",
        help_desc="Generate image and show inline preview",
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/3d",
        group="Media & Voice",
        help_cmd="/3d <prompt> [| path]",
        help_desc="Generate 3D .glb + 2x2 turnaround preview",
        subcommands=("hq", "critique", "blender:", "anim:bob", "anim:spin", "anim:hover", "anim:sway", "anim:recoil"),
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/see",
        group="Media & Voice",
        help_cmd="/see | /open <path>",
        help_desc="Inspect image/3D or open file",
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/open",
        group="Media & Voice",
        aliases=("/o",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/preview",
        group="Media & Voice",
        help_cmd="/preview [@path|mode]",
        help_desc="Image/code slice or kitty|blocks|off",
        subcommands=("auto", "kitty", "iterm2", "sixel", "blocks", "off"),
        aliases=("/p",),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/voice",
        group="Media & Voice",
        help_cmd="/voice [sec|mic|setup]",
        help_desc="Stream voice into editable prompt",
        subcommands=("mic", "setup"),
        aliases=("/v",),
        async_mode="worker",
    ),
    # --- Tools & Settings ---
    SlashCmdSpec(
        name="/online",
        group="Tools & Settings",
        help_cmd="/online [mode|models]",
        help_desc="VPN-guarded remote / hybrid routing",
        subcommands=("status", "offline", "hybrid", "online", "models", "model", "key", "balance", "setup", "vpn", "lane", "memory", "rotate"),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/vault",
        group="Tools & Settings",
        help_cmd="/vault [setup|init|sync|lock]",
        help_desc="E2EE passphrase vault & additive remote sync",
        subcommands=("status", "setup", "init", "unlock", "lock", "seal", "sync", "remote"),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/settings",
        group="Tools & Settings",
        help_cmd="/settings [grp|key val]",
        help_desc="Edit defaults (/vim for modal keys)",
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
        name="/vim",
        group="Tools & Settings",
        subcommands=("on", "off", "status"),
        aliases=("/keymap",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/keymap",
        group="Tools & Settings",
        subcommands=("standard", "vim", "status"),
        in_autocomplete=False,
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/status",
        group="Tools & Settings",
        help_cmd="/status | /bg [cmd]",
        help_desc="Dashboard or background daemon (/attach)",
        aliases=("/s",),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/bg",
        group="Tools & Settings",
        subcommands=("start", "stop", "pause", "resume", "wake", "auto", "status", "attach"),
        aliases=("/heartbeat",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/attach",
        group="Tools & Settings",
        aliases=("/watch",),
        in_autocomplete=False,
        show_in_help=False,
        async_mode="attach",
    ),
    SlashCmdSpec(
        name="/doctor",
        group="Tools & Settings",
        help_cmd="/doctor | /setup",
        help_desc="Stack health check or refresh .env config",
        aliases=("/health",),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/consolidate",
        group="Tools & Settings",
        subcommands=("--dry-run", "--repo", "--limit"),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/setup",
        group="Tools & Settings",
        subcommands=("refresh",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/mcp",
        group="Tools & Settings",
        help_cmd="/mcp [status|tools]",
        help_desc="Inspect or reload external MCP servers",
        subcommands=("status", "tools", "reload"),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/thoughts",
        group="Tools & Settings",
        subcommands=("on", "off"),
        in_autocomplete=False,
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/verbose",
        group="Tools & Settings",
        subcommands=("on", "off"),
        in_autocomplete=False,
        show_in_help=False,
        async_mode="immediate",
    ),
    # --- Session ---
    SlashCmdSpec(
        name="/resume",
        group="Session",
        help_cmd="/resume [id|latest|?]",
        help_desc="Browse & restore saved chats (/history)",
        subcommands=("latest", "list"),
        aliases=("/r", "/history"),
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/history",
        group="Session",
        in_autocomplete=False,
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/compact",
        group="Session",
        help_cmd="/compact | /context",
        help_desc="Free context or inspect budget & cost (/cost)",
        async_mode="worker",
    ),
    SlashCmdSpec(
        name="/context",
        group="Session",
        aliases=("/cost",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/pin",
        group="Session",
        subcommands=("ls", "drop", "clear"),
        aliases=("/add", "/unpin", "/drop"),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/new",
        group="Session",
        help_cmd="/new | /clear | /quit",
        help_desc="Fresh chat | clear | exit (/reset /q)",
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/clear",
        group="Session",
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/reset",
        group="Session",
        in_autocomplete=False,
        show_in_help=False,
        async_mode="sync_guard",
    ),
    SlashCmdSpec(
        name="/help",
        group="Session",
        aliases=("/h",),
        show_in_help=False,
        async_mode="immediate",
    ),
    SlashCmdSpec(
        name="/quit",
        group="Session",
        aliases=("/q", "/exit"),
        show_in_help=False,
        async_mode="exit",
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


_PATH_SKIP_DIRS = frozenset({".git", ".venv", "__pycache__", "node_modules", ".pytest_cache"})
_PATH_ARG_COMMANDS = frozenset({"/open", "/preview", "/see", "/cwd", "/view"})


def complete_path_token(
    raw_prefix: str,
    *,
    cwd: str | None = None,
    dirs_only: bool = False,
    at_prefix: bool = False,
    limit: int = 30,
) -> list[str]:
    """Complete relative/home/absolute filesystem paths under `cwd`, skipping noisy build dirs."""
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

    if not scan_dir.is_dir():
        return []
    try:
        entries = list(scan_dir.iterdir())
    except OSError:
        return []

    dirs_out: list[str] = []
    files_out: list[str] = []
    show_hidden = stem.startswith(".")
    for ent in sorted(entries, key=lambda p: p.name.lower()):
        name = ent.name
        if name in _PATH_SKIP_DIRS:
            continue
        if not show_hidden and name.startswith("."):
            continue
        if stem and not name.startswith(stem):
            continue
        is_dir = ent.is_dir()
        if dirs_only and not is_dir:
            continue
        item = f"{rel_dir}{name}/" if is_dir else f"{rel_dir}{name}"
        if at_prefix:
            item = "@" + item
        if is_dir:
            dirs_out.append(item)
        else:
            files_out.append(item)
    return (dirs_out + files_out)[:limit]


def complete_slash_line(
    line_before_cursor: str,
    *,
    resume_ids: Sequence[str] | None = None,
    cwd: str | None = None,
) -> list[str]:
    """Return Tab-completion candidates for `/commands`, `@path` attachments, path args, `/settings`, and `/resume`."""
    raw = line_before_cursor or ""
    # Any `@path` token right before the cursor (in chat or slash commands) completes workspace paths.
    cur_tok = raw.rsplit(maxsplit=1)[-1] if raw and not raw.endswith((" ", "\t")) else ""
    if cur_tok.startswith("@"):
        return complete_path_token(cur_tok[1:], cwd=cwd, at_prefix=True)
    if cur_tok.lower().startswith("img:"):
        return ["img:" + p for p in complete_path_token(cur_tok[4:], cwd=cwd, at_prefix=False)]

    stripped = raw.lstrip()
    parts = stripped.split(maxsplit=1)
    if len(parts) == 2 or (parts and stripped.endswith((" ", "\t"))):
        raw_head = parts[0].lower()
        head = SHORT_ALIAS_MAP.get(raw_head, raw_head)
        tail = parts[1] if len(parts) == 2 else ""
        tail_toks = tail.split()
        # Token 3: `/settings <key> [val_prefix]`
        if head == "/settings" and (
            (len(tail_toks) == 1 and tail.endswith((" ", "\t")))
            or (len(tail_toks) == 2 and not tail.endswith((" ", "\t")))
        ):
            raw_k = tail_toks[0].lower()
            opts = _get_setting_values(raw_k)
            prefix = tail_toks[1].lower() if len(tail_toks) == 2 else ""
            if raw_k in ("remote_model", "api_model"):
                starts = [o for o in opts if o.lower().startswith(prefix)]
                contains = [o for o in opts if prefix and prefix in o.lower() and o not in starts]
                return starts + contains
            return [o for o in opts if o.lower().startswith(prefix)]

        # Token 3: `/online <subcmd> [arg_prefix]`
        if head == "/online" and (
            (len(tail_toks) == 1 and tail.endswith((" ", "\t")))
            or (len(tail_toks) == 2 and not tail.endswith((" ", "\t")))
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
                return starts + contains
            online_sub_opts = {
                "models": ("all", "coding", "uncensored", "tee"),
                "vpn": ("mullvad", "tor", "off"),
                "lane": ("coding", "uncensored", "tee"),
                "memory": ("tee", "strip", "allow"),
                "rotate": ("auto", "off", "ch", "se", "nl", "de", "no", "is", "any"),
            }.get(sub_c, ())
            return [o for o in online_sub_opts if o.startswith(arg_prefix)]

        # Token 3: `/voice mic [source_prefix]`
        if head == "/voice" and (
            (len(tail_toks) == 1 and tail.endswith((" ", "\t")))
            or (len(tail_toks) == 2 and not tail.endswith((" ", "\t")))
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
                starts = [s["name"] for s in mics if s["name"].lower().startswith(arg_prefix)]
                contains = [
                    s["name"]
                    for s in mics
                    if arg_prefix
                    and (arg_prefix in s["name"].lower() or arg_prefix in str(s.get("desc", "")).lower())
                    and s["name"] not in starts
                ]
                return list(dict.fromkeys(starts + contains))
            return []

        if head in _PATH_ARG_COMMANDS and ((not tail_toks) or len(tail_toks) == 1):
            prefix = tail_toks[0] if (tail_toks and not tail.endswith((" ", "\t"))) else ""
            if tail_toks and tail.endswith((" ", "\t")):
                return []
            if head == "/cwd":
                return complete_path_token(prefix, cwd=cwd, dirs_only=True)
            if head == "/preview":
                modes = [o for o in SUBCOMMAND_OPTIONS.get("/preview", ()) if o.startswith(prefix)]
                paths = complete_path_token(prefix, cwd=cwd)
                return list(dict.fromkeys(modes + paths))
            return complete_path_token(prefix, cwd=cwd)

        if (tail_toks and tail.endswith((" ", "\t"))) or len(tail_toks) >= 2:
            return []
        prefix = tail_toks[0] if tail_toks else ""
        if head == "/resume":
            base = list(SUBCOMMAND_OPTIONS.get("/resume", ("latest", "list")))
            dyn = list(resume_ids) if resume_ids is not None else list(_get_recent_session_ids())
            combined = tuple(dict.fromkeys(base + dyn))
            return [o for o in combined if o.startswith(prefix)]
        opts = SUBCOMMAND_OPTIONS.get(head, ())
        if head == "/model":
            try:
                from engine.remote import list_known_remote_models

                remote_m = [m for m in list_known_remote_models() if not prefix or prefix.lower() in m.lower()]
            except Exception:
                remote_m = []
            local_opts = [o for o in opts if o.startswith(prefix)]
            return list(dict.fromkeys(local_opts + remote_m))
        return [o for o in opts if o.startswith(prefix)]
    if stripped.startswith("/"):
        return [cmd for cmd in SLASH_COMMANDS if cmd.startswith(stripped)]
    return []
