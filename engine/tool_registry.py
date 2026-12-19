"""Single-source declarative registry for tool verbs, schemas, GBNF grammar, and aliases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Declarative specification for one agent tool or block action."""

    name: str
    description: str = ""
    properties: dict[str, dict[str, Any]] | None = None
    required: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    scope: str = "chat"  # "executor" | "chat" | "internal"
    is_block: bool = False  # True for [write]/[append]/[edit] block headers
    shorthand: bool = True  # Allow bare [verb] <arg> normalization
    prompt_doc: bool = True  # Include in CHAT_SYSTEM_PROMPT / unknown-verb hints
    gbnf: bool = True  # Include in GBNF tool-verb production
    extra: bool = False  # Niche utilities omitted from default lean OpenAI chat schemas unless extra_tools=True


TOOL_SPECS: tuple[ToolSpec, ...] = (
    # Core workspace & execution tools (available to both executor and chat)
    ToolSpec(
        name="run",
        description="Run a shell command (python3 -m unittest, py_compile, CLI checks, etc.).",
        properties={"command": {"type": "string"}},
        required=("command",),
        aliases=("exec", "shell", "bash", "sh", "command"),
        scope="executor",
    ),
    ToolSpec(
        name="cd",
        description="Change working directory.",
        properties={"path": {"type": "string"}},
        required=("path",),
        aliases=("chdir",),
        scope="executor",
    ),
    ToolSpec(
        name="workdir",
        scope="internal",
        prompt_doc=False,
    ),
    ToolSpec(
        name="read_sym",
        description="Read line-numbered implementation of a class, method, or function (`Symbol` or `Class.method`).",
        properties={"path": {"type": "string"}, "symbol": {"type": "string"}},
        required=("path", "symbol"),
        aliases=("read_symbol", "get_symbol", "view_symbol"),
        scope="executor",
    ),
    ToolSpec(
        name="refs",
        description="Find AST definitions, imports, calls, and references to a symbol across the repo.",
        properties={"symbol": {"type": "string"}, "path": {"type": "string"}},
        required=("symbol",),
        aliases=("find_refs", "find_references", "references", "callers"),
        scope="executor",
    ),
    ToolSpec(
        name="read",
        description="Read line-numbered file content.",
        properties={"path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}},
        required=("path",),
        aliases=("read_file", "cat"),
        scope="executor",
    ),
    ToolSpec(
        name="ls",
        description="List files and sizes in a directory.",
        properties={"path": {"type": "string"}},
        required=(),
        aliases=("list_dir", "list", "dir"),
        scope="executor",
    ),
    ToolSpec(
        name="grep",
        description="Search regex pattern across files.",
        properties={"pattern": {"type": "string"}, "path": {"type": "string"}},
        required=("pattern",),
        aliases=("search", "ripgrep", "rg"),
        scope="executor",
    ),
    ToolSpec(
        name="diag",
        description="Run semantic cross-file web checks (HTML/JS DOM IDs + ES imports/exports) and LSP/type diagnostics.",
        properties={"path": {"type": "string"}},
        required=(),
        aliases=("diagnostics", "lint", "typecheck"),
        scope="executor",
    ),
    ToolSpec(
        name="scout",
        description="Run a read-only fast codebase scout subagent for a task query to gather file paths and symbol slices.",
        properties={"query": {"type": "string"}},
        required=("query",),
        aliases=("explore", "research"),
        scope="executor",
    ),
    ToolSpec(
        name="swarm",
        description="Dispatch parallel worktree swarm or live resource check: 'status', 'race [N] | <subtask>', or '<subtask1> | <subtask2>'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("swarm_waves", "swarm_race", "parallel_agents", "race_candidates"),
        scope="chat",
    ),
    # Block editing headers (OpenAI schemas + prompts, not [tool] verbs)
    ToolSpec(
        name="write",
        description="Create or overwrite a complete file with content.",
        properties={"path": {"type": "string"}, "content": {"type": "string"}},
        required=("path", "content"),
        aliases=("write_file",),
        scope="executor",
        is_block=True,
        shorthand=False,
        gbnf=False,
    ),
    ToolSpec(
        name="append",
        description="Append new code or text cleanly to the end of an existing file.",
        properties={"path": {"type": "string"}, "content": {"type": "string"}},
        required=("path", "content"),
        aliases=("append_file",),
        scope="executor",
        is_block=True,
        shorthand=False,
        gbnf=False,
    ),
    ToolSpec(
        name="edit",
        description="Replace an exact unique block in a file.",
        properties={"path": {"type": "string"}, "find": {"type": "string"}, "replace": {"type": "string"}},
        required=("path", "find", "replace"),
        aliases=("edit_file",),
        scope="executor",
        is_block=True,
        shorthand=False,
        gbnf=False,
    ),
    # Web, knowledge, store, media, and creative asset tools
    ToolSpec(
        name="web",
        description="Search public docs or the web (e.g. 'mdn Array.map', 'pypi httpx', or plain keywords).",
        properties={"query": {"type": "string"}},
        required=("query",),
        aliases=("web_search", "websearch", "internet_search"),
    ),
    ToolSpec(
        name="fetch",
        description="Fetch and read a web page URL.",
        properties={"url": {"type": "string"}},
        required=("url",),
        aliases=("fetch_url", "open_url", "get_url", "download"),
    ),
    ToolSpec(
        name="lookup",
        description="Look up book metadata by title, author, or ISBN.",
        properties={"query": {"type": "string"}},
        required=("query",),
        extra=True,
    ),
    ToolSpec(
        name="match",
        description="Match a book cover image against OpenLibrary results.",
        properties={"query": {"type": "string"}},
        required=("query",),
        extra=True,
    ),
    ToolSpec(
        name="img",
        description="Search Wikimedia Commons public images.",
        properties={"query": {"type": "string"}},
        required=("query",),
        extra=True,
    ),
    ToolSpec(
        name="gen_img",
        description="Generate a 2D image via configured diffusion/ComfyUI backend (yields LLM VRAM): '<prompt> | <out.png> [| WxH] [| tile|skybox|sprite]'.",
        properties={"prompt": {"type": "string"}, "out": {"type": "string"}},
        required=("prompt",),
        aliases=("generate_image", "gen_image"),
    ),
    ToolSpec(
        name="gen_3d",
        description="Generate a 3D mesh (.glb/.stl/.obj) + preview PNG via headless Blender or GIN_3D_CMD: '<prompt_or_script> | <out.glb>'.",
        properties={"prompt": {"type": "string"}, "out": {"type": "string"}},
        required=("prompt",),
        aliases=("generate_3d", "mesh_3d"),
    ),
    ToolSpec(
        name="snap",
        description="Capture a headless Chromium/WebGL PNG screenshot of a live URL or local HTML file: '<url_or_path> | <out.png>'.",
        properties={"url": {"type": "string"}, "out": {"type": "string"}},
        required=("url",),
        aliases=("screenshot", "web_snap"),
    ),
    ToolSpec(
        name="anim_glb",
        description="Embed cyclic keyframed glTF animations (`bob|spin|hover|sway|recoil|bounce` or targeted `node:preset,...`) into a .glb: '<in.glb> | <spec> [| out.glb]'.",
        properties={"in_path": {"type": "string"}, "preset": {"type": "string"}, "out": {"type": "string"}},
        required=("in_path",),
        aliases=("animate_glb", "glb_anim"),
    ),
    ToolSpec(
        name="note",
        description="Manage persistent notes: 'add <title> | <body>', 'find <query>', 'read <slug>', or 'rm <slug>'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
    ),
    ToolSpec(
        name="remember",
        description="Save a long-term memory entry: '<category> | <key> | <value>'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
    ),
    ToolSpec(
        name="recall",
        description="Search saved long-term memories by keyword.",
        properties={"query": {"type": "string"}},
        required=("query",),
    ),
    ToolSpec(
        name="forget",
        description="Delete a saved long-term memory by key or query.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
    ),
    ToolSpec(
        name="inv",
        description="Manage persistent inventory: 'add|use|find|list|rm <args>'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        extra=True,
    ),
    ToolSpec(
        name="see",
        description="Inspect an image file: '<image_path> | <question>'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
    ),
    ToolSpec(
        name="preview",
        description="Render an image or .glb 3D preview inline in the user's terminal (pass path, or omit for latest asset).",
        properties={"path": {"type": "string"}},
        required=(),
        aliases=("show_image", "show_preview", "preview_image"),
    ),
    ToolSpec(
        name="speak",
        description="Speak short text aloud via local TTS.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        extra=True,
    ),
    ToolSpec(
        name="caveman",
        scope="internal",
        shorthand=False,
        prompt_doc=False,
    ),
    ToolSpec(
        name="plan",
        scope="internal",
        shorthand=False,
        prompt_doc=False,
    ),
    ToolSpec(
        name="pdf-fetch",
        scope="internal",
        prompt_doc=False,
    ),
    ToolSpec(
        name="read-aloud",
        scope="internal",
        shorthand=False,
        prompt_doc=False,
    ),
)

TOOL_VERBS: tuple[str, ...] = tuple(spec.name for spec in TOOL_SPECS if not spec.is_block)
SHORTHAND_VERBS: tuple[str, ...] = tuple(spec.name for spec in TOOL_SPECS if not spec.is_block and spec.shorthand)
GBNF_TOOL_VERBS: tuple[str, ...] = tuple(spec.name for spec in TOOL_SPECS if spec.gbnf)
PROMPT_TOOL_VERBS: tuple[str, ...] = tuple(spec.name for spec in TOOL_SPECS if not spec.is_block and spec.prompt_doc)
FUNC_ALIASES: dict[str, str] = {
    alias: spec.name
    for spec in TOOL_SPECS
    for alias in spec.aliases
}


def build_openai_tool_schemas(
    *,
    scope: str | None = None,
    include_extras: bool = True,
) -> tuple[dict[str, Any], ...]:
    """Build OpenAI function-calling schema list from `TOOL_SPECS`."""
    schemas: list[dict[str, Any]] = []
    for spec in TOOL_SPECS:
        if spec.properties is None or not spec.description:
            continue
        if scope is not None and spec.scope != scope:
            continue
        if not include_extras and spec.extra:
            continue
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": {
                        "type": "object",
                        "properties": dict(spec.properties),
                        "required": list(spec.required),
                    },
                },
            }
        )
    return tuple(schemas)


def gbnf_tool_verb_rule() -> str:
    """Return GBNF alternation string for `tool-verb ::= ...`."""
    return " | ".join(f'"{name}"' for name in GBNF_TOOL_VERBS)


def unknown_tool_hint() -> str:
    """Return standardized actionable tool list for error messages."""
    parts = [f"[tool] run <cmd>"]
    parts.extend(v for v in PROMPT_TOOL_VERBS if v != "run")
    parts.extend(["write", "edit"])
    return ", ".join(parts) + ", or append"
