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
        name="var",
        description=(
            "Manage conversation-scoped Lego-brick variables reused via `$NAME` or `${NAME}` across all tools & shell "
            "(e.g. `STYLE=...`, `PALETTE=...`, `REF=...`, `BASE=...`; `$LAST_IMG`, `$LAST_3D`, `$LAST_PREVIEW` auto-update): "
            "'list', 'NAME=value', 'get NAME', 'unset NAME', or 'clear'."
        ),
        properties={
            "arg": {"type": "string", "description": "Shorthand like 'STYLE=hand-painted fantasy', 'list', or 'unset STYLE'."},
            "action": {"type": "string", "description": "Optional action: 'set', 'get', 'list', 'unset', or 'clear'."},
            "name": {"type": "string", "description": "Variable name (A-Z, 0-9, _; protected OS/API vars blocked)."},
            "value": {"type": "string", "description": "Value to assign when setting a variable."},
        },
        required=(),
        aliases=("set_var", "env_var", "vars"),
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
        description="Generate or edit a 2D image via local diffusion/ComfyUI or online NanoGPT (yields LLM VRAM): '<prompt> | <out.png> [| WxH] [| tile|skybox|sprite]' or 'edit|rmbg|layerize <src.png> | ...'.",
        properties={
            "prompt": {"type": "string"},
            "out": {"type": "string"},
            "size": {"type": "string", "description": "Optional WxH dimensions (e.g. '1024x1024')."},
            "mode": {"type": "string", "description": "Optional mode: 'tile', 'skybox', or 'sprite'."},
        },
        required=("prompt",),
        aliases=("generate_image", "gen_image"),
    ),
    ToolSpec(
        name="gen_3d",
        description=(
            "Generate a 3D mesh (.glb/.stl/.obj) + turnaround preview PNG via MPFB2+hy3dpaint, Hunyuan3D-2.1, or Blender: "
            "'<prompt> | <out.glb> [| human|hero|hero+hands|prop|draft] [| img:<ref.png>] [| pose:a|t] [| hair:<hair.glb>]'. "
            "Use preset 'human' for clean all-quad 53-bone rigged humans with 5-finger hands (run prompt='setup-human' once if MPFB2 is missing), "
            "'hero' for armored/clothed/stylized full-body characters, 'hero+hands' to graft 5-finger hands onto a hero without cutting long hair, "
            "'prop' for weapons/objects, or 'draft' for fast previews."
        ),
        properties={
            "prompt": {"type": "string", "description": "Character/object description, Blender script path, or 'setup-human'."},
            "out": {"type": "string", "description": "Output 3D path (.glb/.gltf/.obj/.stl)."},
            "preset": {"type": "string", "description": "1-word preset: 'human', 'hero', 'hero+hands', 'prop', or 'draft'."},
            "image": {"type": "string", "description": "Optional reference concept image path."},
            "pose": {"type": "string", "description": "Optional humanoid pose: 'a' or 't'."},
            "hair": {"type": "string", "description": "Optional hair .glb attachment path for 'human' preset."},
            "anim": {"type": "string", "description": "Optional cyclic GLB animation ('bob'|'spin'|'hover'|'sway'|'recoil'|'bounce')."},
            "rig": {"type": "boolean", "description": "Include 53-bone skeleton rig in 'human' preset (default true)."},
        },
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
        name="assemble_glb",
        description="Assemble modular 3D .glb parts onto semantic sockets (`head:`, `helmet:`, `hair:`, `cape:`, `pauldron_l:`, `pauldron_r:`, `weapon:`, `shield:`, `backpack:`) while preserving PBR materials & grounded +Y feet: '<base.glb> | <out.glb> | <socket>:<part.glb>[@scale][@x,y,z] ...'.",
        properties={"base_path": {"type": "string"}, "out": {"type": "string"}, "parts": {"type": "string"}},
        required=("base_path", "parts"),
        aliases=("combine_glb", "socket_glb"),
    ),
    ToolSpec(
        name="graft_glb",
        description="Seamlessly graft high-res 3D extremities (`head:`, `hand_l:`, `hand_r:`, `foot_l:`, `foot_r:`) onto a full-body base .glb via 3D cut-plane bisection, radial ring morphing, loop bridging, and PBR cross-fade baking: '<full_base.glb> | <out.glb> | <slot>:<part.glb>[@scale][@x,y,z] ...'.",
        properties={"base_path": {"type": "string"}, "out": {"type": "string"}, "parts": {"type": "string"}},
        required=("base_path", "parts"),
        aliases=("tube_graft", "graft_3d"),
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
        description=(
            "Adaptively inspect any image OR 3D mesh (.glb/.gltf/.obj/.stl) with mode-tuned resolution & prompts: "
            "'<path> [| fast|auto|detailed|ocr|ui|3d|diff|meta] [| zoom:face|hands|hand_l|hand_r|feet|top|bottom|center|x0,y0,x1,y1] [| compare:<other>] [| question]'. "
            "Use 'fast' for quick sanity checks, 'detailed' for deep anatomy/art critique, 'ocr' for exact text/errors, "
            "'ui' for web screenshot QA, '3d'+zoom for direct .glb closeup renders (no throwaway Blender scripts needed), "
            "'diff'/compare for A vs B comparisons, and 'meta' for instant 0-LLM dimensions & blank-canvas detection."
        ),
        properties={
            "path": {"type": "string", "description": "Image or 3D mesh path (.png/.jpg/.webp/.glb/.obj/.stl)."},
            "question": {"type": "string", "description": "Specific visual question or audit focus."},
            "mode": {"type": "string", "description": "Inspection mode: 'fast', 'auto', 'detailed', 'ocr', 'ui', '3d', 'diff', or 'meta'."},
            "zoom": {"type": "string", "description": "Optional 3D camera zoom ('face','hands','hand_l','hand_r','feet','front','back','left','right','top') or 2D crop ('top','bottom','center','x0,y0,x1,y1')."},
            "compare": {"type": "string", "description": "Optional second image/3D path for side-by-side A vs B comparison."},
            "arg": {"type": "string", "description": "Optional raw pipe string alternative to structured fields."},
        },
        required=(),
        aliases=("inspect_image", "vision", "see_3d"),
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
