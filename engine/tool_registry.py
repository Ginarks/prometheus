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
        description="Session $VAR Lego bricks reused across tools & shell ($LAST_IMG/$LAST_3D/$LAST_PREVIEW auto-set): 'NAME=val', 'list', 'get NAME', 'unset NAME', 'clear'.",
        properties={
            "arg": {"type": "string", "description": "e.g. 'STYLE=hand-painted fantasy' or 'list'"},
            "action": {"type": "string", "description": "set|get|list|unset|clear"},
            "name": {"type": "string"},
            "value": {"type": "string"},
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
    ToolSpec(
        name="prior_art",
        description="Offline harness corpus + opt-in SO/GH: '<q> [| so|gh|online] [| bucket:<b>]'.",
        properties={"arg": {"type": "string"}},
        required=(),
        aliases=("philosopher_stone", "check_prior_art", "stone"),
        scope="chat",
    ),
    ToolSpec(
        name="escalate",
        description="Promote multi-step chat to /do plan.",
        properties={"goal": {"type": "string"}},
        required=("goal",),
        aliases=("promote_to_do", "start_plan"),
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
        description="Generate/edit 2D image (local SD/ComfyUI or online NanoGPT): '<prompt> | <out.png> [| WxH] [| tile|skybox|sprite]' or 'edit|rmbg|layerize <src> | ...'.",
        properties={
            "prompt": {"type": "string"},
            "out": {"type": "string"},
            "size": {"type": "string", "description": "WxH (e.g. 1024x1024)"},
            "mode": {"type": "string", "description": "tile|skybox|sprite"},
        },
        required=("prompt",),
        aliases=("generate_image", "gen_image"),
    ),
    ToolSpec(
        name="gen_3d",
        description="Generate 3D mesh (.glb/.obj/.stl) + turnaround PNG. Presets: human (MPFB2 53-bone quad rig + AI paint; prompt='setup-human' once), hero (multi-ROI), hero+hands (5-finger graft), prop, draft.",
        properties={
            "prompt": {"type": "string", "description": "Description, Blender script, or 'setup-human'"},
            "out": {"type": "string", "description": "Output .glb/.obj/.stl"},
            "preset": {"type": "string", "description": "human|hero|hero+hands|prop|draft"},
            "image": {"type": "string", "description": "Ref concept image"},
            "pose": {"type": "string", "description": "a|t"},
            "hair": {"type": "string", "description": "Hair .glb for human"},
            "anim": {"type": "string", "description": "bob|spin|hover|sway|recoil|bounce"},
            "rig": {"type": "boolean", "description": "53-bone rig (human default true)"},
        },
        required=("prompt",),
        aliases=("generate_3d", "mesh_3d"),
    ),
    ToolSpec(
        name="snap",
        description="Headless Chromium/WebGL PNG screenshot of a URL or local HTML: '<url_or_path> | <out.png>'.",
        properties={"url": {"type": "string"}, "out": {"type": "string"}},
        required=("url",),
        aliases=("screenshot", "web_snap"),
    ),
    ToolSpec(
        name="anim_glb",
        description="Embed cyclic glTF animations (bob|spin|hover|sway|recoil|bounce or node:preset): '<in.glb> | <spec> [| out.glb]'.",
        properties={"in_path": {"type": "string"}, "preset": {"type": "string"}, "out": {"type": "string"}},
        required=("in_path",),
        aliases=("animate_glb", "glb_anim"),
    ),
    ToolSpec(
        name="build_character",
        description="Build complete cohesive rigged & animated 3D character GLB natively — `archetype=assassin|ranger|rogue|warden|paladin` (60-bone rig w/ `cape_01..04` + `hair_back_01..03` physics, sword grip & real CC0 Quaternius UAL animations!), OR `<mpfb:<preset>|body.glb> | <out.glb> | proportions=default|heroic|stylized|curvy|hourglass|slim|muscular|heavy|athletic|brute,triangle=slim:0.2;muscular:0.5;heavy:0.3,sliders=waist:-0.6;hips:0.7;bust:0.5,dna=<file.dna.json>,rig=1,weapon=sword`.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("make_character", "hero_glb", "build_hair"),
        extra=True,
    ),
    ToolSpec(
        name="asset_search",
        description="Search local `.mhclo`/`.glb` assets + official CC0 MakeHuman/Quaternius packs, or install a CC0 pack: '<query>' or 'install <pack_id>'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("search_assets", "find_asset", "asset_lib"),
        extra=True,
    ),
    ToolSpec(
        name="cloth_mod",
        description="Sculpt or fix clipping on any garment/hair layer inside a GLB (relax, inflate, shrinkwrap, tuck, real CLOTH drape w/ collision, mask_under, transfer_weights, folds, flare, cinch, billow): '<in.glb> | <layer> | <op1[:k=v];op2> [| out.glb]'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("sculpt_cloth", "drape_cloth", "fit_cloth"),
        extra=True,
    ),
    ToolSpec(
        name="hybrid_outfit",
        description="Best-of-both-worlds character combiner: keep sculpted AI/artist outfit GLB (e.g. gen_3d output) + swap in crisp MPFB2 PBR head, eyes, brows, lashes, tucked hair, optional leather-gloved hands & optional Pure-LBS rig: '<outfit.glb> | <hero.glb> | <out.glb> [| swap_hands=1,head_scale=0.99,rig_from=rigged.glb]'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("hybrid_char", "head_swap"),
        extra=True,
    ),
    ToolSpec(
        name="attach_part",
        description="Attach any standalone rigid weapon/armor/helmet/prop (.glb/.obj/.stl) 100% locked to a single named bone (`lochara` pattern, zero deformation mush): '<hero_rigged.glb> | <bone> | <part> [| out.glb] [| scale=1,offset=0,0,0,rot=0,0,0,align=auto|center|base|grip]'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("bone_attach", "equip_part", "rigid_attach"),
        extra=True,
    ),
    ToolSpec(
        name="rig_anim",
        description="Bake real looping skeletal glTF animation clips (`idle_breathe,walk_cycle,combat_ready,head_look,wave,rom_test`) onto any 53-bone rigged character GLB: '<rigged.glb> | <clip1,clip2> [| out.glb] [| fps=24]'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("bake_anim", "animate_rig"),
        extra=True,
    ),
    ToolSpec(
        name="modular_rig",
        description="Auto-rig any clean multi-layer modular character GLB onto a 53-bone MPFB2 donor skeleton + 4-bone articulated physics cape (`cape_01..04`) + rigid skull/hood lock + auto `mask_under`: '<modular.glb> | <rigged_donor.glb> | <out.glb> [| cape_bones=4,pin_top=0.12]'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("rig_modular", "bind_layers"),
        extra=True,
    ),
    ToolSpec(
        name="cape_rig",
        description="Add a real articulated physics bone chain (`cape_01..04`, parented to `spine_03`) onto any separate cape/cloak mesh in a rigged GLB for dynamic wind/stride wave & engine spring-bone physics: '<rigged.glb> [| layer] [| out.glb] [| bones=4,pin_top=0.12]'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("rig_cape", "physics_cape"),
        extra=True,
    ),
    ToolSpec(
        name="retarget_anim",
        description="Retarget real CC0/Mixamo/Quaternius/BVH humanoid animations (`.glb/.gltf/.fbx/.bvh`, or `list` installed packs) onto any 53/57-bone rigged character GLB with auto pelvis scaling, preserved curled-fist grip & dynamic cape wave: '<target.glb> | <source|alias> [| clips=Idle;Walk;Run] [| out.glb]'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("anim_retarget", "import_anim", "mixamo_retarget"),
        extra=True,
    ),
    ToolSpec(
        name="penta_char",
        description="Build a 60-bone rigged & animated Blender Studio CC0 character GLB with 5 real-time body-axis glTF morphTargets (`slim/curvy/heavy/athletic/stylized` F or `slim/muscular/heavy/athletic/heroic` M) + optional pivot-safe Hunyuan `custom_fit` 6th morphTarget + 6 CC0 Quaternius UAL clips + QA: '<female|male> | <out.glb> [| custom_ref=<hunyuan.glb>,rig=1,fit_strength=1.0,body_blend=0.95,torso_detail=0.0]'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("penta_base", "penta_rig", "morph_char"),
        extra=True,
    ),
    ToolSpec(
        name="live_view",
        description="Fast zero-Blender 3D GLB snapshot renderer (~0.5s) supporting skeletal animation frames, live morphTargets, color tint palettes, and textured/clay/wireframe modes: '<model.glb> | <out.png> [| clip=Walk_Loop,time=0.35,yaw=24,morph=curvy:1.0,palette=original,mode=textured]'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("cli_view", "snap_3d"),
        extra=True,
    ),
    ToolSpec(
        name="char_qa",
        description="Fast binary glTF QA gate auditing meshes, stray helpers, alphaModes, textures, <=4 bone influences, unweighted verts, rigid skull lock, ground contact Y, and embedded animations: '<character.glb>'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("qa_glb", "audit_glb"),
        extra=True,
    ),
    ToolSpec(
        name="inspect_3d",
        description="In-house GPU/CPU 4-view + QA check: '<glb> [| <out.jpg>] [| preset=<p.json>,clip=walk]'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("studio_inspect", "check_3d"),
        extra=True,
    ),
    ToolSpec(
        name="studio_char",
        description="Build 53-bone animated Studio character GLB: '<male|female> | <out.glb> [| image=<png>,custom_ref=<glb>]'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("studio_character",),
        extra=True,
    ),
    ToolSpec(
        name="bg_run",
        description="Run a shell command non-blockingly with log streaming & optional GPU VRAM lock: '<cmd> [| gpu=1,wait_ms=4000]'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        extra=True,
    ),
    ToolSpec(
        name="task",
        description="Manage background tasks: 'list | drain | status <id> | kill <id> | send <id> <text>'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        extra=True,
    ),
    ToolSpec(
        name="gen_world",
        description="Generate biome terrain/water/props GLB in <0.2s: '<biome> [| <out.glb>] [| seed=42,size=64,res=96,inspect=1]'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("world_gen", "terrain_gen"),
        extra=True,
    ),
    ToolSpec(
        name="scene_compose",
        description="Ground rigged actors on a world GLB: '<world.glb> | <actor.glb>[@x,z][@yaw=deg][; ...] [| <out.glb>] [| inspect=1]'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("compose_scene", "place_actors"),
        extra=True,
    ),
    ToolSpec(
        name="assemble_glb",
        description="Snap .glb parts on sockets: '<base> | <out> | <socket>:<part>'.",
        properties={"base_path": {"type": "string"}, "out": {"type": "string"}, "parts": {"type": "string"}},
        required=("base_path", "parts"),
        aliases=("combine_glb", "socket_glb"),
    ),
    ToolSpec(
        name="graft_glb",
        description="Tube-graft head/hands/feet onto base .glb: '<base> | <out> | <slot>:<part>'.",
        properties={"base_path": {"type": "string"}, "out": {"type": "string"}, "parts": {"type": "string"}},
        required=("base_path", "parts"),
        aliases=("tube_graft", "graft_3d"),
    ),
    ToolSpec(
        name="decimate_glb",
        description="LOD decimate .glb: '<in> | <ratio|low|mid|high> [| out]'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("lod_glb", "decimate"),
        extra=True,
    ),
    ToolSpec(
        name="sculpt_glb",
        description="Laplacian smooth .glb w/ crease protect: '<in> | smooth=0.5 [| out]'.",
        properties={"arg": {"type": "string"}},
        required=("arg",),
        aliases=("smooth_glb", "sculpt"),
        extra=True,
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
        description="Adaptive vision for images & .glb/.obj/.stl meshes: modes fast|auto|detailed|ocr|ui|3d|diff|meta (0-LLM blank check), direct 3D zoom, 2D crop, A/B compare.",
        properties={
            "path": {"type": "string", "description": "Image or 3D mesh path"},
            "question": {"type": "string"},
            "mode": {"type": "string", "description": "fast|auto|detailed|ocr|ui|3d|diff|meta"},
            "zoom": {"type": "string", "description": "3D: face|hands|hand_l|hand_r|feet|front|back|top; 2D: top|bottom|center|x0,y0,x1,y1"},
            "compare": {"type": "string", "description": "Second image/3D path for A/B diff"},
            "arg": {"type": "string", "description": "Raw pipe alternative"},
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
    toolbox: str | None = None,
    prompt_text: str = "",
) -> tuple[dict[str, Any], ...]:
    """Build OpenAI function-calling schema list from `TOOL_SPECS` (optionally scoped to a Toolbox)."""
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
    if toolbox and toolbox.strip().lower() != "all":
        from engine.toolboxes import filter_schemas_for_toolbox

        return filter_schemas_for_toolbox(schemas, toolbox, prompt_text=prompt_text)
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
