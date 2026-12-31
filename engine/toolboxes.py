"""Modular Toolboxes — grab just the right lean kit of tools for each job (inspired by deer-flow #8938/#9020).

Instead of sending all 28+ tool schemas (~3,059 tok) on every turn of a 32k local model,
a Toolbox bundles related tools into a crisp, reusable kit:
  - `auto`        — infers the right toolbox(es) from the active prompt/goal
  - `coding`      — run, cd, var, read, read_sym, refs, ls, grep, diag, scout, write, edit, append
  - `creative_3d` — run, var, read, ls, gen_img, gen_3d, anim_glb, assemble_glb, graft_glb, see, preview
  - `vision`      — run, var, read, ls, see, snap, preview
  - `web`         — run, var, read, web, fetch, snap, see
  - `memory`      — read, var, note, remember, recall, forget
  - `research`    — run, var, read, prior_art, web, fetch
  - `swarm`       — run, read, ls, grep, diag, scout, swarm, var
  - `all`         — full tool catalog (no filtering)

Because `Toolboxes` resolves to plain `frozenset[str]` verb names, the exact same active
toolbox can be shared across swarm workers and persisted across `/resume` cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable

from engine.tool_registry import build_openai_tool_schemas


@dataclass(frozen=True, slots=True)
class ToolboxSpec:
    """One named kit of tool verbs with a concise description and auto-routing keywords."""

    name: str
    description: str
    tools: frozenset[str]
    keywords: re.Pattern[str] | None = None


_CORE_ALWAYS: frozenset[str] = frozenset({"run", "var", "read", "ls", "escalate"})

TOOLBOX_SPECS: dict[str, ToolboxSpec] = {
    "coding": ToolboxSpec(
        name="coding",
        description="Edit, search, inspect symbols, diagnose, and test code.",
        tools=frozenset(
            {"run", "bg_run", "task", "cd", "var", "read", "read_sym", "refs", "ls", "grep", "diag", "scout", "write", "append", "edit"}
        ),
        keywords=re.compile(r"\b(code|bug|fix|refactor|test|pytest|unittest|python|js|ts|rust|go|class|func|def|import|lint|compile|git|diff|edit|file)\b", re.I),
    ),
    "creative_3d": ToolboxSpec(
        name="creative_3d",
        description="Generate/edit 2D images, 3D .glb meshes, grafts, rigs, animations, and inspect renders.",
        tools=frozenset(
            {"run", "bg_run", "task", "var", "read", "ls", "gen_img", "gen_3d", "gen_world", "scene_compose", "build_character", "studio_char", "penta_char", "live_view", "inspect_3d", "asset_search", "cloth_mod", "hybrid_outfit", "modular_rig", "attach_part", "rig_anim", "retarget_anim", "cape_rig", "char_qa", "anim_glb", "assemble_glb", "graft_glb", "see", "preview"}
        ),
        keywords=re.compile(r"\b(3d|glb|gltf|obj|stl|blender|mpfb|mesh|rig|hair|hand|hands|sculpt|graft|assemble|anim|texture|pbr|albedo|normal|sprite|skybox|gen_3d|gen_img|gen_world|terrain|world|biome|map|layerize|rmbg|character|humanoid)\b", re.I),
    ),
    "vision": ToolboxSpec(
        name="vision",
        description="Inspect images, OCR text, UI screenshots, and 3D closeup renders.",
        tools=frozenset({"run", "var", "read", "ls", "see", "snap", "preview"}),
        keywords=re.compile(r"\b(see|ocr|screenshot|snap|preview|inspect|visual|image|png|jpg|webp|zoom|compare|blank|ui|layout|render)\b", re.I),
    ),
    "web": ToolboxSpec(
        name="web",
        description="Search docs, fetch web pages, and capture headless browser screenshots.",
        tools=frozenset({"run", "var", "read", "web", "fetch", "snap", "see"}),
        keywords=re.compile(r"\b(web|search|url|http|https|fetch|browse|html|css|docs|api|mdn|pypi|github|scrape)\b", re.I),
    ),
    "memory": ToolboxSpec(
        name="memory",
        description="Manage persistent notes, long-term memories, and session $VAR Lego bricks.",
        tools=frozenset({"read", "var", "note", "remember", "recall", "forget"}),
        keywords=re.compile(r"\b(note|notes|remember|recall|forget|memory|memories|lesson|consolidate|bookmark)\b", re.I),
    ),
    "research": ToolboxSpec(
        name="research",
        description="Offline-first Philosopher's Stone corpus search + opt-in Stack Overflow / GitHub prior art.",
        tools=frozenset({"run", "var", "read", "prior_art", "web", "fetch"}),
        keywords=re.compile(r"\b(prior.?art|best.?practice|stack.?overflow|stackoverflow|philosopher|how do other|compare.?repos?|ecosystem|pattern|research|benchmark.?repos?|mined)\b", re.I),
    ),
    "swarm": ToolboxSpec(
        name="swarm",
        description="Parallel worktree swarm waves, scouting, diagnostics, and coordination.",
        tools=frozenset({"run", "cd", "var", "read", "ls", "grep", "diag", "scout", "swarm"}),
        keywords=re.compile(r"\b(swarm|parallel|waves|race|best.?of|subagent|multi.?agent)\b", re.I),
    ),
    "media_extra": ToolboxSpec(
        name="media_extra",
        description="Books lookup/match, Wikimedia image search, inventory, and local TTS.",
        tools=frozenset({"var", "read", "lookup", "match", "img", "inv", "speak"}),
        keywords=re.compile(r"\b(book|isbn|openlibrary|wikimedia|inventory|tts|speak|read.?aloud)\b", re.I),
    ),
}

VALID_TOOLBOX_NAMES: tuple[str, ...] = ("auto", "all", *tuple(TOOLBOX_SPECS.keys()))


def normalize_toolbox_name(raw: str) -> str:
    """Normalize user/agent toolbox aliases to a canonical name (`auto`, `all`, or key in `TOOLBOX_SPECS`)."""
    cleaned = (raw or "").strip().lower().replace("-", "_")
    if not cleaned or cleaned in ("auto", "smart", "default"):
        return "auto"
    if cleaned in ("all", "full", "*"):
        return "all"
    aliases = {
        "code": "coding",
        "dev": "coding",
        "3d": "creative_3d",
        "creative": "creative_3d",
        "art": "creative_3d",
        "asset": "creative_3d",
        "assets": "creative_3d",
        "img": "creative_3d",
        "see": "vision",
        "vis": "vision",
        "browse": "web",
        "net": "web",
        "mem": "memory",
        "notes": "memory",
        "prior_art": "research",
        "prior": "research",
        "stone": "research",
        "parallel": "swarm",
        "extra": "media_extra",
    }
    canon = aliases.get(cleaned, cleaned)
    return canon if canon in TOOLBOX_SPECS else ""


def parse_toolbox_spec(raw: str) -> tuple[list[str], str]:
    """Parse single or comma-joined toolbox names (e.g. `'coding,vision'`). Returns `(names, error)`."""
    txt = (raw or "").strip()
    if not txt:
        return ["auto"], ""
    names: list[str] = []
    for part in re.split(r"[,\s+]+", txt):
        p = part.strip()
        if not p:
            continue
        norm = normalize_toolbox_name(p)
        if not norm:
            return [], f"unknown toolbox '{p}' (valid: {', '.join(VALID_TOOLBOX_NAMES)})"
        if norm not in names:
            names.append(norm)
    return (names or ["auto"]), ""


def infer_toolboxes(prompt_text: str) -> list[str]:
    """Automatically select the minimal toolbox kit(s) matching `prompt_text` (defaults to `['coding']`)."""
    txt = (prompt_text or "").strip()
    if not txt:
        return ["coding"]
    hits: list[str] = []
    for name, spec in TOOLBOX_SPECS.items():
        if spec.keywords is not None and spec.keywords.search(txt):
            hits.append(name)
    if not hits:
        return ["coding"]
    # Always keep `coding` handy if a non-coding task also mentions file edits/commands
    return hits[:3]


def resolve_toolbox_verbs(
    toolbox_spec: str | Iterable[str] = "auto",
    *,
    prompt_text: str = "",
) -> frozenset[str] | None:
    """Resolve a toolbox spec into allowed tool verb names (`None` means unrestricted `'all'`)."""
    if isinstance(toolbox_spec, str):
        names, err = parse_toolbox_spec(toolbox_spec)
        if err:
            return None
    else:
        names = [normalize_toolbox_name(str(x)) for x in toolbox_spec if normalize_toolbox_name(str(x))]
        if not names:
            names = ["auto"]

    if "all" in names:
        return None
    if "auto" in names:
        resolved = infer_toolboxes(prompt_text)
        names = [n for n in names if n != "auto"] + resolved

    verbs: set[str] = set(_CORE_ALWAYS)
    for n in names:
        spec = TOOLBOX_SPECS.get(n)
        if spec is not None:
            verbs.update(spec.tools)
    return frozenset(verbs)


def filter_schemas_for_toolbox(
    schemas: Iterable[dict[str, Any]],
    toolbox_spec: str | Iterable[str] = "auto",
    *,
    prompt_text: str = "",
) -> tuple[dict[str, Any], ...]:
    """Filter OpenAI tool schemas down to the active Toolbox (always keeping MCP tools unless excluded)."""
    allowed = resolve_toolbox_verbs(toolbox_spec, prompt_text=prompt_text)
    if allowed is None:
        return tuple(schemas)
    out: list[dict[str, Any]] = []
    for item in schemas:
        fn_name = str(((item.get("function") or {}).get("name")) or "").strip().lower()
        if fn_name in allowed or fn_name.startswith("mcp_"):
            out.append(item)
    return tuple(out)


def estimate_toolbox_tokens(
    toolbox_spec: str = "all",
    *,
    prompt_text: str = "",
    include_extras: bool = True,
) -> tuple[int, int]:
    """Return `(tool_count, approx_tokens)` for a toolbox compared to the full schema list."""
    import json

    all_s = build_openai_tool_schemas(include_extras=include_extras)
    filt = filter_schemas_for_toolbox(all_s, toolbox_spec, prompt_text=prompt_text)
    toks = sum(len(json.dumps(x, ensure_ascii=False)) for x in filt) // 4
    return len(filt), toks


def format_toolbox_catalog(active: str = "auto") -> str:
    """Format a compact overview of available Toolboxes and their schema token savings."""
    all_n, all_tok = estimate_toolbox_tokens("all")
    lines = [f"[toolbox] active={active or 'auto'}  (full catalog: {all_n} tools, ~{all_tok} tok)"]
    for name, spec in TOOLBOX_SPECS.items():
        cnt, tok = estimate_toolbox_tokens(name)
        pct = int(round(100.0 * (1.0 - (tok / max(1, all_tok)))))
        mark = "*" if name in (active or "").lower().split(",") else " "
        lines.append(f"  {mark} {name:<12} {cnt:2d} tools  ~{tok:4d} tok (-{pct:2d}%)  {spec.description}")
    lines.append("  Use: /toolbox <name|name1,name2|auto|all>  (e.g. `/toolbox coding`, `/toolbox creative_3d,vision`)")
    return "\n".join(lines)
