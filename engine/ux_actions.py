"""Game-inspired UX helpers: philosophy-aware contextual `/1`..`/4` action chips (+ palette re-exports)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from engine.ux_palette import (
    PALETTE_CATEGORIES,
    PALETTE_WORKFLOWS,
    PaletteEntry,
    all_palette_entries,
    complete_palette_with_hints,
    palette_category_counts,
    search_palette,
)


@dataclass(frozen=True, slots=True)
class QuickAction:
    """One contextual follow-up action bound to `/1`..`/9` (also `Alt+1..4` and Vim `<Space>1..4`)."""

    label: str
    command: str
    hint: str = ""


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


__all__ = [
    "PALETTE_CATEGORIES",
    "PALETTE_WORKFLOWS",
    "PaletteEntry",
    "QuickAction",
    "actions_for_3d",
    "actions_for_diff",
    "actions_for_do",
    "actions_for_img",
    "actions_for_plan",
    "actions_for_see",
    "all_palette_entries",
    "bind_contextual_actions",
    "build_contextual_actions",
    "complete_palette_with_hints",
    "emit_session_actions",
    "format_action_bar",
    "palette_category_counts",
    "resolve_quick_action",
    "search_palette",
    "set_session_actions",
]
