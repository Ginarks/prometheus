"""Project instruction auto-discovery (PROMETHEUS.md / AGENTS.md) and lifecycle hooks."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from core.state import DATA_DIR

DEFAULT_HOOKS_PATH = DATA_DIR / "hooks.json"
_INSTRUCTION_FILENAMES = ("PROMETHEUS.md", "AGENTS.md", ".prometheus/instructions.md", ".prometheus/lessons.md")


def load_project_instructions(
    cwd: str | os.PathLike[str] | None,
    *,
    max_chars: int = 1500,
) -> str:
    """Discover PROMETHEUS.md / AGENTS.md in `cwd` (or nearest repo ancestor) and return a compact block."""
    raw_cwd = str(cwd or "").strip()
    if not raw_cwd:
        return ""
    try:
        start = Path(os.path.expanduser(raw_cwd)).resolve()
    except OSError:
        return ""
    if not start.is_dir():
        return ""

    candidates: list[Path] = []
    cur = start
    for _ in range(3):
        candidates.append(cur)
        if (cur / ".git").exists() or cur.parent == cur:
            break
        cur = cur.parent

    sections: list[str] = []
    seen_files: set[Path] = set()
    used = 0
    for directory in candidates:
        for rel in _INSTRUCTION_FILENAMES:
            fpath = directory / rel
            try:
                resolved = fpath.resolve()
            except OSError:
                continue
            if resolved in seen_files or not fpath.is_file():
                continue
            seen_files.add(resolved)
            try:
                txt = fpath.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if not txt:
                continue
            room = max_chars - used
            if room <= 80:
                break
            header = f"[{rel}]"
            snippet = txt if len(txt) <= room - len(header) - 2 else txt[: max(40, room - len(header) - 6)] + "\n..."
            block = f"{header}\n{snippet}"
            sections.append(block)
            used += len(block) + 1
    return "\n".join(sections)


def record_project_lesson(
    cwd: str | os.PathLike[str] | None,
    lesson: str,
    *,
    max_entries: int = 12,
    skip_if_full: bool = False,
) -> bool:
    """Append a concise unique reflexion lesson into `<cwd>/.prometheus/lessons.md`."""
    raw_cwd = str(cwd or "").strip()
    clean_lesson = " ".join(str(lesson or "").split()).strip("- ").strip()
    if not raw_cwd or not clean_lesson:
        return False
    try:
        base = Path(os.path.expanduser(raw_cwd)).resolve()
    except OSError:
        return False
    if not base.is_dir():
        return False

    target = base / ".prometheus" / "lessons.md"
    existing: list[str] = []
    if target.is_file():
        try:
            for ln in target.read_text(encoding="utf-8", errors="replace").splitlines():
                s = ln.strip()
                if s.startswith("- "):
                    existing.append(s)
        except OSError:
            return False

    bullet = f"- {clean_lesson[:220]}"
    if bullet in existing:
        return False
    cap = max(1, int(max_entries))
    if skip_if_full and len(existing) >= cap:
        return False
    updated = [*existing, bullet][-cap:]
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# Auto-Learned Project Lessons\n" + "\n".join(updated) + "\n", encoding="utf-8")
        return True
    except OSError:
        return False


def _normalize_hook_entries(raw: Any) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"PreToolUse": [], "PostToolUse": []}
    if not isinstance(raw, dict):
        return out
    for event in ("PreToolUse", "PostToolUse"):
        items = raw.get(event)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            cmd = str(item.get("command") or "").strip()
            if not cmd:
                continue
            matcher = str(item.get("matcher") or ".*").strip() or ".*"
            try:
                timeout_s = max(0.5, min(30.0, float(item.get("timeout", 5.0))))
            except (TypeError, ValueError):
                timeout_s = 5.0
            out[event].append({"matcher": matcher, "command": cmd, "timeout": timeout_s})
    return out


def load_lifecycle_hooks(
    cwd: str | os.PathLike[str] | None = None,
    *,
    global_hooks_path: str | os.PathLike[str] | None = DEFAULT_HOOKS_PATH,
) -> dict[str, list[dict[str, Any]]]:
    """Load `PreToolUse` / `PostToolUse` hook definitions from global DATA_DIR and `<cwd>/.prometheus/hooks.json`."""
    merged: dict[str, list[dict[str, Any]]] = {"PreToolUse": [], "PostToolUse": []}
    paths: list[Path] = []
    if global_hooks_path is not None:
        paths.append(Path(global_hooks_path).expanduser())
    if str(cwd or "").strip():
        base = Path(os.path.expanduser(str(cwd).strip()))
        paths.append(base / ".prometheus" / "hooks.json")

    seen: set[Path] = set()
    for p in paths:
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp in seen or not p.is_file():
            continue
        seen.add(rp)
        try:
            parsed = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        norm = _normalize_hook_entries(parsed)
        for k in ("PreToolUse", "PostToolUse"):
            merged[k].extend(norm[k])
    return merged


def run_hooks(
    event: str,
    *,
    verb: str,
    action: str,
    cwd: str | None = None,
    output: str = "",
    global_hooks_path: str | os.PathLike[str] | None = DEFAULT_HOOKS_PATH,
) -> tuple[bool, str]:
    """Execute matching lifecycle hooks; returns `(allowed, message)`."""
    hooks = load_lifecycle_hooks(cwd, global_hooks_path=global_hooks_path).get(event, [])
    if not hooks:
        return True, ""

    target_text = f"{verb} {action}".strip()
    notes: list[str] = []
    env = dict(os.environ)
    env["GIN_HOOK_EVENT"] = event
    env["GIN_HOOK_VERB"] = verb
    env["GIN_HOOK_ACTION"] = action[:4000]
    env["GIN_HOOK_CWD"] = str(cwd or "")
    env["GIN_HOOK_OUTPUT"] = output[:2000]

    run_cwd = str(cwd) if (cwd and Path(cwd).is_dir()) else None
    for spec in hooks:
        try:
            if not re.search(spec["matcher"], target_text, flags=re.IGNORECASE):
                continue
        except re.error:
            if spec["matcher"] not in target_text:
                continue
        try:
            proc = subprocess.run(
                ["bash", "-c", spec["command"]],
                cwd=run_cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=spec["timeout"],
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            if event == "PreToolUse":
                return False, f"blocked by PreToolUse hook error ({exc})"
            continue

        msg = (proc.stderr or proc.stdout or "").strip()
        if proc.returncode != 0:
            detail = msg[:240] or f"exit {proc.returncode}"
            if event == "PreToolUse":
                return False, f"blocked by PreToolUse hook: {detail}"
            notes.append(f"[hook:{event}] {detail}")
        elif msg:
            notes.append(f"[hook:{event}] {msg[:240]}")

    return True, "\n".join(notes)
