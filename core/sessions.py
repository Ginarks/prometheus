"""Persistent chat sessions, listing/resume lookup, and multi-turn history compaction."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any
import uuid

from core.state import DATA_DIR, atomic_write_text

DEFAULT_SESSIONS_DIR = DATA_DIR / "sessions"
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def make_session_id(now: datetime | None = None) -> str:
    """Create a chronologically sortable short session ID."""
    dt = now or datetime.now(timezone.utc)
    return f"{dt.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"


def _sanitize_id(session_id: str) -> str:
    cleaned = _SAFE_ID_RE.sub("-", (session_id or "").strip()).strip(".-")
    return cleaned or make_session_id()


def derive_session_title(msgs: list[dict[str, Any]] | None) -> str:
    """Extract a concise one-line title from the first real user prompt in `msgs`."""
    for m in msgs or []:
        if m.get("role") != "user":
            continue
        txt = str(m.get("content") or "").strip()
        if not txt or txt.startswith("tool result:") or txt.startswith("[Session Recap"):
            continue
        line = " ".join(txt.splitlines()[0].split())
        if len(line) > 64:
            line = line[:61].rstrip() + "..."
        return line
    return "(untitled)"


def save_chat_session(
    session_id: str,
    msgs: list[dict[str, Any]],
    *,
    cwd: str = "",
    route_mode: str = "auto",
    sessions_dir: str | os.PathLike[str] = DEFAULT_SESSIONS_DIR,
    max_keep: int = 30,
) -> Path | None:
    """Atomically persist a non-empty conversation session under `sessions_dir`."""
    non_sys = [m for m in msgs if m.get("role") != "system" and str(m.get("content") or "").strip()]
    if not non_sys:
        return None
    root = Path(sessions_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    sid = _sanitize_id(session_id)
    target = root / f"{sid}.json"
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload = {
        "id": sid,
        "title": derive_session_title(msgs),
        "cwd": cwd,
        "route_mode": route_mode,
        "updated_at": now_iso,
        "msg_count": len(non_sys),
        "msgs": [
            {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
            for m in msgs
            if str(m.get("role") or "") in ("system", "user", "assistant")
        ],
    }
    atomic_write_text(target, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    prune_old_sessions(root, max_keep=max_keep)
    return target


def prune_old_sessions(sessions_dir: Path, *, max_keep: int = 30) -> None:
    if max_keep <= 0 or not sessions_dir.is_dir():
        return
    files = sorted(sessions_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in files[max_keep:]:
        try:
            stale.unlink()
        except OSError:
            pass


def list_chat_sessions(
    sessions_dir: str | os.PathLike[str] = DEFAULT_SESSIONS_DIR,
    *,
    limit: int = 15,
) -> list[dict[str, Any]]:
    """Return metadata dicts for recent saved sessions, newest first."""
    root = Path(sessions_dir).expanduser()
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    files = sorted(root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for fp in files[: max(1, limit)]:
        try:
            data = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        out.append(
            {
                "id": str(data.get("id") or fp.stem),
                "title": str(data.get("title") or "(untitled)"),
                "cwd": str(data.get("cwd") or ""),
                "route_mode": str(data.get("route_mode") or "auto"),
                "updated_at": str(data.get("updated_at") or ""),
                "msg_count": int(data.get("msg_count") or len(data.get("msgs") or [])),
                "path": str(fp),
            }
        )
    return out


def load_chat_session(
    target: str = "latest",
    *,
    sessions_dir: str | os.PathLike[str] = DEFAULT_SESSIONS_DIR,
) -> dict[str, Any] | None:
    """Load saved session by 'latest', ID, prefix, or title substring."""
    root = Path(sessions_dir).expanduser()
    if not root.is_dir():
        return None
    files = sorted(root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        return None

    q = (target or "latest").strip().lower()
    chosen: Path | None = None
    if not q or q == "latest":
        chosen = files[0]
    else:
        for fp in files:
            if fp.stem.lower() == q:
                chosen = fp
                break
        if chosen is None:
            for fp in files:
                if fp.stem.lower().startswith(q):
                    chosen = fp
                    break
        if chosen is None:
            for fp in files:
                try:
                    data = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
                    if q in str(data.get("title") or "").lower():
                        chosen = fp
                        break
                except (OSError, json.JSONDecodeError):
                    continue
    if chosen is None:
        return None
    try:
        loaded = json.loads(chosen.read_text(encoding="utf-8", errors="replace"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _extractive_recap(old_msgs: list[dict[str, Any]]) -> str:
    """Compact older turns deterministically into key requests, paths, and decisions."""
    user_pts: list[str] = []
    asst_pts: list[str] = []
    paths: list[str] = []
    seen_p: set[str] = set()
    path_re = re.compile(r"(?:^|[\s`'\"(])((?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:py|js|ts|rs|go|md|toml|json|png|glb))\b")

    for m in old_msgs:
        role = str(m.get("role") or "")
        txt = str(m.get("content") or "").strip()
        if not txt:
            continue
        for pm in path_re.finditer(txt):
            cand = pm.group(1)
            if cand not in seen_p and len(paths) < 10:
                seen_p.add(cand)
                paths.append(cand)
        if txt.startswith("tool result:") or txt.startswith("[Session Recap"):
            continue
        first = " ".join(txt.splitlines()[0].split())[:140]
        if role == "user" and len(user_pts) < 5:
            user_pts.append(f"- User: {first}")
        elif role == "assistant" and len(asst_pts) < 5:
            asst_pts.append(f"- Assistant: {first}")

    lines = [f"[Session Recap — compacted {len(old_msgs)} earlier messages]"]
    if paths:
        lines.append(f"Files touched/discussed: {', '.join(paths)}")
    lines.extend(user_pts)
    lines.extend(asst_pts[-3:])
    return "\n".join(lines)


def compact_conversation_messages(
    msgs: list[dict[str, Any]],
    *,
    keep_recent_msgs: int = 8,
    summarize_fn: Callable[[list[dict[str, Any]]], str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Compact older conversation history into a single recap while preserving recent turns.

    Returns `(compacted_msgs, dropped_count)`.
    """
    if not msgs:
        return [], 0
    sys_msg = msgs[0] if msgs[0].get("role") == "system" else None
    body = list(msgs[1:] if sys_msg is not None else msgs)
    if len(body) <= max(4, keep_recent_msgs):
        return list(msgs), 0

    split_idx = len(body) - keep_recent_msgs
    # Advance split boundary back if needed so we start kept tail cleanly on a real user prompt.
    while split_idx > 2 and (
        body[split_idx].get("role") != "user"
        or str(body[split_idx].get("content") or "").startswith("tool result:")
    ):
        split_idx -= 1

    if split_idx < 3:
        return list(msgs), 0

    older = body[:split_idx]
    recent = body[split_idx:]

    recap = ""
    if summarize_fn is not None:
        try:
            recap = (summarize_fn(older) or "").strip()
        except Exception:
            recap = ""
    if not recap:
        recap = _extractive_recap(older)
    elif not recap.startswith("[Session Recap"):
        recap = f"[Session Recap — compacted {len(older)} earlier messages]\n{recap}"

    rebuilt: list[dict[str, Any]] = []
    if sys_msg is not None:
        rebuilt.append(sys_msg)
    rebuilt.append({"role": "user", "content": recap})
    rebuilt.append({"role": "assistant", "content": "Understood — I have the prior session recap cleanly loaded."})
    rebuilt.extend(recent)
    return rebuilt, len(older)
