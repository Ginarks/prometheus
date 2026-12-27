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
import os
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

from core.state import DATA_DIR, atomic_write_text
from core.swarm import Swarm, Agent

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
    conv_vars: dict[str, str] | None = None,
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
    
    snapshot = SessionSnapshot(
        session_id=sid,
        title=derive_session_title(msgs),
        msgs=[
            {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
            for m in msgs
            if str(m.get("role") or "") in ("system", "user", "assistant")
        ],
        cwd=cwd,
        route_mode=route_mode,
        conv_vars=dict(conv_vars) if conv_vars else None,
        updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    
    atomic_write_json(target, snapshot.to_dict())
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
        raw_data = json.loads(chosen.read_text(encoding="utf-8", errors="replace"))
        if not isinstance(raw_data, dict):
            return None
        return SessionSnapshot.from_dict(raw_data).to_dict()
    except (OSError, json.JSONDecodeError, KeyError):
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

@dataclass
class SwarmSnapshot:
    """Snapshot of a swarm state for persistence and recovery."""
    snapshot_id: str
    active_id: str | None
    agents: dict[str, dict[str, Any]]
    branches: dict[str, list[list[dict[str, Any]]]] | None = None
    updated_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert snapshot to a JSON-serializable dictionary."""
        data = asdict(self)
        data["id"] = self.snapshot_id
        if not data["updated_at"]:
            data["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SwarmSnapshot":
        """Create a SwarmSnapshot from a JSON-serializable dictionary."""
        return cls(
            snapshot_id=data.get("id", ""),
            active_id=data.get("active_id"),
            agents=data.get("agents", {}),
            branches=data.get("branches"),
            updated_at=data.get("updated_at"),
        )


def save_swarm_snapshot(
    swarm: Swarm,
    snapshot_id: str,
    sessions_dir: str | os.PathLike[str] = DEFAULT_SESSIONS_DIR,
) -> Path | None:
    """Atomically save a snapshot of the entire swarm state."""
    root = Path(sessions_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    sid = _sanitize_id(snapshot_id)
    target = root / f"swarm_{sid}.json"

    snapshot = SwarmSnapshot(
        snapshot_id=sid,
        active_id=swarm.active_id,
        agents={
            aid: a.to_dict()
            for aid, a in swarm.agents.items()
        },
        branches=getattr(swarm, "branches", None),
    )

    atomic_write_json(target, snapshot.to_dict())
    return target


def load_swarm_snapshot(
    snapshot_id: str,
    sessions_dir: str | os.PathLike[str] = DEFAULT_SESSIONS_DIR,
) -> Swarm | None:
    """Load a swarm snapshot and reconstruct the Swarm and Agent objects."""
    root = Path(sessions_dir).expanduser()
    sid = _sanitize_id(snapshot_id)
    target = root / f"swarm_{sid}.json"

    if not target.exists():
        return None

    try:
        with target.open("r", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
        
        # Use the refactored SwarmSnapshot for structured loading
        snapshot = SwarmSnapshot.from_dict(data)
        
        # Reconstruct Agent objects from the snapshot data
        agents = {
            aid: Agent(**a_data) if isinstance(a_data, dict) else Agent(id=aid)
            for aid, a_data in snapshot.agents.items()
        }
        
        swarm = Swarm(agents=agents, active_id=snapshot.active_id)
        
        # Branch reconciliation: If the snapshot contains branch history, reconcile it
        # This assumes SwarmSnapshot.from_dict preserves branch info if available
        if hasattr(snapshot, 'branches') and snapshot.branches:
            for agent_id, histories in snapshot.branches.items():
                swarm.reconcile_branches(agent_id, histories)
        
        return swarm
    except (OSError, json.JSONDecodeError, TypeError, AttributeError):
        return None

@dataclass
class SessionSnapshot:
    """Snapshot of a chat session for persistence and recovery."""
    session_id: str
    title: str
    msgs: list[dict[str, Any]]
    cwd: str = ""
    route_mode: str = "auto"
    conv_vars: dict[str, str] | None = None
    updated_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert snapshot to a JSON-serializable dictionary."""
        data = asdict(self)
        data["id"] = self.session_id
        # Ensure updated_at is set
        if not data["updated_at"]:
            data["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if not data.get("conv_vars"):
            data.pop("conv_vars", None)
        data["msg_count"] = len(self.msgs)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionSnapshot:
        """Create a SessionSnapshot from a JSON-serializable dictionary."""
        raw_vars = data.get("conv_vars")
        clean_vars = {str(k): str(v) for k, v in raw_vars.items()} if isinstance(raw_vars, dict) else None
        return cls(
            session_id=data["id"],
            title=data.get("title", "(untitled)"),
            msgs=data.get("msgs", []),
            cwd=data.get("cwd", ""),
            route_mode=data.get("route_mode", "auto"),
            conv_vars=clean_vars,
            updated_at=data.get("updated_at"),
        )


def atomic_write_json(
    path: str | os.PathLike[str],
    data: Any,
    indent: int = 2,
) -> Path:
    """Atomically write JSON using atomic_write_text."""
    content = json.dumps(data, indent=indent, ensure_ascii=False) + "\n"
    return atomic_write_text(path, content)

class StepInterrupted(Exception):
    """Raised when Ctrl+C interrupts an active step."""