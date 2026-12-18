"""Decoupled structured event stream and JSONL persistence for engine/UI separation."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
from typing import Any

from core.state import DATA_DIR

DEFAULT_EVENTS_PATH = DATA_DIR / "events.jsonl"
DEFAULT_MAX_LOG_BYTES = 512 * 1024


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class Event:
    """Structured engine event consumed by UI renderers or JSONL tailers."""

    ts: str
    kind: str
    message: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "kind": self.kind,
            "message": self.message,
            "data": self.data,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Event:
        return cls(
            ts=str(raw.get("ts") or ""),
            kind=str(raw.get("kind") or "info"),
            message=str(raw.get("message") or ""),
            data=dict(raw.get("data") or {}) if isinstance(raw.get("data"), dict) else {},
        )


def read_recent_events(
    path: str | os.PathLike[str] = DEFAULT_EVENTS_PATH,
    limit: int = 30,
) -> list[Event]:
    """Read up to the last `limit` events from a JSONL event log."""
    target = Path(path).expanduser()
    if not target.is_file() or limit <= 0:
        return []
    ring: deque[Event] = deque(maxlen=limit)
    try:
        with open(target, encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    ring.append(Event.from_dict(obj))
    except OSError:
        return []
    return list(ring)


def tail_events(
    path: str | os.PathLike[str] = DEFAULT_EVENTS_PATH,
    offset: int = 0,
) -> tuple[list[Event], int]:
    """Read newly appended events starting at byte `offset`, handling rotation cleanly."""
    target = Path(path).expanduser()
    if not target.is_file():
        return [], 0
    try:
        size = target.stat().st_size
        start = 0 if size < offset else max(0, offset)
        events: list[Event] = []
        with open(target, encoding="utf-8", errors="replace") as f:
            f.seek(start)
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    events.append(Event.from_dict(obj))
            new_offset = f.tell()
        return events, new_offset
    except OSError:
        return [], offset


class EventBus:
    """Thread-safe event dispatcher writing to subscribers and an optional JSONL log."""

    def __init__(
        self,
        log_path: str | os.PathLike[str] | None = DEFAULT_EVENTS_PATH,
        *,
        max_log_bytes: int = DEFAULT_MAX_LOG_BYTES,
        buffer_size: int = 100,
    ) -> None:
        self.log_path = Path(log_path).expanduser() if log_path is not None else None
        self.max_log_bytes = max(8192, int(max_log_bytes))
        self._lock = threading.RLock()
        self._subscribers: list[Callable[[Event], None]] = []
        self._recent: deque[Event] = deque(maxlen=max(10, int(buffer_size)))

    def subscribe(self, fn: Callable[[Event], None]) -> Callable[[], None]:
        """Register a listener callback and return an unsubscribe function."""
        with self._lock:
            self._subscribers.append(fn)

        def _unsub() -> None:
            with self._lock:
                if fn in self._subscribers:
                    self._subscribers.remove(fn)

        return _unsub

    def recent(self, limit: int = 30) -> list[Event]:
        with self._lock:
            if self._recent:
                items = list(self._recent)
                return items[-limit:] if limit > 0 else items
        if self.log_path is not None:
            return read_recent_events(self.log_path, limit=limit)
        return []

    def _rotate_if_needed(self) -> None:
        if self.log_path is None or not self.log_path.is_file():
            return
        try:
            if self.log_path.stat().st_size <= self.max_log_bytes:
                return
            kept = read_recent_events(self.log_path, limit=200)
            tmp = self.log_path.with_suffix(".jsonl.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for ev in kept:
                    f.write(ev.to_json() + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.log_path)
        except OSError:
            pass

    def emit(self, kind: str, message: str, **data: Any) -> Event:
        """Create, persist, and broadcast a structured Event."""
        ev = Event(ts=_now_iso(), kind=kind, message=message, data=dict(data))
        with self._lock:
            self._recent.append(ev)
            if self.log_path is not None:
                try:
                    self.log_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(self.log_path, "a", encoding="utf-8") as f:
                        f.write(ev.to_json() + "\n")
                    self._rotate_if_needed()
                except OSError:
                    pass
            listeners = list(self._subscribers)

        for fn in listeners:
            try:
                fn(ev)
            except Exception:
                pass
        return ev
