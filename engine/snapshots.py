"""Pre-edit file snapshot journal powering /undo across steps and chat turns."""

from __future__ import annotations

import base64
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
from typing import Any

from core.state import DATA_DIR, atomic_write_text

DEFAULT_UNDO_PATH = DATA_DIR / "undo_history.json"
DEFAULT_MAX_UNDO_BATCHES = 24
DEFAULT_MAX_SNAPSHOT_BYTES = 512 * 1024


@dataclass
class _ActiveBatch:
    label: str
    captured: dict[str, dict[str, Any]] = field(default_factory=dict)


_CURRENT_BATCH: ContextVar[_ActiveBatch | None] = ContextVar("gintools_undo_batch", default=None)


class UndoStore:
    """Thread-safe ring buffer of pre-mutation file snapshots."""

    def __init__(
        self,
        path: str | os.PathLike[str] = DEFAULT_UNDO_PATH,
        *,
        max_batches: int = DEFAULT_MAX_UNDO_BATCHES,
        max_file_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
    ) -> None:
        self.path = Path(path).expanduser()
        self.max_batches = max(1, int(max_batches))
        self.max_file_bytes = max(1024, int(max_file_bytes))
        self._lock = threading.Lock()

    def _load_unlocked(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            return []
        if not isinstance(data, dict):
            return []
        batches = data.get("batches")
        return [b for b in batches if isinstance(b, dict)] if isinstance(batches, list) else []

    def _save_unlocked(self, batches: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        trimmed = batches[-self.max_batches :]
        atomic_write_text(
            self.path,
            json.dumps({"version": 1, "batches": trimmed}, ensure_ascii=False, indent=2) + "\n",
        )

    def _capture_state(self, target: Path) -> dict[str, Any] | None:
        resolved = target.expanduser().resolve()
        key = str(resolved)
        if not resolved.exists():
            return {"path": key, "existed": False, "content_b64": None}
        if not resolved.is_file():
            return None
        try:
            raw = resolved.read_bytes()
        except OSError:
            return None
        if len(raw) > self.max_file_bytes:
            return {"path": key, "existed": True, "too_large": True, "content_b64": None}
        return {
            "path": key,
            "existed": True,
            "content_b64": base64.b64encode(raw).decode("ascii"),
        }

    def record_before_write(self, target: Path, label: str = "edit") -> None:
        """Capture pre-change bytes for target inside the active batch or as a standalone checkpoint."""
        active = _CURRENT_BATCH.get()
        resolved_key = str(target.expanduser().resolve())
        if active is not None:
            if resolved_key in active.captured:
                return
            snap = self._capture_state(target)
            if snap is not None:
                active.captured[resolved_key] = snap
            return

        snap = self._capture_state(target)
        if snap is None:
            return
        self._append_batch(label, [snap])

    def _append_batch(self, label: str, files: list[dict[str, Any]]) -> None:
        if not files:
            return
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "label": " ".join(str(label or "edit").split())[:100],
            "files": files,
        }
        with self._lock:
            batches = self._load_unlocked()
            batches.append(entry)
            self._save_unlocked(batches)

    @contextmanager
    def batch(self, label: str = "turn") -> Iterator[None]:
        """Group all file writes/edits inside this block into one /undo checkpoint."""
        prior = _CURRENT_BATCH.get()
        if prior is not None:
            yield
            return
        active = _ActiveBatch(label=label)
        token = _CURRENT_BATCH.set(active)
        try:
            yield
        finally:
            _CURRENT_BATCH.reset(token)
            if active.captured:
                self._append_batch(active.label, list(active.captured.values()))

    def list_batches(self, limit: int = 8) -> list[dict[str, Any]]:
        """Return newest-first summary dicts for stored /undo checkpoints."""
        with self._lock:
            batches = self._load_unlocked()
        out: list[dict[str, Any]] = []
        for idx, b in enumerate(reversed(batches[-max(1, limit) :]), 1):
            files = b.get("files") or []
            names = [os.path.basename(str(f.get("path") or "")) for f in files if isinstance(f, dict)]
            out.append(
                {
                    "index": idx,
                    "ts": str(b.get("ts") or ""),
                    "label": str(b.get("label") or "edit"),
                    "files": names,
                }
            )
        return out

    def undo(self, count: int = 1) -> tuple[list[dict[str, Any]], list[str]]:
        """Pop and revert up to count most recent batches. Returns (reverted_batches, action_notes)."""
        n = max(1, int(count))
        with self._lock:
            batches = self._load_unlocked()
            if not batches:
                return [], []
            popped = list(reversed(batches[-n:]))
            remaining = batches[: max(0, len(batches) - len(popped))]

            notes: list[str] = []
            for entry in popped:
                files = entry.get("files") or []
                for snap in reversed(files):
                    if not isinstance(snap, dict):
                        continue
                    raw_path = str(snap.get("path") or "").strip()
                    if not raw_path:
                        continue
                    target = Path(raw_path)
                    existed = bool(snap.get("existed"))
                    if snap.get("too_large"):
                        notes.append(f"{target.name} (skipped: exceeded {self.max_file_bytes // 1024}KB cap)")
                        continue
                    if not existed:
                        if target.is_file():
                            target.unlink()
                            notes.append(f"{target.name} (removed)")
                        continue
                    b64 = snap.get("content_b64")
                    if isinstance(b64, str):
                        data = base64.b64decode(b64.encode("ascii"))
                        target.parent.mkdir(parents=True, exist_ok=True)
                        tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.undo.tmp")
                        tmp.write_bytes(data)
                        os.replace(tmp, target)
                        notes.append(f"{target.name} (restored)")

            self._save_unlocked(remaining)
        return popped, notes
