"""Session/execution state dataclass and atomic persistence helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PLAN_PATH = DATA_DIR / "plan.json"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_cwd() -> str:
    """Return ~/.gintools when present, otherwise the process cwd."""
    gintools_dir = Path.home() / ".gintools"
    if gintools_dir.is_dir():
        return str(gintools_dir.resolve())
    return os.getcwd()


@dataclass
class AgentState:
    """Owns all per-session and per-execution agent state."""

    autonomy: str = "cautious"
    auto_floor: str = "q3"
    manual_ttl: int = 0
    latched_caveman: bool = False
    tool_fail_streak: int = 0
    clean_tool_streak: int = 0
    last_gear: int = 0
    last_tool_error: str = ""
    failed_tiers: set[str] = field(default_factory=set)
    active_server_pid: int | None = None
    active_server_model: str = ""
    cwd: str = field(default_factory=default_cwd)
    sandbox: str = "off"
    prefer_device: str = "default"
    spec_mode: str = "default"
    auto_test: bool = False
    msgs: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not (self.cwd or "").strip():
            self.cwd = default_cwd()

    def reset_session_flags(self) -> None:
        """Reset transient routing/execution flags on /reset."""
        self.auto_floor = "q3"
        self.manual_ttl = 0
        self.latched_caveman = False
        self.tool_fail_streak = 0
        self.clean_tool_streak = 0
        self.last_tool_error = ""
        self.failed_tiers.clear()


def atomic_write_text(
    path: str | os.PathLike[str],
    content: str,
    encoding: str = "utf-8",
) -> Path:
    """Atomically write text using temp file + flush + fsync + os.replace."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=target.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return target


def default_plan(goal: str = "", steps: list[str] | None = None) -> dict[str, Any]:
    """Return a clean default plan structure compatible with data/plan.json."""
    step_objs: list[dict[str, Any]] = []
    for idx, instr in enumerate(steps or [], start=1):
        cleaned = " ".join((instr or "").strip().split())
        if cleaned:
            step_objs.append(
                {
                    "id": idx,
                    "instruction": cleaned,
                    "status": "pending",
                    "attempts": 0,
                    "last_error": "",
                    "summary": "",
                }
            )
    return {
        "goal": (goal or "").strip(),
        "status": "active" if step_objs else "idle",
        "current_step": 1 if step_objs else 0,
        "replan_count": 0,
        "updated_at": _now_iso(),
        "steps": step_objs,
    }


def load_plan(path: str | os.PathLike[str] = PLAN_PATH) -> dict[str, Any]:
    """Load plan JSON from disk, falling back to default_plan() if missing or invalid."""
    target = Path(path).expanduser()
    if not target.is_file():
        return default_plan()
    try:
        raw = target.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
            return default_plan()
        return data
    except (OSError, ValueError, TypeError):
        return default_plan()


def save_plan(plan: dict[str, Any], path: str | os.PathLike[str] = PLAN_PATH) -> Path:
    """Persist plan JSON atomically to disk with an updated timestamp."""
    plan["updated_at"] = _now_iso()
    payload = json.dumps(plan, indent=2, ensure_ascii=False) + "\n"
    return atomic_write_text(path, payload, encoding="utf-8")
