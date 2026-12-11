import json
import os
import tempfile
from datetime import datetime, timezone

BASE_DIR = os.path.expanduser("~/.gintools")
DATA_DIR = os.path.join(BASE_DIR, "data")
PLAN_PATH = os.path.join(DATA_DIR, "plan.json")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_plan(goal: str = "", steps: list[str] | None = None) -> dict:
    step_objs = []
    for idx, instr in enumerate(steps or [], start=1):
        cleaned = " ".join((instr or "").strip().split())
        if cleaned:
            step_objs.append({
                "id": idx,
                "instruction": cleaned,
                "status": "pending",  # pending | in_progress | done | blocked
                "attempts": 0,
                "last_error": "",
                "summary": "",
            })
    return {
        "goal": (goal or "").strip(),
        "status": "active" if step_objs else "idle",  # idle | active | done | blocked
        "current_step": 1 if step_objs else 0,
        "replan_count": 0,
        "updated_at": _now_iso(),
        "steps": step_objs,
    }


def load_plan(path: str = PLAN_PATH) -> dict:
    if not os.path.isfile(path):
        return default_plan()
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
            return default_plan()
        return data
    except Exception:
        return default_plan()


def save_plan(plan: dict, path: str = PLAN_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plan["updated_at"] = _now_iso()
    fd, tmp_path = tempfile.mkstemp(prefix=".plan_", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(plan, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def next_pending_step(plan: dict) -> dict | None:
    for st in plan.get("steps") or []:
        if st.get("status") in ("pending", "in_progress"):
            plan["current_step"] = st["id"]
            st["status"] = "in_progress"
            return st
    return None


def mark_step_done(plan: dict, step_id: int, summary: str) -> None:
    for st in plan.get("steps") or []:
        if st["id"] == step_id:
            st["status"] = "done"
            st["last_error"] = ""
            st["summary"] = " ".join((summary or "").strip().split())[:400]
    remaining = [s for s in (plan.get("steps") or []) if s.get("status") != "done"]
    if not remaining:
        plan["status"] = "done"
        plan["current_step"] = 0
    else:
        nxt = next_pending_step(plan)
        if nxt:
            plan["current_step"] = nxt["id"]


def record_step_error(plan: dict, step_id: int, err_msg: str, block_step: bool = False) -> int:
    attempts = 1
    for st in plan.get("steps") or []:
        if st["id"] == step_id:
            st["attempts"] = int(st.get("attempts") or 0) + 1
            attempts = st["attempts"]
            st["last_error"] = " ".join((err_msg or "").strip().split())[:500]
            if block_step:
                st["status"] = "blocked"
    if block_step:
        plan["status"] = "blocked"
    return attempts


def format_prior_summaries(plan: dict) -> str:
    done_steps = [
        f"- Step {s['id']} ({s['instruction']}): {s.get('summary') or 'completed'}"
        for s in (plan.get("steps") or [])
        if s.get("status") == "done"
    ]
    return "\n".join(done_steps) if done_steps else "- (none yet)"
