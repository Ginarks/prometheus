"""Shared CLI prompts, plan/status formatters, argument parsers, and daemon launch helpers."""

from __future__ import annotations

from datetime import datetime, timedelta
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import time
from typing import Any

from core.config import load_runtime_config
from core.policy import normalize_autonomy
from engine.executor import StepResult
from engine.heartbeat import (
    DEFAULT_HEARTBEAT_LOG_PATH,
    DEFAULT_HEARTBEAT_PATH,
    load_heartbeat_status,
)
from engine.tool_registry import PROMPT_TOOL_VERBS

CHAT_SYSTEM_PROMPT = (
    "You are prometheus, a sharp local technical assistant. Be direct, verify before claiming, "
    "and use exact native bracket syntax when tools are needed:\n"
    f"- `[tool] {'|'.join(PROMPT_TOOL_VERBS)} <args>` (one action per line)\n"
    "- `[write] <path>`, `[append] <path>`, `[edit] <path>`, or `[run]` blocks closed with `END` on its own line.\n"
    "Call `[tool] web <keywords>`, `[tool] note add|find|read|rm ...`, and `[tool] remember|recall|forget ...` directly "
    "instead of grepping or writing python scripts to invoke them; write multi-line scripts with `[write] ... END` first. "
    "For browser 3D/WebGL scenes, use Three.js `<script type=\"importmap\">`, mount the renderer canvas directly inside index.html's active container element (matching `#app` ID so no opaque div hides it), "
    "never call `canvas.getContext('2d')` upfront on the WebGL canvas (acquire 2D context lazily only inside fallback), normalize `.glb` assets with `THREE.Box3`, "
    "enable `preserveDrawingBuffer: true`, `ACESFilmicToneMapping` + `PCFSoftShadowMap`, match any user-specified art direction (materials, textures/skyboxes via `[tool] gen_img ... | tile|skybox` + `TextureLoader`/`PMREMGenerator`), "
    "when writing procedural 3D Python builders align cylinder/cone axes cleanly (prefer Blender primitives or rotate `trimesh` Z-axis cylinders to Y-up), "
    "play embedded GLB clips via `gltf.animations` + `THREE.AnimationMixer` (add whole or sub-mesh clips via `[tool] anim_glb ... | rotor:spin,body:hover`), synthesize Web Audio API soundscapes when audio is requested, "
    "visually inspect web builds via `[tool] snap <url> | assets/snap.png` + `[tool] see`, and kill any backgrounded test server PID."
)

PLANNER_SYSTEM_PROMPT = (
    "You are prometheus in PLANNER mode. Break the goal into concise atomic steps "
    "(1 short sentence <= 25 words each): 3 to 7 action steps for edits in existing brownfield repos, "
    "or 5 to 12 steps for greenfield multi-module packages covering source modules, CLI/wiring, tests, and smoke check. "
    "Only emit steps that edit/create files or run verification/smoke checks — read existing files inline during the edit step itself, "
    "and put preservation rules ('keep X untouched / unchanged') inside `CONTRACT:`, NEVER as standalone Inspect/Keep/Leave filler steps. "
    "Jump directly to core modules (NEVER run bare pip install before checking existing python3 imports; avoid empty stub scaffolding or throwaway root smoke_*.py/check_step*.py files; run smoke checks via inline python3 - <<'PY'), "
    "keep early package __init__.py minimal (__version__ only; NEVER import downstream modules in __init__.py until those .py files exist), "
    "ONLY when the goal is a browser/HTML/Three.js/WebGL visual app (NEVER for pure CLI, backend, library, or Python-only goals) specify `<script type=\"importmap\">`, `preserveDrawingBuffer: true`, matching HTML container ID (`#app`), `Box3` GLB normalization, `THREE.AnimationMixer` for animated GLBs (`| anim:...`), static geometry + `[tool] anim_glb <path.glb> | hover|sway|spin|bob|recoil` or `node:preset` (NEVER hand-code raw glTF animation binary blobs in Python), shadows, tone mapping, optional `gen_img ... | tile|skybox` textures/environments and Web Audio SFX when appropriate, ONE single wired entry function (`boot`/`mount`) that imports all FX modules and starts `requestAnimationFrame`, and a final HTTP `[tool] snap` + `[tool] see` check; for non-web CLI/library goals NEVER emit `[tool] snap` or `[tool] see` steps, "
    "and start multi-file projects with 1 single line `CONTRACT: ...` locking shared signatures, "
    "followed by at least 3 concrete numbered steps (`1. ...` through `3.+`; never collapse a multi-step plan into 1 summary step)."
)

REPLANNER_SYSTEM_PROMPT = (
    "You are prometheus in RECURSIVE SUB-PLANNER mode. Break multi-file targets into 2 to 4 DISTINCT sub-steps, "
    "or a blocked single file into AT MOST 2 sub-steps (write core + append/verify; NEVER shatter 1 file into part 2a/2b/2c/2d), "
    "STRICTLY scoped to the target step's own file(s) using existing Module Symbols on disk — "
    "NEVER invent or duplicate downstream files belonging to later plan steps (such as index.html, serve.py, or tests/* inside a js/main.js step). "
    "NEVER create read-only/inspect/keep-untouched/report steps, duplicate append steps for symbols already in Live Module Symbols, "
    "or throwaway root check_step*.py files, NEVER import downstream modules into __init__.py before those .py files exist on disk, "
    "NEVER invent unrelated files or import modules outside Working Directory (such as core/state.py or DATA_DIR), "
    "and NEVER output only 1 step — output ONLY a numbered list (1. ..., 2. ...)."
)

_STATUS_MARKERS: dict[str, str] = {
    "done": "[✓]",
    "in_progress": "[→]",
    "expanded": "[↳]",
    "blocked": "[!]",
    "error": "[!]",
    "checkpointed": "[!]",
    "interrupted": "[!]",
    "capped": "[!]",
    "pending": "[·]",
    "idle": "[·]",
}


def extract_plan_contract(raw_text: str) -> str:
    """Extract optional shared API CONTRACT summary line emitted by planner."""
    for line in (raw_text or "").splitlines():
        s = line.strip()
        m = re.match(r"^CONTRACT\s*:\s*(.+)$", s, flags=re.IGNORECASE)
        if m:
            return " ".join(m.group(1).strip().split())[:380]
    return ""


def parse_plan_steps(raw_text: str) -> list[str]:
    """Parse a numbered or bulleted planner response (including bold/heading prefixes) into clean steps."""
    steps: list[str] = []
    for line in (raw_text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        # Strip optional leading heading hashes (`### `) or bold markers (`**`) before list marker.
        norm = re.sub(r"^(?:#{1,4}\s+|\*{1,2}(?=\s*(?:step\s*\d|\d+[.)])))", "", s, flags=re.IGNORECASE).strip()
        m = re.match(r"^(?:step\s*\d+[:.)-]?|\d+[.)]|[-*•])\s+(.+)$", norm, flags=re.IGNORECASE)
        if m:
            item = m.group(1).strip()
            if item.startswith("**") and item.count("**") >= 2:
                item = item.replace("**", "", 2).strip()
            item = " ".join(item.split())
            if item:
                steps.append(item)
    return steps[:18]


_FILLER_STEP_RE = re.compile(
    r"^(?:leave\s+.+?\s+untouched|keep\s+(?:existing|all|other)\s+.+?(?:untouched|unchanged)|"
    r"(?:read|inspect|open|review)\s+\S+\s+(?:lines?|to\s+(?:confirm|check|match))\b)",
    re.IGNORECASE,
)


def prune_filler_plan_steps(steps: list[str], *, has_existing_code: bool = False) -> list[str]:
    """Drop non-actionable Leave-untouched/Keep-unchanged/Inspect-only filler steps when concrete steps remain."""
    if not has_existing_code or len(steps) < 4:
        return steps
    filtered = [s for s in steps if not _FILLER_STEP_RE.match(s.strip())]
    return filtered if len(filtered) >= 3 else steps


def parse_plan_response(raw_text: str) -> tuple[list[str], str]:
    """Return (steps, optional_api_contract) parsed from planner model output."""
    return parse_plan_steps(raw_text), extract_plan_contract(raw_text)


def get_chat_system_prompt() -> str:
    cfg = load_runtime_config()
    base = CHAT_SYSTEM_PROMPT
    if cfg.agent_name != "prometheus":
        base = base.replace("You are prometheus,", f"You are {cfg.agent_name},", 1)
    if cfg.persona_extra:
        base = f"{base}\nCustom instructions: {cfg.persona_extra}"
    return base


def get_planner_system_prompt() -> str:
    cfg = load_runtime_config()
    base = PLANNER_SYSTEM_PROMPT
    if cfg.agent_name != "prometheus":
        base = base.replace("You are prometheus ", f"You are {cfg.agent_name} ", 1)
    if cfg.persona_extra:
        base = f"{base}\nCustom instructions: {cfg.persona_extra}"
    return base


def get_replanner_system_prompt() -> str:
    cfg = load_runtime_config()
    base = REPLANNER_SYSTEM_PROMPT
    if cfg.agent_name != "prometheus":
        base = base.replace("You are prometheus ", f"You are {cfg.agent_name} ", 1)
    if cfg.persona_extra:
        base = f"{base}\nCustom instructions: {cfg.persona_extra}"
    return base


def build_chat_system_prompt(query: str = "", cwd: str = "", *, incognito: bool = False) -> str:
    """Build the static session-lifetime chat system prompt (KV-cache friendly)."""
    _ = query
    chat_prompt = get_chat_system_prompt()
    base = f"{chat_prompt}\nCurrent working directory: {cwd}" if cwd else chat_prompt
    if incognito:
        return base
    if cwd:
        try:
            from engine.hooks import load_project_instructions

            proj = load_project_instructions(cwd, max_chars=1500)
            if proj:
                return f"{base}\n\n# Project Instructions\n{proj}"
        except Exception:
            pass
    return base


def reset_web_budget_safe() -> None:
    try:
        from engine.web_ops import reset_web_budget as reset_v2_web
        reset_v2_web()
    except Exception:
        pass


_PLAN_EXECUTING = False


def set_plan_executing_safe(active: bool) -> None:
    global _PLAN_EXECUTING
    _PLAN_EXECUTING = bool(active)


def close_gate_io_safe() -> None:
    return None


def status_marker(status: str) -> str:
    """Return a compact visual status marker for a step or run status."""
    return _STATUS_MARKERS.get((status or "").strip().lower(), "[·]")


def format_step_status_line(
    step_res: StepResult,
    total_steps: int,
    *,
    verbose: bool = False,
) -> str:
    """Render one compact status line for a completed/halted step."""
    marker = status_marker(step_res.status)
    line = (
        f"  {marker} step {step_res.step_id}/{total_steps} "
        f"| status={step_res.status} | subturns={step_res.subturns_used}"
    )
    if verbose and step_res.tier_used:
        line += f" | tier={step_res.tier_used}"
    if step_res.last_error:
        err = " ".join(step_res.last_error.split())[:100]
        line += f" | err={err}"
    return line


def format_tool_preview(out: str, max_chars: int = 300, max_lines: int = 6) -> str:
    text = (out or "").strip()
    if not text:
        return "(no output)"
    lines = text.splitlines()
    clipped = False
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        clipped = True
    preview = "\n".join(lines)
    if len(preview) > max_chars:
        preview = preview[:max_chars].rstrip()
        clipped = True
    return f"{preview} ... [{len(text)} chars]" if clipped else preview


def parse_deadline_spec(raw: str, *, now_ts: float | None = None) -> tuple[float | None, str | None]:
    """Parse duration (`30m`, `2h`, `90s`) or local wall-clock time (`HH:MM`) into a Unix timestamp."""
    spec = (raw or "").strip().lower()
    if not spec:
        return None, "missing deadline or duration value"
    base_ts = time.time() if now_ts is None else float(now_ts)

    dur_m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(s|sec|secs|m|min|mins|h|hr|hrs)", spec)
    if dur_m:
        val = float(dur_m.group(1))
        unit = dur_m.group(2)[0]
        mult = 1.0 if unit == "s" else (60.0 if unit == "m" else 3600.0)
        secs = val * mult
        if secs <= 0:
            return None, f"duration must be > 0: '{raw}'"
        return base_ts + secs, None

    hm_m = re.fullmatch(r"(\d{1,2}):(\d{2})", spec)
    if hm_m:
        hh, mm = int(hm_m.group(1)), int(hm_m.group(2))
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            return None, f"invalid HH:MM time '{raw}'"
        now_dt = datetime.fromtimestamp(base_ts)
        target_dt = now_dt.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if target_dt.timestamp() <= base_ts:
            target_dt += timedelta(days=1)
        return target_dt.timestamp(), None

    return None, f"invalid deadline '{raw}' (use e.g. 30m, 2h, 90s, or HH:MM)"


def parse_exec_options(
    arg: str,
    *,
    now_ts: float | None = None,
) -> tuple[bool, int | None, float | None, str | None]:
    """Parse /exec arguments into (until_done, max_cycles_or_steps, deadline_ts, error_msg)."""
    tokens = (arg or "").strip().split()
    if not tokens:
        return False, None, None, None

    until_done = False
    limit: int | None = None
    deadline_ts: float | None = None
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        low = tok.lower()
        if low in ("loop", "--until-done", "until-done"):
            until_done = True
            i += 1
            continue
        if low in ("--max-steps", "--max-cycles"):
            if i + 1 >= len(tokens):
                return False, None, None, f"missing value after {tok}"
            try:
                limit = max(1, int(tokens[i + 1]))
            except ValueError:
                return False, None, None, f"invalid integer '{tokens[i + 1]}'"
            i += 2
            continue
        if low.startswith(("--max-steps=", "--max-cycles=")):
            val = tok.split("=", 1)[1]
            try:
                limit = max(1, int(val))
            except ValueError:
                return False, None, None, f"invalid integer '{val}'"
            i += 1
            continue
        if low in ("--for", "--deadline"):
            if i + 1 >= len(tokens):
                return False, None, None, f"missing value after {tok}"
            ts, d_err = parse_deadline_spec(tokens[i + 1], now_ts=now_ts)
            if d_err:
                return False, None, None, d_err
            deadline_ts = ts
            until_done = True
            i += 2
            continue
        if low.startswith(("--for=", "--deadline=")):
            val = tok.split("=", 1)[1]
            ts, d_err = parse_deadline_spec(val, now_ts=now_ts)
            if d_err:
                return False, None, None, d_err
            deadline_ts = ts
            until_done = True
            i += 1
            continue
        try:
            limit = max(1, int(tok))
            i += 1
            continue
        except ValueError:
            return False, None, None, "usage: /exec [loop|--until-done] [max_cycles] [--for 30m|--deadline HH:MM]"

    if until_done and limit is None:
        limit = 50
    return until_done, limit, deadline_ts, None


def parse_do_options(
    arg: str,
    *,
    now_ts: float | None = None,
) -> tuple[str, dict[str, Any], str | None]:
    """Parse leading runtime modifiers from `/do` or `/go` (`--for`, `--deadline`, `--max-cycles`, `--swarm`, `--seq`, `--worktree`)."""
    import shlex

    raw = (arg or "").strip()
    opts: dict[str, Any] = {
        "deadline_ts": None,
        "max_cycles": None,
        "swarm": False,
        "swarm_mode": "",
        "seq": False,
        "worktree": False,
    }
    if not raw:
        return "", opts, None

    try:
        tokens = shlex.split(raw)
    except ValueError:
        tokens = raw.split()

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        low = tok.lower()
        if low == "--":
            i += 1
            break
        if low in ("--swarm", "--waves", "--race"):
            opts["swarm"] = True
            opts["seq"] = False
            if low == "--waves":
                opts["swarm_mode"] = "waves"
            elif low == "--race":
                opts["swarm_mode"] = "race"
            i += 1
            continue
        if low in ("--seq", "--no-swarm"):
            opts["seq"] = True
            opts["swarm"] = False
            opts["swarm_mode"] = ""
            i += 1
            continue
        if low == "--worktree":
            opts["worktree"] = True
            i += 1
            continue
        if low in ("--for", "--deadline"):
            if i + 1 >= len(tokens):
                return "", opts, f"missing value after {tok}"
            ts, d_err = parse_deadline_spec(tokens[i + 1], now_ts=now_ts)
            if d_err:
                return "", opts, d_err
            opts["deadline_ts"] = ts
            i += 2
            continue
        if low.startswith(("--for=", "--deadline=")):
            val = tok.split("=", 1)[1]
            ts, d_err = parse_deadline_spec(val, now_ts=now_ts)
            if d_err:
                return "", opts, d_err
            opts["deadline_ts"] = ts
            i += 1
            continue
        if low == "--max-cycles":
            if i + 1 >= len(tokens):
                return "", opts, f"missing value after {tok}"
            try:
                opts["max_cycles"] = max(1, int(tokens[i + 1]))
            except ValueError:
                return "", opts, f"invalid integer '{tokens[i + 1]}'"
            i += 2
            continue
        if low.startswith("--max-cycles="):
            val = tok.split("=", 1)[1]
            try:
                opts["max_cycles"] = max(1, int(val))
            except ValueError:
                return "", opts, f"invalid integer '{val}'"
            i += 1
            continue
        break

    goal = raw if i == 0 else " ".join(tokens[i:]).strip()
    return goal, opts, None


def parse_exec_args(arg: str) -> tuple[bool, int | None, str | None]:
    """Parse /exec arguments into (until_done, max_cycles_or_steps, error_msg)."""
    until_done, limit, _deadline_ts, err = parse_exec_options(arg)
    return until_done, limit, err


def format_plan_summary(plan: dict[str, Any]) -> str:
    goal = plan.get("goal") or "(none)"
    status = plan.get("status") or "idle"
    steps = plan.get("steps") or []
    lines = [f"  {status_marker(status)} [plan] status={status} goal={goal} ({len(steps)} steps)"]
    for st in steps:
        sid = st.get("id", "?")
        st_status = st.get("status", "pending")
        attempts = st.get("attempts", 0)
        depth = max(0, int(st.get("depth") or 0))
        indent = "    " + ("  " * depth)
        instr = st.get("instruction", "")
        err = st.get("last_error", "")
        extra = f" | err={err[:80]}" if err else ""
        lines.append(f"{indent}{status_marker(st_status)} {sid}. (x{attempts}) {instr}{extra}")
    return "\n".join(lines)


def drain_pasted_stdin_lines(stream: Any = None, timeout: float = 0.04) -> list[str]:
    """Read any immediately buffered continuation lines from stdin after a multi-line paste."""
    s = sys.stdin if stream is None else stream
    if s is None:
        return []
    try:
        fd = s.fileno()
    except (AttributeError, OSError, ValueError):
        return []

    extra: list[str] = []
    while True:
        try:
            ready, _, _ = select.select([fd], [], [], timeout)
        except (OSError, ValueError):
            break
        if not ready:
            break
        nxt = s.readline()
        if not nxt:
            break
        extra.append(nxt.rstrip("\r\n"))
        timeout = 0.005
    return extra


def launch_headless_daemon(
    *,
    autonomy: str = "autonomous",
    cwd: str | None = None,
    interval_s: float | None = None,
    heartbeat_path: str | os.PathLike[str] = DEFAULT_HEARTBEAT_PATH,
    log_path: str | os.PathLike[str] = DEFAULT_HEARTBEAT_LOG_PATH,
    script_path: str | os.PathLike[str] | None = None,
) -> tuple[bool, int | None, str]:
    """Spawn a detached headless heartbeat process if one is not already active."""
    cur = load_heartbeat_status(heartbeat_path)
    if cur.get("running") and cur.get("headless") and cur.get("pid"):
        return False, int(cur["pid"]), f"already running (pid={cur['pid']}, mode={cur.get('mode')})"

    target_script = str(Path(script_path).resolve()) if script_path else str(Path(__file__).resolve().parent.parent / "cli.py")
    argv = [sys.executable, target_script, "--headless", "--autonomy", normalize_autonomy(autonomy)]
    if cwd:
        argv.extend(["--cwd", cwd])
    if interval_s is not None:
        argv.extend(["--interval", str(interval_s)])

    log_file = Path(log_path).expanduser()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            argv,
            stdout=lf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    return True, proc.pid, f"started detached heartbeat daemon (pid={proc.pid}, log={log_file})"
