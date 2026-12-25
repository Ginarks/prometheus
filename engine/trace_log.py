"""Opt-in verified-trajectory logger writing failure -> fix -> pass records to SQLite."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sqlite3
import subprocess
import threading
from typing import Any

from core.state import DATA_DIR
from engine.plan_ops import _NONZERO_EXIT_LINE_RE

TRACE_SCHEMA_VERSION = 1
MAX_OPEN_EPISODES = 3
MAX_EPISODE_EVENTS = 60
_WRITE_FIX_VERBS = frozenset({"write", "edit", "append"})
_READONLY_TOOL_VERBS = frozenset({"read", "read_sym", "refs", "ls", "grep", "diag", "scout", "cd", "workdir"})
_INSPECTION_CMD_RE = re.compile(
    r"^(?:cd\s+\S+\s*&&\s*)?(?:cat|ls|sed|head|tail|awk|grep|rg|wc|find|stat|pwd|echo|which|git\s+(?:status|diff|log|show))\b",
    re.IGNORECASE,
)
_EXIT_NUM_RE = re.compile(r"^exit(?:[\s_]+(?:code|status))?\s*[:=]?\s*([1-9]\d*)\b", re.IGNORECASE)


def is_tracing_enabled() -> bool:
    """Return True only when opt-in verified-trajectory logging is enabled via env."""
    if (os.environ.get("GIN_TRACES_DB") or "").strip():
        return True
    raw = (os.environ.get("GIN_TRACES") or "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def resolve_traces_path(db_path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the shared SQLite traces database path cross-platform without hardcoded OS roots."""
    if db_path is not None:
        return Path(os.path.expanduser(str(db_path))).resolve()
    env_p = (os.environ.get("GIN_TRACES_DB") or "").strip()
    if env_p:
        return Path(os.path.expanduser(env_p)).resolve()
    return (DATA_DIR / "traces.db").resolve()


_PYTHON_EXE_RE = re.compile(r"^python(?:\d+(?:\.\d+)?)?(?:\.exe)?$", re.IGNORECASE)
_SHELL_REDIRECT_RE = re.compile(r"^(?:[12]?>>?|&>>?)(?:/dev/null|&\d)$|^[12]>&[12]$")
_VIEWER_PIPE_CMDS = frozenset({"tail", "head", "cat", "tee"})
_UNITTEST_NOISE_FLAGS = frozenset(
    {"-v", "--verbose", "-q", "--quiet", "-f", "--failfast", "-c", "--catch", "-b", "--buffer", "--locals"}
)
_PYTEST_NOISE_FLAGS = frozenset(
    {"-v", "-vv", "-vvv", "-q", "--quiet", "-qq", "-s", "--verbose", "--no-header", "--no-summary"}
)
_PYTEST_KV_NOISE_FLAGS = ("--tb=", "--color=", "--capture=")


def normalize_command_key(cmd: str) -> str:
    """Normalize whitespace in a shell command."""
    return " ".join((cmd or "").strip().split())


def _split_unquoted(text: str, seps: tuple[str, ...]) -> list[str]:
    """Split shell text by multi/single-char operators outside single/double quotes."""
    parts: list[str] = []
    buf: list[str] = []
    in_sq = False
    in_dq = False
    esc = False
    i = 0
    ordered = sorted(seps, key=len, reverse=True)
    n = len(text)
    while i < n:
        ch = text[i]
        if esc:
            buf.append(ch)
            esc = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            buf.append(ch)
            esc = True
            i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            buf.append(ch)
            i += 1
            continue
        if not in_sq and not in_dq:
            matched_sep = next((op for op in ordered if text.startswith(op, i)), None)
            if matched_sep is not None:
                parts.append("".join(buf).strip())
                buf.clear()
                i += len(matched_sep)
                continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail or parts:
        parts.append(tail)
    return [p for p in parts if p]


def _shell_tokens(seg: str) -> list[str]:
    try:
        return shlex.split(seg, posix=True)
    except ValueError:
        return seg.split()


def _is_python_exe(tok: str) -> bool:
    name = Path(tok.replace("\\", "/")).name
    return bool(_PYTHON_EXE_RE.match(name))


def _looks_like_test_runner(seg: str) -> bool:
    pipe_head = _split_unquoted(seg, ("|",))[0] if seg else ""
    toks = [t for t in _shell_tokens(pipe_head) if not _SHELL_REDIRECT_RE.match(t)]
    if not toks:
        return False
    low0 = Path(toks[0].replace("\\", "/")).name.lower()
    if _is_python_exe(toks[0]) and len(toks) >= 3 and toks[1] == "-m" and toks[2].lower() in ("unittest", "pytest"):
        return True
    if low0 in ("unittest", "pytest", "py.test"):
        return True
    if len(toks) >= 2 and low0 in ("go", "cargo", "npm") and toks[1].lower() == "test":
        return True
    if low0 == "node" and "--test" in toks[1:]:
        return True
    return False


def _strip_benign_pipes(seg: str) -> str:
    pipes = _split_unquoted(seg, ("|",))
    while len(pipes) > 1:
        tail_toks = _shell_tokens(pipes[-1])
        cmd_name = Path(tail_toks[0]).name.lower() if tail_toks else ""
        if cmd_name in _VIEWER_PIPE_CMDS:
            pipes.pop()
            continue
        break
    return " | ".join(pipes)


def _norm_target_tok(tok: str) -> str:
    if tok.startswith("./") and len(tok) > 2:
        return tok[2:]
    return tok


def canonical_verify_key(cmd: str) -> str:
    """Return a canonical verification key stripping cosmetic shell wrappers/flags while keeping target identity."""
    raw = normalize_command_key(cmd)
    if not raw:
        return ""

    segments = _split_unquoted(raw, ("&&", ";"))
    while segments and re.match(r"^(?:cd|pushd)(?:\s|$)", segments[0], re.IGNORECASE):
        segments.pop(0)
    if not segments:
        return raw

    if len(segments) > 1:
        runner_segs = [s for s in segments if _looks_like_test_runner(s)]
        if runner_segs:
            # Keep single leading test runner (ignores trailing smoke/echo checks) or all chained test runners.
            segments = runner_segs

    normalized_segs: list[str] = []
    for seg in segments:
        core = _strip_benign_pipes(seg)
        toks = [t for t in _shell_tokens(core) if not _SHELL_REDIRECT_RE.match(t)]
        if not toks:
            continue
        if _is_python_exe(toks[0]):
            toks[0] = "python3"
        head = Path(toks[0].replace("\\", "/")).name.lower()

        if (toks[:3] == ["python3", "-m", "unittest"]) or head == "unittest":
            rest = toks[3:] if toks[:3] == ["python3", "-m", "unittest"] else toks[1:]
            kept = [_norm_target_tok(t) for t in rest if t not in _UNITTEST_NOISE_FLAGS]
            normalized_segs.append(shlex.join(["python3", "-m", "unittest", *kept]))
            continue

        if (toks[:3] == ["python3", "-m", "pytest"]) or head in ("pytest", "py.test"):
            rest = toks[3:] if toks[:3] == ["python3", "-m", "pytest"] else toks[1:]
            kept_p: list[str] = []
            skip_next = False
            for t in rest:
                if skip_next:
                    skip_next = False
                    continue
                if t in ("--tb", "--color", "--capture"):
                    skip_next = True
                    continue
                if t in _PYTEST_NOISE_FLAGS or t.startswith(_PYTEST_KV_NOISE_FLAGS):
                    continue
                kept_p.append(_norm_target_tok(t))
            normalized_segs.append(shlex.join(["pytest", *kept_p]))
            continue

        if head == "go" and len(toks) >= 2 and toks[1] == "test":
            kept_g = [_norm_target_tok(t) for t in toks[2:] if t not in ("-v", "-count=1")]
            normalized_segs.append(shlex.join(["go", "test", *kept_g]))
            continue

        if head == "cargo" and len(toks) >= 2 and toks[1] == "test":
            kept_c = [_norm_target_tok(t) for t in toks[2:] if t not in ("-q", "--quiet", "--nocapture")]
            if kept_c and kept_c[-1] == "--":
                kept_c.pop()
            normalized_segs.append(shlex.join(["cargo", "test", *kept_c]))
            continue

        normalized_segs.append(shlex.join([toks[0], *(_norm_target_tok(t) for t in toks[1:])]))

    return " && ".join(normalized_segs) if normalized_segs else raw


def classify_shell_result(out_text: str) -> tuple[str, int | None]:
    """Classify shell execution output into ('fail', exit_code), ('infra_error', None), or ('ok', 0)."""
    text = (out_text or "").strip()
    if not text:
        return "ok", 0
    low = text.lower()
    if low == "denied" or low.startswith("error:"):
        return "infra_error", None
    first_line = low.split("\n", 1)[0].strip()
    if _NONZERO_EXIT_LINE_RE.match(first_line):
        m = _EXIT_NUM_RE.match(first_line)
        return "fail", (int(m.group(1)) if m else 1)
    return "ok", 0


def scrub_trace_text(text: str, cwd: str | None = None, *, max_chars: int = 1200) -> str:
    """Scrub secrets, home paths, and working directory prefixes cleanly."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    try:
        from engine.remote import _scrub_remote_text

        cleaned, _ = _scrub_remote_text(cleaned, strip_memories=False)
    except Exception:
        pass

    if cwd and str(cwd).strip():
        cwd_raw = str(Path(os.path.expanduser(str(cwd))).resolve())
        for variant in dict.fromkeys((str(cwd).strip(), cwd_raw, cwd_raw.replace("\\", "/"))):
            if variant and variant not in ("/", ".", "~"):
                cleaned = cleaned.replace(variant, "<repo>")

    home_str = str(Path.home().resolve())
    for variant in dict.fromkeys((str(Path.home()), home_str, home_str.replace("\\", "/"))):
        if variant and variant not in ("/", "~"):
            cleaned = cleaned.replace(variant, "~")

    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + "..."
    return cleaned


def collect_repo_context(cwd: str | None = None, touched_paths: list[str] | None = None) -> dict[str, Any]:
    """Return scrubbed repository metadata (name, branch, short HEAD, file extensions)."""
    ctx: dict[str, Any] = {"repo": "", "branch": "", "head": "", "langs": []}
    if cwd and str(cwd).strip():
        p = Path(os.path.expanduser(str(cwd))).resolve()
        ctx["repo"] = p.name or "workspace"
        if p.is_dir():
            try:
                br = subprocess.run(
                    ["git", "-C", str(p), "rev-parse", "--abbrev-ref", "HEAD"],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                )
                if br.returncode == 0:
                    ctx["branch"] = (br.stdout or "").strip()[:64]
                hd = subprocess.run(
                    ["git", "-C", str(p), "rev-parse", "--short", "HEAD"],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                )
                if hd.returncode == 0:
                    ctx["head"] = (hd.stdout or "").strip()[:16]
            except (OSError, subprocess.TimeoutExpired):
                pass
    exts: list[str] = []
    for item in touched_paths or []:
        sfx = Path(item).suffix.lower().lstrip(".")
        if sfx and sfx not in exts:
            exts.append(sfx)
    ctx["langs"] = exts[:8]
    return ctx


def open_traces_db(db_path: str | os.PathLike[str] | None = None) -> sqlite3.Connection:
    """Open the shared SQLite traces database cleanly without colliding with existing tables or WAL."""
    target = resolve_traces_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=10.0)
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS verified_trajectories (
            id                   INTEGER PRIMARY KEY AUTOINCREMENT,
            schema_version       INTEGER NOT NULL DEFAULT 1,
            trace_hash           TEXT    NOT NULL UNIQUE,
            session_id           TEXT    NOT NULL DEFAULT '',
            problem              TEXT    NOT NULL,
            diagnosis            TEXT    NOT NULL DEFAULT '',
            final_fix            TEXT    NOT NULL,
            tool_outputs_summary TEXT    NOT NULL DEFAULT '',
            verified             INTEGER NOT NULL DEFAULT 1,
            timestamp            TEXT    NOT NULL,
            repo_context         TEXT    NOT NULL DEFAULT '{}',
            source               TEXT    NOT NULL DEFAULT 'prometheus'
        );

        CREATE INDEX IF NOT EXISTS idx_verified_trajectories_ts
            ON verified_trajectories(timestamp);
        """
    )
    return conn


@dataclass
class _OpenEpisode:
    session_id: str
    cmd_key: str
    cmd_raw: str
    fail_code: int
    fail_output: str
    cwd: str
    steps: list[dict[str, str]] = field(default_factory=list)
    fix_steps: list[str] = field(default_factory=list)
    touched_paths: list[str] = field(default_factory=list)
    events_since_open: int = 0


def _extract_edit_summary(verb: str, action_text: str, out_text: str, cwd: str | None) -> tuple[str, str]:
    first_line = (action_text or "").splitlines()[0].strip() if action_text else ""
    target = first_line
    for prefix in (f"[{verb}]", "[tool]"):
        if target.lower().startswith(prefix):
            target = target[len(prefix) :].strip()
    out_first = (out_text or "").splitlines()[0].strip() if out_text else ""
    summary = f"{verb}: {scrub_trace_text(out_first or target, cwd, max_chars=220)}"
    return summary, target


class TraceRecorder:
    """In-session failure -> fix -> pass verified-trajectory detector and SQLite writer."""

    def __init__(
        self,
        *,
        db_path: str | os.PathLike[str] | None = None,
        session_id_fn: Callable[[], str] | None = None,
    ) -> None:
        self.db_path = resolve_traces_path(db_path)
        self._session_id_fn = session_id_fn or (lambda: "session")
        self._lock = threading.Lock()
        self._episodes: dict[str, _OpenEpisode] = {}
        self._active_session: str | None = None

    @classmethod
    def from_env(cls, *, session_id_fn: Callable[[], str] | None = None) -> TraceRecorder | None:
        if not is_tracing_enabled():
            return None
        return cls(session_id_fn=session_id_fn)

    def _current_session_id(self) -> str:
        try:
            sid = str(self._session_id_fn() or "").strip()
        except Exception:
            sid = ""
        return sid or "session"

    def _expire_stale_episodes(self, current_sid: str) -> None:
        if self._active_session != current_sid:
            self._episodes.clear()
            self._active_session = current_sid
            return
        for key in list(self._episodes):
            ep = self._episodes[key]
            ep.events_since_open += 1
            if ep.events_since_open > MAX_EPISODE_EVENTS:
                self._episodes.pop(key, None)

    def observe(
        self,
        verb: str,
        action_text: str,
        out_text: str,
        *,
        cwd: str | None = None,
    ) -> int | None:
        """Observe one post-tool execution event and persist a verified trajectory when resolved."""
        clean_verb = (verb or "").strip().lower()
        clean_out = (out_text or "").strip()
        inserted_row: int | None = None

        with self._lock:
            sid = self._current_session_id()
            self._expire_stale_episodes(sid)

            if clean_verb == "run":
                cmd_raw = normalize_command_key(action_text)
                cmd_key = canonical_verify_key(action_text)
                if not cmd_key:
                    return None
                status, code = classify_shell_result(clean_out)
                if status == "infra_error":
                    return None

                if cmd_key in self._episodes:
                    ep = self._episodes[cmd_key]
                    if status == "fail":
                        ep.fail_code = int(code or 1)
                        ep.fail_output = clean_out
                        ep.events_since_open = 0
                        return None
                    # status == "ok": canonically matching verification command passed.
                    self._episodes.pop(cmd_key, None)
                    if not ep.fix_steps:
                        # Guard against flaky reruns with zero intervening fix steps.
                        return None
                    inserted_row = self._persist_episode(ep, pass_output=clean_out)
                    return inserted_row

                if status == "fail":
                    if len(self._episodes) >= MAX_OPEN_EPISODES:
                        oldest_key = next(iter(self._episodes))
                        self._episodes.pop(oldest_key, None)
                    self._episodes[cmd_key] = _OpenEpisode(
                        session_id=sid,
                        cmd_key=cmd_key,
                        cmd_raw=cmd_raw,
                        fail_code=int(code or 1),
                        fail_output=clean_out,
                        cwd=cwd or "",
                    )
                    return None

                # A different `run` command succeeded while an episode is open.
                is_inspection = bool(_INSPECTION_CMD_RE.match(cmd_raw))
                step_entry = {
                    "verb": "run",
                    "action": scrub_trace_text(cmd_raw, cwd, max_chars=240),
                    "outcome": "ok",
                }
                for ep in self._episodes.values():
                    ep.steps.append(step_entry)
                    if not is_inspection:
                        ep.fix_steps.append(f"run: {scrub_trace_text(cmd_raw, cwd, max_chars=240)}")
                return None

            if not self._episodes:
                return None

            low_out = clean_out.lower()
            is_ok = not (low_out == "denied" or low_out.startswith("error:") or _NONZERO_EXIT_LINE_RE.match(low_out))
            step_summary, target_path = _extract_edit_summary(clean_verb, action_text, clean_out, cwd)
            step_entry = {
                "verb": clean_verb,
                "action": scrub_trace_text(step_summary, cwd, max_chars=260),
                "outcome": "ok" if is_ok else "error",
            }
            for ep in self._episodes.values():
                ep.steps.append(step_entry)
                if clean_verb in _WRITE_FIX_VERBS and is_ok:
                    ep.fix_steps.append(step_summary)
                    if target_path:
                        ep.touched_paths.append(target_path)
                elif clean_verb not in _READONLY_TOOL_VERBS and is_ok:
                    ep.fix_steps.append(step_summary)
            return None

    def _persist_episode(self, ep: _OpenEpisode, *, pass_output: str) -> int | None:
        fail_head = ep.fail_output if ep.fail_output.lower().startswith("exit") else f"exit {ep.fail_code}: {ep.fail_output}"
        problem = scrub_trace_text(
            f"cmd: {ep.cmd_raw or ep.cmd_key}\n{fail_head}",
            ep.cwd,
            max_chars=1200,
        )
        diagnosis = json.dumps(ep.steps[-12:], ensure_ascii=False)
        final_fix = scrub_trace_text("\n".join(ep.fix_steps[-8:]), ep.cwd, max_chars=1000)
        summary_fail = scrub_trace_text(ep.fail_output, ep.cwd, max_chars=600)
        summary_pass = scrub_trace_text(pass_output or "(exit 0)", ep.cwd, max_chars=400)
        tool_summary = f"[FAIL exit {ep.fail_code}]\n{summary_fail}\n\n[PASS exit 0]\n{summary_pass}"
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        repo_ctx = json.dumps(
            collect_repo_context(ep.cwd, touched_paths=ep.touched_paths),
            ensure_ascii=False,
        )
        digest_src = f"{ep.cmd_key}|{problem}|{final_fix}".encode("utf-8", errors="replace")
        trace_hash = hashlib.sha256(digest_src).hexdigest()

        conn: sqlite3.Connection | None = None
        try:
            conn = open_traces_db(self.db_path)
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO verified_trajectories (
                    schema_version, trace_hash, session_id, problem, diagnosis,
                    final_fix, tool_outputs_summary, verified, timestamp, repo_context, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, 'prometheus')
                """,
                (
                    TRACE_SCHEMA_VERSION,
                    trace_hash,
                    ep.session_id,
                    problem,
                    diagnosis,
                    final_fix,
                    tool_summary,
                    ts,
                    repo_ctx,
                ),
            )
            conn.commit()
            return int(cur.lastrowid) if cur.rowcount > 0 else None
        finally:
            if conn is not None:
                conn.close()


_TRAJ_STOP_WORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "what", "when",
        "where", "which", "have", "has", "had", "are", "was", "were", "can", "could",
        "should", "would", "step", "file", "files", "code", "fix", "run", "test",
        "tests", "python", "python3", "unittest", "pytest", "none", "true", "false",
    }
)


def _collapse_trace_ws(text: str) -> str:
    return " ".join((text or "").split())


def _tokenize_trace_query(text: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for tok in re.findall(r"[A-Za-z0-9_.-]{3,}", (text or "").lower()):
        if tok in _TRAJ_STOP_WORDS or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out


def _extract_repo_cues(repo_context: str) -> list[str]:
    cues: list[str] = []
    seen: set[str] = set()
    raw = (repo_context or "").strip()
    if not raw:
        return cues
    p = Path(os.path.expanduser(raw))
    for cand in (p.name, *p.parts[-2:]):
        cl = cand.strip().lower()
        if len(cl) >= 3 and cl not in ("/", ".", "tmp", "home", "ginarks") and cl not in seen:
            seen.add(cl)
            cues.append(cl)
    for tok in _tokenize_trace_query(raw):
        if tok not in ("home", "ginarks") and tok not in seen:
            seen.add(tok)
            cues.append(tok)
    return cues


def _summarize_diagnosis(raw_diag: str, max_chars: int = 90) -> str:
    clean = (raw_diag or "").strip()
    if not clean:
        return ""
    if clean.startswith("["):
        try:
            loaded = json.loads(clean)
            if isinstance(loaded, list):
                parts: list[str] = []
                for entry in loaded[-4:]:
                    if not isinstance(entry, dict):
                        continue
                    verb = str(entry.get("verb") or "").strip()
                    act = _collapse_trace_ws(str(entry.get("action") or ""))
                    if act:
                        parts.append(f"{verb}({act[:36]})" if verb and not act.startswith(f"{verb}:") else act[:44])
                if parts:
                    joined = " -> ".join(parts)
                    return joined[:max_chars].rstrip() + ("..." if len(joined) > max_chars else "")
        except ValueError:
            pass
    collapsed = _collapse_trace_ws(clean)
    return collapsed[:max_chars].rstrip() + ("..." if len(collapsed) > max_chars else "")


def recall_verified_trajectories(
    db_path: str | os.PathLike[str] | None = None,
    query: str = "",
    repo_context: str = "",
    *,
    limit: int = 3,
    max_chars: int = 700,
    max_item_chars: int = 240,
) -> str:
    """Safely retrieve top-k compact (problem, diagnosis, final_fix) hints from verified_trajectories."""
    if int(limit) <= 0 or int(max_chars) <= 0:
        return ""
    target = resolve_traces_path(db_path)
    if not target.is_file():
        return ""

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 1500;")
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='verified_trajectories'"
        ).fetchone()
        if not has_tbl:
            return ""
        cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(verified_trajectories)").fetchall()}
        if not {"problem", "final_fix"}.issubset(cols):
            return ""
        sel_cols = ["id", "problem", "final_fix"]
        for opt in ("diagnosis", "repo_context", "timestamp"):
            if opt in cols:
                sel_cols.append(opt)
        where_sql = "WHERE verified = 1 " if "verified" in cols else ""
        rows = conn.execute(
            f"SELECT {', '.join(sel_cols)} FROM verified_trajectories {where_sql}ORDER BY id DESC LIMIT 60"
        ).fetchall()
    except (sqlite3.Error, OSError):
        return ""
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    if not rows:
        return ""

    q_tokens = _tokenize_trace_query(query)
    r_cues = _extract_repo_cues(repo_context)
    require_overlap = bool(q_tokens or r_cues)
    total_rows = len(rows)

    scored: list[tuple[float, int, sqlite3.Row]] = []
    for idx, row in enumerate(rows):
        prob = str(row["problem"] or "")
        fix = str(row["final_fix"] or "")
        diag = str(row["diagnosis"] or "") if "diagnosis" in row.keys() else ""
        rctx = str(row["repo_context"] or "") if "repo_context" in row.keys() else ""
        haystack = f"{prob}\n{diag}\n{fix}\n{rctx}".lower()

        overlap_score = 0.0
        for cue in r_cues:
            if cue in haystack:
                overlap_score += 3.0 if cue in rctx.lower() or cue in fix.lower() else 2.0
        for tok in q_tokens:
            if tok in haystack:
                overlap_score += 1.0

        if require_overlap and overlap_score <= 0.0:
            continue
        recency_tie = 0.01 * (total_rows - idx)
        scored.append((overlap_score + recency_tie, int(row["id"] or 0), row))

    if not scored:
        return ""
    scored.sort(key=lambda item: (-item[0], -item[1]))

    lines: list[str] = []
    used = 0
    for _score, _rid, row in scored[: max(1, int(limit))]:
        prob_c = _collapse_trace_ws(str(row["problem"] or ""))[:90]
        diag_raw = str(row["diagnosis"] or "") if "diagnosis" in row.keys() else ""
        diag_c = _summarize_diagnosis(diag_raw, max_chars=70)
        fix_c = _collapse_trace_ws(str(row["final_fix"] or ""))[:90]
        parts = [f"prob: {prob_c}"]
        if diag_c:
            parts.append(f"diag: {diag_c}")
        if fix_c:
            parts.append(f"fix: {fix_c}")
        line = "- [fix] " + " | ".join(parts)
        if len(line) > max_item_chars:
            line = line[: max(40, int(max_item_chars) - 3)].rstrip() + "..."
        sep = 1 if lines else 0
        if used + sep + len(line) > max_chars:
            if not lines:
                lines.append(line[: max(40, int(max_chars) - 3)].rstrip() + "...")
            break
        lines.append(line)
        used += sep + len(line)

    return "\n".join(lines)
