"""Offline symbolic consolidation: distill verified_trajectories into lessons.md and merge duplicate memories."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import zlib

from core.config import get_env_first
from core.state import BASE_DIR
from engine.hooks import record_project_lesson
from engine import memory_ops as _memory_ops
from engine.memory_ops import _open_memory_db
from engine.remote import _scrub_remote_text
from engine.server import fetch_server_model_info, get_health_status
from engine.trace_log import resolve_traces_path

MAX_LESSONS_ENTRIES = 12
MAX_LESSON_CHARS = 220
DEFAULT_CONSOLIDATION_LIMIT = 15
MAX_CONSOLIDATE_MEMORIES = 24
MAX_CONSOLIDATE_PROMPT_CHARS = 12000
DEFAULT_CONSOLIDATE_MAX_TOKENS = 1536
DEFAULT_CONSOLIDATE_TIMEOUT_S = 180.0
COVERAGE_LEDGER_FILENAME = "consolidation_coverage.jsonl"

CONSOLIDATION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["lesson_candidates", "memory_merges"],
    "properties": {
        "lesson_candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["lesson", "source_ids"],
                "properties": {
                    "repo": {"type": "string"},
                    "lesson": {"type": "string"},
                    "source_ids": {"type": "array", "items": {"type": "integer"}},
                },
            },
        },
        "memory_merges": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["keep_id", "drop_ids", "merged_content"],
                "properties": {
                    "keep_id": {"type": "integer"},
                    "drop_ids": {"type": "array", "items": {"type": "integer"}},
                    "merged_kind": {"type": "string"},
                    "merged_key": {"type": "string"},
                    "merged_content": {"type": "string"},
                },
            },
        },
    },
}


class ConsolidationError(RuntimeError):
    """Raised when offline consolidation cannot run safely (e.g. local LLM offline)."""


@dataclass(frozen=True)
class ConsolidationReport:
    """Structured outcome from one offline consolidation pass."""

    new_trajectories: int = 0
    lessons_added: int = 0
    lessons_skipped_cap: int = 0
    memories_merged: int = 0
    dry_run: bool = False
    llm_called: bool = False
    model: str = ""
    repo_path: str = ""
    backup_path: str = ""
    proposed_lessons: tuple[str, ...] = ()
    proposed_merges: tuple[dict[str, Any], ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)

    def format_summary(self) -> str:
        tag = "[consolidate dry-run]" if self.dry_run else "[consolidate]"
        head = (
            f"{tag} new_trajectories={self.new_trajectories} | "
            f"lessons_added={self.lessons_added} | "
            f"lessons_skipped_cap={self.lessons_skipped_cap} | "
            f"memories_merged={self.memories_merged} | "
            f"dry_run={str(self.dry_run).lower()}"
        )
        lines = [head]
        if self.backup_path:
            lines.append(f"  backup: {self.backup_path}")
        for note in self.notes:
            lines.append(f"  note: {note}")
        if self.proposed_lessons:
            lines.append("  lessons:")
            for ls in self.proposed_lessons:
                lines.append(f"    + - {ls}")
        if self.proposed_merges:
            lines.append("  memory merges:")
            for mg in self.proposed_merges:
                lines.append(
                    f"    * keep #{mg['keep_id']} drop {mg['drop_ids']} -> {mg['merged_content'][:110]}"
                )
        return "\n".join(lines)


def ensure_consolidation_schema(conn: sqlite3.Connection) -> None:
    """Create `consolidation_state` inside `memory.db` (never touching `traces.db`)."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS consolidation_state (
            source_table    TEXT NOT NULL,
            source_id       INTEGER NOT NULL,
            source_hash     TEXT NOT NULL DEFAULT '',
            consolidated_at TEXT NOT NULL DEFAULT (datetime('now')),
            PRIMARY KEY (source_table, source_id)
        );
        """
    )


def _watermark_id(scope_key: str) -> int:
    return int(zlib.crc32((scope_key or "global").encode("utf-8")) & 0x7FFFFFFF)


def _compute_memories_hash(rows: list[dict[str, Any]]) -> str:
    payload = "|".join(f"{r['id']}:{r['kind']}:{r['scope']}:{r['content_hash']}" for r in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_existing_lessons(repo_path: Path) -> list[str]:
    target = repo_path / ".prometheus" / "lessons.md"
    if not target.is_file():
        return []
    out: list[str] = []
    try:
        for ln in target.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if s.startswith("- "):
                out.append(s)
    except OSError:
        return []
    return out


def _repo_matches(raw_rctx: str, repo_filter: str) -> bool:
    if not repo_filter:
        return True
    name_low = Path(os.path.expanduser(repo_filter)).resolve().name.lower()
    if not name_low:
        return True
    try:
        parsed = json.loads(raw_rctx or "{}")
    except ValueError:
        parsed = {}
    repo_val = str(parsed.get("repo") or "").strip().lower() if isinstance(parsed, dict) else ""
    return not repo_val or repo_val == name_low or name_low in raw_rctx.lower()


def load_unconsolidated_trajectories(
    mem_conn: sqlite3.Connection | None,
    *,
    traces_db: str | os.PathLike[str] | None = None,
    repo_filter: str = "",
    limit: int = DEFAULT_CONSOLIDATION_LIMIT,
) -> list[dict[str, Any]]:
    """Read unconsolidated `verified = 1` trajectories strictly read-only from `traces.db`."""
    if int(limit) <= 0:
        return []
    target = resolve_traces_path(traces_db)
    if not target.is_file():
        return []

    done_ids: set[int] = set()
    if mem_conn is not None:
        has_state = mem_conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='consolidation_state'"
        ).fetchone()
        if has_state is not None:
            seen_rows = mem_conn.execute(
                "SELECT source_id FROM consolidation_state WHERE source_table = 'verified_trajectories'"
            ).fetchall()
            done_ids = {int(r[0]) for r in seen_rows}

    tr_conn: sqlite3.Connection | None = None
    try:
        tr_conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True, timeout=3.0)
        tr_conn.row_factory = sqlite3.Row
        tr_conn.execute("PRAGMA busy_timeout = 1500;")
        has_tbl = tr_conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='verified_trajectories'"
        ).fetchone()
        if not has_tbl:
            return []
        cols = {str(r["name"]) for r in tr_conn.execute("PRAGMA table_info(verified_trajectories)").fetchall()}
        if not {"id", "problem", "final_fix"}.issubset(cols):
            return []
        sel = ["id", "problem", "final_fix"]
        for opt in ("trace_hash", "diagnosis", "repo_context", "timestamp"):
            if opt in cols:
                sel.append(opt)
        where_sql = "WHERE verified = 1 " if "verified" in cols else ""
        rows = tr_conn.execute(
            f"SELECT {', '.join(sel)} FROM verified_trajectories {where_sql}ORDER BY id DESC LIMIT ?",
            (max(int(limit) * 4, 60),),
        ).fetchall()
    except (sqlite3.Error, OSError):
        return []
    finally:
        if tr_conn is not None:
            try:
                tr_conn.close()
            except sqlite3.Error:
                pass

    out: list[dict[str, Any]] = []
    for row in rows:
        rid = int(row["id"])
        if rid in done_ids:
            continue
        rctx = str(row["repo_context"] or "") if "repo_context" in cols else ""
        if repo_filter and not _repo_matches(rctx, repo_filter):
            continue
        out.append(
            {
                "id": rid,
                "trace_hash": str(row["trace_hash"] or "") if "trace_hash" in cols else "",
                "problem": str(row["problem"] or "")[:500],
                "diagnosis": str(row["diagnosis"] or "")[:350] if "diagnosis" in cols else "",
                "final_fix": str(row["final_fix"] or "")[:450],
                "repo_context": rctx[:160],
                "timestamp": str(row["timestamp"] or "") if "timestamp" in cols else "",
            }
        )
        if len(out) >= limit:
            break
    return out


def _load_candidate_memories(mem_conn: sqlite3.Connection, *, limit: int = 250) -> list[dict[str, Any]]:
    rows = mem_conn.execute(
        """
        SELECT id, kind, scope, key_text, content, content_hash
        FROM memories
        ORDER BY id DESC
        LIMIT ?
        """,
        (max(1, int(limit)),),
    ).fetchall()
    return [
        {
            "id": int(r[0]),
            "kind": str(r[1] or "fact"),
            "scope": str(r[2] or "global"),
            "key_text": str(r[3] or ""),
            "content": str(r[4] or ""),
            "content_hash": str(r[5] or ""),
        }
        for r in rows
    ]


_MEM_STOP_WORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "use", "using",
        "are", "was", "were", "have", "has", "had", "not", "all", "can", "will",
    }
)


def _norm_mem_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9_.-]{2,}", (text or "").lower())
        if tok not in _MEM_STOP_WORDS
    }


def _select_duplicate_memory_candidates(
    memories: list[dict[str, Any]],
    *,
    max_candidates: int = MAX_CONSOLIDATE_MEMORIES,
) -> list[dict[str, Any]]:
    """Pre-filter memories deterministically in Python to keep only potential duplicate clusters."""
    if len(memories) < 2 or int(max_candidates) <= 0:
        return []

    by_key: dict[str, list[int]] = {}
    tokens_by_idx: list[set[str]] = []
    for idx, mem in enumerate(memories):
        k_norm = " ".join((mem.get("key_text") or "").lower().split())
        if len(k_norm) >= 2:
            by_key.setdefault(k_norm, []).append(idx)
        tokens_by_idx.append(_norm_mem_tokens(f"{mem.get('content', '')} {mem.get('key_text', '')}"))

    flagged: set[int] = set()
    for idxs in by_key.values():
        if len(idxs) >= 2:
            flagged.update(idxs)

    n = len(memories)
    for i in range(n):
        ti = tokens_by_idx[i]
        if len(ti) < 2:
            continue
        for j in range(i + 1, n):
            tj = tokens_by_idx[j]
            if len(tj) < 2:
                continue
            inter = len(ti & tj)
            if inter < 3:
                continue
            union = len(ti | tj)
            if (inter / union) >= 0.50:
                flagged.add(i)
                flagged.add(j)

    if not flagged:
        return []

    selected: list[dict[str, Any]] = []
    for idx in sorted(flagged):
        m = memories[idx]
        selected.append(
            {
                **m,
                "content": " ".join(str(m.get("content") or "").split())[:280],
                "key_text": str(m.get("key_text") or "")[:64],
            }
        )
        if len(selected) >= max_candidates:
            break
    return selected


def _collapse_exact_duplicate_memories(
    memories: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically merge normalized-identical memories without spending an LLM call."""
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for mem in memories:
        norm_c = " ".join(str(mem.get("content") or "").lower().split()).strip(" .;,")
        if not norm_c:
            continue
        key = (
            str(mem.get("kind") or "fact").strip().lower(),
            str(mem.get("scope") or "global").strip().lower(),
            norm_c,
        )
        buckets.setdefault(key, []).append(mem)

    exact_merges: list[dict[str, Any]] = []
    dropped_ids: set[int] = set()
    for group in buckets.values():
        if len(group) < 2:
            continue
        ranked = sorted(
            group,
            key=lambda m: (0 if str(m.get("key_text") or "").strip() else 1, -len(str(m.get("content") or "")), int(m["id"])),
        )
        keeper = ranked[0]
        keep_id = int(keeper["id"])
        drop_ids = [int(m["id"]) for m in ranked[1:] if int(m["id"]) != keep_id]
        if not drop_ids:
            continue
        dropped_ids.update(drop_ids)
        exact_merges.append(
            {
                "keep_id": keep_id,
                "drop_ids": drop_ids,
                "kind": str(keeper.get("kind") or "fact"),
                "key_text": str(keeper.get("key_text") or "").strip(),
                "merged_content": " ".join(str(keeper.get("content") or "").split()).strip(),
            }
        )
    remaining = [m for m in memories if int(m["id"]) not in dropped_ids]
    return exact_merges, remaining


def _simplify_consolidation_merges(
    merges: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Flatten transitive or overlapping merge proposals deterministically (pure code)."""
    if len(merges) <= 1:
        return merges
    by_keep: dict[int, dict[str, Any]] = {}
    redirect: dict[int, int] = {}
    for mg in merges:
        keep_id = int(mg["keep_id"])
        while keep_id in redirect:
            keep_id = redirect[keep_id]
        drops = [int(d) for d in (mg.get("drop_ids") or []) if int(d) != keep_id]
        if not drops:
            continue
        entry = by_keep.get(keep_id)
        if entry is None:
            entry = {
                "keep_id": keep_id,
                "drop_ids": [],
                "kind": str(mg.get("kind") or "fact"),
                "key_text": str(mg.get("key_text") or ""),
                "merged_content": str(mg.get("merged_content") or ""),
            }
            by_keep[keep_id] = entry
        for did in drops:
            if did in by_keep and did != keep_id:
                sub = by_keep.pop(did)
                for sub_d in sub.get("drop_ids") or []:
                    if int(sub_d) not in entry["drop_ids"] and int(sub_d) != keep_id:
                        entry["drop_ids"].append(int(sub_d))
                        redirect[int(sub_d)] = keep_id
            if did not in entry["drop_ids"]:
                entry["drop_ids"].append(did)
            redirect[did] = keep_id
    return [v for v in by_keep.values() if v.get("drop_ids")]


def _append_coverage_ledger(
    ledger_dir: Path,
    *,
    scope_key: str,
    repo_path: str,
    model: str,
    llm_called: bool,
    trajectory_ids: list[int],
    lessons_added: int,
    memories_merged: int,
    mem_hash: str,
) -> None:
    """Append an inspectable JSONL checkpoint line recording consolidated provenance."""
    try:
        ledger_dir.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scope": scope_key,
            "repo": repo_path,
            "model": model,
            "llm_called": bool(llm_called),
            "trajectory_ids": [int(i) for i in trajectory_ids],
            "lessons_added": int(lessons_added),
            "memories_merged": int(memories_merged),
            "mem_hash": str(mem_hash or ""),
        }
        target = ledger_dir / COVERAGE_LEDGER_FILENAME
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _compact_trajectories_for_llm(trajectories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for tr in trajectories:
        out.append(
            {
                "id": int(tr.get("id") or 0),
                "problem": " ".join(str(tr.get("problem") or "").split())[:240],
                "diagnosis": " ".join(str(tr.get("diagnosis") or "").split())[:180],
                "final_fix": " ".join(str(tr.get("final_fix") or "").split())[:220],
                "repo_context": str(tr.get("repo_context") or "")[:100],
            }
        )
    return out


def _build_bounded_prompt_payload(
    *,
    repo_name: str,
    trajectories: list[dict[str, Any]],
    memories: list[dict[str, Any]],
    max_prompt_chars: int = MAX_CONSOLIDATE_PROMPT_CHARS,
) -> dict[str, Any]:
    compact_tr = _compact_trajectories_for_llm(trajectories)
    compact_mem = [
        {
            "id": m["id"],
            "kind": m["kind"],
            "key": str(m.get("key_text") or "")[:64],
            "content": " ".join(str(m.get("content") or "").split())[:280],
        }
        for m in memories
    ]
    payload: dict[str, Any] = {
        "repo": repo_name,
        "instructions": (
            "1) From verified_trajectories, distill concise generalizable lessons "
            "(<= 200 chars each, reusable rules across sessions).\n"
            "2) From memories, list ONLY true exact/near-duplicate merges (keep_id/drop_ids from memories[].id)."
        ),
        "verified_trajectories": compact_tr,
        "memories": compact_mem,
    }
    while len(json.dumps(payload, ensure_ascii=False)) > max_prompt_chars:
        if len(compact_mem) > 2:
            compact_mem.pop()
            continue
        if len(compact_tr) > 1:
            compact_tr.pop()
            continue
        break
    return payload


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise ConsolidationError("Local LLM returned empty consolidation output.")
    fence = re.search(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", cleaned, flags=re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        m = re.search(r"\{[\s\S]*\}", cleaned)
        if not m:
            raise ConsolidationError(f"Invalid consolidation JSON: {cleaned[:180]}")
        try:
            parsed = json.loads(m.group(0))
        except ValueError as exc:
            raise ConsolidationError(f"Invalid consolidation JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ConsolidationError(f"Expected JSON object from consolidation model, got {type(parsed).__name__}")
    return parsed


def _is_local_http_url(url: str) -> bool:
    try:
        host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    except ValueError:
        return False
    return host in ("127.0.0.1", "localhost", "::1")


def request_local_consolidation(
    *,
    trajectories: list[dict[str, Any]],
    memories: list[dict[str, Any]],
    repo_name: str = "",
    base_url: str | None = None,
    model_id: str | None = None,
    max_tokens: int = DEFAULT_CONSOLIDATE_MAX_TOKENS,
    timeout_s: float = DEFAULT_CONSOLIDATE_TIMEOUT_S,
) -> tuple[dict[str, Any], str]:
    """Query strictly the local OpenAI-compatible `:8080` server for structured distillation."""
    eff_base = (
        base_url or get_env_first("GIN_LLM_URL", "GIN_LLAMA_SERVER_URL", default="http://127.0.0.1:8080")
    ).strip().rstrip("/")
    if not _is_local_http_url(eff_base):
        raise ConsolidationError(
            f"Refusing non-local URL '{eff_base}'; offline consolidation runs only on local llama-server."
        )

    eff_model = (model_id or "").strip()
    if not eff_model:
        info = fetch_server_model_info(eff_base, timeout=3.0)
        eff_model = str(info.get("id") or "mistral-5-nano").strip() or "mistral-5-nano"

    url = (eff_base if eff_base.endswith("/v1") else f"{eff_base}/v1") + "/chat/completions"
    prompt_payload = _build_bounded_prompt_payload(
        repo_name=repo_name,
        trajectories=trajectories,
        memories=memories,
    )
    user_json = json.dumps(prompt_payload, ensure_ascii=False)
    eff_max_tokens = max(256, min(2048, int(max_tokens)))

    base_req: dict[str, Any] = {
        "model": eff_model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an offline memory consolidation engine. Return ONLY valid JSON matching the schema."
                ),
            },
            {"role": "user", "content": user_json},
        ],
        "max_tokens": eff_max_tokens,
        "temperature": 0.1,
        "stream": False,
        "reasoning_effort": "low",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "symbolic_consolidation",
                "strict": True,
                "schema": CONSOLIDATION_JSON_SCHEMA,
            },
        },
    }

    payload = dict(base_req)
    headers = {"Content-Type": "application/json", "User-Agent": "gintools-consolidate/1.0"}
    resp_data: dict[str, Any] | None = None
    last_err = ""

    for _attempt in range(4):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                resp_data = json.loads(resp.read().decode("utf-8", errors="replace"))
            break
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            except OSError:
                pass
            low = err_body.lower()
            last_err = f"HTTP {exc.code}: {err_body or exc.reason}"
            if exc.code in (400, 422):
                if "reasoning_effort" in payload and (
                    "reasoning" in low or "unknown" in low or "extra" in low
                ):
                    payload.pop("reasoning_effort", None)
                    continue
                rf = payload.get("response_format")
                if isinstance(rf, dict) and rf.get("type") == "json_schema":
                    payload["response_format"] = {"type": "json_object"}
                    continue
                if "response_format" in payload:
                    payload.pop("response_format", None)
                    continue
            raise ConsolidationError(f"Local consolidation request failed ({last_err})") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", None)
            is_timeout = (
                isinstance(exc, TimeoutError)
                or isinstance(reason, TimeoutError)
                or "timed out" in str(exc).lower()
            )
            if is_timeout:
                health = get_health_status(eff_base, timeout=3.0)
                if health in ("ready", "loading"):
                    raise ConsolidationError(
                        f"Local LLM generation timed out after {int(timeout_s)}s at {eff_base} "
                        f"(health={health}, prompt_chars={len(user_json)}); try a smaller --limit."
                    ) from exc
            raise ConsolidationError(
                f"Local LLM server unreachable at {eff_base} ({exc}); offline consolidation does not use remote/TEE."
            ) from exc

    if resp_data is None:
        raise ConsolidationError(f"Local consolidation failed: {last_err or 'no response'}")

    choices = resp_data.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices and isinstance(choices[0], dict) else {}
    content = str(msg.get("content") or "").strip()
    if not content:
        finish = choices[0].get("finish_reason") if choices else ""
        raise ConsolidationError(f"Empty consolidation content from {eff_model} (finish_reason={finish})")
    return _extract_json_object(content), eff_model


def _validate_consolidation_plan(
    raw_plan: dict[str, Any],
    *,
    memories: list[dict[str, Any]],
    existing_lessons: list[str],
    max_lessons: int = MAX_LESSONS_ENTRIES,
) -> tuple[list[str], int, list[dict[str, Any]]]:
    """Validate LLM-proposed lessons and merges deterministically before preview/apply."""
    seen_bullets = set(existing_lessons)
    avail = max(0, int(max_lessons) - len(existing_lessons))
    accepted_lessons: list[str] = []
    skipped_cap = 0

    for item in raw_plan.get("lesson_candidates") or []:
        if isinstance(item, dict):
            raw_txt = str(item.get("lesson") or "")
        elif isinstance(item, str):
            raw_txt = item
        else:
            continue
        clean = " ".join(raw_txt.split()).strip("- ").strip()
        if not clean:
            continue
        clean_scrubbed, _ = _scrub_remote_text(clean, strip_memories=False)
        clipped = clean_scrubbed[:MAX_LESSON_CHARS].rstrip()
        bullet = f"- {clipped}"
        if bullet in seen_bullets:
            continue
        seen_bullets.add(bullet)
        if len(accepted_lessons) < avail:
            accepted_lessons.append(clipped)
        else:
            skipped_cap += 1

    mem_by_id = {int(m["id"]): m for m in memories}
    used_ids: set[int] = set()
    accepted_merges: list[dict[str, Any]] = []

    for mg in raw_plan.get("memory_merges") or []:
        if not isinstance(mg, dict):
            continue
        try:
            keep_id = int(mg.get("keep_id"))
        except (TypeError, ValueError):
            continue
        if keep_id not in mem_by_id or keep_id in used_ids:
            continue
        raw_drops = mg.get("drop_ids") or []
        if not isinstance(raw_drops, list):
            continue
        drop_ids: list[int] = []
        bad = False
        for d in raw_drops:
            try:
                did = int(d)
            except (TypeError, ValueError):
                bad = True
                break
            if did == keep_id or did not in mem_by_id or did in used_ids:
                bad = True
                break
            if did not in drop_ids:
                drop_ids.append(did)
        if bad or not drop_ids:
            continue
        merged_txt = " ".join(str(mg.get("merged_content") or "").split()).strip()
        if not merged_txt:
            continue
        merged_txt, _ = _scrub_remote_text(merged_txt, strip_memories=False)
        orig = mem_by_id[keep_id]
        kind = str(mg.get("merged_kind") or orig["kind"] or "fact").strip() or "fact"
        key_text = str(mg.get("merged_key") if mg.get("merged_key") is not None else orig["key_text"]).strip()
        used_ids.add(keep_id)
        used_ids.update(drop_ids)
        accepted_merges.append(
            {
                "keep_id": keep_id,
                "drop_ids": drop_ids,
                "kind": kind,
                "key_text": key_text,
                "merged_content": merged_txt,
            }
        )

    return accepted_lessons, skipped_cap, accepted_merges


def _create_sqlite_backup(conn: sqlite3.Connection, db_file: Path) -> Path:
    backup_dir = db_file.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bak_path = backup_dir / f"{db_file.name}.bak.{stamp}"
    dst = sqlite3.connect(str(bak_path))
    try:
        conn.backup(dst)
    finally:
        dst.close()
    old_baks = sorted(backup_dir.glob(f"{db_file.name}.bak.*"))
    for stale in old_baks[:-5]:
        try:
            stale.unlink(missing_ok=True)
        except OSError:
            pass
    return bak_path


def _collect_pending_inputs(
    mem_conn: sqlite3.Connection | None,
    *,
    scope_key: str,
    traces_db: str | os.PathLike[str] | None = None,
    repo_filter: str = "",
    limit: int = DEFAULT_CONSOLIDATION_LIMIT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], str, bool]:
    trajectories = load_unconsolidated_trajectories(
        mem_conn,
        traces_db=traces_db,
        repo_filter=repo_filter,
        limit=limit,
    )
    memories: list[dict[str, Any]] = []
    mem_hash = ""
    mem_unchanged = False
    if mem_conn is not None:
        tbls = {
            str(r[0])
            for r in mem_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "memories" in tbls:
            memories = _load_candidate_memories(mem_conn, limit=250)
        mem_hash = _compute_memories_hash(memories)
        if "consolidation_state" in tbls:
            wm_id = _watermark_id(scope_key)
            wm_row = mem_conn.execute(
                "SELECT source_hash FROM consolidation_state WHERE source_table = 'memories_watermark' AND source_id = ?",
                (wm_id,),
            ).fetchone()
            mem_unchanged = wm_row is not None and str(wm_row[0] or "") == mem_hash
    dup_candidates = [] if mem_unchanged else _select_duplicate_memory_candidates(memories)
    return trajectories, dup_candidates, memories, mem_hash, mem_unchanged


def count_pending_consolidation(
    *,
    repo_path: str | os.PathLike[str] | None = None,
    memory_db_path: str | os.PathLike[str] | None = None,
    traces_db_path: str | os.PathLike[str] | None = None,
    limit: int = DEFAULT_CONSOLIDATION_LIMIT,
    repo_filter: str = "",
) -> tuple[int, int]:
    """Return `(pending_trajectories, pending_memories)` strictly read-only (0 writes, 0 LLM calls)."""
    eff_repo = Path(os.path.expanduser(str(repo_path or BASE_DIR))).resolve()
    mem_db = Path(memory_db_path).expanduser() if memory_db_path else _memory_ops.MEMORY_DB_PATH
    scope_key = str(eff_repo) if repo_filter else "global"
    mem_conn: sqlite3.Connection | None = None
    try:
        if mem_db.is_file():
            try:
                mem_conn = sqlite3.connect(f"file:{mem_db}?mode=ro", uri=True, timeout=1.5)
                mem_conn.execute("PRAGMA busy_timeout = 1000;")
            except (sqlite3.Error, OSError):
                mem_conn = None
        trajectories, dup_candidates, _mems, _mhash, _unchanged = _collect_pending_inputs(
            mem_conn,
            scope_key=scope_key,
            traces_db=traces_db_path,
            repo_filter=repo_filter,
            limit=limit,
        )
        return len(trajectories), len(dup_candidates)
    finally:
        if mem_conn is not None:
            try:
                mem_conn.close()
            except sqlite3.Error:
                pass


def run_consolidation(
    *,
    repo_path: str | os.PathLike[str] | None = None,
    memory_db_path: str | os.PathLike[str] | None = None,
    traces_db_path: str | os.PathLike[str] | None = None,
    base_url: str | None = None,
    model_id: str | None = None,
    limit: int = DEFAULT_CONSOLIDATION_LIMIT,
    dry_run: bool = False,
    repo_filter: str = "",
) -> ConsolidationReport:
    """Distill verified_trajectories -> .prometheus/lessons.md and merge duplicate memories locally."""
    eff_repo = Path(os.path.expanduser(str(repo_path or BASE_DIR))).resolve()
    mem_db = Path(memory_db_path).expanduser() if memory_db_path else _memory_ops.MEMORY_DB_PATH
    scope_key = str(eff_repo) if repo_filter else "global"
    wm_id = _watermark_id(scope_key)

    conn = _open_memory_db(mem_db)
    try:
        ensure_consolidation_schema(conn)
        trajectories, dup_candidates, memories, mem_hash, mem_unchanged = _collect_pending_inputs(
            conn,
            scope_key=scope_key,
            traces_db=traces_db_path,
            repo_filter=repo_filter,
            limit=limit,
        )
        exact_merges, residual_memories = _collapse_exact_duplicate_memories(memories)
        dup_candidates = [] if mem_unchanged else _select_duplicate_memory_candidates(residual_memories)
        can_skip_llm = (not trajectories) and (mem_unchanged or not dup_candidates)

        if can_skip_llm and not exact_merges:
            if not dry_run and not mem_unchanged and memories:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO consolidation_state (source_table, source_id, source_hash, consolidated_at)
                        VALUES ('memories_watermark', ?, ?, datetime('now'))
                        ON CONFLICT(source_table, source_id) DO UPDATE SET
                            source_hash = excluded.source_hash,
                            consolidated_at = datetime('now')
                        """,
                        (wm_id, mem_hash),
                    )
            return ConsolidationReport(
                new_trajectories=0,
                dry_run=dry_run,
                llm_called=False,
                repo_path=str(eff_repo),
                notes=("up to date (0 new trajectories, no duplicate memory clusters)",),
            )

        if can_skip_llm and exact_merges:
            accepted_lessons = []
            skipped_cap = 0
            accepted_merges = _simplify_consolidation_merges(exact_merges)
            used_model = "deterministic"
            llm_was_called = False
        else:
            raw_plan, used_model = request_local_consolidation(
                trajectories=trajectories,
                memories=dup_candidates,
                repo_name=eff_repo.name,
                base_url=base_url,
                model_id=model_id,
            )
            existing_lessons = _read_existing_lessons(eff_repo)
            accepted_lessons, skipped_cap, llm_merges = _validate_consolidation_plan(
                raw_plan,
                memories=dup_candidates,
                existing_lessons=existing_lessons,
                max_lessons=MAX_LESSONS_ENTRIES,
            )
            accepted_merges = _simplify_consolidation_merges([*exact_merges, *llm_merges])
            llm_was_called = True

        if dry_run:
            return ConsolidationReport(
                new_trajectories=len(trajectories),
                lessons_added=len(accepted_lessons),
                lessons_skipped_cap=skipped_cap,
                memories_merged=sum(len(m["drop_ids"]) for m in accepted_merges),
                dry_run=True,
                llm_called=llm_was_called,
                model=used_model,
                repo_path=str(eff_repo),
                proposed_lessons=tuple(accepted_lessons),
                proposed_merges=tuple(accepted_merges),
            )

        bak_str = ""
        if accepted_merges:
            bak_str = str(_create_sqlite_backup(conn, mem_db))

        lessons_written = 0
        for lesson_txt in accepted_lessons:
            if record_project_lesson(eff_repo, lesson_txt, max_entries=MAX_LESSONS_ENTRIES, skip_if_full=True):
                lessons_written += 1

        merged_drops = 0
        with conn:
            for mg in accepted_merges:
                keep_id = int(mg["keep_id"])
                drop_ids = list(mg["drop_ids"])
                kind = str(mg["kind"])
                key_text = str(mg["key_text"])
                content = str(mg["merged_content"])
                scope = "project" if kind in ("plan", "file_map", "decision") else "global"
                chash = hashlib.sha256(f"{kind}|{scope}|{content}".encode("utf-8")).hexdigest()

                placeholders = ",".join("?" for _ in drop_ids)
                conn.execute(f"DELETE FROM memories WHERE id IN ({placeholders})", tuple(drop_ids))
                merged_drops += len(drop_ids)

                conflict = conn.execute(
                    "SELECT id FROM memories WHERE content_hash = ? AND id != ?",
                    (chash, keep_id),
                ).fetchone()
                if conflict is not None:
                    conn.execute("DELETE FROM memories WHERE id = ?", (keep_id,))
                    merged_drops += 1
                else:
                    conn.execute(
                        """
                        UPDATE memories
                        SET kind = ?, scope = ?, key_text = ?, content = ?, content_hash = ?, updated_at = datetime('now')
                        WHERE id = ?
                        """,
                        (kind, scope, key_text, content, chash, keep_id),
                    )

            if merged_drops > 0:
                conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")

            for tr in trajectories:
                conn.execute(
                    """
                    INSERT INTO consolidation_state (source_table, source_id, source_hash, consolidated_at)
                    VALUES ('verified_trajectories', ?, ?, datetime('now'))
                    ON CONFLICT(source_table, source_id) DO UPDATE SET
                        source_hash = excluded.source_hash,
                        consolidated_at = datetime('now')
                    """,
                    (int(tr["id"]), str(tr["trace_hash"] or "")),
                )

            updated_memories = _load_candidate_memories(conn, limit=250)
            new_mem_hash = _compute_memories_hash(updated_memories)
            conn.execute(
                """
                INSERT INTO consolidation_state (source_table, source_id, source_hash, consolidated_at)
                VALUES ('memories_watermark', ?, ?, datetime('now'))
                ON CONFLICT(source_table, source_id) DO UPDATE SET
                    source_hash = excluded.source_hash,
                    consolidated_at = datetime('now')
                """,
                (wm_id, new_mem_hash),
            )

        _append_coverage_ledger(
            mem_db.parent,
            scope_key=scope_key,
            repo_path=str(eff_repo),
            model=used_model,
            llm_called=llm_was_called,
            trajectory_ids=[int(t["id"]) for t in trajectories],
            lessons_added=lessons_written,
            memories_merged=merged_drops,
            mem_hash=new_mem_hash,
        )

        return ConsolidationReport(
            new_trajectories=len(trajectories),
            lessons_added=lessons_written,
            lessons_skipped_cap=skipped_cap,
            memories_merged=merged_drops,
            dry_run=False,
            llm_called=llm_was_called,
            model=used_model,
            repo_path=str(eff_repo),
            backup_path=bak_str,
            proposed_lessons=tuple(accepted_lessons),
            proposed_merges=tuple(accepted_merges),
        )
    finally:
        conn.close()
