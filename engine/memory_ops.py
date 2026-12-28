"""Thread-safe native v2 long-term memory (FTS5), tool pattern tracking, and prompt builder."""

from __future__ import annotations

from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import sqlite3
import threading

from core.state import BASE_DIR, DATA_DIR

MEM_PATH = DATA_DIR / "memory.md"
STATE_PATH = DATA_DIR / "state.md"
MEMORY_DB_PATH = DATA_DIR / "memory.db"

MAX_STATE_CHARS = 4500
MAX_MEM_EXCERPT_CHARS = 4500
MAX_RECALL_ITEMS = 5
MAX_TURN_STATE_SLICE_CHARS = 550
TOOL_PATTERN_RETENTION_DAYS = 30
TOOL_PATTERN_MAX_ROWS = 3000
TOOL_PATTERN_PRUNE_EVERY = 50

_CACHE_LOCK = threading.Lock()
_FILE_CACHE: dict[str, tuple[tuple[str, int, int, int | None], str]] = {}
_PRUNE_LOCK = threading.Lock()
_PATTERN_WRITES_SINCE_PRUNE = 0
_PRUNED_DB_PATHS: set[str] = set()


def _open_memory_db(db_path: str | os.PathLike[str] | None = None) -> sqlite3.Connection:
    target = Path(db_path).expanduser() if db_path else MEMORY_DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=10.0)
    already_init = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories_fts'"
    ).fetchone()
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    if already_init:
        return conn
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT NOT NULL DEFAULT 'fact',
            scope TEXT NOT NULL DEFAULT 'global',
            key_text TEXT NOT NULL DEFAULT '',
            content TEXT NOT NULL,
            content_hash TEXT NOT NULL UNIQUE,
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            kind,
            scope,
            key_text,
            content,
            content='memories',
            content_rowid='id'
        );

        CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, kind, scope, key_text, content)
            VALUES (new.id, new.kind, new.scope, new.key_text, new.content);
        END;

        CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, kind, scope, key_text, content)
            VALUES ('delete', old.id, old.kind, old.scope, old.key_text, old.content);
        END;

        CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, kind, scope, key_text, content)
            VALUES ('delete', old.id, old.kind, old.scope, old.key_text, old.content);
            INSERT INTO memories_fts(rowid, kind, scope, key_text, content)
            VALUES (new.id, new.kind, new.scope, new.key_text, new.content);
        END;

        CREATE TABLE IF NOT EXISTS tool_patterns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tool TEXT NOT NULL,
            outcome TEXT NOT NULL DEFAULT 'ok',
            signature TEXT NOT NULL DEFAULT '',
            count INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_tool_patterns_lookup
            ON tool_patterns(tool, signature);

        CREATE INDEX IF NOT EXISTS idx_tool_patterns_created
            ON tool_patterns(created_at);
        """
    )
    return conn


def _build_fts_query(terms: list[str]) -> tuple[str | None, list[str]]:
    cleaned: list[str] = []
    for t in terms:
        tok = re.sub(r"[^A-Za-z0-9_]+", " ", t).strip()
        for piece in tok.split():
            if len(piece) >= 2 and piece not in cleaned:
                cleaned.append(piece)
    if not cleaned:
        return None, []
    limited = cleaned[:8]
    return " OR ".join(f'"{p}"' for p in limited), limited


def native_remember(arg: str, *, db_path: str | os.PathLike[str] | None = None) -> str:
    """Persist a durable fact/decision/note into SQLite FTS5 memory."""
    parts = [p.strip() for p in (arg or "").split("|")]
    if len(parts) >= 3:
        kind = parts[0] or "fact"
        key_text = parts[1]
        content = " ".join(" | ".join(parts[2:]).split())
    elif len(parts) == 2:
        kind = "fact"
        key_text = parts[0]
        content = " ".join(parts[1].split())
    else:
        kind = "fact"
        key_text = ""
        content = " ".join((arg or "").strip().split())

    if not content:
        return "error: missing memory content"

    from engine.remote import _scrub_remote_text

    content, _ = _scrub_remote_text(content, strip_memories=False)
    key_text, _ = _scrub_remote_text(key_text, strip_memories=False)

    scope = "project" if kind in ("plan", "file_map", "decision") else "global"
    h = hashlib.sha256(f"{kind}|{scope}|{content}".encode("utf-8")).hexdigest()

    conn: sqlite3.Connection | None = None
    try:
        conn = _open_memory_db(db_path)
        cur = conn.execute(
            """
            INSERT INTO memories (kind, scope, key_text, content, content_hash, updated_at)
            VALUES (?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(content_hash) DO UPDATE SET
                key_text = COALESCE(NULLIF(excluded.key_text, ''), memories.key_text),
                updated_at = datetime('now')
            """,
            (kind, scope, key_text, content, h),
        )
        conn.commit()
        status = "stored" if cur.rowcount > 0 else "updated"
        return f"remembered [{kind}/{scope}] {content} ({status})"
    except Exception as exc:
        return f"error: {exc}"
    finally:
        if conn is not None:
            conn.close()


def native_forget(arg: str, *, db_path: str | os.PathLike[str] | None = None) -> str:
    """Delete matching memories by key or content substring."""
    terms = (arg or "").strip()
    if not terms:
        return "error: missing search terms"
    like = f"%{terms}%"
    conn: sqlite3.Connection | None = None
    try:
        conn = _open_memory_db(db_path)
        rows = conn.execute(
            "SELECT id, key_text, content FROM memories WHERE key_text LIKE ? OR content LIKE ?",
            (like, like),
        ).fetchall()
        if not rows:
            return f"(no memory matches for: {terms})"
        for r in rows:
            conn.execute("DELETE FROM memories WHERE id = ?", (r[0],))
        conn.commit()
        return f"forgotten {len(rows)} memories:\n" + "\n".join(
            f"- [{r[1] or '(no key)'}]: {r[2][:120]}" for r in rows
        )
    except Exception as exc:
        return f"error: {exc}"
    finally:
        if conn is not None:
            conn.close()


def _normalize_signature(text: str) -> str:
    if not text:
        return ""
    sig = re.sub(r"0x[0-9a-fA-F]+", "0xX", text)
    sig = re.sub(r"/home/\S+", "/home/X", sig)
    sig = re.sub(r"\b\d{2,}\b", "N", sig)
    sig = re.sub(r"\s+", " ", sig).strip()
    return sig[:120]


def _should_prune_patterns(target: Path) -> bool:
    global _PATTERN_WRITES_SINCE_PRUNE
    try:
        key = str(target.resolve())
    except OSError:
        key = str(target)
    with _PRUNE_LOCK:
        _PATTERN_WRITES_SINCE_PRUNE += 1
        if key not in _PRUNED_DB_PATHS:
            _PRUNED_DB_PATHS.add(key)
            _PATTERN_WRITES_SINCE_PRUNE = 0
            return True
        if _PATTERN_WRITES_SINCE_PRUNE >= TOOL_PATTERN_PRUNE_EVERY:
            _PATTERN_WRITES_SINCE_PRUNE = 0
            return True
    return False


def prune_tool_patterns(
    *,
    max_age_days: int | None = None,
    max_rows: int | None = None,
    db_path: str | os.PathLike[str] | None = None,
    conn: sqlite3.Connection | None = None,
    vacuum: bool = False,
) -> dict[str, int]:
    """Prune stale/excess `tool_patterns` rows deterministically while preserving recent signal."""
    target = Path(db_path).expanduser() if db_path else MEMORY_DB_PATH
    eff_days = TOOL_PATTERN_RETENTION_DAYS if max_age_days is None else max_age_days
    eff_cap = TOOL_PATTERN_MAX_ROWS if max_rows is None else max_rows
    own_conn = conn is None
    if own_conn:
        if not target.is_file():
            return {"deleted_stale": 0, "deleted_excess": 0, "remaining": 0}
        conn = _open_memory_db(target)
    assert conn is not None
    deleted_stale = 0
    deleted_excess = 0
    remaining = 0
    try:
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tool_patterns'"
        ).fetchone()
        if not has_tbl:
            return {"deleted_stale": 0, "deleted_excess": 0, "remaining": 0}
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tool_patterns_created ON tool_patterns(created_at)")
        days = max(0, int(eff_days))
        if days > 0:
            cur_stale = conn.execute(
                "DELETE FROM tool_patterns "
                "WHERE created_at IS NOT NULL AND TRIM(created_at) != '' "
                "AND datetime(created_at) < datetime('now', ?)",
                (f"-{days} days",),
            )
            deleted_stale = max(0, int(cur_stale.rowcount or 0))
        cap = max(0, int(eff_cap))
        total_now = int(conn.execute("SELECT COUNT(*) FROM tool_patterns").fetchone()[0])
        if total_now > cap:
            if cap == 0:
                cur_ex = conn.execute("DELETE FROM tool_patterns")
            else:
                cur_ex = conn.execute(
                    """
                    DELETE FROM tool_patterns
                    WHERE id NOT IN (
                        SELECT id FROM tool_patterns
                        ORDER BY datetime(created_at) DESC, count DESC, id DESC
                        LIMIT ?
                    )
                    """,
                    (cap,),
                )
            deleted_excess = max(0, int(cur_ex.rowcount or 0))
        remaining = int(conn.execute("SELECT COUNT(*) FROM tool_patterns").fetchone()[0])
        if deleted_stale or deleted_excess:
            conn.commit()
            conn.execute("PRAGMA optimize;")
            if vacuum and own_conn:
                conn.execute("VACUUM;")
    except Exception:
        pass
    finally:
        if own_conn and conn is not None:
            conn.close()
    return {
        "deleted_stale": deleted_stale,
        "deleted_excess": deleted_excess,
        "remaining": remaining,
    }


def track_tool_outcome(
    tool: str,
    outcome: str,
    signature: str = "",
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> None:
    """Record a tool execution outcome and periodically prune stale/excess pattern rows."""
    target = Path(db_path).expanduser() if db_path else MEMORY_DB_PATH
    conn: sqlite3.Connection | None = None
    try:
        conn = _open_memory_db(target)
        sig = _normalize_signature(signature)
        now = datetime.now().isoformat(timespec="seconds")
        row = conn.execute(
            "SELECT id FROM tool_patterns WHERE tool=? AND signature=? ORDER BY count DESC, id DESC LIMIT 1",
            (tool, sig),
        ).fetchone()
        if row:
            conn.execute(
                "UPDATE tool_patterns SET outcome=?, count=count+1, created_at=? WHERE id=?",
                (outcome, now, row[0]),
            )
        else:
            conn.execute(
                "INSERT INTO tool_patterns (tool, outcome, signature, created_at) VALUES (?, ?, ?, ?)",
                (tool, outcome, sig, now),
            )
        conn.commit()
        if _should_prune_patterns(target):
            prune_tool_patterns(db_path=target, conn=conn)
    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()


def record_silent_turn(
    detail: str = "",
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> None:
    """Record a silent/empty model turn as an error pattern (deferred item, session-end 12-13).

    Surfaces through the existing (tool, signature) pattern intelligence:
    get_pattern_warnings / suggest_fixes / recall warnings, with decay + pruning.
    """
    target = Path(db_path).expanduser() if db_path else MEMORY_DB_PATH
    conn: sqlite3.Connection | None = None
    try:
        conn = _open_memory_db(target)
        sig = _normalize_signature(detail or "empty model reply, no action emitted")
        now = datetime.now().isoformat(timespec="seconds")
        row = conn.execute(
            "SELECT id FROM tool_patterns WHERE tool=? AND signature=? ORDER BY count DESC, id DESC LIMIT 1",
            ("model", sig),
        ).fetchone()
        if row:
            conn.execute(
                "UPDATE tool_patterns SET outcome=?, count=count+1, created_at=? WHERE id=?",
                ("error: silent/empty turn", now, row[0]),
            )
        else:
            conn.execute(
                "INSERT INTO tool_patterns (tool, outcome, signature, created_at) VALUES (?, ?, ?, ?)",
                ("model", "error: silent/empty turn", sig, now),
            )
        conn.commit()
    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()


def _relative_time(iso_str: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_str)
        secs = max(0.0, (datetime.now() - dt).total_seconds())
        if secs < 60:
            return f"{int(secs)}s ago"
        if secs < 3600:
            return f"{int(secs / 60)}m ago"
        if secs < 86400:
            return f"{int(secs / 3600)}h ago"
        return f"{int(secs / 86400)}d ago"
    except Exception:
        return iso_str


def _apply_decay(count: int, created_at: str, half_life_days: float = 7.0) -> int:
    try:
        dt = datetime.fromisoformat(created_at)
        days_old = (datetime.now() - dt).total_seconds() / 86400.0
        if days_old <= half_life_days:
            return count
        decay_factor = 0.5 ** (days_old / half_life_days)
        return max(1, int(count * decay_factor))
    except Exception:
        return count


def get_pattern_warnings(
    limit: int = 3,
    *,
    db_path: str | os.PathLike[str] | None = None,
    include_relative_time: bool = True,
    max_chars: int = 240,
    max_age_days: int = 7,
) -> list[str]:
    eff_limit = max(0, min(3, int(limit)))
    cap_chars = max(0, int(max_chars))
    if eff_limit == 0 or cap_chars == 0:
        return []
    target = Path(db_path).expanduser() if db_path else MEMORY_DB_PATH
    if not target.is_file():
        return []
    conn: sqlite3.Connection | None = None
    try:
        conn = _open_memory_db(target)
        age_days = max(0, int(max_age_days))
        where_age = (
            "AND created_at IS NOT NULL AND TRIM(created_at) != '' "
            "AND datetime(created_at) >= datetime('now', ?)"
            if age_days > 0
            else ""
        )
        params: tuple[Any, ...] = (f"-{age_days} days", max(eff_limit * 4, 16)) if age_days > 0 else (max(eff_limit * 4, 16),)
        rows = conn.execute(
            f"""SELECT tool, outcome, signature, count, created_at, datetime(created_at)
               FROM tool_patterns
               WHERE outcome LIKE 'error%' AND count >= 2 {where_age}
               ORDER BY count DESC, created_at DESC LIMIT ?""",
            params,
        ).fetchall()
        if not rows:
            return []

        ok_rows = conn.execute(
            """SELECT tool, MAX(datetime(created_at))
               FROM tool_patterns
               WHERE outcome NOT LIKE 'error%'
               GROUP BY tool"""
        ).fetchall()
        latest_ok_by_tool = {str(t): str(ts or "") for t, ts in ok_rows if t and ts}

        out: list[str] = []
        used_chars = 0
        for tool, _outcome, signature, count, created_at, err_dt in rows:
            last_ok = latest_ok_by_tool.get(str(tool), "")
            if last_ok and err_dt and last_ok > str(err_dt):
                # Recent healthy tool runs supersede historical failure streaks.
                continue
            effective = _apply_decay(count, created_at)
            clean_sig = " ".join(str(signature or "").split())
            sig_short = clean_sig[:72].rstrip() + ("..." if len(clean_sig) > 72 else "")
            if include_relative_time:
                rel = _relative_time(created_at)
                line = f"[pattern] {tool} fails x{effective} (raw {count}): {sig_short} (last: {rel})"
            else:
                line = f"[pattern] {tool} fails x{effective} (raw {count}): {sig_short}"
            sep = 1 if out else 0
            if used_chars + sep + len(line) > cap_chars:
                if not out and cap_chars >= 24:
                    out.append(line[: cap_chars - 3].rstrip() + "...")
                break
            out.append(line)
            used_chars += sep + len(line)
            if len(out) >= eff_limit:
                break
        return out
    except Exception:
        return []
    finally:
        if conn is not None:
            conn.close()


def suggest_fixes(
    limit: int = 3,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> list[str]:
    target = Path(db_path).expanduser() if db_path else MEMORY_DB_PATH
    if not target.is_file():
        return []
    conn: sqlite3.Connection | None = None
    try:
        conn = _open_memory_db(target)
        rows = conn.execute(
            """SELECT tool, outcome, signature, count FROM tool_patterns
               WHERE outcome LIKE 'error%' AND count >= 5
               ORDER BY count DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        out: list[str] = []
        for tool, _outcome, signature, count in rows:
            sig = signature or ""
            suggestion = None
            if "can't open file" in sig:
                suggestion = "check path spelling, or file was moved/deleted - ls the directory first"
            elif "No such file or directory" in sig:
                suggestion = "target path does not exist - verify with ls before writing/editing"
            elif "Permission denied" in sig:
                suggestion = "needs sudo (s option at gate) or fix file ownership"
            elif "SyntaxError" in sig:
                suggestion = "write tool may have split a string literal - re-read file, rewrite block cleanly"
            elif "ImportError" in sig or "ModuleNotFoundError" in sig:
                suggestion = "import name changed - grep for the def, use the real name"
            elif "empty model reply" in sig or "silent/empty turn" in sig:
                suggestion = "model went silent - emit ONE direct [tool]/[write]/[edit] action now, no preamble"
            if suggestion:
                out.append(f"[suggest] {tool} fails x{count} ({sig[:60]}) -> {suggestion}")
        return out
    except Exception:
        return []
    finally:
        if conn is not None:
            conn.close()


def get_tool_analytics(*, db_path: str | os.PathLike[str] | None = None) -> list[str]:
    target = Path(db_path).expanduser() if db_path else MEMORY_DB_PATH
    if not target.is_file():
        return []
    conn: sqlite3.Connection | None = None
    try:
        conn = _open_memory_db(target)
        rows = conn.execute(
            """SELECT tool, COUNT(*) as total,
                      SUM(CASE WHEN outcome LIKE 'error%' THEN 1 ELSE 0 END) as errors
               FROM tool_patterns
               GROUP BY tool
               ORDER BY total DESC"""
        ).fetchall()
        out: list[str] = []
        for tool, total, errors in rows:
            rate = (total - errors) / total * 100.0 if total > 0 else 0.0
            out.append(f"{tool}: {total} uses, {errors} errors, {rate:.1f}% success")
        return out
    except Exception:
        return []
    finally:
        if conn is not None:
            conn.close()


def is_empty_recall_result(text: str | None) -> bool:
    """Return True when a recall string carries no actual matched memories."""
    clean = (text or "").strip().lower()
    return (
        not clean
        or clean.startswith("(no memory matches")
        or clean.startswith("no matching")
        or clean.startswith("error:")
    )


def native_recall(
    arg: str,
    *,
    limit: int = 8,
    db_path: str | os.PathLike[str] | None = None,
    include_warnings: bool = True,
) -> str:
    """Query FTS5 memories matching arg and optionally append active failure patterns."""
    raw_terms = re.findall(r"[A-Za-z0-9_./-]+", arg or "")
    fts_query, terms = _build_fts_query(raw_terms)
    if not fts_query:
        return "error: missing search terms"
    conn: sqlite3.Connection | None = None
    try:
        conn = _open_memory_db(db_path)
        rows = conn.execute(
            """
            SELECT m.kind, m.scope, m.key_text, m.content
            FROM memories_fts
            JOIN memories m ON m.id = memories_fts.rowid
            WHERE memories_fts MATCH ?
            ORDER BY bm25(memories_fts), m.id DESC
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()
        body = "\n".join(
            f"- [{kind}/{scope}]{f' ({key_text})' if key_text else ''}: {content}"
            for kind, scope, key_text, content in rows
        )
        if not body:
            body = f"(no memory matches for: {' '.join(terms)})"
    except Exception as exc:
        return f"error: {exc}"
    finally:
        if conn is not None:
            conn.close()
    if include_warnings and body and not is_empty_recall_result(body):
        warnings = get_pattern_warnings(limit=2, max_chars=240, db_path=db_path)
        if warnings:
            return f"{body}\n" + "\n".join(warnings)
    return body


def recall_do_memories(
    query_text: str,
    *,
    db_path: str | os.PathLike[str] | None = None,
    limit: int = 4,
    max_chars: int = 500,
) -> str:
    """Retrieve bounded FTS5 memory bullets for /do steps (zero pattern/legacy bloat)."""
    if int(limit) <= 0 or int(max_chars) <= 0 or not (query_text or "").strip():
        return ""
    raw = recall_prompt_memories(query_text, limit=limit, db_path=db_path)
    if is_empty_recall_result(raw):
        return ""
    kept: list[str] = []
    used = 0
    for ln in raw.splitlines():
        clean = ln.strip()
        if not clean:
            continue
        sep = 1 if kept else 0
        if used + sep + len(clean) > max_chars:
            if not kept and max_chars >= 24:
                kept.append(clean[: max_chars - 3].rstrip() + "...")
            break
        kept.append(clean)
        used += sep + len(clean)
        if len(kept) >= limit:
            break
    return "\n".join(kept)


def recall_prompt_memories(
    prompt_text: str,
    *,
    limit: int = MAX_RECALL_ITEMS,
    db_path: str | os.PathLike[str] | None = None,
) -> str:
    target = Path(db_path).expanduser() if db_path else MEMORY_DB_PATH
    if not prompt_text or not target.is_file():
        return ""
    stop_words = {
        "the", "and", "for", "with", "that", "this", "from", "into", "what",
        "how", "why", "when", "where", "which", "have", "has", "had", "are",
        "was", "were", "can", "could", "should", "would", "make", "write",
        "edit", "read", "file", "files", "code", "use", "using", "just",
    }
    raw_tokens = re.findall(r"[A-Za-z0-9_./-]{3,}", prompt_text)
    filtered: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        low = tok.lower()
        if low not in stop_words and low not in seen:
            seen.add(low)
            filtered.append(tok)
        if len(filtered) >= 6:
            break
    fts_query, _ = _build_fts_query(filtered)
    if not fts_query:
        return ""

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(target), timeout=5.0)
        has_fts = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories_fts'"
        ).fetchone()
        if not has_fts:
            return ""
        fetch_lim = min(12, max(int(limit), int(limit) * 2))
        rows = conn.execute(
            """
            SELECT m.kind, m.scope, m.key_text, m.content
            FROM memories_fts
            JOIN memories m ON m.id = memories_fts.rowid
            WHERE memories_fts MATCH ?
            ORDER BY bm25(memories_fts), m.id DESC
            LIMIT ?
            """,
            (fts_query, fetch_lim),
        ).fetchall()
        if not rows:
            return ""
        if len(rows) > int(limit):
            try:
                from core.config import get_env_first
                from engine.remote import (
                    normalize_online_mode,
                    normalize_remote_memory,
                    normalize_require_vpn,
                    resolve_remote_api_key,
                    send_remote_rerank,
                )

                eff_online = normalize_online_mode(get_env_first("GIN_ONLINE_MODE", default="offline"))
                eff_rmem = normalize_remote_memory(get_env_first("GIN_REMOTE_MEMORY", default="tee"))
                rerank_opt = get_env_first("GIN_REMOTE_RERANK", default="").strip().lower() in ("1", "true", "yes")
                if eff_online in ("hybrid", "online") and (eff_rmem == "allow" or rerank_opt) and resolve_remote_api_key():
                    docs = [
                        f"[{k}/{sc}]{f' ({kt})' if kt else ''}: {ct}"
                        for k, sc, kt, ct in rows
                    ]
                    eff_vpn = normalize_require_vpn(get_env_first("GIN_REQUIRE_VPN", default="mullvad"))
                    ok_rr, order = send_remote_rerank(prompt_text, docs, require_vpn=eff_vpn, timeout=8.0)
                    if ok_rr and order:
                        reranked = [rows[i] for i in order if 0 <= i < len(rows)]
                        seen_idx = set(order)
                        reranked.extend(rows[i] for i in range(len(rows)) if i not in seen_idx)
                        rows = reranked
            except Exception:
                pass
        rows = rows[: int(limit)]
        return "\n".join(
            f"- [{kind}/{scope}]{f' ({key_text})' if key_text else ''}: {content}"
            for kind, scope, key_text, content in rows
        )
    except Exception:
        return ""
    finally:
        if conn is not None:
            conn.close()


def _read_optional_cached(path: Path, fallback: str, max_chars: int | None = None) -> str:
    p_str = str(path)
    try:
        st = os.stat(path)
        key = (p_str, st.st_mtime_ns, st.st_size, max_chars)
        with _CACHE_LOCK:
            cached = _FILE_CACHE.get(p_str)
            if cached and cached[0] == key:
                return cached[1]
        data = path.read_text(encoding="utf-8", errors="replace").strip()
        if not data:
            val = fallback
        elif max_chars is not None and len(data) > max_chars:
            val = data[:max_chars].rstrip() + f"\n... [truncated at {max_chars} chars]"
        else:
            val = data
        with _CACHE_LOCK:
            _FILE_CACHE[p_str] = (key, val)
        return val
    except OSError:
        return fallback


def _compact_state_for_turn(
    active_query: str,
    *,
    cwd: str = "",
    state_path: str | os.PathLike[str] | None = None,
    max_chars: int = MAX_TURN_STATE_SLICE_CHARS,
) -> str:
    """Return a compact, repo-scoped state.md slice only when meaningful non-empty state exists."""
    s_path = Path(state_path).expanduser() if state_path else STATE_PATH
    try:
        is_default_state = s_path.resolve() == STATE_PATH.resolve()
    except OSError:
        is_default_state = False
    if cwd and is_default_state:
        try:
            if not Path(os.path.expanduser(cwd)).resolve().is_relative_to(BASE_DIR.resolve()):
                return ""
        except OSError:
            return ""
    raw_state = _read_optional_cached(s_path, "", max_chars=None)
    if not raw_state:
        return ""
    meaningful = [
        ln.strip()
        for ln in raw_state.splitlines()
        if ln.strip() and not ln.strip().startswith("#") and ln.strip() != "- (none)"
    ]
    if not meaningful:
        return ""
    try:
        from engine.context import extract_state_slice

        sliced = extract_state_slice(raw_state, query_text=active_query, max_chars=max_chars).strip()
    except Exception:
        sliced = raw_state[:max_chars].strip()
    if not sliced or sliced == "- (none)":
        return ""
    if len(sliced) > max_chars:
        sliced = sliced[:max_chars].rstrip() + "..."
    return sliced


def build_turn_memory_context(
    user_text: str,
    *,
    cwd: str = "",
    state_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
    recall_limit: int = 3,
    include_state: bool = True,
) -> str:
    """Assemble compact per-turn FTS5 recall + optional state slice for the current user message."""
    parts: list[str] = []
    recalled = recall_prompt_memories(user_text, limit=recall_limit, db_path=db_path)
    if not is_empty_recall_result(recalled):
        parts.append(f"# recalled memories (FTS5)\n{recalled}")
    if include_state:
        state_slice = _compact_state_for_turn(user_text, cwd=cwd, state_path=state_path)
        if state_slice:
            parts.append(f"# state.md (active slice)\n{state_slice}")
    return "\n\n".join(parts)


def build_memory_system_prompt(
    system_base: str,
    active_query: str = "",
    *,
    mem_path: str | os.PathLike[str] | None = None,
    state_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
    include_legacy_memory_md: bool = False,
    include_state: bool = True,
    include_warnings: bool = False,
    include_analytics: bool = False,
) -> str:
    """Assemble memory-augmented prompt without legacy memory.md or ticking stats by default."""
    parts = [system_base]
    if include_legacy_memory_md:
        m_path = Path(mem_path).expanduser() if mem_path else MEM_PATH
        mem_excerpt = _read_optional_cached(m_path, "no memory yet", max_chars=MAX_MEM_EXCERPT_CHARS)
        parts.append(f"# memory.md (reference excerpt)\n{mem_excerpt}")
    if include_state:
        s_path = Path(state_path).expanduser() if state_path else STATE_PATH
        state = _read_optional_cached(
            s_path,
            "## Active Plan\n- (none)\n\n## File & Symbol Map\n- (none)",
            max_chars=MAX_STATE_CHARS,
        )
        parts.append(f"# state.md (capped at {MAX_STATE_CHARS} chars)\n{state}")
    recalled = recall_prompt_memories(active_query, db_path=db_path)
    if not is_empty_recall_result(recalled):
        parts.append(f"# recalled memories (FTS5)\n{recalled}")
    if include_warnings:
        warnings = get_pattern_warnings(limit=3, db_path=db_path, include_relative_time=False)
        if warnings:
            parts.append("# known failure patterns\n" + "\n".join(warnings))
        fixes = suggest_fixes(limit=2, db_path=db_path)
        if fixes:
            parts.append("# fix suggestions for recurring failures\n" + "\n".join(fixes))
    if include_analytics:
        analytics = get_tool_analytics(db_path=db_path)
        if analytics:
            parts.append("# tool analytics\n" + "\n".join(analytics))
    return "\n\n".join(parts)


def dispatch_native_memory(stripped_line: str) -> str | None:
    """Dispatch [tool] remember / recall / forget natively."""
    text = (stripped_line or "").strip()
    low = text.lower()
    if low.startswith("[tool] remember "):
        return native_remember(text[16:].strip())
    if low == "[tool] remember":
        return "error: missing memory content"
    if low.startswith("[tool] recall "):
        return native_recall(text[14:].strip())
    if low == "[tool] recall":
        return "error: missing search terms"
    if low.startswith("[tool] forget "):
        return native_forget(text[14:].strip())
    if low == "[tool] forget":
        return "error: missing search terms"
    return None


def _main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Manage native memory.db hygiene")
    parser.add_argument("--prune", action="store_true", help="Prune stale/excess tool_patterns rows")
    parser.add_argument("--days", type=int, default=TOOL_PATTERN_RETENTION_DAYS, help="Retention days")
    parser.add_argument("--max-rows", type=int, default=TOOL_PATTERN_MAX_ROWS, help="Max rows to keep")
    parser.add_argument("--vacuum", action="store_true", help="Run VACUUM after pruning")
    parser.add_argument("--db", type=str, default=None, help="Path to memory.db")
    args = parser.parse_args(argv)
    if args.prune:
        res = prune_tool_patterns(
            max_age_days=args.days,
            max_rows=args.max_rows,
            db_path=args.db,
            vacuum=bool(args.vacuum),
        )
        print(
            f"[memory] pruned tool_patterns: stale={res['deleted_stale']} "
            f"excess={res['deleted_excess']} remaining={res['remaining']}"
        )
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
