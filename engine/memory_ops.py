"""Thread-safe native v2 long-term memory (FTS5), tool pattern tracking, and prompt builder."""

from __future__ import annotations

from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import sqlite3
import threading

from core.state import DATA_DIR

MEM_PATH = DATA_DIR / "memory.md"
STATE_PATH = DATA_DIR / "state.md"
MEMORY_DB_PATH = DATA_DIR / "memory.db"

MAX_STATE_CHARS = 4500
MAX_MEM_EXCERPT_CHARS = 4500
MAX_RECALL_ITEMS = 5

_CACHE_LOCK = threading.Lock()
_FILE_CACHE: dict[str, tuple[tuple[str, int, int, int | None], str]] = {}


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


def track_tool_outcome(
    tool: str,
    outcome: str,
    signature: str = "",
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> None:
    """Record a tool execution outcome for pattern warnings and analytics."""
    conn: sqlite3.Connection | None = None
    try:
        conn = _open_memory_db(db_path)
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
    limit: int = 5,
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
            """SELECT tool, outcome, signature, count, created_at
               FROM tool_patterns
               WHERE outcome LIKE 'error%' AND count >= 2
               ORDER BY count DESC, created_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        out: list[str] = []
        for tool, _outcome, signature, count, created_at in rows:
            effective = _apply_decay(count, created_at)
            rel = _relative_time(created_at)
            out.append(f"[pattern] {tool} fails x{effective} (raw {count}): {signature} (last: {rel})")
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


def native_recall(
    arg: str,
    *,
    limit: int = 8,
    db_path: str | os.PathLike[str] | None = None,
) -> str:
    """Query FTS5 memories matching arg and append active failure patterns."""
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
    warnings = get_pattern_warnings(limit=3, db_path=db_path)
    return f"{body}\n" + "\n".join(warnings) if warnings else body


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
        if not rows:
            return ""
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


def build_memory_system_prompt(
    system_base: str,
    active_query: str = "",
    *,
    mem_path: str | os.PathLike[str] | None = None,
    state_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> str:
    """Assemble chat system prompt with cached memory.md, state.md, FTS5 recalls, and stats."""
    m_path = Path(mem_path).expanduser() if mem_path else MEM_PATH
    s_path = Path(state_path).expanduser() if state_path else STATE_PATH
    mem_excerpt = _read_optional_cached(m_path, "no memory yet", max_chars=MAX_MEM_EXCERPT_CHARS)
    state = _read_optional_cached(
        s_path,
        "## Active Plan\n- (none)\n\n## File & Symbol Map\n- (none)",
        max_chars=MAX_STATE_CHARS,
    )
    recalled = recall_prompt_memories(active_query, db_path=db_path)
    parts = [
        system_base,
        f"# memory.md (reference excerpt)\n{mem_excerpt}",
        f"# state.md (capped at {MAX_STATE_CHARS} chars)\n{state}",
    ]
    if recalled:
        parts.append(f"# recalled memories (FTS5)\n{recalled}")
    warnings = get_pattern_warnings(limit=3, db_path=db_path)
    if warnings:
        parts.append("# known failure patterns\n" + "\n".join(warnings))
    fixes = suggest_fixes(limit=2, db_path=db_path)
    if fixes:
        parts.append("# fix suggestions for recurring failures\n" + "\n".join(fixes))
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
