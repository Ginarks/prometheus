import hashlib
import os
import re
import sqlite3
from datetime import datetime

BASE_DIR = os.path.expanduser("~/.gintools")
DATA_DIR = os.path.join(BASE_DIR, "data")
MEM = os.path.join(DATA_DIR, "memory.md")
STATE = os.path.join(DATA_DIR, "state.md")
DB_PATH = os.path.join(DATA_DIR, "memory.db")

MAX_STATE_CHARS = 4500
MAX_MEM_EXCERPT_CHARS = 4500
MAX_RECALL_ITEMS = 5


def open_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;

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

def _build_fts_query(terms):
    cleaned = []
    for t in terms:
        tok = re.sub(r"[^A-Za-z0-9_]+", " ", t).strip()
        for piece in tok.split():
            if len(piece) >= 2 and piece not in cleaned:
                cleaned.append(piece)
    if not cleaned:
        return None, []
    return " OR ".join(f'"{p}"' for p in cleaned[:8]), cleaned[:8]

def t_remember(arg):
    parts = [p.strip() for p in arg.split("|")]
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
        content = " ".join(arg.strip().split())

    if not content:
        return "error: missing memory content"

    scope = "project" if kind in ("plan", "file_map", "decision") else "global"
    h = hashlib.sha256(f"{kind}|{scope}|{content}".encode("utf-8")).hexdigest()

    conn = None
    try:
        conn = open_db()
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
    except Exception as e:
        return f"error: {e}"
    finally:
        if conn is not None:
            conn.close()


def t_forget(arg):
    terms = arg.strip()
    if not terms:
        return "error: missing search terms"
    like = f"%{terms}%"
    conn = None
    try:
        conn = open_db()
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
    except Exception as e:
        return f"error: {e}"
    finally:
        if conn is not None:
            conn.close()

def t_recall(arg, limit=8):
    raw_terms = re.findall(r"[A-Za-z0-9_./-]+", arg or "")
    fts_query, terms = _build_fts_query(raw_terms)
    if not fts_query:
        return "error: missing search terms"
    conn = None
    try:
        conn = open_db()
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
    except Exception as e:
        return f"error: {e}"
    finally:
        if conn is not None:
            conn.close()
    warnings = get_pattern_warnings(limit=3)
    if warnings:
        return body + "\n" + "\n".join(warnings)
    return body


def _read_optional(path, fallback, max_chars=None):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            data = f.read().strip()
            if not data:
                return fallback
            if max_chars is not None and len(data) > max_chars:
                return data[:max_chars].rstrip() + f"\n... [truncated at {max_chars} chars]"
            return data
    except OSError:
        return fallback


def recall_prompt_memories(prompt_text, limit=MAX_RECALL_ITEMS):
    if not prompt_text or not os.path.exists(DB_PATH):
        return ""
    stop_words = {
        "the", "and", "for", "with", "that", "this", "from", "into", "what",
        "how", "why", "when", "where", "which", "have", "has", "had", "are",
        "was", "were", "can", "could", "should", "would", "make", "write",
        "edit", "read", "file", "files", "code", "use", "using", "just",
    }
    raw_tokens = re.findall(r"[A-Za-z0-9_./-]{3,}", prompt_text)
    filtered = []
    seen = set()
    for tok in raw_tokens:
        low = tok.lower()
        if low not in stop_words and low not in seen:
            seen.add(low)
            filtered.append(tok)
        if len(filtered) >= 6:
            break
    if not filtered:
        return ""

    fts_query, _ = _build_fts_query(filtered)
    if not fts_query:
        return ""
 
    conn = None
    try:
        conn = sqlite3.connect(DB_PATH)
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



_FILE_CACHE = {}


def _read_optional_cached(path, fallback, max_chars=None):
    try:
        st = os.stat(path)
        key = (path, st.st_mtime_ns, st.st_size, max_chars)
        cached = _FILE_CACHE.get(path)
        if cached and cached[0] == key:
            return cached[1]
        val = _read_optional(path, fallback, max_chars=max_chars)
        _FILE_CACHE[path] = (key, val)
        return val
    except OSError:
        return fallback


def build_system_prompt(system_base, active_query=""):
    mem_excerpt = _read_optional_cached(MEM, "no memory yet", max_chars=MAX_MEM_EXCERPT_CHARS)
    state = _read_optional_cached(
        STATE,
        "## Active Plan\n- (none)\n\n## File & Symbol Map\n- (none)",
        max_chars=MAX_STATE_CHARS,
    )
    recalled = recall_prompt_memories(active_query)
    parts = [
        system_base,
        f"# memory.md (reference excerpt)\n{mem_excerpt}",
        f"# state.md (capped at {MAX_STATE_CHARS} chars)\n{state}",
    ]
    if recalled:
        parts.append(f"# recalled memories (FTS5)\n{recalled}")
    try:
        warnings = get_pattern_warnings(limit=3)
        if warnings:
            parts.append("# known failure patterns\n" + "\n".join(warnings))
        fixes = suggest_fixes(limit=2)
        if fixes:
            parts.append("# fix suggestions for recurring failures\n" + "\n".join(fixes))
        analytics = get_tool_analytics()
        if analytics:
            parts.append("# tool analytics\n" + "\n".join(analytics))
    except Exception:
        pass
    return "\n\n".join(parts)


def _normalize_signature(text):
    """Normalize an error/output text into a signature for grouping."""
    if not text:
        return ""
    # strip variable parts: paths, numbers, hex ids
    sig = re.sub(r"0x[0-9a-fA-F]+", "0xX", text)
    sig = re.sub(r"/home/\S+", "/home/X", sig)
    sig = re.sub(r"\b\d{2,}\b", "N", sig)
    sig = re.sub(r"\s+", " ", sig).strip()
    return sig[:120]


def track_tool_outcome(tool, outcome, signature=""):
    """Record a tool outcome. Increments count for identical (tool, signature)."""
    conn = open_db()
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
    conn.close()


def suggest_fixes(limit=3):
    """For high-count failure patterns, suggest a fix based on the signature."""
    conn = open_db()
    rows = conn.execute(
        """SELECT tool, outcome, signature, count FROM tool_patterns
           WHERE outcome LIKE 'error%' AND count >= 5
           ORDER BY count DESC LIMIT ?""",
        (limit,),
    ).fetchall()
    conn.close()
    out = []
    for tool, outcome, signature, count in rows:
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


def _relative_time(iso_str):
    """Convert ISO timestamp to relative time like '2m ago', '3d ago'."""
    from datetime import datetime
    try:
        dt = datetime.fromisoformat(iso_str)
        delta = datetime.now() - dt
        secs = delta.total_seconds()
        if secs < 60:
            return f"{int(secs)}s ago"
        elif secs < 3600:
            return f"{int(secs / 60)}m ago"
        elif secs < 86400:
            return f"{int(secs / 3600)}h ago"
        else:
            return f"{int(secs / 86400)}d ago"
    except Exception:
        return iso_str


def _apply_decay(count, created_at, half_life_days=7):
    """Reduce effective count for old patterns. Patterns older than half_life lose weight."""
    from datetime import datetime
    try:
        dt = datetime.fromisoformat(created_at)
        days_old = (datetime.now() - dt).total_seconds() / 86400
        if days_old <= half_life_days:
            return count
        decay_factor = 0.5 ** (days_old / half_life_days)
        return max(1, int(count * decay_factor))
    except Exception:
        return count


def get_tool_analytics():
    """Return tool usage statistics: uses, errors, success rate."""
    conn = open_db()
    rows = conn.execute(
        """SELECT tool, COUNT(*) as total,
                  SUM(CASE WHEN outcome LIKE 'error%' THEN 1 ELSE 0 END) as errors
           FROM tool_patterns
           GROUP BY tool
           ORDER BY total DESC"""
    ).fetchall()
    conn.close()
    out = []
    for tool, total, errors in rows:
        success_rate = (total - errors) / total * 100 if total > 0 else 0
        out.append(f"{tool}: {total} uses, {errors} errors, {success_rate:.1f}% success")
    return out


def get_pattern_warnings(limit=5):
    """Return repeated failure signatures worth knowing about."""
    conn = open_db()
    rows = conn.execute(
        """SELECT tool, outcome, signature, count, created_at
           FROM tool_patterns
           WHERE outcome LIKE 'error%' AND count >= 2
           ORDER BY count DESC, created_at DESC LIMIT ?""",
        (limit,),
    ).fetchall()
    conn.close()
    out = []
    for tool, outcome, signature, count, created_at in rows:
        effective = _apply_decay(count, created_at)
        rel = _relative_time(created_at)
        out.append(f"[pattern] {tool} fails x{effective} (raw {count}): {signature} (last: {rel})")
    return out
