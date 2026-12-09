import hashlib
import unicodedata
import os
import re
import sqlite3
from datetime import datetime

BASE_DIR = os.path.expanduser("~/.gintools")
DATA_DIR = os.path.join(BASE_DIR, "data")
NOTES_DIR = os.path.join(DATA_DIR, "notes")
NOTES_DB_PATH = os.path.join(DATA_DIR, "notes.db")


def _slugify(title):
    norm = unicodedata.normalize("NFKD", (title or "").strip().lower())
    ascii_only = norm.encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", "-", ascii_only).strip("-")
    return s[:60] or "note"


def open_notes_db(db_path=None):
    target = db_path or NOTES_DB_PATH
    os.makedirs(os.path.dirname(target), exist_ok=True)
    conn = sqlite3.connect(target)
    already_init = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='notes_fts'"
    ).fetchone()
    if already_init:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;

        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            slug TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            path TEXT NOT NULL,
            body TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
            slug,
            title,
            body,
            content='notes',
            content_rowid='id'
        );

        CREATE TRIGGER IF NOT EXISTS notes_ai AFTER INSERT ON notes BEGIN
            INSERT INTO notes_fts(rowid, slug, title, body)
            VALUES (new.id, new.slug, new.title, new.body);
        END;

        CREATE TRIGGER IF NOT EXISTS notes_ad AFTER DELETE ON notes BEGIN
            INSERT INTO notes_fts(notes_fts, rowid, slug, title, body)
            VALUES ('delete', old.id, old.slug, old.title, old.body);
        END;

        CREATE TRIGGER IF NOT EXISTS notes_au AFTER UPDATE ON notes BEGIN
            INSERT INTO notes_fts(notes_fts, rowid, slug, title, body)
            VALUES ('delete', old.id, old.slug, old.title, old.body);
            INSERT INTO notes_fts(rowid, slug, title, body)
            VALUES (new.id, new.slug, new.title, new.body);
        END;
        """
    )
    return conn


def _sync_note_index(conn, slug, title, path, body):
    conn.execute(
        """
        INSERT INTO notes (slug, title, path, body, updated_at)
        VALUES (?, ?, ?, ?, datetime('now'))
        ON CONFLICT(slug) DO UPDATE SET
            title = excluded.title,
            path = excluded.path,
            body = excluded.body,
            updated_at = datetime('now')
        """,
        (slug, title, path, body),
    )
    conn.commit()


def _note_add(arg, notes_dir=None, db_path=None):
    parts = [p.strip() for p in (arg or "").split("|", 1)]
    title = " ".join((parts[0] if len(parts) >= 1 else "").split())
    body = (parts[1] if len(parts) >= 2 else "").strip()
    if not title or not body:
        return "error: usage: note add <title> | <body>"

    ndir = notes_dir or NOTES_DIR
    os.makedirs(ndir, exist_ok=True)
    slug = _slugify(title)
    md_path = os.path.join(ndir, f"{slug}.md")
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    conn = None
    try:
        if os.path.isfile(md_path):
            with open(md_path, encoding="utf-8", errors="replace") as f:
                existing = f.read()
            addition = f"\n\n## {stamp}\n\n{body}\n"
            full_text = existing.rstrip() + addition
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(full_text)
            action = "appended"
        else:
            full_text = f"# {title}\n\n_Updated: {stamp}_\n\n{body}\n"
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(full_text)
            action = "created"

        conn = open_notes_db(db_path)
        _sync_note_index(conn, slug, title, md_path, full_text)
        return f"note {action}: {title} -> {md_path}"
    except Exception as e:
        return f"error: {e}"
    finally:
        if conn is not None:
            conn.close()


def _note_find(arg, db_path=None, limit=8):
    q = " ".join((arg or "").strip().split())
    if not q:
        return "error: usage: note find <query>"

    raw_terms = re.findall(r"[A-Za-z0-9À-ÿ_./-]+", q)
    terms = []
    for tok in raw_terms:
        cleaned_tok = re.sub(r"[^A-Za-z0-9À-ÿ_]+", " ", tok).strip()
        for part in cleaned_tok.split():
            if len(part) >= 2 and part not in terms:
                terms.append(part)

    conn = None
    try:
        conn = open_notes_db(db_path)
        rows = []
        if terms:
            fts_q = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms[:8])
            try:
                rows = conn.execute(
                    """
                    SELECT n.slug, n.title, n.path, n.body
                    FROM notes_fts
                    JOIN notes n ON n.id = notes_fts.rowid
                    WHERE notes_fts MATCH ?
                    ORDER BY bm25(notes_fts), n.id DESC
                    LIMIT ?
                    """,
                    (fts_q, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []

        if not rows:
            like_q = f"%{q}%"
            rows = conn.execute(
                """
                SELECT slug, title, path, body FROM notes
                WHERE lower(title) LIKE lower(?) OR lower(body) LIKE lower(?)
                ORDER BY id DESC
                LIMIT ?
                """,
                (like_q, like_q, limit),
            ).fetchall()

        if not rows:
            return f"(no note matches for: {q})"

        out = []
        for slug, title, path, body in rows:
            snippet = " ".join(body.split())[:140]
            out.append(f"- [{slug}] {title} ({path}): {snippet}")
        return "\n".join(out)[:1500]
    except Exception as e:
        return f"error: {e}"
    finally:
        if conn is not None:
            conn.close()


def _note_read(arg, notes_dir=None, db_path=None):
    target = " ".join((arg or "").strip().split())
    if not target:
        return "error: usage: note read <title or slug>"

    ndir = notes_dir or NOTES_DIR
    slug = _slugify(target)
    md_path = os.path.join(ndir, f"{slug}.md")

    if not os.path.isfile(md_path):
        conn = None
        try:
            conn = open_notes_db(db_path)
            row = conn.execute(
                "SELECT path FROM notes WHERE slug = ? OR lower(title) = lower(?) LIMIT 1",
                (slug, target),
            ).fetchone()
            if row and os.path.isfile(row[0]):
                base_real = os.path.realpath(ndir)
                cand_real = os.path.realpath(row[0])
                if os.path.commonpath([base_real, cand_real]) == base_real:
                    md_path = cand_real
 
        finally:
            if conn is not None:
                conn.close()

    if not os.path.isfile(md_path):
        return f"error: note not found: {target}"

    try:
        with open(md_path, encoding="utf-8", errors="replace") as f:
            content = f.read().strip()
        return f"path: {md_path}\n\n{content}"[:2000]
    except Exception as e:
        return f"error: {e}"


def t_note(arg, notes_dir=None, db_path=None):
    raw = (arg or "").strip()
    if not raw:
        return "error: usage: note <add|find|read|rm> ..."
    parts = raw.split(None, 1)
    sub = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""

    if sub == "add":
        return _note_add(rest, notes_dir=notes_dir, db_path=db_path)
    if sub == "find":
        return _note_find(rest, db_path=db_path)
    if sub == "read":
        return _note_read(rest, notes_dir=notes_dir, db_path=db_path)
    if sub in ("rm", "delete"):
        return delete_note(rest, notes_dir=notes_dir, db_path=db_path)
    return f"error: unknown note subcommand '{sub}' (expected add, find, read, rm)"


def delete_note(identifier, notes_dir=None, db_path=None):
    raw = (identifier or "").strip()
    if not raw:
        return "error: usage: note rm <slug_or_title>"

    slug = _slugify(raw)
    ndir = notes_dir or NOTES_DIR
    conn = None
    try:
        conn = open_notes_db(db_path)
        row = conn.execute(
            "SELECT slug, title, path FROM notes WHERE slug = ? OR lower(title) = lower(?)",
            (slug, raw),
        ).fetchone()
        if not row:
            return f"error: note not found: {raw}"

        found_slug, title, note_path = row
        conn.execute("DELETE FROM notes WHERE slug = ?", (found_slug,))
        conn.commit()
    except Exception as e:
        return f"error: {e}"
    finally:
        if conn is not None:
            conn.close()

    target_path = note_path or os.path.join(ndir, f"{found_slug}.md")
    if target_path and os.path.isfile(target_path):
        os.remove(target_path)

    return f"deleted note '{title}' ({found_slug})"
