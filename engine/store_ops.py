"""Thread-safe native v2 persistent notes and inventory databases (SQLite FTS5)."""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import re
import sqlite3
import unicodedata

from core.state import DATA_DIR, atomic_write_text

NOTES_DIR = DATA_DIR / "notes"
NOTES_DB_PATH = DATA_DIR / "notes.db"
INV_DB_PATH = DATA_DIR / "inventory.db"


def _slugify(title: str) -> str:
    norm = unicodedata.normalize("NFKD", (title or "").strip().lower())
    ascii_only = norm.encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", "-", ascii_only).strip("-")
    return s[:60] or "note"


def _open_notes_db(db_path: str | os.PathLike[str] | None = None) -> sqlite3.Connection:
    target = Path(db_path).expanduser() if db_path else NOTES_DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=10.0)
    already_init = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='notes_fts'"
    ).fetchone()
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    if already_init:
        return conn
    conn.executescript(
        """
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


def _note_add(
    arg: str,
    *,
    notes_dir: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> str:
    parts = [p.strip() for p in (arg or "").split("|", 1)]
    title = " ".join((parts[0] if len(parts) >= 1 else "").split())
    body = (parts[1] if len(parts) >= 2 else "").strip()
    if not title or not body:
        return "error: usage: note add <title> | <body>"

    ndir = Path(notes_dir).expanduser() if notes_dir else NOTES_DIR
    ndir.mkdir(parents=True, exist_ok=True)
    slug = _slugify(title)
    md_path = ndir / f"{slug}.md"
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    conn: sqlite3.Connection | None = None
    try:
        if md_path.is_file():
            existing = md_path.read_text(encoding="utf-8", errors="replace")
            full_text = existing.rstrip() + f"\n\n## {stamp}\n\n{body}\n"
            action = "appended"
        else:
            full_text = f"# {title}\n\n_Updated: {stamp}_\n\n{body}\n"
            action = "created"
        atomic_write_text(md_path, full_text)

        conn = _open_notes_db(db_path)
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
            (slug, title, str(md_path), full_text),
        )
        conn.commit()
        return f"note {action}: {title} -> {md_path}"
    except Exception as exc:
        return f"error: {exc}"
    finally:
        if conn is not None:
            conn.close()


def _note_find(
    arg: str,
    *,
    db_path: str | os.PathLike[str] | None = None,
    limit: int = 8,
) -> str:
    q = " ".join((arg or "").strip().split())
    if not q:
        return "error: usage: note find <query>"

    terms: list[str] = []
    for tok in re.findall(r"[A-Za-z0-9À-ÿ_./-]+", q):
        cleaned_tok = re.sub(r"[^A-Za-z0-9À-ÿ_]+", " ", tok).strip()
        for part in cleaned_tok.split():
            if len(part) >= 2 and part not in terms:
                terms.append(part)

    conn: sqlite3.Connection | None = None
    try:
        conn = _open_notes_db(db_path)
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

        out = [f"- [{slug}] {title} ({path}): {' '.join(body.split())[:140]}" for slug, title, path, body in rows]
        return "\n".join(out)[:1500]
    except Exception as exc:
        return f"error: {exc}"
    finally:
        if conn is not None:
            conn.close()


def _note_read(
    arg: str,
    *,
    notes_dir: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> str:
    target = " ".join((arg or "").strip().split())
    if not target:
        return "error: usage: note read <title or slug>"

    ndir = Path(notes_dir).expanduser() if notes_dir else NOTES_DIR
    slug = _slugify(target)
    md_path = ndir / f"{slug}.md"

    if not md_path.is_file():
        conn: sqlite3.Connection | None = None
        try:
            conn = _open_notes_db(db_path)
            row = conn.execute(
                "SELECT path FROM notes WHERE slug = ? OR lower(title) = lower(?) LIMIT 1",
                (slug, target),
            ).fetchone()
            if row and os.path.isfile(row[0]):
                base_real = os.path.realpath(ndir)
                cand_real = os.path.realpath(row[0])
                if os.path.commonpath([base_real, cand_real]) == base_real:
                    md_path = Path(cand_real)
        finally:
            if conn is not None:
                conn.close()

    if not md_path.is_file():
        return f"error: note not found: {target}"

    try:
        content = md_path.read_text(encoding="utf-8", errors="replace").strip()
        return f"path: {md_path}\n\n{content}"[:2000]
    except Exception as exc:
        return f"error: {exc}"


def _note_delete(
    identifier: str,
    *,
    notes_dir: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> str:
    raw = (identifier or "").strip()
    if not raw:
        return "error: usage: note rm <slug_or_title>"

    slug = _slugify(raw)
    ndir = Path(notes_dir).expanduser() if notes_dir else NOTES_DIR
    conn: sqlite3.Connection | None = None
    try:
        conn = _open_notes_db(db_path)
        row = conn.execute(
            "SELECT slug, title, path FROM notes WHERE slug = ? OR lower(title) = lower(?)",
            (slug, raw),
        ).fetchone()
        if not row:
            return f"error: note not found: {raw}"
        found_slug, title, note_path = row
        conn.execute("DELETE FROM notes WHERE slug = ?", (found_slug,))
        conn.commit()
    except Exception as exc:
        return f"error: {exc}"
    finally:
        if conn is not None:
            conn.close()

    target_path = Path(note_path) if note_path else (ndir / f"{found_slug}.md")
    if target_path.is_file():
        target_path.unlink(missing_ok=True)
    return f"deleted note '{title}' ({found_slug})"


def native_note(
    arg: str,
    *,
    notes_dir: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> str:
    """Create, search, read, or delete markdown notes backed by notes.db FTS5."""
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
        return _note_delete(rest, notes_dir=notes_dir, db_path=db_path)
    return f"error: unknown note subcommand '{sub}' (expected add, find, read, rm)"


def _open_inv_db(db_path: str | os.PathLike[str] | None = None) -> sqlite3.Connection:
    target = Path(db_path).expanduser() if db_path else INV_DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=10.0)
    already_init = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='items_fts'"
    ).fetchone()
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    if already_init:
        return conn
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'general',
            location TEXT NOT NULL DEFAULT 'unspecified',
            quantity REAL NOT NULL DEFAULT 1.0,
            unit TEXT NOT NULL DEFAULT 'pcs',
            min_qty REAL NOT NULL DEFAULT 0.0,
            notes TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL DEFAULT (datetime('now')),
            UNIQUE(name, location)
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(
            name,
            category,
            location,
            notes,
            content='items',
            content_rowid='id'
        );

        CREATE TRIGGER IF NOT EXISTS items_ai AFTER INSERT ON items BEGIN
            INSERT INTO items_fts(rowid, name, category, location, notes)
            VALUES (new.id, new.name, new.category, new.location, new.notes);
        END;

        CREATE TRIGGER IF NOT EXISTS items_ad AFTER DELETE ON items BEGIN
            INSERT INTO items_fts(items_fts, rowid, name, category, location, notes)
            VALUES ('delete', old.id, old.name, old.category, old.location, old.notes);
        END;

        CREATE TRIGGER IF NOT EXISTS items_au AFTER UPDATE ON items BEGIN
            INSERT INTO items_fts(items_fts, rowid, name, category, location, notes)
            VALUES ('delete', old.id, old.name, old.category, old.location, old.notes);
            INSERT INTO items_fts(rowid, name, category, location, notes)
            VALUES (new.id, new.name, new.category, new.location, new.notes);
        END;
        """
    )
    return conn


def _fmt_qty(val: float) -> str:
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return f"{val:g}"


def _parse_qty_unit(raw_qty: str, default_qty: float = 1.0, default_unit: str = "pcs") -> tuple[float | None, str | None]:
    s = (raw_qty or "").strip()
    if not s:
        return float(default_qty), default_unit
    m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*([A-Za-zÀ-ÿ%€$°_-]*)\s*$", s)
    if not m:
        return None, None
    return float(m.group(1)), (m.group(2).strip() or default_unit)


def _fmt_item(row: tuple) -> str:
    item_id, name, category, location, qty, unit, min_qty, notes, _updated_at = row
    tag = " [OUT]" if qty <= 0 else (" [LOW]" if min_qty > 0 and qty <= min_qty else "")
    note_part = f" — {notes}" if notes else ""
    return f"#{item_id} {name}: {_fmt_qty(qty)} {unit} @ {location} ({category}){tag}{note_part}"


def _inv_add(arg: str, *, db_path: str | os.PathLike[str] | None = None) -> str:
    parts = [p.strip() for p in (arg or "").split("|")]
    name = " ".join((parts[0] if len(parts) >= 1 else "").split())
    if not name:
        return "error: usage: inv add <name> | [qty [unit]] | [location] | [category] | [notes]"

    qty_part = parts[1] if len(parts) >= 2 else ""
    qty, unit = _parse_qty_unit(qty_part)
    if qty is None or unit is None:
        return f"error: invalid quantity '{qty_part}'"

    location = " ".join((parts[2] if len(parts) >= 3 and parts[2] else "unspecified").split())
    category = " ".join((parts[3] if len(parts) >= 4 and parts[3] else "general").split())
    notes = " ".join((parts[4] if len(parts) >= 5 else "").split())

    conn: sqlite3.Connection | None = None
    try:
        conn = _open_inv_db(db_path)
        existing = conn.execute(
            "SELECT id, quantity, unit, category, notes FROM items WHERE lower(name)=lower(?) AND lower(location)=lower(?)",
            (name, location),
        ).fetchone()
        if existing:
            item_id, old_qty, old_unit, old_cat, old_notes = existing
            new_qty = float(old_qty) + qty
            new_unit = unit if qty_part.strip() and re.search(r"[A-Za-zÀ-ÿ]", qty_part) else old_unit
            new_cat = category if len(parts) >= 4 and parts[3] else old_cat
            new_notes = notes or old_notes
            conn.execute(
                "UPDATE items SET quantity=?, unit=?, category=?, notes=?, updated_at=datetime('now') WHERE id=?",
                (new_qty, new_unit, new_cat, new_notes, item_id),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            return f"updated: {_fmt_item(row)}"

        cur = conn.execute(
            "INSERT INTO items (name, category, location, quantity, unit, notes, updated_at) VALUES (?, ?, ?, ?, ?, ?, datetime('now'))",
            (name, category, location, qty, unit, notes),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM items WHERE id = ?", (cur.lastrowid,)).fetchone()
        return f"added: {_fmt_item(row)}"
    except Exception as exc:
        return f"error: {exc}"
    finally:
        if conn is not None:
            conn.close()


def _inv_use(arg: str, *, db_path: str | os.PathLike[str] | None = None) -> str:
    raw = (arg or "").strip()
    if not raw:
        return "error: usage: inv use <name or #id> [qty]"
    parts = raw.rsplit(None, 1)
    amt = 1.0
    target = raw
    if len(parts) == 2 and re.fullmatch(r"\d+(?:\.\d+)?", parts[1]):
        amt = float(parts[1])
        target = parts[0].strip()
    if amt <= 0:
        return "error: usage quantity must be positive"

    conn: sqlite3.Connection | None = None
    try:
        conn = _open_inv_db(db_path)
        if target.startswith("#") and target[1:].isdigit():
            row = conn.execute("SELECT * FROM items WHERE id = ?", (int(target[1:]),)).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM items WHERE lower(name) = lower(?) ORDER BY id ASC LIMIT 1",
                (target,),
            ).fetchone() or conn.execute(
                "SELECT * FROM items WHERE lower(name) LIKE lower(?) ORDER BY id ASC LIMIT 1",
                (f"%{target}%",),
            ).fetchone()
        if not row:
            return f"error: item not found: {target}"
        item_id = row[0]
        new_qty = max(0.0, float(row[4]) - amt)
        conn.execute("UPDATE items SET quantity=?, updated_at=datetime('now') WHERE id=?", (new_qty, item_id))
        conn.commit()
        updated = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
        return f"used {_fmt_qty(amt)} -> {_fmt_item(updated)}"
    except Exception as exc:
        return f"error: {exc}"
    finally:
        if conn is not None:
            conn.close()


def _inv_find(arg: str, *, db_path: str | os.PathLike[str] | None = None, limit: int = 12) -> str:
    q = " ".join((arg or "").strip().split())
    if not q:
        return "error: usage: inv find <query>"
    terms: list[str] = []
    for tok in re.findall(r"[A-Za-z0-9À-ÿ_./-]+", q):
        cleaned_tok = re.sub(r"[^A-Za-z0-9À-ÿ_]+", " ", tok).strip()
        for part in cleaned_tok.split():
            if len(part) >= 2 and part not in terms:
                terms.append(part)

    conn: sqlite3.Connection | None = None
    try:
        conn = _open_inv_db(db_path)
        rows = []
        if terms:
            fts_q = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms[:8])
            try:
                rows = conn.execute(
                    """
                    SELECT i.* FROM items_fts
                    JOIN items i ON i.id = items_fts.rowid
                    WHERE items_fts MATCH ?
                    ORDER BY bm25(items_fts), i.id DESC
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
                SELECT * FROM items
                WHERE lower(name) LIKE lower(?) OR lower(category) LIKE lower(?)
                   OR lower(location) LIKE lower(?) OR lower(notes) LIKE lower(?)
                ORDER BY id DESC LIMIT ?
                """,
                (like_q, like_q, like_q, like_q, limit),
            ).fetchall()
        if not rows:
            return f"(no inventory matches for: {q})"
        return "\n".join(_fmt_item(r) for r in rows)[:1500]
    except Exception as exc:
        return f"error: {exc}"
    finally:
        if conn is not None:
            conn.close()


def _inv_list(arg: str = "", *, db_path: str | os.PathLike[str] | None = None, limit: int = 25) -> str:
    filt = " ".join((arg or "").strip().split())
    conn: sqlite3.Connection | None = None
    try:
        conn = _open_inv_db(db_path)
        if filt:
            like_q = f"%{filt}%"
            rows = conn.execute(
                """
                SELECT * FROM items
                WHERE lower(location) LIKE lower(?) OR lower(category) LIKE lower(?)
                ORDER BY location ASC, name ASC LIMIT ?
                """,
                (like_q, like_q, limit),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM items ORDER BY location ASC, name ASC LIMIT ?", (limit,)).fetchall()
        if not rows:
            return "(inventory empty)" if not filt else f"(no items matching filter: {filt})"
        return "\n".join(_fmt_item(r) for r in rows)[:1500]
    except Exception as exc:
        return f"error: {exc}"
    finally:
        if conn is not None:
            conn.close()


def _inv_delete(identifier: str, *, db_path: str | os.PathLike[str] | None = None) -> str:
    raw = (identifier or "").strip().lstrip("#")
    if not raw:
        return "error: usage: inv rm <id_or_name>"
    conn: sqlite3.Connection | None = None
    try:
        conn = _open_inv_db(db_path)
        if raw.isdigit():
            row = conn.execute("SELECT id, name FROM items WHERE id = ?", (int(raw),)).fetchone()
        else:
            row = conn.execute("SELECT id, name FROM items WHERE lower(name) = lower(?)", (raw,)).fetchone()
        if not row:
            return f"error: inventory item not found: {identifier}"
        conn.execute("DELETE FROM items WHERE id = ?", (row[0],))
        conn.commit()
        return f"deleted inventory item #{row[0]} ({row[1]})"
    except Exception as exc:
        return f"error: {exc}"
    finally:
        if conn is not None:
            conn.close()


def native_inv(arg: str, *, db_path: str | os.PathLike[str] | None = None) -> str:
    """Manage personal inventory items backed by inventory.db FTS5."""
    raw = (arg or "").strip()
    if not raw:
        return "error: usage: inv <add|use|find|list|rm> ..."
    parts = raw.split(None, 1)
    sub = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""
    if sub == "add":
        return _inv_add(rest, db_path=db_path)
    if sub == "use":
        return _inv_use(rest, db_path=db_path)
    if sub == "find":
        return _inv_find(rest, db_path=db_path)
    if sub == "list":
        return _inv_list(rest, db_path=db_path)
    if sub in ("rm", "delete"):
        return _inv_delete(rest, db_path=db_path)
    return f"error: unknown inv subcommand '{sub}' (expected add, use, find, list, rm)"


def dispatch_native_store(stripped_line: str) -> str | None:
    """Dispatch [tool] note / inv natively."""
    text = (stripped_line or "").strip()
    low = text.lower()
    if low.startswith("[tool] note "):
        return native_note(text[12:].strip())
    if low == "[tool] note":
        return "error: usage: note <add|find|read|rm> ..."
    if low.startswith("[tool] inv "):
        return native_inv(text[11:].strip())
    if low == "[tool] inv":
        return "error: usage: inv <add|use|find|list|rm> ..."
    return None
