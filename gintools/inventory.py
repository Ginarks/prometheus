import os
import re
import sqlite3

BASE_DIR = os.path.expanduser("~/.gintools")
DATA_DIR = os.path.join(BASE_DIR, "data")
INV_DB_PATH = os.path.join(DATA_DIR, "inventory.db")


def open_inv_db(db_path=None):
    target = db_path or INV_DB_PATH
    os.makedirs(os.path.dirname(target), exist_ok=True)
    conn = sqlite3.connect(target)
    already_init = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='items_fts'"
    ).fetchone()
    if already_init:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;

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


def _fmt_qty(val):
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return f"{val:g}"


def _parse_qty_unit(raw_qty, default_qty=1.0, default_unit="pcs"):
    s = (raw_qty or "").strip()
    if not s:
        return float(default_qty), default_unit
    m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*([A-Za-zÀ-ÿ%€$°_-]*)\s*$", s)
    if not m:
        return None, None
    qty = float(m.group(1))
    unit = m.group(2).strip() or default_unit
    return qty, unit


def _status_tag(qty, min_qty):
    if qty <= 0:
        return " [OUT]"
    if min_qty > 0 and qty <= min_qty:
        return " [LOW]"
    return ""


def _fmt_item(row):
    item_id, name, category, location, qty, unit, min_qty, notes, updated_at = row
    q_str = _fmt_qty(qty)
    tag = _status_tag(qty, min_qty)
    note_part = f" — {notes}" if notes else ""
    return f"#{item_id} {name}: {q_str} {unit} @ {location} ({category}){tag}{note_part}"


def _inv_add(arg, db_path=None):
    parts = [p.strip() for p in (arg or "").split("|")]
    name = " ".join((parts[0] if len(parts) >= 1 else "").split())
    if not name:
        return "error: usage: inv add <name> | [qty [unit]] | [location] | [category] | [notes]"

    qty_part = parts[1] if len(parts) >= 2 else ""
    qty, unit = _parse_qty_unit(qty_part, default_qty=1.0, default_unit="pcs")
    if qty is None:
        return f"error: invalid quantity '{qty_part}'"

    location = " ".join((parts[2] if len(parts) >= 3 and parts[2] else "unspecified").split())
    category = " ".join((parts[3] if len(parts) >= 4 and parts[3] else "general").split())
    notes = " ".join((parts[4] if len(parts) >= 5 else "").split())

    conn = None
    try:
        conn = open_inv_db(db_path)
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
                """
                UPDATE items
                SET quantity = ?, unit = ?, category = ?, notes = ?, updated_at = datetime('now')
                WHERE id = ?
                """,
                (new_qty, new_unit, new_cat, new_notes, item_id),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            return f"updated: {_fmt_item(row)}"

        cur = conn.execute(
            """
            INSERT INTO items (name, category, location, quantity, unit, notes, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
            """,
            (name, category, location, qty, unit, notes),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM items WHERE id = ?", (cur.lastrowid,)).fetchone()
        return f"added: {_fmt_item(row)}"
    except Exception as e:
        return f"error: {e}"
    finally:
        if conn is not None:
            conn.close()


def _inv_use(arg, db_path=None):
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

    conn = None
    try:
        conn = open_inv_db(db_path)
        if target.startswith("#") and target[1:].isdigit():
            row = conn.execute("SELECT * FROM items WHERE id = ?", (int(target[1:]),)).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM items WHERE lower(name) = lower(?) ORDER BY id ASC LIMIT 1",
                (target,),
            ).fetchone()
            if not row:
                row = conn.execute(
                    "SELECT * FROM items WHERE lower(name) LIKE lower(?) ORDER BY id ASC LIMIT 1",
                    (f"%{target}%",),
                ).fetchone()

        if not row:
            return f"error: item not found: {target}"

        item_id = row[0]
        cur_qty = float(row[4])
        new_qty = max(0.0, cur_qty - amt)
        conn.execute(
            "UPDATE items SET quantity = ?, updated_at = datetime('now') WHERE id = ?",
            (new_qty, item_id),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
        return f"used {_fmt_qty(amt)} -> {_fmt_item(updated)}"
    except Exception as e:
        return f"error: {e}"
    finally:
        if conn is not None:
            conn.close()


def _inv_find(arg, db_path=None, limit=12):
    q = " ".join((arg or "").strip().split())
    if not q:
        return "error: usage: inv find <query>"

    raw_terms = re.findall(r"[A-Za-z0-9À-ÿ_./-]+", q)
    terms = []
    for tok in raw_terms:
        cleaned_tok = re.sub(r"[^A-Za-z0-9À-ÿ_]+", " ", tok).strip()
        for part in cleaned_tok.split():
            if len(part) >= 2 and part not in terms:
                terms.append(part)

    conn = None
    try:
        conn = open_inv_db(db_path)
        rows = []
        if terms:
            fts_q = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms[:8])
            try:
                rows = conn.execute(
                    """
                    SELECT i.*
                    FROM items_fts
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
                WHERE lower(name) LIKE lower(?)
                   OR lower(category) LIKE lower(?)
                   OR lower(location) LIKE lower(?)
                   OR lower(notes) LIKE lower(?)
                ORDER BY id DESC
                LIMIT ?
                """,
                (like_q, like_q, like_q, like_q, limit),
            ).fetchall()

        if not rows:
            return f"(no inventory matches for: {q})"
        return "\n".join(_fmt_item(r) for r in rows)[:1500]
    except Exception as e:
        return f"error: {e}"
    finally:
        if conn is not None:
            conn.close()


def _inv_list(arg="", db_path=None, limit=25):
    filt = " ".join((arg or "").strip().split())
    conn = None
    try:
        conn = open_inv_db(db_path)
        if filt:
            like_q = f"%{filt}%"
            rows = conn.execute(
                """
                SELECT * FROM items
                WHERE lower(location) LIKE lower(?) OR lower(category) LIKE lower(?)
                ORDER BY location ASC, name ASC
                LIMIT ?
                """,
                (like_q, like_q, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM items ORDER BY location ASC, name ASC LIMIT ?",
                (limit,),
            ).fetchall()

        if not rows:
            return "(inventory empty)" if not filt else f"(no items matching filter: {filt})"
        return "\n".join(_fmt_item(r) for r in rows)[:1500]
    except Exception as e:
        return f"error: {e}"
    finally:
        if conn is not None:
            conn.close()

def t_inv(arg, db_path=None):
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
        return delete_item(rest, db_path=db_path)
    return f"error: unknown inv subcommand '{sub}' (expected add, use, find, list, rm)"


def delete_item(identifier, db_path=None):
    raw = (identifier or "").strip().lstrip("#")
    if not raw:
        return "error: usage: inv rm <id_or_name>"

    conn = None
    try:
        conn = open_inv_db(db_path)
        if raw.isdigit():
            item_id = int(raw)
            row = conn.execute(
                "SELECT id, name FROM items WHERE id = ?",
                (item_id,),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT id, name FROM items WHERE lower(name) = lower(?)",
                (raw,),
            ).fetchone()

        if not row:
            return f"error: inventory item not found: {identifier}"

        item_id, name = row
        conn.execute("DELETE FROM items WHERE id = ?", (item_id,))
        conn.commit()
        return f"deleted inventory item #{item_id} ({name})"
    except Exception as e:
        return f"error: {e}"
    finally:
        if conn is not None:
            conn.close()
