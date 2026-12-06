#!/usr/bin/env python3
import hashlib
import os
import sqlite3

BASE_DIR = os.path.expanduser("~/.gintools")
MEM_PATH = os.path.join(BASE_DIR, "memory.md")
STATE_PATH = os.path.join(BASE_DIR, "state.md")
DB_PATH = os.path.join(BASE_DIR, "memory.db")


def init_db(conn):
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
        """
    )
    conn.commit()


def add_memory(conn, kind, scope, key_text, content):
    clean = " ".join(content.strip().split())
    if not clean:
        return False
    h = hashlib.sha256(f"{kind}|{scope}|{clean}".encode("utf-8")).hexdigest()
    cur = conn.execute(
        """
        INSERT OR IGNORE INTO memories (kind, scope, key_text, content, content_hash)
        VALUES (?, ?, ?, ?, ?)
        """,
        (kind, scope, key_text.strip(), clean, h),
    )
    return cur.rowcount > 0


def parse_markdown_lines(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    items = []
    heading = "general"
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if s.startswith("#"):
            heading = s.lstrip("#").strip().lower() or "general"
            continue
        if s.startswith(("- ", "* ", "+ ")):
            s = s[2:].strip()
        items.append((heading, s))
    return items


def migrate():
    os.makedirs(BASE_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    init_db(conn)

    inserted = 0
    for heading, line in parse_markdown_lines(MEM_PATH):
        kind = "plan" if any(w in heading for w in ("plan", "todo", "task")) else "fact"
        if add_memory(conn, kind, "global", heading, line):
            inserted += 1

    plan_items = []
    map_items = []
    decision_items = []

    for heading, line in parse_markdown_lines(STATE_PATH):
        if "plan" in heading or line.startswith(("[ ]", "[x]", "[X]")):
            plan_items.append(line)
            if add_memory(conn, "plan", "project", heading, line):
                inserted += 1
        elif "map" in heading or "file" in heading or ":" in line:
            map_items.append(line)
            if add_memory(conn, "file_map", "project", heading, line):
                inserted += 1
        else:
            decision_items.append(line)
            if add_memory(conn, "decision", "project", heading, line):
                inserted += 1

    conn.commit()

    if not os.path.exists(STATE_PATH) or os.path.getsize(STATE_PATH) == 0:
        plan_md = "\n".join(f"- {x}" if not x.startswith("- ") else x for x in (plan_items or ["[ ] Define current task"]))
        map_md = "\n".join(f"- {x}" if not x.startswith("- ") else x for x in (map_items or ["(none mapped yet)"]))
        dec_md = "\n".join(f"- {x}" if not x.startswith("- ") else x for x in (decision_items or ["(none yet)"]))
        template = (
            "## Active Plan\n"
            f"{plan_md}\n\n"
            "## File & Symbol Map\n"
            f"{map_md}\n\n"
            "## Key Decisions\n"
            f"{dec_md}\n"
        )
        with open(STATE_PATH, "w", encoding="utf-8") as f:
            f.write(template)

    total = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    conn.close()
    print(f"Migrated {inserted} new entries into {DB_PATH} (total stored: {total}).")
    print(f"Preserved {MEM_PATH} and {STATE_PATH}.")


if __name__ == "__main__":
    migrate()
