//! Schema-compatible SQLite FTS5 long-term memory (`memory.db`), notes (`notes.db`),
//! verified trajectory traces (`traces.db`), and project instruction discovery
//! (`PROMETHEUS.md`, `AGENTS.md`, `.prometheus/lessons.md`, `.prometheus/prompts/<phase>.md`).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::Result;
use rusqlite::{Connection, OpenFlags, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub fn default_data_dir() -> PathBuf {
    if let Ok(p) = std::env::var("PROM_DATA_DIR")
        && !p.trim().is_empty()
    {
        return PathBuf::from(p.trim());
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        let h = PathBuf::from(home.trim());
        let legacy = h.join(".gintools/data");
        if legacy.is_dir() {
            return legacy;
        }
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
            && !xdg.trim().is_empty()
        {
            return PathBuf::from(xdg.trim()).join("prometheus");
        }
        return h.join(".local/share/prometheus");
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg.trim()).join("prometheus");
    }
    PathBuf::from("data")
}

pub fn default_memory_db_path() -> PathBuf {
    default_data_dir().join("memory.db")
}

pub fn default_notes_db_path() -> PathBuf {
    default_data_dir().join("notes.db")
}

pub fn default_traces_db_path() -> PathBuf {
    if let Ok(env_p) = std::env::var("GIN_TRACES_DB")
        && !env_p.trim().is_empty()
    {
        return PathBuf::from(env_p.trim());
    }
    default_data_dir().join("traces.db")
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

// --------------------------------------------------------------------------- Memory DB (FTS5)

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub id: i64,
    pub kind: String,
    pub scope: String,
    pub key_text: String,
    pub content: String,
    pub content_hash: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolPatternEntry {
    pub tool: String,
    pub outcome: String,
    pub signature: String,
    pub created_at: String,
    pub count: i64,
}

pub fn open_memory_db(path: &Path) -> Result<Connection> {
    if let Some(par) = path.parent() {
        std::fs::create_dir_all(par)?;
    }
    let conn = Connection::open(path)?;
    conn.busy_timeout(std::time::Duration::from_secs(10))?;
    conn.execute_batch(
        r#"
        PRAGMA journal_mode=WAL;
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
            kind, scope, key_text, content,
            content='memories', content_rowid='id'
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
            outcome TEXT NOT NULL,
            signature TEXT,
            created_at TEXT DEFAULT (datetime('now')),
            count INTEGER DEFAULT 1
        );
        CREATE INDEX IF NOT EXISTS idx_tool_patterns_tool ON tool_patterns(tool);
        CREATE INDEX IF NOT EXISTS idx_tool_patterns_outcome ON tool_patterns(outcome);
        CREATE INDEX IF NOT EXISTS idx_tool_patterns_signature ON tool_patterns(signature);
        CREATE TABLE IF NOT EXISTS consolidation_state (
            source_table    TEXT NOT NULL,
            source_id       INTEGER NOT NULL,
            source_hash     TEXT NOT NULL DEFAULT '',
            consolidated_at TEXT NOT NULL DEFAULT (datetime('now')),
            PRIMARY KEY (source_table, source_id)
        );
        "#,
    )?;
    Ok(conn)
}

pub fn remember(
    db_path: &Path,
    kind: &str,
    scope: &str,
    key_text: &str,
    content: &str,
) -> Result<i64> {
    let clean = content.trim();
    if clean.is_empty() {
        anyhow::bail!("memory content must not be empty");
    }
    let conn = open_memory_db(db_path)?;
    let chash = sha256_hex(clean.as_bytes());
    conn.execute(
        r#"
        INSERT INTO memories(kind, scope, key_text, content, content_hash, updated_at)
        VALUES (?1, ?2, ?3, ?4, ?5, datetime('now'))
        ON CONFLICT(content_hash) DO UPDATE SET
            kind = excluded.kind,
            scope = excluded.scope,
            key_text = excluded.key_text,
            updated_at = datetime('now')
        "#,
        params![
            if kind.trim().is_empty() { "fact" } else { kind.trim() },
            if scope.trim().is_empty() { "global" } else { scope.trim() },
            key_text.trim(),
            clean,
            chash
        ],
    )?;
    let id: i64 = conn.query_row(
        "SELECT id FROM memories WHERE content_hash = ?1",
        params![chash],
        |r| r.get(0),
    )?;
    Ok(id)
}

fn sanitize_fts_query(raw: &str) -> String {
    let tokens: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| t.len() >= 2)
        .take(8)
        .map(|t| format!("\"{t}\""))
        .collect();
    tokens.join(" OR ")
}

pub fn recall(db_path: &Path, query: &str, scope: Option<&str>, limit: usize) -> Result<Vec<MemoryEntry>> {
    if !db_path.is_file() {
        return Ok(Vec::new());
    }
    let conn = open_memory_db(db_path)?;
    let lim = limit.clamp(1, 50) as i64;
    let fts_q = sanitize_fts_query(query);
    let mut out = Vec::new();
    if !fts_q.is_empty() {
        let sql = if scope.is_some() {
            "SELECT m.id, m.kind, m.scope, m.key_text, m.content, m.content_hash, m.updated_at
             FROM memories_fts f JOIN memories m ON m.id = f.rowid
             WHERE memories_fts MATCH ?1 AND (m.scope = ?2 OR m.scope = 'global')
             ORDER BY (bm25(memories_fts) - MAX(0.0, 1.0 - (julianday('now') - julianday(m.updated_at)) / 30.0) * 0.5), m.id DESC LIMIT ?3"
        } else {
            "SELECT m.id, m.kind, m.scope, m.key_text, m.content, m.content_hash, m.updated_at
             FROM memories_fts f JOIN memories m ON m.id = f.rowid
             WHERE memories_fts MATCH ?1
             ORDER BY (bm25(memories_fts) - MAX(0.0, 1.0 - (julianday('now') - julianday(m.updated_at)) / 30.0) * 0.5), m.id DESC LIMIT ?2"
        };
        let mapped = if let Some(sc) = scope {
            let mut stmt = conn.prepare(sql)?;
            let rows = stmt.query_map(params![fts_q, sc, lim], map_mem_row)?;
            rows.flatten().collect::<Vec<_>>()
        } else {
            let mut stmt = conn.prepare(sql)?;
            let rows = stmt.query_map(params![fts_q, lim], map_mem_row)?;
            rows.flatten().collect::<Vec<_>>()
        };
        out = mapped;
    }
    if out.is_empty() && !query.trim().is_empty() {
        let like = format!("%{}%", query.trim());
        let mut stmt = conn.prepare(
            "SELECT id, kind, scope, key_text, content, content_hash, updated_at
             FROM memories WHERE content LIKE ?1 OR key_text LIKE ?1
             ORDER BY id DESC LIMIT ?2",
        )?;
        out = stmt.query_map(params![like, lim], map_mem_row)?.flatten().collect();
    }
    Ok(out)
}

pub fn list_recent_memories(db_path: &Path, limit: usize) -> Result<Vec<MemoryEntry>> {
    if !db_path.is_file() {
        return Ok(Vec::new());
    }
    let conn = open_memory_db(db_path)?;
    let mut stmt = conn.prepare(
        "SELECT id, kind, scope, key_text, content, content_hash, updated_at FROM memories ORDER BY id DESC LIMIT ?1",
    )?;
    let rows = stmt.query_map(params![limit.clamp(1, 100) as i64], map_mem_row)?;
    Ok(rows.flatten().collect())
}

pub fn forget_memory(db_path: &Path, id_or_query: &str) -> Result<usize> {
    if !db_path.is_file() {
        return Ok(0);
    }
    let conn = open_memory_db(db_path)?;
    let t = id_or_query.trim();
    if let Ok(id) = t.parse::<i64>() {
        return Ok(conn.execute("DELETE FROM memories WHERE id = ?1", params![id])?);
    }
    if t.is_empty() {
        return Ok(0);
    }
    let like = format!("%{t}%");
    Ok(conn.execute(
        "DELETE FROM memories WHERE content LIKE ?1 OR key_text LIKE ?1",
        params![like],
    )?)
}

/// Remove ephemeral memories older than `older_than_days` while preserving permanent `keep_kinds`.
pub fn prune_stale_memories(db_path: &Path, older_than_days: i64, keep_kinds: &[&str]) -> Result<usize> {
    if !db_path.is_file() || older_than_days < 0 {
        return Ok(0);
    }
    let conn = open_memory_db(db_path)?;
    let mut stmt = conn.prepare(
        "SELECT id, kind FROM memories WHERE (julianday('now') - julianday(updated_at)) >= ?1",
    )?;
    let candidates: Vec<(i64, String)> = stmt
        .query_map(params![older_than_days as f64], |r| Ok((r.get(0)?, r.get(1)?)))?
        .flatten()
        .collect();
    let mut removed = 0usize;
    for (id, kind) in candidates {
        if !keep_kinds.iter().any(|k| k.eq_ignore_ascii_case(kind.trim())) {
            removed += conn.execute("DELETE FROM memories WHERE id = ?1", params![id])?;
        }
    }
    Ok(removed)
}

/// Run SQLite quick integrity check and rebuild the FTS5 index from `memories` (`codex #69968`).
pub fn verify_and_rebuild_fts(db_path: &Path) -> Result<String> {
    if !db_path.is_file() {
        return Ok("memory.db not created yet (0 rows)".into());
    }
    let mut conn = open_memory_db(db_path)?;
    let qc: String = conn
        .query_row("PRAGMA quick_check", [], |r| r.get(0))
        .unwrap_or_else(|e| format!("err:{e}"));
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    tx.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')", [])?;
    tx.commit()?;
    let rows = memory_count(db_path);
    Ok(format!("quick_check={qc} | FTS5 rebuilt cleanly ({rows} memories)"))
}

pub fn memory_count(db_path: &Path) -> usize {
    if !db_path.is_file() {
        return 0;
    }
    open_memory_db(db_path)
        .ok()
        .and_then(|c| c.query_row("SELECT COUNT(*) FROM memories", [], |r| r.get::<_, i64>(0)).ok())
        .map(|n| n.max(0) as usize)
        .unwrap_or(0)
}

pub fn track_tool_outcome(db_path: &Path, tool: &str, outcome: &str, signature: &str) -> Result<()> {
    let conn = open_memory_db(db_path)?;
    let sig: String = signature.chars().take(180).collect();
    let updated = conn.execute(
        "UPDATE tool_patterns SET count = count + 1, created_at = datetime('now')
         WHERE tool = ?1 AND outcome = ?2 AND signature = ?3",
        params![tool, outcome, sig],
    )?;
    if updated == 0 {
        conn.execute(
            "INSERT INTO tool_patterns(tool, outcome, signature, count) VALUES (?1, ?2, ?3, 1)",
            params![tool, outcome, sig],
        )?;
    }
    let _ = conn.execute(
        "DELETE FROM tool_patterns WHERE id NOT IN (SELECT id FROM tool_patterns ORDER BY id DESC LIMIT 3000)",
        [],
    );
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolUsageSummary {
    pub tool: String,
    pub ok_count: i64,
    pub fail_count: i64,
}

/// Aggregate per-tool ok/fail counts and top recent failure signatures from `memory.db`.
pub fn get_tool_analytics(
    db_path: &Path,
    limit: usize,
) -> (Vec<ToolUsageSummary>, Vec<ToolPatternEntry>, usize) {
    let total_memories = memory_count(db_path);
    let Ok(conn) = open_memory_db(db_path) else {
        return (Vec::new(), Vec::new(), total_memories);
    };
    let mut tools = Vec::new();
    if let Ok(mut stmt) = conn.prepare(
        "SELECT tool,
                COALESCE(SUM(CASE WHEN outcome = 'ok' THEN count ELSE 0 END), 0) AS ok_cnt,
                COALESCE(SUM(CASE WHEN outcome != 'ok' THEN count ELSE 0 END), 0) AS fail_cnt
         FROM tool_patterns
         GROUP BY tool
         ORDER BY (ok_cnt + fail_cnt) DESC
         LIMIT ?1",
    ) && let Ok(rows) = stmt.query_map(params![limit.clamp(1, 30) as i64], |r| {
        Ok(ToolUsageSummary {
            tool: r.get(0)?,
            ok_count: r.get(1)?,
            fail_count: r.get(2)?,
        })
    }) {
        tools = rows.flatten().collect();
    }
    let warnings = get_pattern_warnings(db_path, limit.min(10));
    (tools, warnings, total_memories)
}

pub fn get_pattern_warnings(db_path: &Path, limit: usize) -> Vec<ToolPatternEntry> {
    let Ok(conn) = open_memory_db(db_path) else {
        return Vec::new();
    };
    let Ok(mut stmt) = conn.prepare(
        "SELECT tool, outcome, COALESCE(signature,''), COALESCE(created_at,''), COALESCE(count,1)
         FROM tool_patterns WHERE outcome = 'fail' ORDER BY count DESC, id DESC LIMIT ?1",
    ) else {
        return Vec::new();
    };
    let Ok(rows) = stmt.query_map(params![limit.clamp(1, 20) as i64], |r| {
        Ok(ToolPatternEntry {
            tool: r.get(0)?,
            outcome: r.get(1)?,
            signature: r.get(2)?,
            created_at: r.get(3)?,
            count: r.get(4)?,
        })
    }) else {
        return Vec::new();
    };
    rows.flatten().collect()
}

fn map_mem_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<MemoryEntry> {
    Ok(MemoryEntry {
        id: r.get(0)?,
        kind: r.get(1)?,
        scope: r.get(2)?,
        key_text: r.get(3)?,
        content: r.get(4)?,
        content_hash: r.get(5)?,
        updated_at: r.get(6)?,
    })
}

// --------------------------------------------------------------------------- Notes DB (FTS5)

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteEntry {
    pub id: i64,
    pub slug: String,
    pub title: String,
    pub path: String,
    pub body: String,
    pub updated_at: String,
}

pub fn open_notes_db(path: &Path) -> Result<Connection> {
    if let Some(par) = path.parent() {
        std::fs::create_dir_all(par)?;
    }
    let conn = Connection::open(path)?;
    conn.busy_timeout(std::time::Duration::from_secs(10))?;
    conn.execute_batch(
        r#"
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            slug TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            path TEXT NOT NULL,
            body TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
            slug, title, body,
            content='notes', content_rowid='id'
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
        "#,
    )?;
    Ok(conn)
}

/// Reject traversal, separator, NUL, or control characters in markdown note slugs (`ChatDev#638`).
pub fn validate_note_slug(raw: &str) -> Result<String> {
    let s = raw.trim();
    if s.is_empty()
        || s.contains('\0')
        || s.contains(['/', '\\'])
        || s.contains("..")
        || s.chars().any(|c| c.is_control())
        || Path::new(s).components().any(|c| !matches!(c, std::path::Component::Normal(_)))
    {
        anyhow::bail!("invalid note slug '{raw}'");
    }
    Ok(s.to_string())
}

pub fn upsert_note(db_path: &Path, slug: &str, title: &str, file_path: &str, body: &str) -> Result<()> {
    let clean_slug = validate_note_slug(slug)?;
    let conn = open_notes_db(db_path)?;
    conn.execute(
        r#"
        INSERT INTO notes(slug, title, path, body, updated_at)
        VALUES (?1, ?2, ?3, ?4, datetime('now'))
        ON CONFLICT(slug) DO UPDATE SET
            title = excluded.title,
            path = excluded.path,
            body = excluded.body,
            updated_at = datetime('now')
        "#,
        params![clean_slug, title.trim(), file_path, body],
    )?;
    Ok(())
}

pub fn find_notes(db_path: &Path, query: &str, limit: usize) -> Result<Vec<NoteEntry>> {
    if !db_path.is_file() {
        return Ok(Vec::new());
    }
    let conn = open_notes_db(db_path)?;
    let lim = limit.clamp(1, 50) as i64;
    let fts_q = sanitize_fts_query(query);
    let mut out = Vec::new();
    if !fts_q.is_empty() {
        let mut stmt = conn.prepare(
            "SELECT n.id, n.slug, n.title, n.path, n.body, n.updated_at
             FROM notes_fts f JOIN notes n ON n.id = f.rowid
             WHERE notes_fts MATCH ?1 ORDER BY bm25(notes_fts), n.id DESC LIMIT ?2",
        )?;
        out = stmt.query_map(params![fts_q, lim], map_note_row)?.flatten().collect();
    }
    if out.is_empty() {
        if query.trim().is_empty() {
            let mut stmt = conn.prepare(
                "SELECT id, slug, title, path, body, updated_at FROM notes ORDER BY updated_at DESC, id DESC LIMIT ?1",
            )?;
            out = stmt.query_map(params![lim], map_note_row)?.flatten().collect();
        } else {
            let like = format!("%{}%", query.trim());
            let mut stmt = conn.prepare(
                "SELECT id, slug, title, path, body, updated_at FROM notes
                 WHERE slug LIKE ?1 OR title LIKE ?1 OR body LIKE ?1 ORDER BY id DESC LIMIT ?2",
            )?;
            out = stmt.query_map(params![like, lim], map_note_row)?.flatten().collect();
        }
    }
    Ok(out)
}

pub fn read_note(db_path: &Path, slug: &str) -> Result<Option<NoteEntry>> {
    if !db_path.is_file() {
        return Ok(None);
    }
    let conn = open_notes_db(db_path)?;
    let mut stmt = conn.prepare(
        "SELECT id, slug, title, path, body, updated_at FROM notes WHERE slug = ?1 LIMIT 1",
    )?;
    let mut rows = stmt.query_map(params![slug.trim()], map_note_row)?;
    Ok(rows.next().and_then(|r| r.ok()))
}

pub fn delete_note(db_path: &Path, slug: &str) -> Result<usize> {
    if !db_path.is_file() {
        return Ok(0);
    }
    let conn = open_notes_db(db_path)?;
    Ok(conn.execute("DELETE FROM notes WHERE slug = ?1", params![slug.trim()])?)
}

pub fn notes_count(db_path: &Path) -> usize {
    if !db_path.is_file() {
        return 0;
    }
    open_notes_db(db_path)
        .ok()
        .and_then(|c| c.query_row("SELECT COUNT(*) FROM notes", [], |r| r.get::<_, i64>(0)).ok())
        .map(|n| n.max(0) as usize)
        .unwrap_or(0)
}

fn map_note_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<NoteEntry> {
    Ok(NoteEntry {
        id: r.get(0)?,
        slug: r.get(1)?,
        title: r.get(2)?,
        path: r.get(3)?,
        body: r.get(4)?,
        updated_at: r.get(5)?,
    })
}

// --------------------------------------------------------------------------- Verified Trajectories

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryEntry {
    pub id: i64,
    pub trace_hash: String,
    pub problem: String,
    pub diagnosis: String,
    pub final_fix: String,
    pub timestamp: String,
}

/// Read unconsolidated verified trajectories strictly read-only from `traces_db`.
pub fn load_unconsolidated_trajectories(
    traces_db: &Path,
    memory_db: &Path,
    limit: usize,
) -> Result<Vec<TrajectoryEntry>> {
    if !traces_db.is_file() {
        return Ok(Vec::new());
    }
    let t_conn = Connection::open_with_flags(
        traces_db,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    let _ = t_conn.busy_timeout(std::time::Duration::from_secs(10));
    let mut done_ids: HashSet<i64> = HashSet::new();
    if memory_db.is_file() {
        let m_conn = open_memory_db(memory_db)?;
        if let Ok(mut st) = m_conn.prepare(
            "SELECT source_id FROM consolidation_state WHERE source_table = 'verified_trajectories'",
        ) {
            for id in st.query_map([], |r| r.get::<_, i64>(0))?.flatten() {
                done_ids.insert(id);
            }
        }
    }
    let mut stmt = t_conn.prepare(
        "SELECT id, COALESCE(trace_hash,''), problem, COALESCE(diagnosis,''), final_fix, COALESCE(timestamp,'')
         FROM verified_trajectories WHERE verified = 1 ORDER BY id DESC LIMIT ?1",
    )?;
    let mut out = Vec::new();
    for row in stmt.query_map(params![(limit * 3).max(20) as i64], |r| {
        Ok(TrajectoryEntry {
            id: r.get(0)?,
            trace_hash: r.get(1)?,
            problem: r.get(2)?,
            diagnosis: r.get(3)?,
            final_fix: r.get(4)?,
            timestamp: r.get(5)?,
        })
    })? {
        if let Ok(t) = row
            && !done_ids.contains(&t.id)
        {
            out.push(t);
            if out.len() >= limit {
                break;
            }
        }
    }
    Ok(out)
}

pub fn mark_trajectory_consolidated(memory_db: &Path, id: i64, hash: &str) -> Result<()> {
    let conn = open_memory_db(memory_db)?;
    conn.execute(
        "INSERT OR IGNORE INTO consolidation_state(source_table, source_id, source_hash) VALUES ('verified_trajectories', ?1, ?2)",
        params![id, hash],
    )?;
    Ok(())
}

// --------------------------------------------------------------------------- Project Instructions & Phase Overrides

const INSTRUCTION_FILENAMES: &[&str] = &[
    "PROMETHEUS.md",
    "AGENTS.md",
    ".prometheus/instructions.md",
    ".prometheus/lessons.md",
];

/// Discover `PROMETHEUS.md` / `AGENTS.md` / `.prometheus/instructions.md` / `.prometheus/lessons.md`
/// up to 3 ancestor levels (stopping at `.git`), bounded to `max_chars`.
pub fn load_project_instructions(cwd: &Path, max_chars: usize) -> String {
    let Ok(start) = cwd.canonicalize() else {
        return String::new();
    };
    let mut dirs = Vec::new();
    let mut cur = start;
    for _ in 0..3 {
        let has_git = cur.join(".git").exists();
        dirs.push(cur.clone());
        if has_git {
            break;
        }
        let Some(par) = cur.parent() else { break };
        if par == cur {
            break;
        }
        cur = par.to_path_buf();
    }

    let mut seen = HashSet::new();
    let mut blocks = Vec::new();
    let mut used = 0usize;
    for d in dirs {
        for rel in INSTRUCTION_FILENAMES {
            let fp = d.join(rel);
            let Ok(res) = fp.canonicalize() else { continue };
            if !seen.insert(res) || !fp.is_file() {
                continue;
            }
            let Ok(txt) = std::fs::read_to_string(&fp) else { continue };
            let trimmed = txt.trim();
            if trimmed.is_empty() {
                continue;
            }
            let room = max_chars.saturating_sub(used);
            if room <= 80 {
                break;
            }
            let snippet: String = trimmed.chars().take(room.saturating_sub(rel.len() + 6)).collect();
            let block = format!("[{rel}]\n{snippet}");
            used += block.len() + 1;
            blocks.push(block);
        }
    }
    blocks.join("\n\n")
}

/// Append a unique concise lesson bullet (`<= 220` chars, cap `12`) to `<cwd>/.prometheus/lessons.md`.
pub fn record_project_lesson(cwd: &Path, lesson: &str) -> Result<bool> {
    let clean: String = lesson
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_start_matches(['-', ' '])
        .chars()
        .take(220)
        .collect();
    if clean.is_empty() {
        return Ok(false);
    }
    let target = cwd.join(".prometheus/lessons.md");
    let mut existing: Vec<String> = Vec::new();
    if let Ok(raw) = std::fs::read_to_string(&target) {
        for ln in raw.lines() {
            let s = ln.trim();
            if s.starts_with("- ") {
                existing.push(s.to_string());
            }
        }
    }
    let bullet = format!("- {clean}");
    if existing.contains(&bullet) {
        return Ok(false);
    }
    existing.push(bullet);
    if existing.len() > 12 {
        let drop_n = existing.len() - 12;
        existing.drain(..drop_n);
    }
    if let Some(par) = target.parent() {
        std::fs::create_dir_all(par)?;
    }
    std::fs::write(&target, format!("# Auto-Learned Project Lessons\n{}\n", existing.join("\n")))?;
    Ok(true)
}

pub fn load_phase_prompt_override(phase: &str, cwd: &Path) -> String {
    let target = cwd.join(format!(".prometheus/prompts/{phase}.md"));
    std::fs::read_to_string(target)
        .map(|s| s.trim().chars().take(2000).collect())
        .unwrap_or_default()
}

/// Append a verified trajectory episode (`verified = 1`) into `traces.db`.
pub fn record_verified_trajectory(
    traces_db: &Path,
    problem: &str,
    diagnosis: &str,
    final_fix: &str,
    repo_context: &str,
) -> Result<i64> {
    if let Some(par) = traces_db.parent() {
        std::fs::create_dir_all(par)?;
    }
    let conn = Connection::open(traces_db)?;
    conn.busy_timeout(std::time::Duration::from_secs(10))?;
    conn.execute_batch(
        r#"
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS verified_trajectories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT DEFAULT (datetime('now')),
            trace_hash TEXT,
            problem TEXT NOT NULL,
            diagnosis TEXT DEFAULT '',
            final_fix TEXT NOT NULL,
            repo_context TEXT DEFAULT '',
            verified INTEGER DEFAULT 1
        );
        "#,
    )?;
    let thash = sha256_hex(format!("{problem}|{final_fix}").as_bytes());
    conn.execute(
        "INSERT INTO verified_trajectories(trace_hash, problem, diagnosis, final_fix, repo_context, verified)
         VALUES (?1, ?2, ?3, ?4, ?5, 1)",
        params![thash, problem.trim(), diagnosis.trim(), final_fix.trim(), repo_context.trim()],
    )?;
    Ok(conn.last_insert_rowid())
}

// --------------------------------------------------------------------------- Inventory DB

pub fn default_inventory_db_path() -> PathBuf {
    default_data_dir().join("inventory.db")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InventoryEntry {
    pub key: String,
    pub category: String,
    pub value: String,
    pub updated_at: String,
}

pub fn open_inventory_db(path: &Path) -> Result<Connection> {
    if let Some(par) = path.parent() {
        std::fs::create_dir_all(par)?;
    }
    let conn = Connection::open(path)?;
    conn.busy_timeout(std::time::Duration::from_secs(10))?;
    conn.execute_batch(
        r#"
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS inventory (
            key TEXT PRIMARY KEY,
            category TEXT NOT NULL DEFAULT 'general',
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        "#,
    )?;
    Ok(conn)
}

pub fn inventory_put(db_path: &Path, key: &str, category: &str, value: &str) -> Result<()> {
    let k = key.trim();
    if k.is_empty() {
        anyhow::bail!("inventory key must not be empty");
    }
    let conn = open_inventory_db(db_path)?;
    let cat = if category.trim().is_empty() { "general" } else { category.trim() };
    conn.execute(
        "INSERT INTO inventory(key, category, value, updated_at)
         VALUES (?1, ?2, ?3, datetime('now'))
         ON CONFLICT(key) DO UPDATE SET
            category = excluded.category,
            value = excluded.value,
            updated_at = datetime('now')",
        params![k, cat, value.trim()],
    )?;
    Ok(())
}

pub fn inventory_get(db_path: &Path, key: &str) -> Result<Option<InventoryEntry>> {
    if !db_path.is_file() {
        return Ok(None);
    }
    let conn = open_inventory_db(db_path)?;
    let mut stmt = conn.prepare("SELECT key, category, value, updated_at FROM inventory WHERE key = ?1")?;
    let mut rows = stmt.query_map(params![key.trim()], |r| {
        Ok(InventoryEntry {
            key: r.get(0)?,
            category: r.get(1)?,
            value: r.get(2)?,
            updated_at: r.get(3)?,
        })
    })?;
    Ok(rows.next().transpose()?)
}

pub fn inventory_find(db_path: &Path, query: &str, limit: usize) -> Result<Vec<InventoryEntry>> {
    if !db_path.is_file() {
        return Ok(Vec::new());
    }
    let conn = open_inventory_db(db_path)?;
    let lim = limit.clamp(1, 50) as i64;
    let like = format!("%{}%", query.trim());
    let mut stmt = conn.prepare(
        "SELECT key, category, value, updated_at FROM inventory
         WHERE key LIKE ?1 OR category LIKE ?1 OR value LIKE ?1
         ORDER BY updated_at DESC LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![like, lim], |r| {
        Ok(InventoryEntry {
            key: r.get(0)?,
            category: r.get(1)?,
            value: r.get(2)?,
            updated_at: r.get(3)?,
        })
    })?;
    Ok(rows.flatten().collect())
}

pub fn inventory_rm(db_path: &Path, key: &str) -> Result<usize> {
    if !db_path.is_file() {
        return Ok(0);
    }
    let conn = open_inventory_db(db_path)?;
    Ok(conn.execute("DELETE FROM inventory WHERE key = ?1", params![key.trim()])?)
}

pub fn inventory_count(db_path: &Path) -> usize {
    if !db_path.is_file() {
        return 0;
    }
    open_inventory_db(db_path)
        .ok()
        .and_then(|c| c.query_row("SELECT COUNT(*) FROM inventory", [], |r| r.get::<_, i64>(0)).ok())
        .map(|n| n.max(0) as usize)
        .unwrap_or(0)
}
