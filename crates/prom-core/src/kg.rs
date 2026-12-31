//! Native SQLite Knowledge Graph (`knowledge_graph.db`) inspired by LearnHarness (`amosblomqvist/learnharness`).
//!
//! Stores concepts (`mastery`, `confidence`, spaced-repetition `next_review_ts`), prerequisites
//! (`from -> to` DAG edges), and atomic held/shaky/misconception propositions with reasoning chains.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::memory::default_data_dir;
use crate::sessions::unix_now_secs;

pub fn default_knowledge_graph_db_path() -> PathBuf {
    default_data_dir().join("knowledge_graph.db")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KgConcept {
    pub slug: String,
    pub title: String,
    pub domain: String,
    pub mastery: f64,
    pub confidence: f64,
    pub reps: i64,
    pub next_review_ts: u64,
    pub updated_ts: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KgProposition {
    pub id: i64,
    pub concept_slug: String,
    pub statement: String,
    pub status: String, // "held" | "shaky" | "misconception"
    pub reasoning_chain: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KgProbeReport {
    pub target: Option<KgConcept>,
    pub prerequisites: Vec<KgConcept>,
    pub held_propositions: Vec<KgProposition>,
    pub gaps: Vec<KgProposition>,
    pub learning_path: Vec<KgConcept>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KgStats {
    pub concepts: usize,
    pub mastered: usize,
    pub propositions: usize,
    pub edges: usize,
    pub due_now: usize,
}

fn open_kg_db(db_path: &Path) -> Result<Connection> {
    if let Some(par) = db_path.parent() {
        std::fs::create_dir_all(par)?;
    }
    let conn = Connection::open(db_path)?;
    conn.busy_timeout(std::time::Duration::from_secs(10))?;
    conn.execute_batch(
        "PRAGMA journal_mode=WAL;
         CREATE TABLE IF NOT EXISTS kg_concepts (
             slug TEXT PRIMARY KEY,
             title TEXT NOT NULL,
             domain TEXT NOT NULL DEFAULT 'general',
             mastery REAL NOT NULL DEFAULT 0.0,
             confidence REAL NOT NULL DEFAULT 0.5,
             reps INTEGER NOT NULL DEFAULT 0,
             next_review_ts INTEGER NOT NULL DEFAULT 0,
             updated_ts INTEGER NOT NULL
         );
         CREATE TABLE IF NOT EXISTS kg_edges (
             from_slug TEXT NOT NULL,
             to_slug TEXT NOT NULL,
             relation TEXT NOT NULL DEFAULT 'prerequisite',
             PRIMARY KEY (from_slug, to_slug, relation)
         );
         CREATE TABLE IF NOT EXISTS kg_propositions (
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             concept_slug TEXT NOT NULL,
             statement TEXT NOT NULL,
             status TEXT NOT NULL DEFAULT 'held',
             reasoning_chain TEXT NOT NULL DEFAULT '',
             updated_ts INTEGER NOT NULL
         );",
    )?;
    Ok(conn)
}

fn row_to_concept(row: &rusqlite::Row<'_>) -> rusqlite::Result<KgConcept> {
    Ok(KgConcept {
        slug: row.get(0)?,
        title: row.get(1)?,
        domain: row.get(2)?,
        mastery: row.get(3)?,
        confidence: row.get(4)?,
        reps: row.get(5)?,
        next_review_ts: row.get::<_, i64>(6)?.max(0) as u64,
        updated_ts: row.get::<_, i64>(7)?.max(0) as u64,
    })
}

fn clamp_unit_f64(v: f64, fallback: f64) -> f64 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { fallback }
}

pub fn kg_upsert_concept(
    db_path: &Path,
    slug: &str,
    title: &str,
    domain: &str,
    mastery: f64,
    confidence: f64,
) -> Result<()> {
    let clean_slug = slug.trim();
    if clean_slug.is_empty() {
        anyhow::bail!("knowledge graph concept slug must not be empty");
    }
    let conn = open_kg_db(db_path)?;
    let now = unix_now_secs() as i64;
    let m = clamp_unit_f64(mastery, 0.0);
    let c = clamp_unit_f64(confidence, 0.5);
    conn.execute(
        "INSERT INTO kg_concepts (slug, title, domain, mastery, confidence, reps, next_review_ts, updated_ts)
         VALUES (?1, ?2, ?3, ?4, ?5, 0, ?6, ?6)
         ON CONFLICT(slug) DO UPDATE SET
           title=excluded.title,
           domain=excluded.domain,
           mastery=excluded.mastery,
           confidence=excluded.confidence,
           updated_ts=excluded.updated_ts",
        params![clean_slug, title.trim(), domain.trim(), m, c, now],
    )?;
    Ok(())
}

pub fn kg_add_edge(db_path: &Path, from_prereq: &str, to_target: &str, relation: &str) -> Result<()> {
    let from = from_prereq.trim();
    let to = to_target.trim();
    if from.is_empty() || to.is_empty() {
        anyhow::bail!("knowledge graph edge endpoints must be non-empty");
    }
    if from == to {
        anyhow::bail!("refusing self-referential knowledge graph edge `{from} -> {to}`");
    }
    let conn = open_kg_db(db_path)?;
    let rel = if relation.trim().is_empty() { "prerequisite" } else { relation.trim() };
    conn.execute(
        "INSERT OR IGNORE INTO kg_edges (from_slug, to_slug, relation) VALUES (?1, ?2, ?3)",
        params![from, to, rel],
    )?;
    Ok(())
}

pub fn kg_add_proposition(
    db_path: &Path,
    concept_slug: &str,
    statement: &str,
    status: &str,
    reasoning_chain: &str,
) -> Result<i64> {
    let cs = concept_slug.trim();
    let stmt_txt = statement.trim();
    if cs.is_empty() || stmt_txt.is_empty() {
        anyhow::bail!("knowledge graph proposition requires non-empty concept_slug and statement");
    }
    let conn = open_kg_db(db_path)?;
    let now = unix_now_secs() as i64;
    let st = match status.trim().to_ascii_lowercase().as_str() {
        "shaky" | "misconception" => status.trim().to_ascii_lowercase(),
        _ => "held".to_string(),
    };
    conn.execute(
        "INSERT INTO kg_propositions (concept_slug, statement, status, reasoning_chain, updated_ts)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![cs, stmt_txt, st, reasoning_chain.trim(), now],
    )?;
    Ok(conn.last_insert_rowid())
}

/// FSRS-inspired spaced-repetition update for `grade` in `{again, hard, good, easy}`.
pub fn kg_record_review(db_path: &Path, slug: &str, grade: &str) -> Result<KgConcept> {
    let conn = open_kg_db(db_path)?;
    let now = unix_now_secs();
    let existing: Option<KgConcept> = conn
        .query_row(
            "SELECT slug, title, domain, mastery, confidence, reps, next_review_ts, updated_ts FROM kg_concepts WHERE slug=?1",
            params![slug.trim()],
            row_to_concept,
        )
        .optional()?;
    let mut cur = existing.unwrap_or(KgConcept {
        slug: slug.trim().to_string(),
        title: slug.trim().to_string(),
        domain: "general".into(),
        mastery: 0.2,
        confidence: 0.3,
        reps: 0,
        next_review_ts: now,
        updated_ts: now,
    });
    let (delta_m, delta_c, interval_secs): (f64, f64, u64) = match grade.trim().to_ascii_lowercase().as_str() {
        "again" | "fail" => (-0.25, -0.20, 600),
        "hard" => (0.05, 0.05, 3600 * 12),
        "easy" => (0.28, 0.22, 86400 * (3 * (cur.reps.max(1) as u64)).min(45)),
        _ => (0.16, 0.14, 86400 * (cur.reps.max(1) as u64).min(21)),
    };
    cur.mastery = (cur.mastery + delta_m).clamp(0.0, 1.0);
    cur.confidence = (cur.confidence + delta_c).clamp(0.0, 1.0);
    cur.reps = if delta_m < 0.0 { 0 } else { cur.reps + 1 };
    cur.next_review_ts = now + interval_secs;
    cur.updated_ts = now;

    conn.execute(
        "INSERT INTO kg_concepts (slug, title, domain, mastery, confidence, reps, next_review_ts, updated_ts)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
         ON CONFLICT(slug) DO UPDATE SET
           mastery=excluded.mastery,
           confidence=excluded.confidence,
           reps=excluded.reps,
           next_review_ts=excluded.next_review_ts,
           updated_ts=excluded.updated_ts",
        params![
            cur.slug,
            cur.title,
            cur.domain,
            cur.mastery,
            cur.confidence,
            cur.reps,
            cur.next_review_ts as i64,
            cur.updated_ts as i64
        ],
    )?;
    Ok(cur)
}

pub fn kg_due_reviews(db_path: &Path, now_ts: u64, limit: usize) -> Result<Vec<KgConcept>> {
    let conn = open_kg_db(db_path)?;
    let mut stmt = conn.prepare(
        "SELECT slug, title, domain, mastery, confidence, reps, next_review_ts, updated_ts
         FROM kg_concepts
         WHERE next_review_ts <= ?1
         ORDER BY mastery ASC, next_review_ts ASC
         LIMIT ?2",
    )?;
    let rows = stmt
        .query_map(params![now_ts as i64, limit as i64], row_to_concept)?
        .filter_map(Result::ok)
        .collect();
    Ok(rows)
}

/// Plan ordered prerequisite learning path from unmastered roots (`mastery < 0.75`) up to `goal_slug`.
pub fn kg_plan_path(db_path: &Path, goal_slug: &str) -> Result<Vec<KgConcept>> {
    let conn = open_kg_db(db_path)?;
    let mut concepts: HashMap<String, KgConcept> = HashMap::new();
    {
        let mut st = conn.prepare(
            "SELECT slug, title, domain, mastery, confidence, reps, next_review_ts, updated_ts FROM kg_concepts",
        )?;
        for c in st.query_map([], row_to_concept)?.flatten() {
            concepts.insert(c.slug.clone(), c);
        }
    }
    let mut prereqs: HashMap<String, Vec<String>> = HashMap::new();
    {
        let mut st = conn.prepare("SELECT from_slug, to_slug FROM kg_edges WHERE relation='prerequisite'")?;
        let mut rows = st.query([])?;
        while let Some(r) = rows.next()? {
            let from: String = r.get(0)?;
            let to: String = r.get(1)?;
            prereqs.entry(to).or_default().push(from);
        }
    }

    // BFS backward to collect ancestor prerequisites, then emit deepest-first (foundations -> goal)
    let mut visited = HashSet::new();
    let mut layers: Vec<String> = Vec::new();
    let mut q = VecDeque::new();
    q.push_back(goal_slug.trim().to_string());
    while let Some(node) = q.pop_front() {
        if !visited.insert(node.clone()) {
            continue;
        }
        layers.push(node.clone());
        if let Some(parents) = prereqs.get(&node) {
            for p in parents {
                if !visited.contains(p) {
                    q.push_back(p.clone());
                }
            }
        }
    }
    layers.reverse();
    let mut out = Vec::new();
    for slug in layers {
        if let Some(c) = concepts.get(&slug) {
            if c.mastery < 0.85 || slug == goal_slug.trim() {
                out.push(c.clone());
            }
        } else {
            out.push(KgConcept {
                slug: slug.clone(),
                title: slug,
                domain: "general".into(),
                mastery: 0.0,
                confidence: 0.0,
                reps: 0,
                next_review_ts: 0,
                updated_ts: unix_now_secs(),
            });
        }
    }
    Ok(out)
}

pub fn kg_probe_topic(db_path: &Path, goal_slug: &str) -> Result<KgProbeReport> {
    let conn = open_kg_db(db_path)?;
    let slug = goal_slug.trim();
    let target = conn
        .query_row(
            "SELECT slug, title, domain, mastery, confidence, reps, next_review_ts, updated_ts FROM kg_concepts WHERE slug=?1",
            params![slug],
            row_to_concept,
        )
        .optional()?;
    let path = kg_plan_path(db_path, slug)?;
    let prerequisites: Vec<KgConcept> = path.iter().filter(|c| c.slug != slug).cloned().collect();

    let mut held_propositions = Vec::new();
    let mut gaps = Vec::new();
    let mut st = conn.prepare(
        "SELECT id, concept_slug, statement, status, reasoning_chain FROM kg_propositions ORDER BY id DESC LIMIT 60",
    )?;
    let relevant: HashSet<String> = path.iter().map(|c| c.slug.clone()).collect();
    let rows = st.query_map([], |row| {
        Ok(KgProposition {
            id: row.get(0)?,
            concept_slug: row.get(1)?,
            statement: row.get(2)?,
            status: row.get(3)?,
            reasoning_chain: row.get(4)?,
        })
    })?;
    for prop in rows.flatten() {
        if relevant.contains(&prop.concept_slug) || prop.concept_slug == slug {
            if prop.status == "held" {
                held_propositions.push(prop);
            } else {
                gaps.push(prop);
            }
        }
    }
    Ok(KgProbeReport {
        target,
        prerequisites,
        held_propositions,
        gaps,
        learning_path: path,
    })
}

pub fn kg_stats(db_path: &Path) -> Result<KgStats> {
    let conn = open_kg_db(db_path)?;
    let now = unix_now_secs() as i64;
    let concepts: i64 = conn.query_row("SELECT COUNT(*) FROM kg_concepts", [], |r| r.get(0))?;
    let mastered: i64 = conn.query_row("SELECT COUNT(*) FROM kg_concepts WHERE mastery >= 0.80", [], |r| r.get(0))?;
    let propositions: i64 = conn.query_row("SELECT COUNT(*) FROM kg_propositions", [], |r| r.get(0))?;
    let edges: i64 = conn.query_row("SELECT COUNT(*) FROM kg_edges", [], |r| r.get(0))?;
    let due_now: i64 = conn.query_row("SELECT COUNT(*) FROM kg_concepts WHERE next_review_ts <= ?1", params![now], |r| r.get(0))?;
    Ok(KgStats {
        concepts: concepts.max(0) as usize,
        mastered: mastered.max(0) as usize,
        propositions: propositions.max(0) as usize,
        edges: edges.max(0) as usize,
        due_now: due_now.max(0) as usize,
    })
}
