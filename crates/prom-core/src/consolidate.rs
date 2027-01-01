//! Offline memory & verified trajectory consolidation primitives.
//!
//! Strictly local-only: only loopback `http://127.0.0.1:...` or `http://localhost:...`
//! endpoints may receive memory/trajectory data during consolidation.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::memory::{
    MemoryEntry, TrajectoryEntry, load_unconsolidated_trajectories, open_memory_db,
    record_project_lesson, sha256_hex,
};

pub const DEFAULT_CONSOLIDATION_LIMIT: usize = 12;
pub const MAX_LESSON_CHARS: usize = 220;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ConsolidationLessonCandidate {
    #[serde(default)]
    pub repo: String,
    pub lesson: String,
    #[serde(default)]
    pub source_ids: Vec<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ConsolidationMergeProposal {
    pub keep_id: i64,
    pub drop_ids: Vec<i64>,
    #[serde(default)]
    pub merged_kind: String,
    #[serde(default)]
    pub merged_key: String,
    pub merged_content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ConsolidationPlan {
    #[serde(default)]
    pub lesson_candidates: Vec<ConsolidationLessonCandidate>,
    #[serde(default)]
    pub memory_merges: Vec<ConsolidationMergeProposal>,
}

#[derive(Debug, Clone, Default)]
pub struct ConsolidationReport {
    pub new_trajectories: usize,
    pub lessons_added: usize,
    pub lessons_skipped_cap: usize,
    pub memories_merged: usize,
    pub dry_run: bool,
    pub llm_called: bool,
    pub proposed_lessons: Vec<String>,
    pub notes: Vec<String>,
}

impl ConsolidationReport {
    pub fn format_summary(&self) -> String {
        let tag = if self.dry_run {
            "[consolidate dry-run]"
        } else {
            "[consolidate]"
        };
        let mut lines = vec![format!(
            "{tag} new_trajectories={} | lessons_added={} | lessons_skipped_cap={} | memories_merged={} | llm_called={}",
            self.new_trajectories,
            self.lessons_added,
            self.lessons_skipped_cap,
            self.memories_merged,
            self.llm_called,
        )];
        for n in &self.notes {
            lines.push(format!("  note: {n}"));
        }
        for l in &self.proposed_lessons {
            lines.push(format!("  + - {l}"));
        }
        lines.join("\n")
    }
}

/// Reject any non-loopback endpoint so private memories/traces never leave the host.
pub fn is_local_endpoint_url(url: &str) -> bool {
    let trimmed = url.trim().to_ascii_lowercase();
    let Some(rest) = trimmed.strip_prefix("http://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    let host = if let Some(after_lb) = authority.strip_prefix('[') {
        let Some(end_rb) = after_lb.find(']') else {
            return false;
        };
        &authority[..=end_rb + 1]
    } else {
        authority.split(':').next().unwrap_or("")
    };
    matches!(host, "127.0.0.1" | "localhost" | "[::1]")
}

/// Collect unconsolidated verified trajectories (RO) and near-duplicate memories.
pub fn collect_consolidation_inputs(
    traces_db: &Path,
    memory_db: &Path,
    limit: usize,
) -> Result<(Vec<TrajectoryEntry>, Vec<MemoryEntry>)> {
    let trajectories = load_unconsolidated_trajectories(traces_db, memory_db, limit)?;
    let mut mems = Vec::new();
    if memory_db.is_file() {
        let conn = open_memory_db(memory_db)?;
        let mut stmt = conn.prepare(
            "SELECT id, kind, scope, key_text, content, content_hash, updated_at
             FROM memories ORDER BY id ASC LIMIT 250",
        )?;
        mems = stmt
            .query_map([], |r| {
                Ok(MemoryEntry {
                    id: r.get(0)?,
                    kind: r.get(1)?,
                    scope: r.get(2)?,
                    key_text: r.get(3)?,
                    content: r.get(4)?,
                    content_hash: r.get(5)?,
                    updated_at: r.get(6)?,
                })
            })?
            .flatten()
            .collect();
    }
    Ok((trajectories, mems))
}

/// Deterministic normalized-duplicate collapse (runs even without calling LLM).
pub fn deterministic_duplicate_merges(memories: &[MemoryEntry]) -> Vec<ConsolidationMergeProposal> {
    let mut buckets: HashMap<(String, String, String), Vec<&MemoryEntry>> = HashMap::new();
    for m in memories {
        let norm: String = m
            .content
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        let norm = norm.trim_matches(|c: char| " .;,\"'".contains(c)).to_string();
        if norm.is_empty() {
            continue;
        }
        let k = (
            m.kind.trim().to_ascii_lowercase(),
            m.scope.trim().to_ascii_lowercase(),
            norm,
        );
        buckets.entry(k).or_default().push(m);
    }
    let mut merges = Vec::new();
    for mut grp in buckets.into_values() {
        if grp.len() < 2 {
            continue;
        }
        grp.sort_by_key(|m| (m.key_text.trim().is_empty(), std::cmp::Reverse(m.content.len()), m.id));
        let keep = grp[0];
        let drop_ids: Vec<i64> = grp[1..].iter().map(|m| m.id).filter(|id| *id != keep.id).collect();
        if drop_ids.is_empty() {
            continue;
        }
        merges.push(ConsolidationMergeProposal {
            keep_id: keep.id,
            drop_ids,
            merged_kind: keep.kind.clone(),
            merged_key: keep.key_text.clone(),
            merged_content: keep.content.split_whitespace().collect::<Vec<_>>().join(" "),
        });
    }
    merges
}

/// Build strict JSON-mode consolidation prompt for local `:8080` LLM.
pub fn build_consolidation_prompt(trajectories: &[TrajectoryEntry], memories: &[MemoryEntry]) -> String {
    let mut p = String::from(
        "You are consolidating verified engineering trajectories and stored memories.\n\
         Return ONLY valid JSON with keys `lesson_candidates` ([{\"lesson\":\"...\",\"source_ids\":[...]}]) \
         and `memory_merges` ([{\"keep_id\":1,\"drop_ids\":[2],\"merged_kind\":\"fact\",\"merged_key\":\"\",\"merged_content\":\"...\"}]).\n\
         Lessons must be <= 200 chars, actionable, non-secret, and generalizable.\n\n",
    );
    if !trajectories.is_empty() {
        p.push_str("## Unconsolidated Verified Trajectories\n");
        for t in trajectories.iter().take(12) {
            let prob: String = t.problem.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(240).collect();
            let fix: String = t.final_fix.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(240).collect();
            p.push_str(&format!("- id={} problem={prob:?} fix={fix:?}\n", t.id));
        }
        p.push('\n');
    }
    if memories.len() >= 2 {
        p.push_str("## Candidate Duplicate Memories\n");
        for m in memories.iter().take(40) {
            let txt: String = m.content.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(200).collect();
            p.push_str(&format!("- id={} [{}|{}] key={:?} content={txt:?}\n", m.id, m.kind, m.scope, m.key_text));
        }
    }
    p
}

/// Extract `ConsolidationPlan` from a raw model response (tolerates ```json fences).
pub fn parse_consolidation_plan(raw: &str) -> Result<ConsolidationPlan> {
    let trimmed = raw.trim();
    let json_slice = if let Some(s) = trimmed.find('{')
        && let Some(e) = trimmed.rfind('}')
        && e >= s
    {
        &trimmed[s..=e]
    } else {
        trimmed
    };
    Ok(serde_json::from_str::<ConsolidationPlan>(json_slice)?)
}

/// Apply validated lessons and memory merges atomically; marks trajectories consolidated.
pub fn apply_consolidation_plan(
    memory_db: &Path,
    cwd: &Path,
    trajectories: &[TrajectoryEntry],
    memories: &[MemoryEntry],
    plan: &ConsolidationPlan,
    dry_run: bool,
    llm_called: bool,
) -> Result<ConsolidationReport> {
    let mut report = ConsolidationReport {
        new_trajectories: trajectories.len(),
        dry_run,
        llm_called,
        ..Default::default()
    };

    // Merge deterministic duplicate proposals + LLM proposals cleanly
    let mut all_merges = deterministic_duplicate_merges(memories);
    all_merges.extend(plan.memory_merges.iter().cloned());

    let valid_ids: HashSet<i64> = memories.iter().map(|m| m.id).collect();
    let mut used: HashSet<i64> = HashSet::new();
    let mut clean_merges: Vec<ConsolidationMergeProposal> = Vec::new();
    for mg in all_merges {
        if !valid_ids.contains(&mg.keep_id) || used.contains(&mg.keep_id) {
            continue;
        }
        let drops: Vec<i64> = mg
            .drop_ids
            .into_iter()
            .filter(|id| *id != mg.keep_id && valid_ids.contains(id) && !used.contains(id))
            .collect();
        let merged = mg.merged_content.split_whitespace().collect::<Vec<_>>().join(" ");
        if drops.is_empty() || merged.is_empty() {
            continue;
        }
        used.insert(mg.keep_id);
        for d in &drops {
            used.insert(*d);
        }
        clean_merges.push(ConsolidationMergeProposal {
            keep_id: mg.keep_id,
            drop_ids: drops,
            merged_kind: if mg.merged_kind.is_empty() {
                "fact".into()
            } else {
                mg.merged_kind
            },
            merged_key: mg.merged_key,
            merged_content: merged,
        });
    }

    let looks_secret = |s: &str| -> bool {
        let low = s.to_ascii_lowercase();
        ["-----begin", "ghp_", "github_pat_", "glpat-", "akia", "xoxb-", "xoxp-"]
            .iter()
            .any(|p| low.contains(p))
            || s.split_whitespace().any(|tok| tok.starts_with("sk-") && tok.len() >= 23)
    };
    let mut clean_lessons: Vec<String> = Vec::new();
    let mut seen_lessons: HashSet<String> = HashSet::new();
    for cand in &plan.lesson_candidates {
        let stripped: String = cand
            .lesson
            .chars()
            .filter(|c| !c.is_control() || c.is_whitespace())
            .collect();
        let s: String = stripped
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .trim_start_matches('-')
            .trim()
            .chars()
            .take(MAX_LESSON_CHARS)
            .collect();
        if !s.is_empty() && !looks_secret(&s) && seen_lessons.insert(s.clone()) {
            clean_lessons.push(s);
        }
    }

    if dry_run {
        report.proposed_lessons = clean_lessons;
        report.memories_merged = clean_merges.len();
        return Ok(report);
    }

    if !clean_lessons.is_empty() {
        let _ = snapshot_lessons_anchor(cwd);
    }
    for l in &clean_lessons {
        if record_project_lesson(cwd, l)? {
            report.lessons_added += 1;
            report.proposed_lessons.push(l.clone());
        } else {
            report.lessons_skipped_cap += 1;
        }
    }

    if memory_db.exists() || !clean_merges.is_empty() || !trajectories.is_empty() {
        let mut conn = open_memory_db(memory_db)?;
        let tx = conn.transaction()?;
        for mg in &clean_merges {
            let new_hash = sha256_hex(mg.merged_content.as_bytes());
            let updated = tx.execute(
                "UPDATE memories SET kind = ?1, key_text = ?2, content = ?3, content_hash = ?4, updated_at = datetime('now') WHERE id = ?5",
                params![mg.merged_kind, mg.merged_key, mg.merged_content, new_hash, mg.keep_id],
            );
            if updated.is_err() {
                continue;
            }
            for drop_id in &mg.drop_ids {
                tx.execute("DELETE FROM memories WHERE id = ?1", params![drop_id])?;
            }
            report.memories_merged += 1;
        }
        for t in trajectories {
            let h = if t.trace_hash.is_empty() {
                sha256_hex(format!("{}:{}", t.problem, t.final_fix).as_bytes())
            } else {
                t.trace_hash.clone()
            };
            tx.execute(
                "INSERT OR IGNORE INTO consolidation_state(source_table, source_id, source_hash) VALUES ('verified_trajectories', ?1, ?2)",
                params![t.id, h],
            )?;
        }
        tx.commit()?;
    }

    Ok(report)
}

/// Capture a clean rollback anchor copy of `.prometheus/lessons.md` before consolidation edits.
pub fn snapshot_lessons_anchor(cwd: &Path) -> Result<PathBuf> {
    let prom_dir = cwd.join(".prometheus");
    std::fs::create_dir_all(&prom_dir)?;
    let lessons = prom_dir.join("lessons.md");
    let anchor = prom_dir.join("lessons.md.anchor.bak");
    if lessons.is_file() {
        std::fs::copy(&lessons, &anchor)?;
    } else if !anchor.is_file() {
        std::fs::write(&anchor, "")?;
    }
    Ok(anchor)
}

/// Restore `.prometheus/lessons.md` from its last pre-consolidation anchor snapshot.
pub fn rollback_lessons_to_anchor(cwd: &Path) -> Result<String> {
    let prom_dir = cwd.join(".prometheus");
    let lessons = prom_dir.join("lessons.md");
    let anchor = prom_dir.join("lessons.md.anchor.bak");
    if !anchor.is_file() {
        bail!("no consolidation anchor found at {}", anchor.display());
    }
    std::fs::copy(&anchor, &lessons)?;
    Ok(format!("Rolled back {} to pre-consolidation anchor.", lessons.display()))
}

/// Ensure caller never accidentally passes a remote URL to consolidation.
pub fn validate_local_consolidation_url(url: &str) -> Result<()> {
    if !is_local_endpoint_url(url) {
        bail!("consolidation refused non-local endpoint {url:?} (privacy boundary)");
    }
    Ok(())
}
