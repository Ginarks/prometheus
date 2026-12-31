//! Philosopher's Stone Altar & Token-Savings Ledger (`stone.rs`).
//!
//! Reads mined GitHub corpora under `<data_dir>/stones/*/commits.jsonl` (and
//! `~/.gintools/data/stones`), maintains a persistent `altar.json` ledger of
//! queued vs executed "Sacrifices" (concrete architectural upgrades mined from
//! top repos), and tracks cumulative `token_gain.json` savings across `rtk`/`caveman`
//! output/schema compression runs.

use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::memory::default_data_dir;
use crate::sessions::unix_now_secs;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AltarStatus {
    Pending,
    Sacrificed,
    Skipped,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AltarSacrifice {
    pub id: usize,
    pub title: String,
    pub source_repo: String,
    #[serde(default)]
    pub sha: String,
    pub status: AltarStatus,
    pub notes: String,
    pub updated_ts: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AltarLedger {
    pub sacrifices: Vec<AltarSacrifice>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenGainStats {
    pub commands: u64,
    pub raw_bytes: u64,
    pub compressed_bytes: u64,
}

impl TokenGainStats {
    pub fn saved_bytes(&self) -> u64 {
        self.raw_bytes.saturating_sub(self.compressed_bytes)
    }

    pub fn est_tokens_saved(&self) -> u64 {
        self.saved_bytes() / 4
    }

    pub fn pct_saved(&self) -> f64 {
        if self.raw_bytes == 0 {
            0.0
        } else {
            (self.saved_bytes() as f64 * 100.0) / (self.raw_bytes as f64)
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct StoneCorpusInfo {
    pub name: String,
    pub repos: usize,
    pub commits: usize,
    pub path: PathBuf,
}

#[derive(Debug, Clone, Serialize)]
pub struct StoneStats {
    pub corpora: Vec<StoneCorpusInfo>,
    pub altar_pending: usize,
    pub altar_sacrificed: usize,
    pub altar_skipped: usize,
    pub gain: TokenGainStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct StoneCommitHit {
    pub corpus: String,
    pub score: f64,
    pub repo: String,
    pub sha: String,
    pub date: String,
    pub subject: String,
    pub buckets: Vec<String>,
}

/// Candidate stone root directories (deduplicated canonical paths).
pub fn stone_roots() -> Vec<PathBuf> {
    let mut cands = vec![default_data_dir().join("stones")];
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        cands.push(PathBuf::from(home).join(".gintools/data/stones"));
    }
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for p in cands {
        let key = p.canonicalize().unwrap_or_else(|_| p.clone());
        if seen.insert(key) && p.is_dir() {
            out.push(p);
        }
    }
    out
}

pub fn default_altar_path() -> PathBuf {
    default_data_dir().join("stones/altar.json")
}

pub fn default_gain_path() -> PathBuf {
    default_data_dir().join("stones/token_gain.json")
}

pub fn load_altar(path: &Path) -> AltarLedger {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_altar(path: &Path, ledger: &AltarLedger) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, serde_json::to_string_pretty(ledger)? + "\n")
        .with_context(|| format!("writing {}", path.display()))
}

/// Add a mined gem / improvement onto the Altar if an entry with the same title does not exist.
pub fn add_altar_sacrifice(
    path: &Path,
    title: &str,
    source_repo: &str,
    sha: &str,
    notes: &str,
) -> Result<AltarSacrifice> {
    let clean = title.trim();
    if clean.is_empty() {
        bail!("Altar sacrifice title cannot be empty");
    }
    let mut ledger = load_altar(path);
    if let Some(existing) = ledger
        .sacrifices
        .iter()
        .find(|s| s.title.eq_ignore_ascii_case(clean))
    {
        return Ok(existing.clone());
    }
    let next_id = ledger.sacrifices.iter().map(|s| s.id).max().unwrap_or(0) + 1;
    let item = AltarSacrifice {
        id: next_id,
        title: clean.to_string(),
        source_repo: source_repo.trim().to_string(),
        sha: sha.trim().to_string(),
        status: AltarStatus::Pending,
        notes: notes.trim().to_string(),
        updated_ts: unix_now_secs(),
    };
    ledger.sacrifices.push(item.clone());
    save_altar(path, &ledger)?;
    Ok(item)
}

/// Mark a queued Altar item sacrificed (by numeric ID or substring match) with verification notes.
pub fn sacrifice_on_altar(path: &Path, selector: &str, note: &str) -> Result<AltarSacrifice> {
    let mut ledger = load_altar(path);
    let trimmed = selector.trim();
    let idx = if let Ok(id) = trimmed.parse::<usize>() {
        ledger.sacrifices.iter().position(|s| s.id == id)
    } else {
        let low = trimmed.to_ascii_lowercase();
        ledger
            .sacrifices
            .iter()
            .position(|s| s.title.to_ascii_lowercase().contains(&low))
    }
    .ok_or_else(|| anyhow::anyhow!("No Altar sacrifice matching '{trimmed}'"))?;

    let entry = &mut ledger.sacrifices[idx];
    entry.status = AltarStatus::Sacrificed;
    if !note.trim().is_empty() {
        entry.notes = note.trim().to_string();
    }
    entry.updated_ts = unix_now_secs();
    let res = entry.clone();
    save_altar(path, &ledger)?;
    Ok(res)
}

pub fn load_token_gain(path: &Path) -> TokenGainStats {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn record_token_saving(path: &Path, raw_bytes: usize, compressed_bytes: usize) {
    if raw_bytes == 0 || compressed_bytes >= raw_bytes {
        return;
    }
    let mut g = load_token_gain(path);
    g.commands = g.commands.saturating_add(1);
    g.raw_bytes = g.raw_bytes.saturating_add(raw_bytes as u64);
    g.compressed_bytes = g.compressed_bytes.saturating_add(compressed_bytes as u64);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(js) = serde_json::to_string_pretty(&g) {
        let _ = std::fs::write(path, js);
    }
}

fn discover_corpora_in(roots: &[PathBuf]) -> Vec<StoneCorpusInfo> {
    let mut by_name: BTreeMap<String, StoneCorpusInfo> = BTreeMap::new();
    for root in roots {
        let Ok(rd) = std::fs::read_dir(root) else {
            continue;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            if !p.is_dir() {
                continue;
            }
            let commits_p = p.join("commits.jsonl");
            if !commits_p.is_file() {
                continue;
            }
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("stone")
                .to_string();
            let (mut repos, mut commits) = (0usize, 0usize);
            if let Ok(raw) = std::fs::read_to_string(p.join("summary.json"))
                && let Ok(v) = serde_json::from_str::<Value>(&raw)
            {
                repos = v.get("total_repos").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                commits = v.get("total_commits").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            }
            if commits == 0
                && let Ok(f) = std::fs::File::open(&commits_p)
            {
                commits = BufReader::new(f).lines().count();
            }
            if repos == 0
                && let Ok(f) = std::fs::File::open(p.join("repos.jsonl"))
            {
                repos = BufReader::new(f).lines().count();
            }
            by_name.entry(name.clone()).or_insert(StoneCorpusInfo {
                name,
                repos,
                commits,
                path: commits_p,
            });
        }
    }
    by_name.into_values().collect()
}

pub fn stone_status(altar_path: &Path, gain_path: &Path) -> StoneStats {
    let corpora = discover_corpora_in(&stone_roots());
    let ledger = load_altar(altar_path);
    let mut pending = 0;
    let mut sacrificed = 0;
    let mut skipped = 0;
    for s in &ledger.sacrifices {
        match s.status {
            AltarStatus::Pending => pending += 1,
            AltarStatus::Sacrificed => sacrificed += 1,
            AltarStatus::Skipped => skipped += 1,
        }
    }
    StoneStats {
        corpora,
        altar_pending: pending,
        altar_sacrificed: sacrificed,
        altar_skipped: skipped,
        gain: load_token_gain(gain_path),
    }
}

/// Search across all discovered `stones/*/commits.jsonl` corpora by query terms & commit signal.
pub fn stone_search(query: &str, limit: usize) -> Vec<StoneCommitHit> {
    let terms: Vec<String> = query
        .split_whitespace()
        .map(|t| t.trim().to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    let corpora = discover_corpora_in(&stone_roots());
    let mut hits = Vec::new();
    for corp in corpora {
        let Ok(f) = std::fs::File::open(&corp.path) else {
            continue;
        };
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            let Ok(v) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            let subj = v.get("subject").and_then(|x| x.as_str()).unwrap_or("");
            let body = v.get("body_snippet").and_then(|x| x.as_str()).unwrap_or("");
            let repo = v.get("repo").and_then(|x| x.as_str()).unwrap_or("");
            let hay = format!("{repo} {subj} {body}").to_ascii_lowercase();
            let matched = terms.iter().filter(|t| hay.contains(t.as_str())).count();
            if !terms.is_empty() && matched == 0 {
                continue;
            }
            let mut sc = (matched as f64) * 20.0;
            if subj.starts_with("fix") || subj.starts_with("perf") || subj.starts_with("feat") {
                sc += 8.0;
            }
            if matched == terms.len() && !terms.is_empty() {
                sc += 15.0;
            }
            let date = v.get("date").and_then(|x| x.as_str()).unwrap_or("").to_string();
            if date.starts_with("2026") {
                sc += 4.0;
            }
            let buckets = v
                .get("buckets")
                .and_then(|x| x.as_array())
                .map(|a| a.iter().filter_map(|i| i.as_str().map(str::to_string)).collect())
                .unwrap_or_default();
            hits.push(StoneCommitHit {
                corpus: corp.name.clone(),
                score: sc,
                repo: repo.to_string(),
                sha: v.get("sha").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                date,
                subject: subj.chars().take(120).collect(),
                buckets,
            });
        }
    }
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.date.cmp(&a.date))
    });
    hits.truncate(limit.clamp(1, 50));
    hits
}
