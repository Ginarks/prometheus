//! Philosopher's Stone Altar & Token-Savings Ledger (`stone.rs`).
//!
//! Reads mined GitHub corpora under `<data_dir>/stones/*/commits.jsonl` (and
//! `~/.gintools/data/stones`), maintains a persistent `altar.json` ledger of
//! queued vs executed "Sacrifices" (concrete architectural upgrades mined from
//! top repos), and tracks cumulative `token_gain.json` savings across `rtk`/`caveman`
//! output/schema compression runs.

use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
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
    /// Cumulative lifetime total of sacrifices executed on the Altar across batches.
    #[serde(default)]
    pub lifetime_sacrificed: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenGainStats {
    pub commands: u64,
    pub raw_bytes: u64,
    pub compressed_bytes: u64,
    #[serde(default)]
    pub remote_tokens_used: u64,
    #[serde(default)]
    pub remote_spend_usd: f64,
    #[serde(default)]
    pub prompt_tokens_seen: u64,
    #[serde(default)]
    pub cached_tokens_seen: u64,
}

impl TokenGainStats {
    pub fn saved_bytes(&self) -> u64 {
        self.raw_bytes.saturating_sub(self.compressed_bytes)
    }

    pub fn est_tokens_saved(&self) -> u64 {
        self.saved_bytes() / 4
    }

    pub fn est_cost_saved_usd(&self) -> f64 {
        (self.est_tokens_saved() as f64 / 1_000_000.0) * 0.40
    }

    pub fn kv_cache_hit_pct(&self) -> f64 {
        if self.prompt_tokens_seen == 0 {
            0.0
        } else {
            (self.cached_tokens_seen as f64 * 100.0) / (self.prompt_tokens_seen as f64)
        }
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
    pub altar_total: usize,
    pub lifetime_sacrificed: usize,
    pub gain: TokenGainStats,
}

impl StoneStats {
    pub fn altar_drain_pct(&self) -> f64 {
        if self.altar_total == 0 {
            0.0
        } else {
            (self.altar_sacrificed as f64 * 100.0) / (self.altar_total as f64)
        }
    }

    pub fn milestone_grade(&self) -> &'static str {
        if self.lifetime_sacrificed >= 200 {
            "PHILOSOPHER'S STONE (Bicentennial 200+)"
        } else if self.lifetime_sacrificed >= 100 {
            "PHILOSOPHER'S STONE (Centennial 100+)"
        } else if self.lifetime_sacrificed >= 50 {
            "ALCHEMIC GOLD (50+)"
        } else if self.lifetime_sacrificed >= 25 {
            "CRUCIBLE STEEL (25+)"
        } else {
            "FORGING"
        }
    }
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
    let mut ledger: AltarLedger = std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    let active_sac = ledger
        .sacrifices
        .iter()
        .filter(|s| s.status == AltarStatus::Sacrificed)
        .count();
    if ledger.lifetime_sacrificed < active_sac {
        ledger.lifetime_sacrificed = active_sac;
    }
    ledger
}

pub fn save_altar(path: &Path, ledger: &AltarLedger) -> Result<()> {
    let body = serde_json::to_string_pretty(ledger)? + "\n";
    crate::system::atomic_write_bytes_with_mode(path, body.as_bytes(), Some(0o600))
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
    if clean.is_empty() || clean.chars().any(|c| c.is_control()) {
        bail!("Altar sacrifice title must be non-empty without control characters");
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

    let was_sacrificed = ledger.sacrifices[idx].status == AltarStatus::Sacrificed;
    {
        let entry = &mut ledger.sacrifices[idx];
        entry.status = AltarStatus::Sacrificed;
        if !note.trim().is_empty() {
            entry.notes = note.trim().to_string();
        }
        entry.updated_ts = unix_now_secs();
    }
    let active_sac = ledger
        .sacrifices
        .iter()
        .filter(|s| s.status == AltarStatus::Sacrificed)
        .count();
    if !was_sacrificed {
        ledger.lifetime_sacrificed = ledger.lifetime_sacrificed.saturating_add(1).max(active_sac);
    }
    let res = ledger.sacrifices[idx].clone();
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
    if let Ok(js) = serde_json::to_string_pretty(&g) {
        let _ = crate::system::atomic_write_bytes(path, js.as_bytes());
    }
}

/// Accumulate estimated remote token & USD spend alongside compression gain stats (`cc-haha`).
pub fn record_remote_spend(path: &Path, est_tokens: usize, cost_usd: f64) {
    let clean_cost = if cost_usd.is_finite() && cost_usd > 0.0 { cost_usd } else { 0.0 };
    if est_tokens == 0 && clean_cost <= 0.0 {
        return;
    }
    let mut g = load_token_gain(path);
    g.remote_tokens_used = g.remote_tokens_used.saturating_add(est_tokens as u64);
    g.remote_spend_usd += clean_cost;
    if let Ok(js) = serde_json::to_string_pretty(&g) {
        let _ = crate::system::atomic_write_bytes(path, js.as_bytes());
    }
}

/// Accumulate real server-reported prompt & KV-cache hit tokens (`DeepSeek-Reasonix` cache hit metric).
pub fn record_cache_telemetry(path: &Path, prompt_tokens: usize, cached_tokens: usize) {
    if prompt_tokens == 0 && cached_tokens == 0 {
        return;
    }
    let mut g = load_token_gain(path);
    g.prompt_tokens_seen = g.prompt_tokens_seen.saturating_add(prompt_tokens as u64);
    g.cached_tokens_seen = g.cached_tokens_seen.saturating_add(cached_tokens as u64);
    if let Ok(js) = serde_json::to_string_pretty(&g) {
        let _ = crate::system::atomic_write_bytes(path, js.as_bytes());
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
        altar_total: ledger.sacrifices.len(),
        lifetime_sacrificed: ledger.lifetime_sacrificed.max(sacrificed),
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

/// Deterministic failure-taxonomy classes inspired by `a2ui` & `epic-harness`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureClass {
    TypeError,
    SyntaxError,
    TestFail,
    Timeout,
    PermissionDenied,
    ContextOverflow,
    ToolError,
    Unknown,
}

impl FailureClass {
    pub fn as_str(&self) -> &'static str {
        match self {
            FailureClass::TypeError => "type_error",
            FailureClass::SyntaxError => "syntax_error",
            FailureClass::TestFail => "test_fail",
            FailureClass::Timeout => "timeout",
            FailureClass::PermissionDenied => "permission_denied",
            FailureClass::ContextOverflow => "context_overflow",
            FailureClass::ToolError => "tool_error",
            FailureClass::Unknown => "unknown",
        }
    }
}

/// Classify an error or tool failure string into a deterministic `FailureClass`.
pub fn classify_failure(text: &str) -> FailureClass {
    let low = text.to_ascii_lowercase();
    if low.contains("context length")
        || low.contains("context_length_exceeded")
        || low.contains("too many tokens")
        || low.contains("maximum context")
    {
        FailureClass::ContextOverflow
    } else if low.contains("timed out") || low.contains("timeout") || low.contains("deadline elapsed") {
        FailureClass::Timeout
    } else if low.contains("permission denied")
        || low.contains("operation not permitted")
        || low.contains("blocked by policy")
        || low.contains("requires approval")
        || low.contains("denied by user")
    {
        FailureClass::PermissionDenied
    } else if low.contains("test result: failed")
        || low.contains("assertion failed")
        || low.contains("assertion `left == right` failed")
        || low.contains("panicked at")
        || low.contains("pytest") && low.contains("failed")
        || low.contains("failed") && low.contains("test")
    {
        FailureClass::TestFail
    } else if low.contains("expected `")
        || low.contains("mismatched types")
        || low.contains("typeerror")
        || low.contains("cannot find value")
        || low.contains("trait bound")
        || low.contains("error[e0308]")
    {
        FailureClass::TypeError
    } else if low.contains("syntaxerror")
        || low.contains("unexpected token")
        || low.contains("expected `;`")
        || low.contains("unterminated string")
        || low.contains("parse error")
    {
        FailureClass::SyntaxError
    } else if low.contains("error") || low.contains("failed") || low.contains("exit") {
        FailureClass::ToolError
    } else {
        FailureClass::Unknown
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerdictEntry {
    pub ts: u64,
    pub verified: bool,
    pub tool: String,
    pub failure_class: String,
    pub summary: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct VerdictStats {
    pub total: usize,
    pub verified: usize,
    pub unverified: usize,
    pub classes: BTreeMap<String, usize>,
}

impl VerdictStats {
    pub fn verified_pct(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            (self.verified as f64 * 100.0) / (self.total as f64)
        }
    }
}

/// Sweep stale verdicts older than `max_age_secs` from `verdicts.jsonl` (`ECC` stale verdict invalidation).
pub fn invalidate_stale_verdicts(path: &Path, max_age_secs: u64) -> Result<usize> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Ok(0);
    };
    let cutoff = unix_now_secs().saturating_sub(max_age_secs);
    let mut kept = Vec::new();
    let mut dropped = 0usize;
    for line in raw.lines() {
        let Ok(v) = serde_json::from_str::<VerdictEntry>(line) else {
            continue;
        };
        if v.ts >= cutoff {
            kept.push(line.to_string());
        } else {
            dropped += 1;
        }
    }
    if dropped > 0 {
        let body = if kept.is_empty() {
            String::new()
        } else {
            format!("{}\n", kept.join("\n"))
        };
        crate::system::atomic_write_bytes(path, body.as_bytes())?;
    }
    Ok(dropped)
}

pub fn default_verdicts_path() -> PathBuf {
    default_data_dir().join("stones/verdicts.jsonl")
}

/// Append a trust-weighted verification or classified failure record to `verdicts.jsonl`.
pub fn record_verdict(path: &Path, verified: bool, tool: &str, summary: &str) {
    let cls = if verified {
        "verified_pass".to_string()
    } else {
        classify_failure(summary).as_str().to_string()
    };
    let clean_tool: String = tool.trim().chars().filter(|c| !c.is_control()).take(64).collect();
    let clean_summary: String = summary
        .chars()
        .filter(|c| !c.is_control() || *c == ' ')
        .take(180)
        .collect();
    let entry = VerdictEntry {
        ts: unix_now_secs(),
        verified,
        tool: clean_tool,
        failure_class: cls,
        summary: clean_summary,
    };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(line) = serde_json::to_string(&entry)
        && let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path)
    {
        let _ = writeln!(f, "{line}");
    }
}

pub fn load_verdict_stats(path: &Path) -> VerdictStats {
    let mut stats = VerdictStats::default();
    let Ok(f) = std::fs::File::open(path) else {
        return stats;
    };
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        let Ok(v) = serde_json::from_str::<VerdictEntry>(&line) else {
            continue;
        };
        stats.total += 1;
        if v.verified {
            stats.verified += 1;
        } else {
            stats.unverified += 1;
            *stats.classes.entry(v.failure_class).or_insert(0) += 1;
        }
    }
    stats
}

/// Coarse per-task regression gate (`epic-harness/src/evolve/seesaw.rs`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SeesawRegistry {
    #[serde(default)]
    pub best_scores: BTreeMap<String, f64>,
    #[serde(default)]
    pub updated_ts: u64,
}

pub fn default_seesaw_path() -> PathBuf {
    default_data_dir().join("stones/seesaw.json")
}

pub fn load_seesaw(path: &Path) -> SeesawRegistry {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

/// Verify `new_score` against historical best for `task_id`; fails with diagnostic if regressed beyond `tolerance`.
pub fn check_and_update_seesaw(
    path: &Path,
    task_id: &str,
    new_score: f64,
    tolerance: f64,
) -> std::result::Result<f64, String> {
    let mut reg = load_seesaw(path);
    let prev = reg.best_scores.get(task_id).copied().unwrap_or(0.0);
    if prev > 0.0 && new_score + tolerance.max(0.0) < prev {
        return Err(format!(
            "Seesaw regression on '{task_id}': new={new_score:.3} < best={prev:.3} (tol={tolerance:.3})"
        ));
    }
    let next_best = prev.max(new_score);
    reg.best_scores.insert(task_id.to_string(), next_best);
    reg.updated_ts = unix_now_secs();
    if let Ok(js) = serde_json::to_string_pretty(&reg) {
        let _ = crate::system::atomic_write_bytes(path, js.as_bytes());
    }
    Ok(next_best)
}

#[derive(Debug, Clone, Serialize)]
pub struct EvolveReviewReport {
    pub total_verdicts: usize,
    pub verified: usize,
    pub unverified: usize,
    pub top_failure_class: Option<String>,
    pub seesaw_gates: usize,
    pub lessons_anchor_exists: bool,
    pub recommended_focus: String,
    pub healthy: bool,
}

/// Self-evolving critic loop (`epic-harness/src/evolve/{critic,synthesis}.rs`): digests failure taxonomy,
/// seesaw stability & lesson anchor presence to recommend the next concrete hardening step.
pub fn evolve_review_and_gate(
    cwd: &Path,
    verdicts_path: &Path,
    seesaw_path: &Path,
) -> EvolveReviewReport {
    let vs = load_verdict_stats(verdicts_path);
    let ss = load_seesaw(seesaw_path);
    let top_cls = vs
        .classes
        .iter()
        .max_by_key(|(_, cnt)| *cnt)
        .map(|(k, v)| format!("{k} ({v})"));
    let anchor_exists = cwd.join(".prometheus/lessons.anchor.md").is_file();
    let focus = match vs.classes.iter().max_by_key(|(_, cnt)| *cnt).map(|(k, _)| k.as_str()) {
        Some("type_error") | Some("syntax_error") => "Tighten inline post-edit LSP/syntax checks before writes.".into(),
        Some("test_fail") => "Run targeted regression tests & test-guard audit before finishing turns.".into(),
        Some("timeout") => "Keep commands incremental and raise PROM_STREAM_IDLE_SECS or split batches.".into(),
        Some("context_overflow") => "Trim stale observations and use scoped ToolboxKit kits (/toolbox code).".into(),
        Some("permission_denied") => "Respect sandbox/autonomy boundaries and inspect secrets safely.".into(),
        _ if vs.unverified > vs.verified => "Verify changes with /diag and /bench-harness to record verified telemetry.".into(),
        _ => "Harness telemetry healthy — ready for deeper feature / eval cycles.".into(),
    };
    let healthy = vs.unverified <= vs.verified || vs.total == 0;
    EvolveReviewReport {
        total_verdicts: vs.total,
        verified: vs.verified,
        unverified: vs.unverified,
        top_failure_class: top_cls,
        seesaw_gates: ss.best_scores.len(),
        lessons_anchor_exists: anchor_exists,
        recommended_focus: focus,
        healthy,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct StoneGapCandidate {
    pub title: String,
    pub normalized_key: String,
    pub corpus: String,
    pub sha: String,
    pub sample_repos: Vec<String>,
    pub consensus_repos: usize,
    pub score: f64,
    pub matched_failures: Vec<String>,
    pub buckets: Vec<String>,
}

fn canonical_commit_key(subject: &str) -> String {
    let mut s = subject.trim();
    if let Some((_, rest)) = s.split_once(": ")
        && s[..s.len() - rest.len()].len() <= 36
    {
        s = rest;
    }
    if let Some(pos) = s.rfind(" (#")
        && s.ends_with(')')
    {
        s = &s[..pos];
    }
    let words: Vec<String> = s
        .split(|c: char| !c.is_ascii_alphanumeric())
        .map(str::to_ascii_lowercase)
        .filter(|w| {
            w.len() >= 3
                && !matches!(
                    w.as_str(),
                    "the"
                        | "and"
                        | "for"
                        | "with"
                        | "from"
                        | "into"
                        | "when"
                        | "that"
                        | "this"
                        | "fix"
                        | "add"
                        | "feat"
                        | "use"
                        | "guard"
                        | "ensure"
                        | "handle"
                        | "support"
                        | "implement"
                )
        })
        .take(6)
        .collect();
    words.join(" ")
}

fn has_whole_word(hay_low: &str, needle: &str) -> bool {
    hay_low
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| w == needle || w.starts_with(needle) && needle.len() >= 4)
}

fn is_boilerplate_commit(subj: &str) -> bool {
    let low = subj.trim().to_ascii_lowercase();
    low.starts_with("chore")
        || low.starts_with("deps")
        || low.starts_with("build(deps")
        || low.starts_with("ci:")
        || low.starts_with("docs:")
        || low.starts_with("style:")
        || low.starts_with("merge ")
        || low.starts_with("update readme")
        || low.starts_with("bump version")
        || low.contains("bump the ")
        || low.contains("release v")
}

fn derive_failure_boost_terms(verdicts_path: &Path, evals_path: &Path) -> Vec<String> {
    let mut terms = HashSet::new();
    let vs = load_verdict_stats(verdicts_path);
    for cls in vs.classes.keys() {
        match cls.as_str() {
            "type_error" | "syntax_error" => {
                for k in ["lsp", "syntax", "type", "edit", "patch"] {
                    terms.insert(k.to_string());
                }
            }
            "test_fail" => {
                for k in ["test", "assert", "unittest", "cargo", "verify"] {
                    terms.insert(k.to_string());
                }
            }
            "timeout" => {
                for k in ["timeout", "stream", "retry", "backoff", "cancel"] {
                    terms.insert(k.to_string());
                }
            }
            "context_overflow" => {
                for k in ["compact", "cache", "truncate", "context", "mask"] {
                    terms.insert(k.to_string());
                }
            }
            _ => {}
        }
    }
    for run in crate::eval_models::load_model_evals(evals_path, 12) {
        for out in run.tasks.into_iter().filter(|o| !o.passed) {
            if out.detail.contains("timed out") {
                terms.insert("timeout".into());
            }
            if out.detail.contains("edit_file [err]") {
                terms.insert("edit".into());
                terms.insert("patch".into());
            }
            if out.task_id.contains("utf8") || out.detail.contains("utf-8") {
                terms.insert("utf".into());
                terms.insert("unicode".into());
            }
        }
    }
    terms.into_iter().collect()
}

/// Rank unseen high-ROI Stone candidates across `stones/*/commits.jsonl` by cross-repo consensus,
/// failure-trace resonance (`verdicts.jsonl` + `model_evals.jsonl`), and optional topic filter.
pub fn rank_stone_gaps(
    altar_path: &Path,
    verdicts_path: &Path,
    evals_path: &Path,
    topic: &str,
    limit: usize,
) -> Vec<StoneGapCandidate> {
    let corpora = discover_corpora_in(&stone_roots());
    rank_stone_gaps_in_corpora(&corpora, altar_path, verdicts_path, evals_path, topic, limit)
}

pub fn rank_stone_gaps_in_corpora(
    corpora: &[StoneCorpusInfo],
    altar_path: &Path,
    verdicts_path: &Path,
    evals_path: &Path,
    topic: &str,
    limit: usize,
) -> Vec<StoneGapCandidate> {
    let existing = load_altar(altar_path);
    let mut seen_shas = HashSet::new();
    let mut seen_keys = HashSet::new();
    for s in &existing.sacrifices {
        if !s.sha.is_empty() {
            seen_shas.insert(s.sha.clone());
        }
        let k = canonical_commit_key(&s.title);
        if !k.is_empty() {
            seen_keys.insert(k);
        }
    }
    let topic_terms: Vec<String> = topic
        .split_whitespace()
        .map(|w| w.trim().to_ascii_lowercase())
        .filter(|w| !w.is_empty())
        .collect();
    let fail_terms = derive_failure_boost_terms(verdicts_path, evals_path);

    struct ClusterAgg {
        title: String,
        corpus: String,
        sha: String,
        repos: HashSet<String>,
        sample_repos: Vec<String>,
        base_score: f64,
        matched_failures: HashSet<String>,
        buckets: HashSet<String>,
    }
    let mut clusters: std::collections::HashMap<String, ClusterAgg> = std::collections::HashMap::new();

    for corp in corpora {
        let Ok(f) = std::fs::File::open(&corp.path) else {
            continue;
        };
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            let Ok(v) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            let subj = v.get("subject").and_then(|x| x.as_str()).unwrap_or("").trim();
            if subj.len() < 12 || is_boilerplate_commit(subj) {
                continue;
            }
            let sha = v.get("sha").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let key = canonical_commit_key(subj);
            if key.is_empty() || (!sha.is_empty() && seen_shas.contains(&sha)) || seen_keys.contains(&key) {
                continue;
            }
            let repo = v.get("repo").and_then(|x| x.as_str()).unwrap_or("unknown");
            let body = v.get("body_snippet").and_then(|x| x.as_str()).unwrap_or("");
            let hay = format!("{repo} {subj} {body}").to_ascii_lowercase();
            if !topic_terms.is_empty() && !topic_terms.iter().all(|t| hay.contains(t.as_str())) {
                continue;
            }
            let mut sc = if subj.starts_with("fix") || subj.starts_with("perf") || subj.starts_with("feat") {
                12.0
            } else {
                4.0
            };
            sc += (topic_terms.len() as f64) * 20.0;
            if v.get("date").and_then(|x| x.as_str()).unwrap_or("").starts_with("2026") {
                sc += 6.0;
            }
            let mut f_hits = Vec::new();
            for ft in &fail_terms {
                if has_whole_word(&hay, ft) {
                    sc += 22.0;
                    f_hits.push(ft.clone());
                }
            }
            let buckets: Vec<String> = v
                .get("buckets")
                .and_then(|x| x.as_array())
                .map(|a| a.iter().filter_map(|i| i.as_str().map(str::to_string)).collect())
                .unwrap_or_default();
            for b in &buckets {
                if matches!(
                    b.as_str(),
                    "recovery_retries" | "memory_compaction" | "eval_benchmark" | "routing_local_models"
                ) {
                    sc += 5.0;
                }
            }
            let entry = clusters.entry(key).or_insert_with(|| ClusterAgg {
                title: subj.chars().take(120).collect(),
                corpus: corp.name.clone(),
                sha: sha.clone(),
                repos: HashSet::new(),
                sample_repos: Vec::new(),
                base_score: sc,
                matched_failures: HashSet::new(),
                buckets: HashSet::new(),
            });
            if entry.repos.insert(repo.to_string()) && entry.sample_repos.len() < 4 {
                entry.sample_repos.push(repo.to_string());
            }
            if sc > entry.base_score {
                entry.base_score = sc;
                entry.title = subj.chars().take(120).collect();
                entry.sha = sha;
            }
            entry.matched_failures.extend(f_hits);
            entry.buckets.extend(buckets);
        }
    }

    let mut ranked: Vec<StoneGapCandidate> = clusters
        .into_iter()
        .map(|(k, c)| {
            let cons = c.repos.len();
            let consensus_bonus = 14.0 * (cons.saturating_sub(1).min(8) as f64);
            StoneGapCandidate {
                title: c.title,
                normalized_key: k,
                corpus: c.corpus,
                sha: c.sha,
                sample_repos: c.sample_repos,
                consensus_repos: cons,
                score: c.base_score + consensus_bonus,
                matched_failures: c.matched_failures.into_iter().collect(),
                buckets: c.buckets.into_iter().collect(),
            }
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.consensus_repos.cmp(&a.consensus_repos))
    });
    ranked.truncate(limit.clamp(1, 30));
    ranked
}
