//! Comparative model-vs-harness evaluation ledger & external baseline registry.
//!
//! Tracks reproducible local/remote model runs (`raw` zero-tool vs `harness` full Prometheus)
//! alongside optional published external harness baselines (`external_baselines.json`),
//! persisting history in `stones/model_evals.jsonl` with `0o600` atomic metadata saves.

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::memory::default_data_dir;
use crate::sessions::unix_now_secs;
use crate::system::atomic_write_bytes_with_mode;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum EvalMode {
    Harness,
    Raw,
    #[default]
    Ab,
}

impl EvalMode {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "harness" | "prom" | "tools" => Self::Harness,
            "raw" | "bare" | "notools" => Self::Raw,
            _ => Self::Ab,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Harness => "harness",
            Self::Raw => "raw",
            Self::Ab => "ab",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalBaseline {
    pub model_id: String,
    pub canonical_family: String,
    pub external_harness: String,
    pub benchmark: String,
    pub score_pct: f64,
    #[serde(default)]
    pub avg_cost_usd: Option<f64>,
    #[serde(default)]
    pub tok_per_s: Option<f64>,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub updated_at: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelEvalTaskOutcome {
    pub task_id: String,
    pub category: String,
    pub passed: bool,
    pub steps: usize,
    pub ttft_ms: f64,
    pub tok_per_s: f64,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub est_cost_usd: f64,
    pub wall_ms: f64,
    #[serde(default)]
    pub infer_tok_per_s: f64,
    #[serde(default)]
    pub think_tokens: usize,
    #[serde(default)]
    pub spec_accept_pct: f64,
    #[serde(default)]
    pub slab_hit_pct: f64,
    #[serde(default)]
    pub fail_bucket: Option<String>,
    #[serde(default)]
    pub detail: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelEvalRunRecord {
    pub ts: u64,
    pub model: String,
    pub mode: String,
    pub is_remote: bool,
    pub solved: usize,
    pub total: usize,
    pub pass_pct: f64,
    pub avg_steps: f64,
    pub avg_ttft_ms: f64,
    pub avg_tok_per_s: f64,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub cache_hit_pct: f64,
    pub est_cost_usd: f64,
    pub wall_ms: f64,
    #[serde(default)]
    pub avg_infer_tok_per_s: f64,
    #[serde(default)]
    pub think_tokens: usize,
    #[serde(default)]
    pub spec_accept_pct: f64,
    #[serde(default)]
    pub slab_hit_pct: f64,
    #[serde(default)]
    pub tasks: Vec<ModelEvalTaskOutcome>,
}

pub fn default_external_baselines_path() -> PathBuf {
    default_data_dir().join("stones/external_baselines.json")
}

pub fn default_model_evals_path() -> PathBuf {
    default_data_dir().join("stones/model_evals.jsonl")
}

fn clean_single_line(raw: &str, max_chars: usize) -> String {
    raw.chars()
        .filter(|c| !c.is_control() || *c == ' ')
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(max_chars)
        .collect()
}

/// Normalize provider prefixes (`TEE/`, `openai/`) and GGUF quant suffixes for family matching.
pub fn canonical_model_family(raw_id: &str) -> String {
    let trimmed = raw_id.trim();
    let no_provider = trimmed.rsplit('/').next().unwrap_or(trimmed);
    let low = no_provider.to_ascii_lowercase();
    let stem = low.split(".gguf").next().unwrap_or(&low);
    let mut toks: Vec<&str> = stem.split(['-', '_']).filter(|s| !s.is_empty()).collect();
    while let Some(&last) = toks.last() {
        let is_tag = matches!(
            last,
            "uncensored" | "abliterated" | "ud" | "it" | "instruct" | "moe" | "xs" | "xl"
        ) || last.starts_with("iq")
            || last.starts_with("q4")
            || last.starts_with("q5")
            || last.starts_with("q6")
            || last.starts_with("q8")
            || last.starts_with("mxfp")
            || (last.len() == 4 && last.bytes().all(|b| b.is_ascii_digit()));
        if is_tag && toks.len() > 2 {
            toks.pop();
        } else {
            break;
        }
    }
    toks.join("-")
}

pub fn load_external_baselines(path: &Path) -> Vec<ExternalBaseline> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<ExternalBaseline>>(&s).ok())
        .unwrap_or_default()
}

pub fn save_external_baselines(path: &Path, items: &[ExternalBaseline]) -> Result<()> {
    let body = format!("{}\n", serde_json::to_string_pretty(items)?);
    atomic_write_bytes_with_mode(path, body.as_bytes(), Some(0o600))
}

/// Validate and insert or update an external harness benchmark entry cleanly.
pub fn upsert_external_baseline(path: &Path, mut entry: ExternalBaseline) -> Result<()> {
    entry.model_id = clean_single_line(&entry.model_id, 128);
    entry.external_harness = clean_single_line(&entry.external_harness, 80);
    entry.benchmark = clean_single_line(&entry.benchmark, 80);
    entry.source = clean_single_line(&entry.source, 160);
    entry.notes = clean_single_line(&entry.notes, 200);
    if entry.model_id.is_empty() || entry.external_harness.is_empty() || entry.benchmark.is_empty() {
        bail!("external baseline requires non-empty model_id, external_harness, and benchmark");
    }
    if !entry.score_pct.is_finite() || !(0.0..=100.0).contains(&entry.score_pct) {
        bail!("baseline score_pct must be finite within 0..=100");
    }
    entry.avg_cost_usd = entry.avg_cost_usd.filter(|c| c.is_finite() && *c >= 0.0);
    entry.tok_per_s = entry.tok_per_s.filter(|t| t.is_finite() && *t >= 0.0);
    if entry.canonical_family.trim().is_empty() {
        entry.canonical_family = canonical_model_family(&entry.model_id);
    } else {
        entry.canonical_family = clean_single_line(&entry.canonical_family, 96).to_ascii_lowercase();
    }
    if entry.updated_at == 0 {
        entry.updated_at = unix_now_secs();
    }

    let mut list = load_external_baselines(path);
    if let Some(pos) = list.iter().position(|b| {
        b.model_id.eq_ignore_ascii_case(&entry.model_id)
            && b.external_harness.eq_ignore_ascii_case(&entry.external_harness)
            && b.benchmark.eq_ignore_ascii_case(&entry.benchmark)
    }) {
        list[pos] = entry;
    } else {
        list.push(entry);
    }
    save_external_baselines(path, &list)
}

/// Match external baselines by exact model ID first, falling back to canonical model family.
pub fn match_external_baselines<'a>(
    baselines: &'a [ExternalBaseline],
    model_id: &str,
) -> Vec<&'a ExternalBaseline> {
    let exact: Vec<&ExternalBaseline> = baselines
        .iter()
        .filter(|b| b.model_id.eq_ignore_ascii_case(model_id.trim()))
        .collect();
    if !exact.is_empty() {
        return exact;
    }
    let fam = canonical_model_family(model_id);
    if fam.is_empty() {
        return Vec::new();
    }
    baselines
        .iter()
        .filter(|b| {
            let bf = if b.canonical_family.is_empty() {
                canonical_model_family(&b.model_id)
            } else {
                b.canonical_family.to_ascii_lowercase()
            };
            !bf.is_empty() && (bf == fam || bf.contains(&fam) || fam.contains(&bf))
        })
        .collect()
}

pub fn record_model_eval(path: &Path, rec: &ModelEvalRunRecord) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let line = serde_json::to_string(rec)?;
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{line}")?;
    Ok(())
}

pub fn load_model_evals(path: &Path, limit: usize) -> Vec<ModelEvalRunRecord> {
    let Ok(f) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let mut rows: Vec<ModelEvalRunRecord> = BufReader::new(f)
        .lines()
        .map_while(Result::ok)
        .filter_map(|ln| serde_json::from_str::<ModelEvalRunRecord>(&ln).ok())
        .collect();
    if limit > 0 && rows.len() > limit {
        rows.drain(..rows.len() - limit);
    }
    rows
}

/// Format side-by-side comparison showing `Prometheus` vs `Raw` lift and external baselines.
pub fn format_eval_comparison_table(
    runs: &[ModelEvalRunRecord],
    baselines: &[ExternalBaseline],
) -> String {
    if runs.is_empty() && baselines.is_empty() {
        return "No model eval runs or external baselines recorded yet.\n\
                Run `prom bench-models --models local` or `prom bench-models --add-baseline \"model|harness|bench|score|cost|source\"`."
            .to_string();
    }

    // Index latest raw pass% per model so `harness` rows show exact A/B delta when paired.
    let mut latest_raw: BTreeMap<String, f64> = BTreeMap::new();
    for r in runs {
        if r.mode.eq_ignore_ascii_case("raw") {
            latest_raw.insert(r.model.to_ascii_lowercase(), r.pass_pct);
        }
    }

    let mut out = String::from(
        "Model | Mode | Solved | Steps | TTFT | E2E t/s | Infer t/s | Think | Spec% | Slab% | KV Hit% | Cost$ | Prom vs Raw | External Baseline\n\
         ---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---\n",
    );
    for r in runs {
        let lift = if r.mode.eq_ignore_ascii_case("harness")
            && let Some(raw_pct) = latest_raw.get(&r.model.to_ascii_lowercase())
        {
            format!("{:+.1}%", r.pass_pct - raw_pct)
        } else {
            "-".to_string()
        };
        let ext_hits = match_external_baselines(baselines, &r.model);
        let ext_lbl = if let Some(b) = ext_hits.first() {
            let cost_s = b
                .avg_cost_usd
                .map(|c| format!(" (${c:.3})"))
                .unwrap_or_default();
            format!("{}/{} {:.1}%{}", b.external_harness, b.benchmark, b.score_pct, cost_s)
        } else {
            "-".to_string()
        };
        let infer_s = if r.avg_infer_tok_per_s > 0.0 {
            format!("{:.1}", r.avg_infer_tok_per_s)
        } else {
            "-".to_string()
        };
        let think_s = if r.think_tokens > 0 {
            r.think_tokens.to_string()
        } else {
            "-".to_string()
        };
        let spec_s = if r.spec_accept_pct > 0.0 {
            format!("{:.0}%", r.spec_accept_pct)
        } else {
            "-".to_string()
        };
        let slab_s = if r.slab_hit_pct > 0.0 {
            format!("{:.0}%", r.slab_hit_pct)
        } else {
            "-".to_string()
        };
        out.push_str(&format!(
            "{} | {} | {}/{} ({:.0}%) | {:.1} | {:.0}ms | {:.1} | {} | {} | {} | {} | {:.1}% | ${:.4} | {} | {}\n",
            r.model,
            r.mode,
            r.solved,
            r.total,
            r.pass_pct,
            r.avg_steps,
            r.avg_ttft_ms,
            r.avg_tok_per_s,
            infer_s,
            think_s,
            spec_s,
            slab_s,
            r.cache_hit_pct,
            r.est_cost_usd,
            lift,
            ext_lbl,
        ));
    }
    if runs.is_empty() && !baselines.is_empty() {
        for b in baselines {
            out.push_str(&format!(
                "{} | ext-ref | - | - | - | {} | - | - | - | - | - | {} | - | {}/{} {:.1}%\n",
                b.model_id,
                b.tok_per_s
                    .map(|t| format!("{t:.1}"))
                    .unwrap_or_else(|| "-".into()),
                b.avg_cost_usd
                    .map(|c| format!("${c:.4}"))
                    .unwrap_or_else(|| "-".into()),
                b.external_harness,
                b.benchmark,
                b.score_pct,
            ));
        }
    }
    out
}
