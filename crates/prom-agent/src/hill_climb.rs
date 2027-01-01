//! Monotonic hill-climb / test-time-compute optimization loop (`compression_bench`-inspired).
//!
//! Runs iterative agent modification attempts against a deterministic verification + scoring
//! command, keeping only improvements and rolling the workspace back cleanly on regressions.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use prom_core::{AutonomyMode, ToolboxKit, atomic_write_bytes};
use prom_cua::CuaSafetyPolicy;
use serde::{Deserialize, Serialize};

use crate::{AgentRuntime, ChatMessage, LlmClient, LlmEndpoint};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OptimizeDirection {
    Minimize,
    Maximize,
}

impl OptimizeDirection {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "max" | "maximize" | "higher" | "score" | "ratio" => Self::Maximize,
            _ => Self::Minimize,
        }
    }

    pub fn is_better(self, candidate: f64, best: f64) -> bool {
        match self {
            Self::Minimize => candidate < best,
            Self::Maximize => candidate > best,
        }
    }

    pub fn verb(self) -> &'static str {
        match self {
            Self::Minimize => "minimize",
            Self::Maximize => "maximize",
        }
    }
}

#[derive(Debug, Clone)]
pub struct HillClimbConfig {
    pub goal: String,
    pub score_cmd: String,
    pub direction: OptimizeDirection,
    pub iterations: usize,
    pub max_steps_per_iter: usize,
    pub toolbox: ToolboxKit,
}

impl Default for HillClimbConfig {
    fn default() -> Self {
        Self {
            goal: String::new(),
            score_cmd: String::new(),
            direction: OptimizeDirection::Minimize,
            iterations: 5,
            max_steps_per_iter: 6,
            toolbox: ToolboxKit::Tree,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HillClimbStepRecord {
    pub iteration: usize,
    pub kept: bool,
    pub score: Option<f64>,
    pub best_score: f64,
    pub delta: Option<f64>,
    pub elapsed_ms: u128,
    pub tokens: usize,
    pub steps: usize,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HillClimbReport {
    pub baseline_score: f64,
    pub best_score: f64,
    pub direction: OptimizeDirection,
    pub kept_count: usize,
    pub reverted_count: usize,
    pub total_tokens: usize,
    pub total_ms: u128,
    pub curve: Vec<HillClimbStepRecord>,
}

/// Extract the final finite numeric score (`score=N`, `bytes=N`, or trailing numeric token) from command stdout.
pub fn parse_scalar_metric(stdout: &str) -> Result<f64> {
    for line in stdout.lines().rev() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        for tok in trimmed.split_whitespace().rev() {
            let clean = tok
                .trim_matches(|c: char| matches!(c, ',' | ';' | ')' | ']' | '}' | '"' | '\''))
                .split('=')
                .next_back()
                .unwrap_or(tok);
            if let Ok(v) = clean.parse::<f64>()
                && v.is_finite()
            {
                return Ok(v);
            }
        }
    }
    bail!("no finite numeric score found in score_cmd stdout")
}

fn eval_score_cmd(cwd: &Path, cmd: &str) -> Result<f64> {
    let out = Command::new("sh")
        .arg("-c")
        .arg(cmd)
        .current_dir(cwd)
        .output()
        .with_context(|| format!("spawning score_cmd `{cmd}`"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        bail!(
            "score_cmd exited {}: {}",
            out.status.code().unwrap_or(-1),
            stderr.trim()
        );
    }
    parse_scalar_metric(&stdout)
}

fn collect_rel_files(
    root: &Path,
    rel: &Path,
    ignore_file: Option<&Path>,
    out: &mut BTreeMap<PathBuf, Vec<u8>>,
    total_bytes: &mut usize,
) -> Result<()> {
    const MAX_FILES: usize = 512;
    const MAX_BYTES: usize = 32 * 1024 * 1024;
    let cur = root.join(rel);
    for ent in std::fs::read_dir(&cur)? {
        let ent = ent?;
        let name = ent.file_name();
        let name_s = name.to_string_lossy();
        if matches!(name_s.as_ref(), ".git" | "target" | "node_modules" | ".venv" | "__pycache__") {
            continue;
        }
        let child_rel = rel.join(&name);
        let full_p = root.join(&child_rel);
        if ignore_file.is_some_and(|ig| ig == full_p) {
            continue;
        }
        let meta = ent.metadata()?;
        if meta.is_dir() {
            collect_rel_files(root, &child_rel, ignore_file, out, total_bytes)?;
        } else if meta.is_file() {
            if out.len() >= MAX_FILES || *total_bytes + meta.len() as usize > MAX_BYTES {
                bail!("workspace exceeds hill-climb snapshot limit");
            }
            let bytes = std::fs::read(ent.path())?;
            *total_bytes += bytes.len();
            out.insert(child_rel, bytes);
        }
    }
    Ok(())
}

/// Snapshot non-ignored workspace files for fast deterministic regression rollback.
pub fn capture_workspace_snapshot(cwd: &Path) -> Result<BTreeMap<PathBuf, Vec<u8>>> {
    capture_workspace_snapshot_excluding(cwd, None)
}

fn capture_workspace_snapshot_excluding(
    cwd: &Path,
    ignore_file: Option<&Path>,
) -> Result<BTreeMap<PathBuf, Vec<u8>>> {
    let mut map = BTreeMap::new();
    let mut total_bytes = 0usize;
    collect_rel_files(cwd, Path::new(""), ignore_file, &mut map, &mut total_bytes)?;
    Ok(map)
}

/// Restore workspace exactly to `snap`, rewriting modified files and removing stray new files.
pub fn restore_workspace_snapshot(
    cwd: &Path,
    snap: &BTreeMap<PathBuf, Vec<u8>>,
    ignore_file: Option<&Path>,
) -> Result<()> {
    let cur = capture_workspace_snapshot_excluding(cwd, ignore_file)?;
    let keep: BTreeSet<&PathBuf> = snap.keys().collect();
    for rel in cur.keys() {
        if !keep.contains(rel) {
            let _ = std::fs::remove_file(cwd.join(rel));
        }
    }
    for (rel, bytes) in snap {
        let dst = cwd.join(rel);
        if cur.get(rel).map(|b| b.as_slice()) != Some(bytes.as_slice()) {
            atomic_write_bytes(&dst, bytes)?;
        }
    }
    Ok(())
}

/// Run an autonomous monotonic hill-climb loop in `cwd` against `score_cmd`.
pub async fn run_hill_climb(
    client: &LlmClient,
    ep: &LlmEndpoint,
    cwd: &Path,
    cfg: &HillClimbConfig,
    curve_log_path: Option<&Path>,
) -> Result<HillClimbReport> {
    if cfg.goal.trim().is_empty() || cfg.score_cmd.trim().is_empty() {
        bail!("hill_climb requires non-empty goal and score_cmd");
    }
    let t_start = Instant::now();
    let baseline_score = eval_score_cmd(cwd, &cfg.score_cmd)
        .context("evaluating initial baseline score_cmd before hill climb")?;
    let mut best_score = baseline_score;
    let abs_log = curve_log_path.map(|p| if p.is_absolute() { p.to_path_buf() } else { cwd.join(p) });
    let ig = abs_log.as_deref();
    let mut best_snap = capture_workspace_snapshot_excluding(cwd, ig)?;
    let mut curve = Vec::with_capacity(cfg.iterations);
    let mut kept_count = 0usize;
    let mut reverted_count = 0usize;
    let mut total_tokens = 0usize;

    let max_iters = cfg.iterations.clamp(1, 32);
    let max_steps = cfg.max_steps_per_iter.clamp(2, 16);

    for iteration in 1..=max_iters {
        let t_iter = Instant::now();
        let history_lines: String = curve
            .iter()
            .rev()
            .take(4)
            .rev()
            .map(|r: &HillClimbStepRecord| {
                format!(
                    "- iter {}: {} score={} best={:.4} ({})",
                    r.iteration,
                    if r.kept { "KEPT" } else { "REVERTED" },
                    r.score.map(|v| format!("{v:.4}")).unwrap_or_else(|| "err".into()),
                    r.best_score,
                    r.note
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let hist_block = if history_lines.is_empty() {
            String::from("(first attempt)")
        } else {
            history_lines
        };
        let prompt = format!(
            "Optimization Goal: {}\nMetric command: `{}` (direction: {} | current best score: {:.4} | baseline: {:.4} | iteration {iteration}/{max_iters}).\n\
            Recent attempts:\n{hist_block}\n\n\
            Make one focused, high-leverage improvement, verify `{}` passes with an improved metric, and stop cleanly.",
            cfg.goal,
            cfg.score_cmd,
            cfg.direction.verb(),
            best_score,
            baseline_score,
            cfg.score_cmd,
        );

        let mut rt = AgentRuntime::new(CuaSafetyPolicy::DryRun);
        rt.cwd = cwd.to_path_buf();
        rt.toolbox = cfg.toolbox;
        rt.autonomy = AutonomyMode::Unleashed;
        rt.incognito = true;
        let mut msgs = vec![ChatMessage::text("system", rt.build_immutable_system_prompt("hill_climb"))];
        let turn_res = rt
            .run_chat_turn(client, ep, &mut msgs, &prompt, max_steps, false)
            .await;

        let (tokens, steps, turn_err) = match turn_res {
            Ok(r) => (r.stats.est_tokens, r.steps, None),
            Err(e) => (0, 0, Some(format!("{e:#}"))),
        };
        total_tokens += tokens;

        let (kept, score, delta, note) = if let Some(err) = turn_err {
            let _ = restore_workspace_snapshot(cwd, &best_snap, ig);
            reverted_count += 1;
            (false, None, None, format!("agent error: {err}"))
        } else {
            match eval_score_cmd(cwd, &cfg.score_cmd) {
                Ok(cand) if cfg.direction.is_better(cand, best_score) => {
                    let d = cand - best_score;
                    best_score = cand;
                    best_snap = capture_workspace_snapshot_excluding(cwd, ig)?;
                    kept_count += 1;
                    (true, Some(cand), Some(d), format!("improved by {d:+.4}"))
                }
                Ok(cand) => {
                    let d = cand - best_score;
                    restore_workspace_snapshot(cwd, &best_snap, ig)?;
                    reverted_count += 1;
                    (false, Some(cand), Some(d), format!("no gain ({d:+.4}), reverted"))
                }
                Err(e) => {
                    restore_workspace_snapshot(cwd, &best_snap, ig)?;
                    reverted_count += 1;
                    (false, None, None, format!("verify failed, reverted: {e:#}"))
                }
            }
        };

        let rec = HillClimbStepRecord {
            iteration,
            kept,
            score,
            best_score,
            delta,
            elapsed_ms: t_iter.elapsed().as_millis(),
            tokens,
            steps,
            note,
        };
        if let Some(log_p) = curve_log_path {
            if let Some(par) = log_p.parent() {
                let _ = std::fs::create_dir_all(par);
            }
            if let Ok(line) = serde_json::to_string(&rec) {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(log_p) {
                    let _ = writeln!(f, "{line}");
                }
            }
        }
        curve.push(rec);
    }

    Ok(HillClimbReport {
        baseline_score,
        best_score,
        direction: cfg.direction,
        kept_count,
        reverted_count,
        total_tokens,
        total_ms: t_start.elapsed().as_millis(),
        curve,
    })
}
