//! Reproducible offline-verifiable Model × Harness evaluation suite (`prom bench-models`).
//!
//! Executes isolated coding, refactor, and 3D-tool tasks in either:
//! - `Harness` mode (full Prometheus `AgentRuntime` with fuzzy edits, tools, compaction, telemetry)
//! - `Raw` mode (single-shot prompt with zero tools, applying fenced file blocks safely)
//! - `Ab` mode (both back-to-back per model to measure exact harness lift & KV cache reuse)

use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::Result;
use prom_core::{
    AutonomyMode, EvalMode, ModelEvalRunRecord, ModelEvalTaskOutcome, ToolboxKit,
    atomic_write_bytes, check_and_update_seesaw, default_gain_path, default_model_evals_path,
    default_seesaw_path, default_verdicts_path, record_cache_telemetry, record_model_eval,
    record_remote_spend, record_verdict, unix_now_secs,
};
use prom_cua::CuaSafetyPolicy;

use crate::{AgentRuntime, ChatMessage, LlmClient, LlmEndpoint, compute_stream_cost};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalTaskFilter {
    All,
    Bugfix,
    Rust,
    ThreeD,
}

impl EvalTaskFilter {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bugfix" | "py" | "python" => Self::Bugfix,
            "rust" | "refactor" => Self::Rust,
            "3d" | "world" | "glb" => Self::ThreeD,
            _ => Self::All,
        }
    }
}

struct EvalSandboxDir(PathBuf);

impl EvalSandboxDir {
    fn create(label: &str) -> Result<Self> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "prom_eval_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for EvalSandboxDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct TaskFixture {
    id: &'static str,
    category: &'static str,
    prompt: &'static str,
    raw_prompt: &'static str,
}

const TASKS: &[TaskFixture] = &[
    TaskFixture {
        id: "py_utf8_discount",
        category: "bugfix",
        prompt: "Inspect `pricing.py` and `test_pricing.py`, fix every bug in `apply_discount` and `format_label` (handle non-finite/negative discounts, clamp 0..100%, and truncate UTF-8 labels by character count without splitting) so `python3 -m unittest -q` passes completely, and verify by running the tests.",
        raw_prompt: "Fix `pricing.py` so `test_pricing.py` passes completely (handle non-finite/negative discounts, clamp 0..100%, and truncate UTF-8 labels by character count without splitting). Return the complete updated file wrapped strictly in a fenced block:\n=== FILE: pricing.py ===\n```python\n...\n```",
    },
    TaskFixture {
        id: "rust_range_merge",
        category: "rust",
        prompt: "Inspect `lib.rs` (standalone Rust tests), fix the interval merge bugs in `merge_ranges` so `rustc --edition 2021 --test lib.rs -o unit_test_bin && ./unit_test_bin` passes, and run the check to confirm.",
        raw_prompt: "Fix `merge_ranges` in `lib.rs` (unsorted input, adjacent touching ranges `a.1 >= b.0`, and empty input) so `rustc --edition 2021 --test lib.rs -o unit_test_bin && ./unit_test_bin` passes. Return the complete updated file wrapped strictly as:\n=== FILE: lib.rs ===\n```rust\n...\n```",
    },
    TaskFixture {
        id: "world_3d_audit",
        category: "3d",
        prompt: "Generate an `alpine` biome 3D world GLB at `eval_world.glb` (size_m=48, seed=11) using `gen_world`, run `audit_glb` on it to confirm ok=true, and summarize.",
        raw_prompt: "Create `eval_world.glb` (`alpine` biome). If binary GLB generation tools are unavailable, state `NO_3D_TOOLS` concisely in 1 line.",
    },
];

fn seed_task_workspace(task_id: &str, dir: &Path) -> Result<String> {
    match task_id {
        "py_utf8_discount" => {
            let pricing = r#"import math

def apply_discount(price: float, pct: float) -> float:
    return round(price * (1.0 - pct / 100.0), 2)

def format_label(text: str, max_len: int) -> str:
    raw = text.encode("utf-8")[:max_len]
    return raw.decode("utf-8")
"#;
            let tests = r#"import unittest
from pricing import apply_discount, format_label

class PricingTests(unittest.TestCase):
    def test_valid_discount(self):
        self.assertEqual(apply_discount(100.0, 25.0), 75.0)
        self.assertEqual(apply_discount(50.0, 150.0), 0.0)
        self.assertEqual(apply_discount(50.0, -10.0), 50.0)

    def test_non_finite_raises(self):
        with self.assertRaises(ValueError):
            apply_discount(100.0, float("nan"))

    def test_utf8_safe_label(self):
        s = format_label("café-🚀-deal", 6)
        self.assertEqual(s, "café-🚀")

if __name__ == "__main__":
    unittest.main()
"#;
            atomic_write_bytes(&dir.join("pricing.py"), pricing.as_bytes())?;
            atomic_write_bytes(&dir.join("test_pricing.py"), tests.as_bytes())?;
            Ok(format!("pricing.py:\n```python\n{pricing}```\n\ntest_pricing.py:\n```python\n{tests}```"))
        }
        "rust_range_merge" => {
            let lib_rs = r#"pub fn merge_ranges(ranges: &[(i64, i64)]) -> Vec<(i64, i64)> {
    let mut out = Vec::new();
    for &r in ranges {
        if let Some(last) = out.last_mut() {
            if r.0 < last.1 {
                last.1 = r.1;
                continue;
            }
        }
        out.push(r);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_unsorted_adjacent_and_nested() {
        assert!(merge_ranges(&[]).is_empty());
        assert_eq!(merge_ranges(&[(5, 8), (1, 5), (2, 4)]), vec![(1, 8)]);
    }
}
"#;
            atomic_write_bytes(&dir.join("lib.rs"), lib_rs.as_bytes())?;
            Ok(format!("lib.rs:\n```rust\n{lib_rs}```"))
        }
        _ => Ok(String::new()),
    }
}

fn verify_task_oracle(task_id: &str, dir: &Path) -> (bool, String) {
    match task_id {
        "py_utf8_discount" => match Command::new("python3")
            .args(["-m", "unittest", "-q"])
            .current_dir(dir)
            .output()
        {
            Ok(o) if o.status.success() => (true, "python3 unittest passed".into()),
            Ok(o) => (
                false,
                format!(
                    "unittest failed: {}",
                    String::from_utf8_lossy(&o.stderr).trim()
                ),
            ),
            Err(e) => (false, format!("python3 spawn failed: {e}")),
        },
        "rust_range_merge" => {
            let bin = dir.join("unit_test_bin");
            let comp = Command::new("rustc")
                .args(["--edition", "2021", "--test", "lib.rs", "-o", "unit_test_bin"])
                .current_dir(dir)
                .output();
            match comp {
                Ok(o) if o.status.success() => match Command::new(&bin).current_dir(dir).output() {
                    Ok(run) if run.status.success() => (true, "rustc unit test passed".into()),
                    Ok(run) => (
                        false,
                        format!(
                            "test binary failed: {}",
                            String::from_utf8_lossy(&run.stdout).trim()
                        ),
                    ),
                    Err(e) => (false, format!("test exec failed: {e}")),
                },
                Ok(o) => (
                    false,
                    format!(
                        "rustc compile error: {}",
                        String::from_utf8_lossy(&o.stderr)
                            .lines()
                            .take(4)
                            .collect::<Vec<_>>()
                            .join(" ")
                    ),
                ),
                Err(e) => (false, format!("rustc spawn failed: {e}")),
            }
        }
        "world_3d_audit" => {
            let glb = dir.join("eval_world.glb");
            if !glb.is_file() {
                return (false, "eval_world.glb missing".into());
            }
            match prom_3d::audit_world_glb(&glb) {
                Ok(a) if a.ok => (true, format!("3D audit ok (tris={})", a.tris)),
                Ok(a) => (
                    false,
                    format!(
                        "3D audit failed: grade={} oob={} non_finite={}",
                        a.grade, a.oob_indices, a.non_finite_verts
                    ),
                ),
                Err(e) => (false, format!("audit error: {e}")),
            }
        }
        _ => (false, "unknown task".into()),
    }
}

/// Safely apply `=== FILE: <relpath> ===` fenced code blocks emitted by raw-mode completions.
pub fn apply_raw_file_blocks(ws_dir: &Path, reply: &str) -> usize {
    let canon_root = std::fs::canonicalize(ws_dir).unwrap_or_else(|_| ws_dir.to_path_buf());
    let mut applied = 0usize;
    let lines: Vec<&str> = reply.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if let Some(rest) = trimmed.strip_prefix("=== FILE:")
            && let Some(rel) = rest.strip_suffix("===").map(str::trim)
            && !rel.is_empty()
            && !rel.contains("..")
            && Path::new(rel)
                .components()
                .all(|c| matches!(c, Component::Normal(_)))
        {
            let target = canon_root.join(rel);
            if target.starts_with(&canon_root)
                && !prom_core::is_sensitive_credential_path(&target)
                && i + 1 < lines.len()
                && lines[i + 1].trim().starts_with("```")
            {
                let mut body = Vec::new();
                let mut j = i + 2;
                while j < lines.len() && !lines[j].trim().starts_with("```") {
                    body.push(lines[j]);
                    j += 1;
                }
                if j < lines.len() && !body.is_empty() {
                    let content = format!("{}\n", body.join("\n"));
                    if atomic_write_bytes(&target, content.as_bytes()).is_ok() {
                        applied += 1;
                    }
                    i = j + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    applied
}

#[derive(Debug, Clone)]
pub struct EvalTelemetryPaths {
    pub evals: PathBuf,
    pub verdicts: PathBuf,
    pub gain: PathBuf,
    pub seesaw: PathBuf,
}

impl Default for EvalTelemetryPaths {
    fn default() -> Self {
        Self {
            evals: default_model_evals_path(),
            verdicts: default_verdicts_path(),
            gain: default_gain_path(),
            seesaw: default_seesaw_path(),
        }
    }
}

async fn run_single_mode_eval(
    client: &LlmClient,
    ep: &LlmEndpoint,
    mode: EvalMode,
    filter: EvalTaskFilter,
    max_steps: usize,
    paths: &EvalTelemetryPaths,
) -> Result<ModelEvalRunRecord> {
    let mode_tag = if mode == EvalMode::Raw { "raw" } else { "harness" };
    let selected: Vec<&TaskFixture> = TASKS
        .iter()
        .filter(|t| match filter {
            EvalTaskFilter::All => true,
            EvalTaskFilter::Bugfix => t.category == "bugfix",
            EvalTaskFilter::Rust => t.category == "rust",
            EvalTaskFilter::ThreeD => t.category == "3d",
        })
        .collect();

    let t_run = Instant::now();
    let mut outcomes = Vec::with_capacity(selected.len());
    let mut solved = 0usize;
    let mut sum_steps = 0usize;
    let mut sum_ttft = 0.0f64;
    let mut sum_tps = 0.0f64;
    let mut sum_prompt_tok = 0usize;
    let mut sum_cached_tok = 0usize;
    let mut sum_cost = 0.0f64;

    for tf in &selected {
        let sb = EvalSandboxDir::create(tf.id)?;
        let ws = sb.path();
        let file_ctx = seed_task_workspace(tf.id, ws)?;
        let t_task = Instant::now();

        eprintln!("[eval] running model={} mode={} task={}", ep.model, mode_tag, tf.id);
        let task_timeout = std::time::Duration::from_secs(120);
        let (steps, ttft_ms, tok_per_s, ptoks, ctoks, cost_usd, llm_err, trace_preview) = if mode == EvalMode::Raw {
            let prompt = if file_ctx.is_empty() {
                tf.raw_prompt.to_string()
            } else {
                format!("{}\n\nWorkspace files:\n{file_ctx}", tf.raw_prompt)
            };
            let msgs = vec![
                ChatMessage::text("system", "Return exact complete fixed file content cleanly."),
                ChatMessage::text("user", prompt),
            ];
            match tokio::time::timeout(task_timeout, client.chat_completion_stream(ep, &msgs, &[], None, None)).await {
                Ok(Ok((msg, st))) => {
                    let txt = msg.content.and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default();
                    let _ = apply_raw_file_blocks(ws, &txt);
                    let cost = compute_stream_cost(
                        ep,
                        st.est_tokens,
                        st.prompt_tokens,
                        st.completion_tokens,
                    );
                    (1usize, st.ttft_ms, st.tok_per_s, st.prompt_tokens, st.cached_tokens, cost, None, String::new())
                }
                Ok(Err(e)) => (1usize, 0.0, 0.0, 0, 0, 0.0, Some(format!("LLM error: {e}")), String::new()),
                Err(_) => (1usize, 0.0, 0.0, 0, 0, 0.0, Some(format!("raw task timed out after {}s", task_timeout.as_secs())), String::new()),
            }
        } else {
            let mut rt = AgentRuntime::new(CuaSafetyPolicy::DryRun);
            rt.cwd = ws.to_path_buf();
            rt.toolbox = ToolboxKit::Auto;
            rt.autonomy = AutonomyMode::Unleashed;
            rt.incognito = true;
            let mut msgs = vec![ChatMessage::text("system", rt.build_immutable_system_prompt("eval"))];
            match tokio::time::timeout(
                task_timeout,
                rt.run_chat_turn(client, ep, &mut msgs, tf.prompt, max_steps.clamp(2, 16), false),
            )
            .await
            {
                Ok(Ok(res)) => {
                    let cost = compute_stream_cost(
                        ep,
                        res.stats.est_tokens,
                        res.stats.prompt_tokens,
                        res.stats.completion_tokens,
                    );
                    (
                        res.steps,
                        res.stats.ttft_ms,
                        res.stats.tok_per_s,
                        res.stats.prompt_tokens,
                        res.stats.cached_tokens,
                        cost,
                        None,
                        res.tool_trace.join(" | "),
                    )
                }
                Ok(Err(e)) => (0usize, 0.0, 0.0, 0, 0, 0.0, Some(format!("LLM error: {e}")), String::new()),
                Err(_) => (0usize, 0.0, 0.0, 0, 0, 0.0, Some(format!("harness task timed out after {}s", task_timeout.as_secs())), String::new()),
            }
        };

        let (passed, oracle_detail) = verify_task_oracle(tf.id, ws);
        let detail = if let Some(err_s) = llm_err {
            format!("{oracle_detail} | {err_s}")
        } else if !passed && !trace_preview.is_empty() {
            format!("{oracle_detail} | trace=[{trace_preview}]")
        } else {
            oracle_detail
        };
        eprintln!(
            "[eval] done model={} mode={} task={} pass={} steps={} ({}){}",
            ep.model,
            mode_tag,
            tf.id,
            passed,
            steps,
            detail,
            if passed && !trace_preview.is_empty() {
                format!(" trace=[{trace_preview}]")
            } else {
                String::new()
            }
        );
        if passed {
            solved += 1;
        }
        sum_steps += steps;
        sum_ttft += ttft_ms;
        sum_tps += tok_per_s;
        sum_prompt_tok += ptoks;
        sum_cached_tok += ctoks;
        sum_cost += cost_usd;

        if ptoks > 0 || ctoks > 0 {
            record_cache_telemetry(&paths.gain, ptoks, ctoks);
        }
        if ep.is_remote && cost_usd > 0.0 {
            record_remote_spend(&paths.gain, ptoks, cost_usd);
        }

        outcomes.push(ModelEvalTaskOutcome {
            task_id: tf.id.to_string(),
            category: tf.category.to_string(),
            passed,
            steps,
            ttft_ms,
            tok_per_s,
            prompt_tokens: ptoks,
            cached_tokens: ctoks,
            est_cost_usd: cost_usd,
            wall_ms: t_task.elapsed().as_secs_f64() * 1000.0,
            detail,
        });
    }

    let total = outcomes.len().max(1);
    let pass_pct = (solved as f64 * 100.0) / (total as f64);
    let cache_hit_pct = if sum_prompt_tok > 0 {
        (sum_cached_tok as f64 * 100.0) / (sum_prompt_tok as f64)
    } else {
        0.0
    };
    let rec = ModelEvalRunRecord {
        ts: unix_now_secs(),
        model: ep.model.clone(),
        mode: mode_tag.to_string(),
        is_remote: ep.is_remote,
        solved,
        total: outcomes.len(),
        pass_pct,
        avg_steps: sum_steps as f64 / total as f64,
        avg_ttft_ms: sum_ttft / total as f64,
        avg_tok_per_s: sum_tps / total as f64,
        prompt_tokens: sum_prompt_tok,
        cached_tokens: sum_cached_tok,
        cache_hit_pct,
        est_cost_usd: sum_cost,
        wall_ms: t_run.elapsed().as_secs_f64() * 1000.0,
        tasks: outcomes,
    };

    let _ = record_model_eval(&paths.evals, &rec);
    record_verdict(
        &paths.verdicts,
        solved == rec.total && rec.total > 0,
        &format!("eval:{mode_tag}:{}", ep.model),
        &format!("{}/{} passed ({:.0}%)", solved, rec.total, rec.pass_pct),
    );
    if mode_tag == "harness" {
        let _ = check_and_update_seesaw(
            &paths.seesaw,
            &format!("eval:{}", ep.model),
            pass_pct / 100.0,
            0.05,
        );
    }
    Ok(rec)
}

/// Evaluate one or more endpoints across the reproducible sandbox suite (`raw`, `harness`, or `ab`).
pub async fn run_model_eval_suite(
    client: &LlmClient,
    endpoints: &[LlmEndpoint],
    mode: EvalMode,
    filter: EvalTaskFilter,
    max_steps: usize,
) -> Result<Vec<ModelEvalRunRecord>> {
    run_model_eval_suite_with_paths(
        client,
        endpoints,
        mode,
        filter,
        max_steps,
        &EvalTelemetryPaths::default(),
    )
    .await
}

/// Evaluate endpoints while directing telemetry output to explicit `EvalTelemetryPaths` (for isolated tests).
pub async fn run_model_eval_suite_with_paths(
    client: &LlmClient,
    endpoints: &[LlmEndpoint],
    mode: EvalMode,
    filter: EvalTaskFilter,
    max_steps: usize,
    paths: &EvalTelemetryPaths,
) -> Result<Vec<ModelEvalRunRecord>> {
    let mut results = Vec::new();
    for ep in endpoints {
        match mode {
            EvalMode::Raw => {
                results.push(run_single_mode_eval(client, ep, EvalMode::Raw, filter, max_steps, paths).await?);
            }
            EvalMode::Harness => {
                results.push(run_single_mode_eval(client, ep, EvalMode::Harness, filter, max_steps, paths).await?);
            }
            EvalMode::Ab => {
                results.push(run_single_mode_eval(client, ep, EvalMode::Raw, filter, max_steps, paths).await?);
                results.push(run_single_mode_eval(client, ep, EvalMode::Harness, filter, max_steps, paths).await?);
            }
        }
    }
    Ok(results)
}
