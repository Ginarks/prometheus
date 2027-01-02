//! Native zero-GIL Rust Prometheus Agent Core (`prom-agent`).
//!
//! Connects `prom_core`, `prom_3d`, `prom_render`, and `prom_cua` into one unified async
//! OpenAI-compatible tool-calling loop with SSE streaming, `reasoning_effort` fallback,
//! live cancel, privacy scrubbing, NanoGPT `/models` + balance + web search + image gen,
//! file checkpoint undo, `bwrap` sandboxing, and 15 native tools.

pub mod eval;
pub mod hill_climb;
pub mod lsp;
pub mod mcp;
pub mod shell;
mod client;
mod compact;
mod schemas;
mod scrub;

pub use client::*;
pub use compact::*;
pub use eval::{
    EvalTaskFilter, EvalTelemetryPaths, ExternalTaskSpec, apply_raw_file_blocks,
    eval_task_ids_for, load_external_task_jsonl, run_external_eval_suite,
    run_external_eval_suite_with_paths, run_model_eval_suite, run_model_eval_suite_with_paths,
};
pub use hill_climb::*;
pub use schemas::*;
pub use scrub::*;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures::StreamExt;
use prom_core::{
    AutonomyMode, BackgroundTaskManager, ConsolidationPlan, ConsolidationReport, ConvVars,
    LlamaServerProps, LocalBackendInfo, NANOGPT_SUBSCRIPTION_USAGE_URL, RemoteModelEntry,
    RouteDecision, SandboxMode, ShellRisk, ToolboxKit, UndoStack, VpnMode,
    apply_consolidation_plan, atomic_write_bytes, audit_test_weakening, build_bwrap_args,
    build_consolidation_prompt,
    build_container_args, build_pagerank_repomap, classify_failure, classify_shell_command,
    collect_consolidation_inputs, default_gain_path, default_inventory_db_path,
    default_knowledge_graph_db_path, default_memory_db_path, default_notes_db_path,
    default_remote_cache_path, default_traces_db_path, delete_note, find_call_edges, find_notes,
    find_symbol_refs, find_symbol_span, forget_memory, get_pattern_warnings, inventory_find,
    inventory_get, inventory_put, inventory_rm, is_bwrap_available, is_container_available,
    kg_add_edge, kg_add_proposition, kg_due_reviews, kg_plan_path, kg_probe_topic,
    kg_record_review, kg_stats, kg_upsert_concept, load_phase_prompt_override,
    load_project_instructions, lookup_remote_model_price_per_m, lookup_remote_model_split_price,
    parse_consolidation_plan, parse_llama_server_props, parse_nanogpt_models_payload,
    parse_tor_proxy_host_port, prom_temp_path, read_file_slice, read_note, recall,
    record_cache_telemetry, record_remote_spend, record_token_saving, record_verdict,
    record_verified_trajectory, remember, resolve_remote_api_key,
    resolve_remote_base_url, resolve_vpn_aware_base_url, resolve_vpn_mode, run_lifecycle_hook,
    save_ranked_remote_models, track_tool_outcome, unix_now_secs, upsert_note,
    validate_local_consolidation_url, validate_note_slug, verify_vpn_guard,
};
use prom_cua::{CuaAction, CuaSafetyPolicy, cua_brain_presets, detect_capabilities, execute_cua_action};
use prom_render::{HeadlessRenderer, RenderOptions};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};

fn scrub_message_value(val: &Value) -> Value {
    match val {
        Value::String(s) => {
            let trimmed = s.trim();
            if (trimmed.starts_with('{') || trimmed.starts_with('['))
                && let Ok(parsed) = serde_json::from_str::<Value>(trimmed)
                && let Ok(clean_s) = serde_json::to_string(&scrub_json_secrets(&parsed))
            {
                return Value::String(clean_s);
            }
            Value::String(scrub_sensitive_text(s))
        }
        Value::Array(arr) => Value::Array(
            arr.iter()
                .map(|item| {
                    if let Some(obj) = item.as_object()
                        && obj.get("type").and_then(|t| t.as_str()) == Some("text")
                        && let Some(txt) = obj.get("text").and_then(|t| t.as_str())
                    {
                        let mut cloned = obj.clone();
                        cloned.insert("text".into(), Value::String(scrub_sensitive_text(txt)));
                        return Value::Object(cloned);
                    }
                    item.clone()
                })
                .collect(),
        ),
        other => other.clone(),
    }
}

fn sanitize_messages_for_endpoint(ep: &LlmEndpoint, messages: &[ChatMessage]) -> Vec<ChatMessage> {
    if !ep.strip_local_memories {
        return messages.to_vec();
    }
    messages
        .iter()
        .map(|m| {
            let mut copy = m.clone();
            copy.content = copy.content.as_ref().map(scrub_message_value);
            if let Some(tcs) = copy.tool_calls.as_mut() {
                for tc in tcs.iter_mut() {
                    if let Value::String(s) = scrub_message_value(&Value::String(tc.function.arguments.clone())) {
                        tc.function.arguments = s;
                    }
                }
            }
            copy
        })
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(Value::String(text.into())),
            tool_call_id: None,
            tool_calls: None,
        }
    }

    pub fn user_with_png_b64(text: impl Into<String>, png_b64: &str) -> Self {
        Self {
            role: "user".into(),
            content: Some(json!([
                { "type": "text", "text": text.into() },
                { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{png_b64}") } }
            ])),
            tool_call_id: None,
            tool_calls: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default = "default_fn_type")]
    pub call_type: String,
    pub function: ToolCallFn,
}

fn default_fn_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFn {
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct LlmEndpoint {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    #[serde(default)]
    pub is_remote: bool,
    #[serde(default)]
    pub is_tee: bool,
    #[serde(default)]
    pub strip_local_memories: bool,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub vpn_mode: VpnMode,
}

impl std::fmt::Debug for LlmEndpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlmEndpoint")
            .field("base_url", &prom_core::scrub_url_credentials(&self.base_url))
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("is_remote", &self.is_remote)
            .field("is_tee", &self.is_tee)
            .field("strip_local_memories", &self.strip_local_memories)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("vpn_mode", &self.vpn_mode)
            .finish()
    }
}

impl LlmEndpoint {
    /// Derive concrete OpenAI-compatible endpoint from a `RouteDecision`.
    pub fn from_route(route: &RouteDecision, api_key: Option<String>) -> Self {
        if route.is_remote {
            let base = resolve_remote_base_url();
            Self {
                base_url: base,
                model: route.model.id.clone(),
                api_key,
                is_remote: true,
                is_tee: route.model.tee_protected,
                strip_local_memories: route.strip_local_memories,
                reasoning_effort: None,
                vpn_mode: VpnMode::Off,
            }
        } else {
            let base = std::env::var("GIN_LOCAL_URL")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "http://127.0.0.1:8080/v1".to_string());
            let clean_id = route
                .model
                .id
                .split('#')
                .next()
                .unwrap_or(&route.model.id)
                .to_string();
            Self {
                base_url: base.trim_end_matches('/').to_string(),
                model: clean_id,
                api_key: None,
                is_remote: false,
                is_tee: true,
                strip_local_memories: false,
                reasoning_effort: None,
                vpn_mode: VpnMode::Off,
            }
        }
    }

    /// Build a remote NanoGPT endpoint directly from a model slug.
    pub fn remote_model(model: impl Into<String>, api_key: Option<String>) -> Self {
        let model_id = model.into();
        let is_tee = model_id.to_ascii_lowercase().starts_with("tee/");
        Self {
            base_url: resolve_remote_base_url(),
            model: model_id,
            api_key,
            is_remote: true,
            is_tee,
            strip_local_memories: !is_tee,
            reasoning_effort: None,
            vpn_mode: VpnMode::Off,
        }
    }

    /// Build a strictly local endpoint (e.g. `http://127.0.0.1:8080/v1`).
    pub fn local(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            model: model.into(),
            api_key: None,
            is_remote: false,
            is_tee: true,
            strip_local_memories: false,
            reasoning_effort: None,
            vpn_mode: VpnMode::Off,
        }
    }

    /// Attach a VPN privacy guard (`Mullvad` or `Tor` with `.onion` URL switch when appropriate).
    pub fn with_vpn(mut self, vpn: VpnMode) -> Self {
        self.vpn_mode = vpn;
        if self.is_remote && vpn == VpnMode::Tor {
            self.base_url = resolve_vpn_aware_base_url(vpn);
        }
        self
    }

    pub fn privacy_badge(&self) -> &'static str {
        if !self.is_remote {
            "LOCAL"
        } else if self.is_tee {
            "TEE"
        } else {
            "REMOTE"
        }
    }
}

/// Live streaming events emitted during a turn (Main or Worker pane).
#[derive(Debug, Clone)]
pub enum AgentEvent {
    Token(String),
    Thinking(String),
    ToolStart { name: String, args: String },
    ToolEnd { name: String, summary: String },
    Stats { ttft_ms: f64, tok_per_s: f64, chars: usize },
    Cancelled,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct StreamStats {
    pub ttft_ms: f64,
    pub elapsed_ms: f64,
    pub est_tokens: usize,
    pub tok_per_s: f64,
    pub cancelled: bool,
    pub finish_reason: Option<String>,
    pub est_cost_usd: f64,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub cache_hit_pct: f64,
    pub infer_tok_per_s: f64,
    pub infer_decode_ms: f64,
    pub infer_prefill_ms: f64,
    pub think_tokens: usize,
    pub spec_drafted: usize,
    pub spec_accepted: usize,
    pub slab_hits: usize,
    pub slab_misses: usize,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct InferUsageMetrics {
    pub decode_tok_per_s: f64,
    pub decode_ms: f64,
    pub prefill_ms: f64,
    pub think_tokens: usize,
    pub spec_drafted: usize,
    pub spec_accepted: usize,
    pub slab_hits: usize,
    pub slab_misses: usize,
}

pub(crate) fn extract_infer_metrics(val: &Value) -> Option<InferUsageMetrics> {
    let m = val.pointer("/usage/prom_infer_metrics")?;
    Some(InferUsageMetrics {
        decode_tok_per_s: m.get("decode_tok_per_s").and_then(|v| v.as_f64()).unwrap_or(0.0),
        decode_ms: m.get("decode_ms").and_then(|v| v.as_f64()).unwrap_or(0.0),
        prefill_ms: m.get("prefill_ms").and_then(|v| v.as_f64()).unwrap_or(0.0),
        think_tokens: m.get("think_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
        spec_drafted: m.get("spec_drafted").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
        spec_accepted: m.get("spec_accepted").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
        slab_hits: m.get("slab_hits").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
        slab_misses: m.get("slab_misses").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
    })
}

fn extract_usage_tokens(val: &Value) -> (usize, usize, usize) {
    let Some(u) = val.get("usage") else {
        return (0, 0, 0);
    };
    let pt = u.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let ct = u.get("completion_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let cached = u
        .pointer("/prompt_tokens_details/cached_tokens")
        .or_else(|| u.get("cache_read_input_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    (pt, ct, cached)
}

pub(crate) fn compute_stream_cost(
    ep: &LlmEndpoint,
    est_tokens: usize,
    prompt_toks: usize,
    comp_toks: usize,
) -> f64 {
    if !ep.is_remote {
        return 0.0;
    }
    let cache_p = default_remote_cache_path();
    if prompt_toks > 0 || comp_toks > 0 {
        let (pp, cp) = lookup_remote_model_split_price(&cache_p, &ep.model);
        return (prompt_toks as f64 / 1_000_000.0) * pp + (comp_toks as f64 / 1_000_000.0) * cp;
    }
    let unit = lookup_remote_model_price_per_m(&cache_p, &ep.model);
    (est_tokens as f64 / 1_000_000.0) * unit
}
#[derive(Debug, Clone, Serialize)]
pub struct AgentTurnResult {
    pub ok: bool,
    pub steps: usize,
    pub model: String,
    pub reply: String,
    pub vars: BTreeMap<String, String>,
    pub tool_trace: Vec<String>,
    pub stats: StreamStats,
    pub files_modified: Vec<String>,
}

#[derive(Debug)]
pub struct ApprovalRequest {
    pub command: String,
    pub reason: String,
    pub respond_to: tokio::sync::oneshot::Sender<bool>,
}

/// Downscale oversized (> 1280px wide) PNG screenshots by 2x before VLM HTTPS upload so remote
/// grounding keeps crisp yellow Vimium badges while slashing payload size and latency.
fn downscale_png_for_vlm(png_bytes: &[u8], orig_w: i32, orig_h: i32) -> (Vec<u8>, i32, i32) {
    if orig_w <= 1280 || orig_h <= 800 {
        return (png_bytes.to_vec(), orig_w.max(1), orig_h.max(1));
    }
    let Ok(decoded) = prom_render::png_dec::decode_png(png_bytes) else {
        return (png_bytes.to_vec(), orig_w.max(1), orig_h.max(1));
    };
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let sw = (w / 2).max(1);
    let sh = (h / 2).max(1);
    let mut rgb = Vec::with_capacity(sw * sh * 3);
    for y in 0..sh {
        let r0 = y * 2;
        let r1 = (r0 + 1).min(h - 1);
        for x in 0..sw {
            let c0 = x * 2;
            let c1 = (c0 + 1).min(w - 1);
            for ch in 0..3 {
                let p00 = decoded.rgba[(r0 * w + c0) * 4 + ch] as u16;
                let p01 = decoded.rgba[(r0 * w + c1) * 4 + ch] as u16;
                let p10 = decoded.rgba[(r1 * w + c0) * 4 + ch] as u16;
                let p11 = decoded.rgba[(r1 * w + c1) * 4 + ch] as u16;
                rgb.push(((p00 + p01 + p10 + p11 + 2) / 4) as u8);
            }
        }
    }
    let out = prom_3d::png_enc::encode_rgb_png(sw as u32, sh as u32, &rgb);
    if out.len() < png_bytes.len() {
        (out, sw as i32, sh as i32)
    } else {
        (png_bytes.to_vec(), w as i32, h as i32)
    }
}

/// Extract bare or fenced `{"action":...}` / `{"op":...}` JSON tool calls when a small local
/// CUA model outputs raw JSON text instead of a structured OpenAI `tool_calls` array.
pub fn recover_cua_text_tool_calls(txt: &str, step: usize) -> Vec<ToolCall> {
    let stripped = txt
        .trim()
        .strip_prefix("```json")
        .or_else(|| txt.trim().strip_prefix("```"))
        .map(|s| s.trim_end().strip_suffix("```").unwrap_or(s).trim())
        .unwrap_or_else(|| txt.trim());
    let mut out = Vec::new();
    let bytes = stripped.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'{' {
            i += 1;
            continue;
        }
        let mut depth = 0i32;
        let mut in_str = false;
        let mut esc = false;
        let mut end = None;
        let mut j = i;
        while j < bytes.len() {
            let b = bytes[j];
            if esc {
                esc = false;
            } else if in_str {
                if b == b'\\' {
                    esc = true;
                } else if b == b'"' {
                    in_str = false;
                }
            } else {
                match b {
                    b'"' => in_str = true,
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            end = Some(j + 1);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            j += 1;
        }
        let Some(end_idx) = end else {
            break;
        };
        let slice = &stripped[i..end_idx];
        if let Ok(val) = serde_json::from_str::<Value>(slice)
            && val.is_object()
        {
            let idx = out.len();
            if val.get("action").is_some() || val.get("op").is_some() {
                out.push(ToolCall {
                    id: format!("cua_inline_{step}_{idx}"),
                    call_type: "function".into(),
                    function: ToolCallFn {
                        name: "cua_act".into(),
                        arguments: json!({ "action_json": val }).to_string(),
                    },
                });
            } else if val.get("text").is_some() && val.get("voice").is_some() {
                out.push(ToolCall {
                    id: format!("cua_inline_{step}_{idx}"),
                    call_type: "function".into(),
                    function: ToolCallFn {
                        name: "speak".into(),
                        arguments: val.to_string(),
                    },
                });
            } else if val.get("command").is_some() {
                out.push(ToolCall {
                    id: format!("cua_inline_{step}_{idx}"),
                    call_type: "function".into(),
                    function: ToolCallFn {
                        name: "vimium".into(),
                        arguments: val.to_string(),
                    },
                });
            }
        }
        i = end_idx;
    }
    out
}

pub struct AgentRuntime {
    pub vars: ConvVars,
    pub bg: BackgroundTaskManager,
    pub cua_policy: CuaSafetyPolicy,
    pub cwd: PathBuf,
    pub sandbox_bwrap: bool,
    pub sandbox_mode: SandboxMode,
    pub toolbox: ToolboxKit,
    pub max_ctx_chars: Option<usize>,
    pub max_turn_cost_usd: Option<f64>,
    pub autonomy: AutonomyMode,
    pub undo: UndoStack,
    pub files_modified: Vec<String>,
    pub incognito: bool,
    pub memory_db: PathBuf,
    pub notes_db: PathBuf,
    pub inventory_db: PathBuf,
    pub traces_db: PathBuf,
    pub kg_db: PathBuf,
    pub allow_remote_vision: bool,
    pub mcp: Option<Arc<mcp::McpRegistry>>,
    pub approval_tx: Option<mpsc::UnboundedSender<ApprovalRequest>>,
    pub lsp_pool: Arc<lsp::LspPool>,
    shell_session: Option<Arc<shell::PersistentShellSession>>,
    http: Option<LlmClient>,
    renderer: Mutex<Option<HeadlessRenderer>>,
}

fn is_code_file_path(path: &str) -> bool {
    matches!(
        std::path::Path::new(path).extension().and_then(|e| e.to_str()),
        Some("py" | "rs" | "js" | "ts" | "tsx" | "jsx" | "go" | "c" | "cpp" | "h" | "sh" | "toml")
    )
}

impl AgentRuntime {
    pub fn new(cua_policy: CuaSafetyPolicy) -> Self {
        Self {
            vars: ConvVars::new(),
            bg: BackgroundTaskManager::new("/tmp/gin_tasks"),
            cua_policy,
            cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            sandbox_bwrap: false,
            sandbox_mode: SandboxMode::Off,
            toolbox: ToolboxKit::All,
            max_ctx_chars: None,
            max_turn_cost_usd: None,
            autonomy: AutonomyMode::Unleashed,
            undo: UndoStack::default(),
            files_modified: Vec::new(),
            incognito: false,
            memory_db: default_memory_db_path(),
            notes_db: default_notes_db_path(),
            inventory_db: default_inventory_db_path(),
            traces_db: default_traces_db_path(),
            kg_db: default_knowledge_graph_db_path(),
            allow_remote_vision: false,
            mcp: None,
            approval_tx: None,
            lsp_pool: Arc::new(lsp::LspPool::default()),
            shell_session: None,
            http: LlmClient::new().ok(),
            renderer: Mutex::new(None),
        }
    }

    fn effective_sandbox_mode(&self) -> SandboxMode {
        if self.sandbox_mode != SandboxMode::Off {
            self.sandbox_mode
        } else if self.sandbox_bwrap {
            SandboxMode::Bwrap
        } else {
            SandboxMode::Off
        }
    }

    async fn authorize_shell_command(&self, cmd: &str) -> Result<()> {
        match classify_shell_command(cmd, self.autonomy) {
            ShellRisk::Safe => Ok(()),
            ShellRisk::Blocked(reason) => bail!("{reason}"),
            ShellRisk::NeedsApproval(reason) => {
                if let Some(tx) = &self.approval_tx {
                    let (ok_tx, ok_rx) = tokio::sync::oneshot::channel();
                    let _ = tx.send(ApprovalRequest {
                        command: cmd.to_string(),
                        reason: reason.clone(),
                        respond_to: ok_tx,
                    });
                    if !ok_rx.await.unwrap_or(false) {
                        bail!("shell command denied by user ({reason})");
                    }
                    Ok(())
                } else {
                    bail!("shell command requires approval ({reason}) under {:?} mode", self.autonomy);
                }
            }
        }
    }

    fn resolve_path(&self, raw: &str) -> PathBuf {
        let trimmed = raw.trim();
        if trimmed.starts_with('/') {
            PathBuf::from(trimmed)
        } else if let Some(rest) = trimmed.strip_prefix("~/")
            && let Ok(h) = std::env::var("HOME")
        {
            PathBuf::from(h).join(rest)
        } else {
            self.cwd.join(trimmed)
        }
    }

    /// Reject ungrounded `cua_act` pixel clicks, invented `vimium follow:<letters>`, or blind
    /// `vimium hints` calls (when user did not ask to merely show hints) during Argus runs.
    pub fn check_argus_click_grounding(
        toolbox: ToolboxKit,
        tool_name: &str,
        raw_args: &str,
        msgs: &[ChatMessage],
    ) -> Option<String> {
        if toolbox != ToolboxKit::Cua || (tool_name != "cua_act" && tool_name != "vimium") {
            return None;
        }
        let user_ctx = msgs
            .iter()
            .find(|m| m.role == "user")
            .and_then(|m| m.content.as_ref()?.as_str())?;
        if !user_ctx.contains("ARGUS WATCHER GOAL:") {
            return None;
        }
        let parsed = serde_json::from_str::<Value>(raw_args).ok()?;
        let goal_line = user_ctx.lines().next().unwrap_or("");
        if tool_name == "vimium" {
            let cmd = parsed.get("command").and_then(|v| v.as_str()).unwrap_or("").trim();
            let low = cmd.to_ascii_lowercase();
            if matches!(low.as_str(), "hints" | "show_hints" | "f" | "hints_tab" | "new_tab_hints")
                && !goal_line.to_ascii_lowercase().contains("hint")
            {
                return Some(
                    "vimium `hints` only displays badges for a human without reading the screen or selecting anything. Call `screen_locate` (e.g. target=\"video\" / button label) to visually pick and click it.".into()
                );
            }
            let letters = low
                .strip_prefix("follow:")
                .or_else(|| low.strip_prefix("hint:"))
                .or_else(|| low.strip_prefix("select:"))
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let hint_letters = letters?;
            let goal_has_letters = goal_line
                .to_ascii_lowercase()
                .split(|c: char| !c.is_ascii_alphanumeric())
                .any(|tok| tok == hint_letters);
            let tool_has_letters = msgs.iter().filter(|m| m.role == "tool").any(|m| {
                m.content
                    .as_ref()
                    .and_then(|v| v.as_str())
                    .and_then(|s| serde_json::from_str::<Value>(s).ok())
                    .and_then(|v| v.get("hint")?.as_str().map(|h| h.eq_ignore_ascii_case(hint_letters)))
                    == Some(true)
            });
            if goal_has_letters || tool_has_letters {
                return None;
            }
            return Some(format!(
                "ungrounded vimium follow:{hint_letters} rejected: hint letters '{hint_letters}' were not provided by user or screen_locate. Call `screen_locate` instead to visually read badges and click the target."
            ));
        }
        let act = parsed.get("action_json").unwrap_or(&parsed);
        let act_name = act.get("action").and_then(|v| v.as_str())?;
        if !matches!(act_name, "click" | "double_click" | "right_click") {
            return None;
        }
        let (Some(cx), Some(cy)) = (
            act.get("x").and_then(|v| v.as_i64()).map(|v| v as i32),
            act.get("y").and_then(|v| v.as_i64()).map(|v| v as i32),
        ) else {
            return None;
        };
        if goal_line.contains(&cx.to_string()) && goal_line.contains(&cy.to_string()) {
            return None;
        }
        let goal_low = goal_line.to_ascii_lowercase();
        let goal_tokens: Vec<&str> = goal_low
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|w| w.len() >= 3)
            .collect();
        for line in user_ctx.lines() {
            if let Some(after) = line.split("bounds=[").nth(1)
                && let Some(inside) = after.split(']').next()
            {
                let nums: Vec<i32> = inside
                    .split(',')
                    .filter_map(|p| p.trim().parse::<i32>().ok())
                    .collect();
                if nums.len() >= 4
                    && cx >= nums[0] - 16
                    && cx <= nums[0] + nums[2] + 16
                    && cy >= nums[1] - 16
                    && cy <= nums[1] + nums[3] + 16
                {
                    return None;
                }
            }
            if let Some(after) = line.split("center=[").nth(1)
                && let Some(inside) = after.split(']').next()
            {
                let nums: Vec<i32> = inside
                    .split(',')
                    .filter_map(|p| p.trim().parse::<i32>().ok())
                    .collect();
                if nums.len() >= 2 && (cx - nums[0]).abs() <= 45 && (cy - nums[1]).abs() <= 35 {
                    let elem_name = line
                        .split("name=\"")
                        .nth(1)
                        .and_then(|s| s.split('"').next())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let name_matches = elem_name
                        .split(|c: char| !c.is_ascii_alphanumeric())
                        .filter(|w| w.len() >= 3)
                        .any(|w| goal_tokens.contains(&w));
                    if name_matches || elem_name.is_empty() {
                        return None;
                    }
                }
            }
        }
        for m in msgs.iter().filter(|m| m.role == "tool") {
            let Some(raw) = m.content.as_ref().and_then(|v| v.as_str()) else {
                continue;
            };
            if let Ok(v) = serde_json::from_str::<Value>(raw)
                && let (Some(tx), Some(ty)) = (
                    v.get("x").and_then(|n| n.as_i64()).map(|n| n as i32),
                    v.get("y").and_then(|n| n.as_i64()).map(|n| n as i32),
                )
                && (cx - tx).abs() <= 45
                && (cy - ty).abs() <= 35
            {
                return None;
            }
        }
        Some(format!(
            "ungrounded click({cx}, {cy}) rejected: coordinates not found in AT-SPI/UI snapshot. Call `screen_locate` first (e.g. target=\"Fullscreen\"/\"Allow this time\") or use keyboard/vimium (`F11`/`space`)."
        ))
    }

    /// Guard writes against `..` workspace escapes and symlinks escaping allowed roots (`cwd` or optionally `temp_dir`).
    fn ensure_write_safe_within(&self, target: &Path, allow_tmp: bool) -> Result<()> {
        if self.autonomy == prom_core::AutonomyMode::Unleashed {
            return Ok(());
        }
        let canon_cwd = std::fs::canonicalize(&self.cwd).unwrap_or_else(|_| self.cwd.clone());
        let has_parent_dir = target.components().any(|c| matches!(c, std::path::Component::ParentDir));
        let canon_tmp = (allow_tmp && !has_parent_dir).then(|| {
            let td = std::env::temp_dir();
            std::fs::canonicalize(&td).unwrap_or(td)
        });
        let within_roots = |p: &Path| -> bool {
            p.starts_with(&canon_cwd) || canon_tmp.as_ref().is_some_and(|t| p.starts_with(t))
        };
        if std::fs::symlink_metadata(target).is_ok_and(|m| m.file_type().is_symlink()) {
            let link_target = std::fs::canonicalize(target).or_else(|_| std::fs::read_link(target))?;
            let resolved = if link_target.is_absolute() {
                link_target
            } else {
                target.parent().unwrap_or(&self.cwd).join(link_target)
            };
            if !within_roots(&resolved) {
                bail!("autonomy guard: refusing to write through symlink `{}` escaping allowed root `{}`", target.display(), canon_cwd.display());
            }
        }
        let mut ancestor = Some(target);
        while let Some(cur) = ancestor {
            if cur.exists() {
                let canon_cur = std::fs::canonicalize(cur)?;
                if !within_roots(&canon_cur) {
                    bail!("autonomy guard: write target `{}` escapes allowed workspace `{}`", target.display(), canon_cwd.display());
                }
                return Ok(());
            }
            ancestor = cur.parent();
        }
        bail!("autonomy guard: unable to verify workspace boundary for `{}`", target.display());
    }

    fn ensure_workspace_write_safe(&self, target: &Path) -> Result<()> {
        self.ensure_write_safe_within(target, false)
    }

    fn ensure_client(&mut self) -> Result<LlmClient> {
        match &self.http {
            Some(c) => Ok(c.clone()),
            None => {
                let c = LlmClient::new()?;
                self.http = Some(c.clone());
                Ok(c)
            }
        }
    }

    fn mcp_tool_schemas(&self) -> Vec<Value> {
        self.mcp.as_ref().map(|r| r.openai_tool_schemas()).unwrap_or_default()
    }

    /// Capture undo checkpoint, write `bytes`, and roll back automatically if an existing
    /// syntactically valid `.py`/`.json`/`.sh` file is broken by the update.
    fn checked_write_with_rollback(
        &mut self,
        path: &Path,
        label: &str,
        bytes: &[u8],
    ) -> Result<Vec<lsp::DiagnosticItem>> {
        let check_syntax_guard = path.is_file()
            && matches!(
                path.extension().and_then(|e| e.to_str()),
                Some("py" | "json" | "sh" | "bash")
            );
        let orig_syntax_ok = check_syntax_guard
            && !lsp::quick_syntax_check(path).iter().any(|d| d.level == "error");
        self.undo.capture(path, label);
        atomic_write_bytes(path, bytes)?;
        let sw = lsp::quick_syntax_check(path);
        if orig_syntax_ok && sw.iter().any(|d| d.level == "error") {
            let _ = self.undo.restore_last();
            let err_summary: String = sw
                .iter()
                .filter(|d| d.level == "error")
                .map(|d| d.message.as_str())
                .collect::<Vec<_>>()
                .join(" | ");
            anyhow::bail!(
                "{label} rolled back in {}: replacement broke syntax ({err_summary}). Fix indentation and retry.",
                path.display()
            );
        }
        self.files_modified.push(path.display().to_string());
        Ok(sw)
    }

    pub async fn dispatch_tool(
        &mut self,
        name: &str,
        raw_args: &str,
    ) -> Result<(String, Option<String>)> {
        let expanded = self.vars.expand(raw_args);
        let trimmed_args = expanded.trim();
        let args: Value = if trimmed_args.is_empty() {
            json!({})
        } else {
            let parsed: Value = serde_json::from_str(trimmed_args)
                .with_context(|| format!("invalid JSON arguments for tool `{name}`"))?;
            if !parsed.is_object() {
                bail!("tool `{name}` requires a JSON object for arguments");
            }
            parsed
        };
        match name {
            "read_file" => {
                let p = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
                if self.autonomy != prom_core::AutonomyMode::Unleashed {
                    let check_p = self.resolve_path(p.trim_start_matches('@').split('#').next().unwrap_or(p));
                    if prom_core::is_sensitive_credential_path(&check_p) {
                        bail!("autonomy guard: refusing read of credential/secret file `{}`", check_p.display());
                    }
                }
                let s = args.get("start_line").or_else(|| args.get("line_start")).and_then(|v| v.as_u64());
                let e = args.get("end_line").or_else(|| args.get("line_end")).and_then(|v| v.as_u64());
                let spec = match (s, e) {
                    (Some(a), Some(b)) => format!("{p}#L{a}-L{b}"),
                    (Some(a), None) => format!("{p}#L{a}"),
                    _ => p.to_string(),
                };
                let (lbl, content) = read_file_slice(&spec, &self.cwd, 12_000)?;
                Ok((serde_json::to_string(&json!({ "ok": true, "label": lbl, "content": content }))?, None))
            }
            "write_file" => {
                let p_raw = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
                let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
                if p_raw.trim().is_empty() {
                    bail!("write_file requires non-empty path");
                }
                let cleaned_owned;
                let write_body = if is_code_file_path(p_raw) {
                    cleaned_owned = compact::strip_sequential_line_numbers(content);
                    cleaned_owned.as_str()
                } else {
                    content
                };
                let path = self.resolve_path(p_raw);
                self.ensure_workspace_write_safe(&path)?;
                let sw = self.checked_write_with_rollback(&path, "write_file", write_body.as_bytes())?;
                let mut res = json!({ "ok": true, "path": path.display().to_string(), "bytes": write_body.len() });
                if !sw.is_empty() {
                    res["syntax_warnings"] = json!(sw);
                }
                Ok((serde_json::to_string(&res)?, None))
            }
            "edit_file" => {
                let p_raw = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
                let target = args.get("target").and_then(|v| v.as_str()).unwrap_or("");
                let raw_repl = args.get("replacement").and_then(|v| v.as_str()).unwrap_or("");
                let clean_r;
                let repl = if is_code_file_path(p_raw) {
                    clean_r = compact::strip_sequential_line_numbers(raw_repl);
                    clean_r.as_str()
                } else {
                    raw_repl
                };
                let exact_only = args.get("exact").and_then(|v| v.as_bool()).unwrap_or(false);
                let replace_all = args.get("replace_all").and_then(|v| v.as_bool()).unwrap_or(false);
                let path = self.resolve_path(p_raw);
                self.ensure_workspace_write_safe(&path)?;
                let orig = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
                let (updated, match_mode) = match fuzzy_edit_replace_with_opts(&orig, target, repl, exact_only, replace_all) {
                    Ok(pair) => pair,
                    Err(e) => {
                        let first_tok = target.lines().next().unwrap_or("").trim();
                        let hint: String = orig
                            .lines()
                            .enumerate()
                            .filter(|(_, l)| !first_tok.is_empty() && l.contains(first_tok.split('(').next().unwrap_or(first_tok)))
                            .take(4)
                            .map(|(idx, l)| format!("{}: {}", idx + 1, l))
                            .collect::<Vec<_>>()
                            .join("\n");
                        let tip = "Tip: if edit_file fails to match cleanly, use write_file with the complete updated file content instead.";
                        if hint.is_empty() {
                            anyhow::bail!("edit failed in {}: {e:#}\n{tip}", path.display());
                        }
                        anyhow::bail!("edit failed in {}: {e:#}\nClosest matching lines:\n{hint}\n{tip}", path.display());
                    }
                };
                let sw = self.checked_write_with_rollback(&path, "edit_file", updated.as_bytes())?;
                let mut res = json!({ "ok": true, "path": path.display().to_string(), "match_mode": match_mode });
                if !sw.is_empty() {
                    res["syntax_warnings"] = json!(sw);
                }
                Ok((serde_json::to_string(&res)?, None))
            }
            "grep_search" => {
                let pat = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("");
                let root = args.get("path").and_then(|v| v.as_str()).map(|p| self.resolve_path(p)).unwrap_or_else(|| self.cwd.clone());
                let skip_creds = self.autonomy != prom_core::AutonomyMode::Unleashed;
                let re = regex::RegexBuilder::new(pat)
                    .size_limit(256 * 1024)
                    .build()
                    .context("invalid or oversized regex pattern")?;
                let mut hits = Vec::new();
                fn push_match(hits: &mut Vec<String>, p: &Path, idx: usize, line: &str) {
                    let clean = scrub_sensitive_text(line.trim());
                    let clipped: String = clean.chars().take(180).collect();
                    hits.push(format!("{}:{}: {clipped}", p.display(), idx + 1));
                }
                fn walk(dir: &Path, re: &Regex, hits: &mut Vec<String>, depth: usize, skip_creds: bool) {
                    if depth > 4 || hits.len() >= 60 { return; }
                    let Ok(rd) = std::fs::read_dir(dir) else { return; };
                    for ent in rd.flatten() {
                        if ent.file_type().is_ok_and(|t| t.is_symlink()) { continue; }
                        let p = ent.path();
                        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                        if is_ignored_walk_dir(name) { continue; }
                        if skip_creds && prom_core::is_sensitive_credential_path(&p) { continue; }
                        if p.is_dir() {
                            walk(&p, re, hits, depth + 1, skip_creds);
                        } else if p.is_file() && p.metadata().map(|m| m.len() < 512_000).unwrap_or(false)
                            && let Ok(txt) = std::fs::read_to_string(&p)
                        {
                            for (idx, line) in txt.lines().enumerate() {
                                if re.is_match(line) {
                                    push_match(hits, &p, idx, line);
                                    if hits.len() >= 60 { break; }
                                }
                            }
                        }
                    }
                }
                if root.is_file() {
                    if skip_creds && prom_core::is_sensitive_credential_path(&root) {
                        bail!("autonomy guard: refusing grep on credential file `{}`", root.display());
                    }
                    if root.metadata().map(|m| m.len() < 1_048_576).unwrap_or(false)
                        && let Ok(txt) = std::fs::read_to_string(&root)
                    {
                        for (idx, line) in txt.lines().enumerate() {
                            if re.is_match(line) {
                                push_match(&mut hits, &root, idx, line);
                                if hits.len() >= 60 { break; }
                            }
                        }
                    }
                } else {
                    walk(&root, &re, &mut hits, 0, skip_creds);
                }
                Ok((serde_json::to_string(&json!({ "ok": true, "matches": hits }))?, None))
            }
            "list_files" => {
                let root = args.get("path").and_then(|v| v.as_str()).map(|p| self.resolve_path(p)).unwrap_or_else(|| self.cwd.clone());
                let mut files = Vec::new();
                fn ls_walk(dir: &Path, base: &Path, files: &mut Vec<String>, depth: usize) {
                    if depth > 3 || files.len() >= 120 { return; }
                    let Ok(rd) = std::fs::read_dir(dir) else { return; };
                    for ent in rd.flatten() {
                        if ent.file_type().is_ok_and(|t| t.is_symlink()) { continue; }
                        let p = ent.path();
                        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                        if is_ignored_walk_dir(name) { continue; }
                        let rel = p.strip_prefix(base).unwrap_or(&p).display().to_string();
                        if p.is_dir() {
                            files.push(format!("{rel}/"));
                            ls_walk(&p, base, files, depth + 1);
                        } else {
                            files.push(rel);
                        }
                        if files.len() >= 120 { break; }
                    }
                }
                ls_walk(&root, &root, &mut files, 0);
                files.sort();
                Ok((serde_json::to_string(&json!({ "ok": true, "root": root.display().to_string(), "files": files }))?, None))
            }
            "gen_world" => {
                let out_raw = args.get("out_glb").and_then(|v| v.as_str()).unwrap_or("/tmp/agent_world.glb");
                let out_p = self.resolve_path(out_raw);
                self.ensure_write_safe_within(&out_p, true)?;
                let biome = args.get("biome").and_then(|v| v.as_str()).unwrap_or("island");
                let seed = args.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
                let size_m = args.get("size_m").and_then(|v| v.as_f64()).unwrap_or(64.0) as f32;
                let meta = prom_3d::generate_world_glb(&out_p, biome, seed, size_m, 96, 512, 0.14)?;
                let out_str = out_p.display().to_string();
                let _ = self.vars.set("LAST_3D", &out_str);
                Ok((serde_json::to_string(&meta)?, None))
            }
            "compose_scene" => {
                let w_raw = args.get("world_glb").and_then(|v| v.as_str()).unwrap_or("/tmp/agent_world.glb");
                let a_raw = args.get("actor_glb").and_then(|v| v.as_str()).unwrap_or("");
                let out_raw = args.get("out_glb").and_then(|v| v.as_str()).unwrap_or("/tmp/agent_scene.glb");
                let w_p = self.resolve_path(w_raw);
                let a_p = self.resolve_path(a_raw);
                let out_p = self.resolve_path(out_raw);
                if prom_core::is_sensitive_credential_path(&w_p) || prom_core::is_sensitive_credential_path(&a_p) {
                    bail!("security guard: refusing to read credential path in compose_scene");
                }
                self.ensure_write_safe_within(&out_p, true)?;
                let x = args.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let z = args.get("z").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let yaw = args.get("yaw_deg").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let placement = prom_3d::ActorPlacement {
                    name: "Actor_0".into(),
                    glb: a_p,
                    x,
                    z,
                    yaw_deg: yaw,
                    scale: 1.0,
                };
                let meta = prom_3d::compose_scene_glb(&w_p, &[placement], &out_p)?;
                let out_str = out_p.display().to_string();
                let _ = self.vars.set("LAST_3D", &out_str);
                Ok((serde_json::to_string(&meta)?, None))
            }
            "audit_glb" => {
                let p_raw = args.get("path").and_then(|v| v.as_str()).unwrap_or("/tmp/agent_world.glb");
                let p = self.resolve_path(p_raw);
                if prom_core::is_sensitive_credential_path(&p) {
                    bail!("security guard: refusing to audit credential path `{}`", p.display());
                }
                let audit = prom_3d::audit_world_glb(&p)?;
                Ok((serde_json::to_string(&audit)?, None))
            }
            "render_4panel" => {
                let glb_raw = args.get("glb_path").and_then(|v| v.as_str()).unwrap_or("/tmp/agent_world.glb");
                let out_raw = args.get("out_png").and_then(|v| v.as_str()).unwrap_or("/tmp/agent_4panel.png");
                let glb_p = self.resolve_path(glb_raw);
                let out_p = self.resolve_path(out_raw);
                if prom_core::is_sensitive_credential_path(&glb_p) {
                    bail!("security guard: refusing to read credential path `{}`", glb_p.display());
                }
                self.ensure_write_safe_within(&out_p, true)?;
                let shader = args.get("shader").and_then(|v| v.as_str()).unwrap_or("default");
                let doc = prom_3d::parse_glb(&glb_p)?;
                let mut guard = self.renderer.lock().unwrap();
                if guard.is_none() { *guard = Some(HeadlessRenderer::new()?); }
                let res = guard.as_mut().unwrap().render_world_4panel_png(
                    &doc,
                    &RenderOptions { width: 640, height: 440, shader: shader.to_string(), ..Default::default() },
                    &out_p,
                )?;
                let out_str = out_p.display().to_string();
                let _ = self.vars.set("LAST_PREVIEW", &out_str);
                Ok((serde_json::to_string(&json!({ "ok": true, "out_png": out_str, "elapsed_ms": res.elapsed_ms, "shader": res.shader }))?, None))
            }
            "see_image" => {
                let p_raw = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
                let question = args.get("question").and_then(|v| v.as_str()).unwrap_or("Inspect this visual.");
                let p = self.resolve_path(p_raw);
                if prom_core::is_sensitive_credential_path(&p) {
                    bail!("security guard: refusing to inspect credential path `{}`", p.display());
                }
                let png_path = if p.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("glb")) == Some(true) {
                    let doc = prom_3d::parse_glb(&p)?;
                    let mut guard = self.renderer.lock().unwrap();
                    if guard.is_none() { *guard = Some(HeadlessRenderer::new()?); }
                    let out_p = prom_temp_path("prom_see_3d.png");
                    let _ = guard.as_mut().unwrap().render_world_4panel_png(
                        &doc,
                        &RenderOptions { width: 640, height: 440, shader: "default".into(), ..Default::default() },
                        &out_p,
                    )?;
                    out_p
                } else {
                    p
                };
                let bytes = std::fs::read(&png_path).with_context(|| format!("reading {}", png_path.display()))?;
                let b64 = STANDARD.encode(&bytes);
                Ok((serde_json::to_string(&json!({ "ok": true, "image_path": png_path.display().to_string(), "question": question }))?, Some(b64)))
            }
            "cua_inspect" => {
                let windows: Vec<Value> = prom_cua::query_hyprland_windows()
                    .ok()
                    .and_then(|v| v.as_array().cloned())
                    .unwrap_or_default()
                    .into_iter()
                    .take(24)
                    .map(|w| json!({
                        "class": w.get("class").cloned().unwrap_or(Value::Null),
                        "title": w.get("title").cloned().unwrap_or(Value::Null),
                        "workspace": w.pointer("/workspace/id").cloned().unwrap_or(Value::Null),
                        "at": w.get("at").cloned().unwrap_or(Value::Null),
                        "size": w.get("size").cloned().unwrap_or(Value::Null),
                        "focused": w.get("focusHistoryID").and_then(|x| x.as_i64()) == Some(0),
                    }))
                    .collect();
                let ui_snapshot = prom_cua::read_ui_snapshot().ok();
                Ok((serde_json::to_string(&json!({ "capabilities": detect_capabilities(), "installed_apps": prom_cua::detect_installed_apps(), "windows": windows, "ui_snapshot": ui_snapshot, "brains": cua_brain_presets(), "policy": self.cua_policy }))?, None))
            }
            "cua_act" => {
                let act_val = match args.get("action_json") {
                    Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| json!({})),
                    Some(v) => v.clone(),
                    None => args,
                };
                if act_val.get("op").is_some() {
                    let ui_act: prom_cua::UiAction = serde_json::from_value(act_val)?;
                    if self.cua_policy == CuaSafetyPolicy::ReadOnly {
                        bail!("ReadOnly CUA policy forbids semantic UI dispatch");
                    }
                    if self.cua_policy == CuaSafetyPolicy::DryRun {
                        return Ok((
                            json!({
                                "ok": true,
                                "dry_run": true,
                                "ui_action": ui_act,
                                "socket": prom_cua::default_ui_socket_path(),
                            })
                            .to_string(),
                            None,
                        ));
                    }
                    let sock = prom_cua::default_ui_socket_path();
                    let resp = prom_cua::request_ui_ipc(
                        &sock,
                        &prom_cua::UiIpcRequest::Dispatch { action: ui_act },
                    )?;
                    return Ok((serde_json::to_string(&resp)?, None));
                }
                let pre_focus_target = if act_val
                    .get("action")
                    .and_then(|v| v.as_str())
                    .is_some_and(|a| matches!(a, "type" | "key" | "click" | "double_click" | "scroll"))
                {
                    act_val
                        .get("window")
                        .or_else(|| act_val.get("target"))
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                } else {
                    None
                };
                if let Some(win_target) = pre_focus_target {
                    execute_cua_action(
                        &CuaAction::FocusWindow { target: win_target },
                        self.cua_policy,
                    )?;
                }
                let act: CuaAction = serde_json::from_value(act_val)?;
                let mut res = execute_cua_action(&act, self.cua_policy)?;
                let img_b64 = res.as_object_mut().and_then(|m| m.remove("image_base64")).and_then(|v| v.as_str().map(str::to_string));
                Ok((serde_json::to_string(&res)?, img_b64))
            }
            "speak" => {
                let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
                let voice = args
                    .get("voice")
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                if text.is_empty() {
                    bail!("speak requires non-empty `text`");
                }
                if self.cua_policy == CuaSafetyPolicy::ReadOnly {
                    bail!("ReadOnly CUA policy forbids audio output (`speak`)");
                }
                if self.cua_policy == CuaSafetyPolicy::DryRun {
                    let (parsed_voice, body) = prom_core::parse_speak_input(&text, voice.as_deref());
                    let lang = prom_core::detect_speech_lang(&body);
                    return Ok((
                        json!({
                            "ok": true,
                            "dry_run": true,
                            "text": body,
                            "voice": parsed_voice.unwrap_or_else(|| "auto".into()),
                            "lang": lang,
                        })
                        .to_string(),
                        None,
                    ));
                }
                let report = tokio::task::spawn_blocking(move || {
                    prom_core::speak_text(&text, voice.as_deref(), true)
                })
                .await??;
                Ok((serde_json::to_string(&report)?, None))
            }
            "vimium" => {
                let command = args.get("command").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
                let text = args.get("text").and_then(|v| v.as_str()).map(str::to_string);
                let submit = args.get("submit").and_then(|v| v.as_bool()).unwrap_or(true);
                let window = args.get("window").and_then(|v| v.as_str()).map(str::to_string);
                let policy = self.cua_policy;
                let res = tokio::task::spawn_blocking(move || {
                    prom_cua::vimium::execute_vimium_command(
                        &command,
                        text.as_deref(),
                        submit,
                        window.as_deref(),
                        policy,
                    )
                })
                .await??;
                Ok((serde_json::to_string(&res)?, None))
            }
            "screen_locate" => {
                let target = args.get("target").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
                if target.is_empty() {
                    bail!("screen_locate requires non-empty `target`");
                }
                if self.cua_policy == CuaSafetyPolicy::DryRun {
                    return Ok((
                        json!({
                            "ok": true,
                            "dry_run": true,
                            "target": target,
                            "x": 500,
                            "y": 400,
                        })
                        .to_string(),
                        None,
                    ));
                }
                let caps = detect_capabilities();
                let capture_tool = caps
                    .capture_tool
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("no capture backend available (`grim`/`scrot`)"))?;
                let active_win = prom_cua::query_hyprland_windows()
                    .ok()
                    .and_then(|v| {
                        v.as_array().and_then(|arr| {
                            arr.iter()
                                .find(|w| w.get("focusHistoryID").and_then(|x| x.as_i64()) == Some(0))
                                .cloned()
                        })
                    });
                let (wx, wy, ww, wh) = active_win
                    .as_ref()
                    .and_then(|w| {
                        let at = w.get("at")?.as_array()?;
                        let sz = w.get("size")?.as_array()?;
                        Some((
                            at.first()?.as_i64()? as i32,
                            at.get(1)?.as_i64()? as i32,
                            sz.first()?.as_i64()? as i32,
                            sz.get(1)?.as_i64()? as i32,
                        ))
                    })
                    .unwrap_or((0, 0, 0, 0));
                let active_cls = active_win
                    .as_ref()
                    .and_then(|w| w.get("class").and_then(|v| v.as_str()))
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let is_browser = ["firefox", "chromium", "google-chrome", "brave", "vivaldi", "zen-browser"]
                    .iter()
                    .any(|b| active_cls.contains(b));
                let target_low = target.to_ascii_lowercase();
                let is_media_ctrl = [
                    "fullscreen",
                    "full screen",
                    "play",
                    "pause",
                    "mute",
                    "volume",
                    "captions",
                    "subtitles",
                    "theater",
                    "miniplayer",
                    "settings",
                ]
                .iter()
                .any(|k| target_low.contains(k));
                if is_browser && is_media_ctrl && ww > 40 && wh > 40 {
                    let policy = self.cua_policy;
                    let mx = wx + ww / 2;
                    let my = wy + wh / 2;
                    let _ = tokio::task::spawn_blocking(move || {
                        let r = execute_cua_action(&CuaAction::Move { x: mx, y: my }, policy);
                        std::thread::sleep(std::time::Duration::from_millis(120));
                        r
                    })
                    .await;
                }
                let use_vimium = is_browser
                    && args.get("vimium").and_then(|v| v.as_bool()).unwrap_or(true)
                    && self.allow_remote_vision
                    && resolve_remote_api_key().is_some();
                if use_vimium {
                    let policy = self.cua_policy;
                    let _ = tokio::task::spawn_blocking(move || {
                        let r = prom_cua::vimium::execute_vimium_command("hints", None, false, None, policy);
                        std::thread::sleep(std::time::Duration::from_millis(160));
                        r
                    })
                    .await;
                }
                let out_path = PathBuf::from("/tmp/prom_cua_locate.png");
                let mut cmd = std::process::Command::new(capture_tool);
                if capture_tool == "grim" && ww > 20 && wh > 20 {
                    cmd.args(["-g", &format!("{wx},{wy} {ww}x{wh}")]);
                }
                let st = cmd.arg(&out_path).status()?;
                if !st.success() {
                    if use_vimium {
                        let _ = prom_cua::vimium::execute_vimium_command("escape", None, false, None, self.cua_policy);
                    }
                    bail!("screenshot command '{capture_tool}' exited with {st}");
                }
                let png_bytes = std::fs::read(&out_path)?;
                let (orig_w, orig_h) = if png_bytes.len() >= 24 && &png_bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
                    (
                        u32::from_be_bytes([png_bytes[16], png_bytes[17], png_bytes[18], png_bytes[19]]) as i32,
                        u32::from_be_bytes([png_bytes[20], png_bytes[21], png_bytes[22], png_bytes[23]]) as i32,
                    )
                } else {
                    (ww.max(1280), wh.max(720))
                };
                let (vlm_bytes, send_w, send_h) = downscale_png_for_vlm(&png_bytes, orig_w, orig_h);
                let b64 = STANDARD.encode(&vlm_bytes);
                if self.allow_remote_vision
                    && let Some(key) = resolve_remote_api_key()
                {
                    let mut vlm_ep = LlmEndpoint::remote_model("Qwen/Qwen2.5-VL-72B-Instruct", Some(key));
                    vlm_ep.vpn_mode = prom_core::resolve_vpn_mode();
                    let client = self.ensure_client()?;
                    let prompt = if use_vimium {
                        format!(
                            "Look at this {send_w}x{send_h} browser screenshot showing yellow Vimium link-hint badges (`A`, `SS`, `DF`, ...). To activate \"{target}\": 1) If a yellow hint badge sits on/near it, reply ONLY `{{\"hint\": \"<letters>\"}}`. 2) Otherwise if clearly visible, reply ONLY `{{\"x\": <int>, \"y\": <int>}}`. 3) If \"{target}\" is NOT visible on screen (never guess!), reply ONLY `{{\"found\": false}}`."
                        )
                    } else {
                        format!(
                            "Look at this {send_w}x{send_h} UI screenshot. If \"{target}\" is visible, reply ONLY `{{\"x\": <int>, \"y\": <int>}}` giving its pixel center. If NOT clearly visible, reply ONLY `{{\"found\": false}}`."
                        )
                    };
                    let vlm_msgs = vec![ChatMessage::user_with_png_b64(prompt, &b64)];
                    let vlm_res = client
                        .chat_completion_stream(&vlm_ep, &vlm_msgs, &[], None, None)
                        .await;
                    let txt = match vlm_res {
                        Ok((vlm_reply, _)) => vlm_reply.content.as_ref().and_then(|v| v.as_str()).unwrap_or("").to_string(),
                        Err(e) => {
                            if use_vimium {
                                let _ = prom_cua::vimium::execute_vimium_command("escape", None, false, None, self.cua_policy);
                            }
                            return Err(e);
                        }
                    };
                    if let Some((start, end)) = txt.find('{').and_then(|s| txt[s..].find('}').map(|e| (s, s + e + 1)))
                        && let Ok(parsed) = serde_json::from_str::<Value>(&txt[start..end])
                    {
                        if parsed.get("found").and_then(|v| v.as_bool()) == Some(false) {
                            if use_vimium {
                                let _ = prom_cua::vimium::execute_vimium_command("escape", None, false, None, self.cua_policy);
                            }
                            return Ok((
                                json!({
                                    "ok": false,
                                    "found": false,
                                    "target": target,
                                    "hint": "Element not clearly visible on screen right now — do NOT guess coordinates; tell the user clearly (or try F11 if fullscreen was requested).",
                                })
                                .to_string(),
                                None,
                            ));
                        }
                        if use_vimium
                            && let Some(hint_str) = parsed.get("hint").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty())
                        {
                            let follow_cmd = format!("follow:{hint_str}");
                            let policy = self.cua_policy;
                            let h_copy = hint_str.to_string();
                            let follow_res = tokio::task::spawn_blocking(move || {
                                prom_cua::vimium::execute_vimium_command(&follow_cmd, None, false, None, policy)
                            })
                            .await?;
                            let ok_follow = follow_res.is_ok();
                            if !ok_follow {
                                let _ = prom_cua::vimium::execute_vimium_command("escape", None, false, None, self.cua_policy);
                            } else {
                                return Ok((
                                    json!({
                                        "ok": true,
                                        "mode": "vimium_hint",
                                        "target": target,
                                        "hint": h_copy,
                                        "clicked": true,
                                    })
                                    .to_string(),
                                    None,
                                ));
                            }
                        }
                        if use_vimium {
                            let _ = prom_cua::vimium::execute_vimium_command("escape", None, false, None, self.cua_policy);
                        }
                        if let (Some(lx), Some(ly)) = (
                            parsed.get("x").and_then(|v| v.as_i64()),
                            parsed.get("y").and_then(|v| v.as_i64()),
                        ) {
                            let log_w = if ww > 20 { ww } else { orig_w };
                            let log_h = if wh > 20 { wh } else { orig_h };
                            let sx = log_w as f64 / send_w.max(1) as f64;
                            let sy = log_h as f64 / send_h.max(1) as f64;
                            let abs_x = wx + ((lx as f64 * sx).round() as i32).clamp(0, log_w);
                            let abs_y = wy + ((ly as f64 * sy).round() as i32).clamp(0, log_h);
                            return Ok((
                                json!({
                                    "ok": true,
                                    "target": target,
                                    "x": abs_x,
                                    "y": abs_y,
                                    "window_origin": [wx, wy],
                                    "image_size": [orig_w, orig_h],
                                    "sent_size": [send_w, send_h],
                                })
                                .to_string(),
                                None,
                            ));
                        }
                    } else if use_vimium {
                        let _ = prom_cua::vimium::execute_vimium_command("escape", None, false, None, self.cua_policy);
                    }
                } else if use_vimium {
                    let _ = prom_cua::vimium::execute_vimium_command("escape", None, false, None, self.cua_policy);
                }
                Ok((
                    json!({
                        "ok": false,
                        "target": target,
                        "screenshot": out_path.display().to_string(),
                        "hint": "No VLM coordinate response available (offline mode or VLM unavailable); inspect AT-SPI controls, use Vimium (`hints`/`focus_input`/`open`), try `cua_act` `key=\"F11\"` (fullscreen) or `space` (play/pause), or launch `prom argus --mode hybrid` with a NanoGPT API key for visual grounding.",
                    })
                    .to_string(),
                    None,
                ))
            }
            "bg_cmd" => {
                let cmd = args.get("cmd").and_then(|v| v.as_str()).unwrap_or("true");
                let gpu = args.get("gpu").and_then(|v| v.as_bool()).unwrap_or(false);
                self.authorize_shell_command(cmd).await?;
                let eff_sandbox = self.effective_sandbox_mode();
                let eff_cmd = if let Some((rt_bin, net_none)) = eff_sandbox.container_runtime()
                    && is_container_available(rt_bin)
                {
                    let argv = build_container_args(rt_bin, cmd, &self.cwd, net_none);
                    argv.iter().map(|a| format!("'{}'", a.replace('\'', "'\\''"))).collect::<Vec<_>>().join(" ")
                } else if eff_sandbox == SandboxMode::Bwrap && is_bwrap_available() {
                    let argv = build_bwrap_args(&["sh", "-c", cmd], &self.cwd, true);
                    argv.iter().map(|a| format!("'{}'", a.replace('\'', "'\\''"))).collect::<Vec<_>>().join(" ")
                } else {
                    cmd.to_string()
                };
                let mut snap = self.bg.start_cmd(&eff_cmd, Some(&self.cwd), gpu, 10_000).await?;
                let raw_len = snap.tail.len();
                snap.tail = compress_cli_output(&snap.tail, 2400);
                if snap.tail.len() < raw_len {
                    record_token_saving(&default_gain_path(), raw_len, snap.tail.len());
                }
                let mut val = serde_json::to_value(&snap)?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("workspace_root".into(), json!(self.cwd.to_string_lossy()));
                    if snap.tail.contains("Ran 0 tests") || snap.tail.contains("No such file or directory") {
                        obj.insert(
                            "note".into(),
                            json!(format!("Commands start directly in workspace root '{}'; use relative paths directly without 'cd'.", self.cwd.display())),
                        );
                    }
                }
                Ok((val.to_string(), None))
            }
            "session_shell" => {
                let cmd = args.get("cmd").and_then(|v| v.as_str()).unwrap_or("true");
                let reset_first = args.get("reset").and_then(|v| v.as_bool()).unwrap_or(false);
                self.authorize_shell_command(cmd).await?;
                if self.shell_session.is_none() {
                    self.shell_session = Some(Arc::new(shell::PersistentShellSession::new(
                        &self.cwd,
                        self.effective_sandbox_mode(),
                    )));
                }
                let sess = self.shell_session.as_ref().expect("initialized shell session").clone();
                if reset_first {
                    sess.reset();
                }
                let cmd_owned = cmd.to_string();
                let res = tokio::task::spawn_blocking(move || sess.exec(&cmd_owned)).await??;
                let raw_len = res.output.len();
                let comp = compress_cli_output(&res.output, 2400);
                if comp.len() < raw_len {
                    record_token_saving(&default_gain_path(), raw_len, comp.len());
                }
                let mut resp = json!({
                    "ok": res.exit_code == 0,
                    "exit_code": res.exit_code,
                    "cwd": res.pwd,
                    "workspace_root": self.cwd.to_string_lossy(),
                    "output": comp
                });
                let ws_str = self.cwd.to_string_lossy();
                if res.pwd != ws_str.as_ref() {
                    resp["note"] = json!(format!(
                        "Active shell cwd is '{}', whereas workspace root is '{}'. Pass {{\"reset\":true}} or 'cd {}' before running project tests.",
                        res.pwd, ws_str, ws_str
                    ));
                }
                Ok((resp.to_string(), None))
            }
            "web_fetch" => {
                let url = args.get("url").and_then(|v| v.as_str()).unwrap_or("").trim();
                if !url.starts_with("http://") && !url.starts_with("https://") {
                    bail!("web_fetch url must start with http:// or https://");
                }
                let client = self.ensure_client()?;
                let (status, text) = client.fetch_url_text(url, 6000).await?;
                Ok((serde_json::to_string(&json!({ "ok": (200..400).contains(&status), "status": status, "url": url, "text": text }))?, None))
            }
            "web_search" => {
                let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("").trim();
                let key = resolve_remote_api_key();
                let client = self.ensure_client()?;
                let val = client.web_search(query, key.as_deref()).await?;
                Ok((serde_json::to_string(&val)?, None))
            }
            "scrape_urls" => {
                let urls: Vec<String> = args
                    .get("urls")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                    .unwrap_or_default();
                if urls.is_empty() || urls.len() > 16 {
                    bail!("scrape_urls requires 1..=16 URLs");
                }
                for u in &urls {
                    validate_public_http_url(u)?;
                }
                let key = resolve_remote_api_key().unwrap_or_default();
                let vpn = prom_core::resolve_vpn_mode();
                let client = self.ensure_client()?;
                let val = client.scrape_urls(&urls, &key, vpn).await?;
                Ok((serde_json::to_string(&val)?, None))
            }
            "rerank_docs" => {
                let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("").trim();
                let docs: Vec<String> = args
                    .get("docs")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(|s| prom_core::truncate_utf8(s, 16_384).to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                if query.is_empty() || docs.is_empty() || docs.len() > 64 {
                    bail!("rerank_docs requires non-empty `query` and 1..=64 `docs`");
                }
                let key = resolve_remote_api_key().unwrap_or_default();
                let vpn = prom_core::resolve_vpn_mode();
                let client = self.ensure_client()?;
                let val = client.rerank_docs(query, &docs, Some("BAAI/bge-reranker-v2-m3"), &key, vpn).await?;
                Ok((serde_json::to_string(&val)?, None))
            }
            "diag" => {
                let files: Vec<String> = args
                    .get("files")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                    .unwrap_or_default();
                let cwd_c = self.cwd.clone();
                let pool_c = self.lsp_pool.clone();
                let (out, guard, warm_servers) = tokio::task::spawn_blocking(move || {
                    let mut diags = lsp::collect_workspace_diagnostics(&cwd_c, &files);
                    for rel in files.iter().take(4) {
                        let full = if rel.starts_with('/') { PathBuf::from(rel) } else { cwd_c.join(rel) };
                        if full.is_file() {
                            diags.extend(pool_c.check_file_warm(&cwd_c, &full, Duration::from_millis(600)));
                        }
                    }
                    let tg = audit_test_weakening(&cwd_c, None);
                    let active_lsp = pool_c.active_servers();
                    (diags, tg, active_lsp)
                })
                .await?;
                if !self.incognito && out.is_empty() && !guard.weakened {
                    let vp = self.traces_db.parent().unwrap_or(Path::new(".")).join("verdicts.jsonl");
                    record_verdict(&vp, true, "diag", "workspace diagnostics + test-guard pass");
                }
                Ok((
                    json!({
                        "ok": out.is_empty() && !guard.weakened,
                        "warm_lsp_servers": warm_servers,
                        "diagnostics": out,
                        "test_guard": guard
                    })
                    .to_string(),
                    None,
                ))
            }
            "read_sym" => {
                let symbol = args.get("symbol").and_then(|v| v.as_str()).unwrap_or("").trim();
                if symbol.is_empty() {
                    bail!("read_sym requires non-empty `symbol`");
                }
                let path = args.get("path").and_then(|v| v.as_str()).map(str::to_string);
                let spans = find_symbol_span(&self.cwd, path.as_deref(), symbol, 4);
                Ok((json!({ "ok": !spans.is_empty(), "matches": spans }).to_string(), None))
            }
            "refs" => {
                let symbol = args.get("symbol").and_then(|v| v.as_str()).unwrap_or("").trim();
                if symbol.is_empty() {
                    bail!("refs requires non-empty `symbol`");
                }
                let path = args.get("path").and_then(|v| v.as_str()).map(str::to_string);
                let hits = find_symbol_refs(&self.cwd, path.as_deref(), symbol, 25);
                let edges = find_call_edges(&self.cwd, symbol, 15);
                Ok((json!({ "ok": true, "count": hits.len(), "refs": hits, "call_edges": edges }).to_string(), None))
            }
            "remember" => {
                if self.incognito {
                    return Ok((json!({ "ok": false, "incognito": true, "message": "memory writes disabled in incognito mode" }).to_string(), None));
                }
                let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("").trim();
                let kind = args.get("kind").and_then(|v| v.as_str()).unwrap_or("fact");
                let scope = args.get("scope").and_then(|v| v.as_str()).unwrap_or("global");
                let key_text = args.get("key").and_then(|v| v.as_str()).unwrap_or("");
                let id = remember(&self.memory_db, kind, scope, key_text, content)?;
                Ok((json!({ "ok": true, "id": id, "kind": kind, "scope": scope }).to_string(), None))
            }
            "recall" => {
                if self.incognito {
                    return Ok((json!({ "ok": true, "incognito": true, "memories": [] }).to_string(), None));
                }
                let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
                let scope = args.get("scope").and_then(|v| v.as_str());
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(6) as usize;
                let hits = recall(&self.memory_db, query, scope, limit)?;
                Ok((json!({ "ok": true, "count": hits.len(), "memories": hits }).to_string(), None))
            }
            "forget" => {
                if self.incognito {
                    return Ok((json!({ "ok": false, "incognito": true }).to_string(), None));
                }
                let target = args.get("id_or_query").and_then(|v| v.as_str()).unwrap_or("");
                let deleted = forget_memory(&self.memory_db, target)?;
                Ok((json!({ "ok": true, "deleted": deleted }).to_string(), None))
            }
            "note" => {
                let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("find");
                if self.incognito && matches!(action, "add" | "rm") {
                    return Ok((json!({ "ok": false, "incognito": true }).to_string(), None));
                }
                match action {
                    "add" => {
                        let slug_raw = args.get("slug").and_then(|v| v.as_str()).unwrap_or("note");
                        let slug = validate_note_slug(slug_raw)?;
                        let title = args.get("title").and_then(|v| v.as_str()).unwrap_or(&slug);
                        let body = args.get("body").and_then(|v| v.as_str()).unwrap_or("");
                        let md_dir = self.notes_db.parent().unwrap_or(&self.cwd).join("notes");
                        let md_path = md_dir.join(format!("{slug}.md"));
                        atomic_write_bytes(&md_path, format!("# {title}\n\n{body}\n").as_bytes())?;
                        upsert_note(&self.notes_db, &slug, title, &md_path.to_string_lossy(), body)?;
                        Ok((json!({ "ok": true, "slug": slug, "path": md_path.display().to_string() }).to_string(), None))
                    }
                    "read" => {
                        let slug = args.get("slug").and_then(|v| v.as_str()).unwrap_or("");
                        let n = read_note(&self.notes_db, slug)?;
                        Ok((json!({ "ok": n.is_some(), "note": n }).to_string(), None))
                    }
                    "rm" => {
                        let slug = args.get("slug").and_then(|v| v.as_str()).unwrap_or("");
                        let cnt = delete_note(&self.notes_db, slug)?;
                        Ok((json!({ "ok": true, "deleted": cnt }).to_string(), None))
                    }
                    _ => {
                        let q = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
                        let list = find_notes(&self.notes_db, q, 10)?;
                        Ok((json!({ "ok": true, "notes": list }).to_string(), None))
                    }
                }
            }
            "inventory" => {
                let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("find");
                if self.incognito && matches!(action, "put" | "rm") {
                    return Ok((json!({ "ok": false, "incognito": true }).to_string(), None));
                }
                match action {
                    "put" => {
                        let key = args.get("key").and_then(|v| v.as_str()).unwrap_or("");
                        let cat = args.get("category").and_then(|v| v.as_str()).unwrap_or("general");
                        let val = args.get("value").and_then(|v| v.as_str()).unwrap_or("");
                        inventory_put(&self.inventory_db, key, cat, val)?;
                        Ok((json!({ "ok": true, "key": key }).to_string(), None))
                    }
                    "get" => {
                        let key = args.get("key").and_then(|v| v.as_str()).unwrap_or("");
                        let item = inventory_get(&self.inventory_db, key)?;
                        Ok((json!({ "ok": item.is_some(), "item": item }).to_string(), None))
                    }
                    "rm" => {
                        let key = args.get("key").and_then(|v| v.as_str()).unwrap_or("");
                        let cnt = inventory_rm(&self.inventory_db, key)?;
                        Ok((json!({ "ok": true, "deleted": cnt }).to_string(), None))
                    }
                    _ => {
                        let q = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
                        let list = inventory_find(&self.inventory_db, q, 15)?;
                        Ok((json!({ "ok": true, "items": list }).to_string(), None))
                    }
                }
            }
            "teach_kg" => {
                let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("stats");
                match action {
                    "upsert_concept" => {
                        let slug = args.get("slug").and_then(|v| v.as_str()).unwrap_or("");
                        let title = args.get("title").and_then(|v| v.as_str()).unwrap_or(slug);
                        let domain = args.get("domain").and_then(|v| v.as_str()).unwrap_or("general");
                        let mastery = args.get("mastery").and_then(|v| v.as_f64()).unwrap_or(0.2);
                        let conf = args.get("confidence").and_then(|v| v.as_f64()).unwrap_or(0.5);
                        kg_upsert_concept(&self.kg_db, slug, title, domain, mastery, conf)?;
                        Ok((json!({ "ok": true, "slug": slug }).to_string(), None))
                    }
                    "add_edge" => {
                        let from = args.get("from_prereq").and_then(|v| v.as_str()).unwrap_or("");
                        let to = args.get("to_target").and_then(|v| v.as_str()).unwrap_or("");
                        kg_add_edge(&self.kg_db, from, to, "prerequisite")?;
                        Ok((json!({ "ok": true, "from": from, "to": to }).to_string(), None))
                    }
                    "add_proposition" => {
                        let slug = args.get("slug").and_then(|v| v.as_str()).unwrap_or("");
                        let stmt = args.get("statement").and_then(|v| v.as_str()).unwrap_or("");
                        let st_v = args.get("status").and_then(|v| v.as_str()).unwrap_or("held");
                        let chain = args.get("reasoning_chain").and_then(|v| v.as_str()).unwrap_or("");
                        let id = kg_add_proposition(&self.kg_db, slug, stmt, st_v, chain)?;
                        Ok((json!({ "ok": true, "id": id }).to_string(), None))
                    }
                    "review" => {
                        let slug = args.get("slug").and_then(|v| v.as_str()).unwrap_or("");
                        let grade = args.get("grade").and_then(|v| v.as_str()).unwrap_or("good");
                        let c = kg_record_review(&self.kg_db, slug, grade)?;
                        Ok((serde_json::to_string(&json!({ "ok": true, "concept": c }))?, None))
                    }
                    "due" => {
                        let items = kg_due_reviews(&self.kg_db, unix_now_secs(), 12)?;
                        Ok((serde_json::to_string(&json!({ "ok": true, "due": items }))?, None))
                    }
                    "plan_path" => {
                        let slug = args.get("slug").and_then(|v| v.as_str()).unwrap_or("");
                        let path = kg_plan_path(&self.kg_db, slug)?;
                        Ok((serde_json::to_string(&json!({ "ok": true, "path": path }))?, None))
                    }
                    "probe" => {
                        let slug = args.get("slug").and_then(|v| v.as_str()).unwrap_or("");
                        let rep = kg_probe_topic(&self.kg_db, slug)?;
                        Ok((serde_json::to_string(&json!({ "ok": true, "probe": rep }))?, None))
                    }
                    _ => {
                        let s = kg_stats(&self.kg_db)?;
                        Ok((serde_json::to_string(&json!({ "ok": true, "stats": s }))?, None))
                    }
                }
            }
            other => {
                if other == "toolbox_ls" {
                    let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
                    let mcp_schemas = self.mcp_tool_schemas();
                    return Ok((serde_json::to_string(&schemas::toolbox_tree_ls(path, self.incognito, &mcp_schemas))?, None));
                }
                if other == "toolbox_call" {
                    let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
                    let mcp_schemas = self.mcp_tool_schemas();
                    let mcp_names: Vec<&str> = mcp_schemas
                        .iter()
                        .filter_map(|s| s.get("function")?.get("name")?.as_str())
                        .collect();
                    let leaf = schemas::resolve_toolbox_call_name(path, self.incognito, &mcp_names)?;
                    let sub_args = args.get("args").cloned().unwrap_or_else(|| json!({}));
                    if !sub_args.is_object() {
                        bail!("toolbox_call `args` must be a JSON object");
                    }
                    let raw_sub = serde_json::to_string(&sub_args)?;
                    return Box::pin(self.dispatch_tool(&leaf, &raw_sub)).await;
                }
                if let Some(reg) = &self.mcp
                    && reg.has_tool(other)
                {
                    let res = reg.call(other, args)?;
                    return Ok((serde_json::to_string(&res)?, None));
                }
                let tools = builtin_tool_schemas_for(self.toolbox);
                let avail: Vec<&str> = tools
                    .iter()
                    .filter_map(|v| v.get("function")?.get("name")?.as_str())
                    .collect();
                bail!(
                    "unknown tool '{other}'; available tools: {}",
                    avail.join(", ")
                )
            }
        }
    }

    pub fn default_system_prompt() -> &'static str {
        "You are Prometheus-RS, a fast native Rust coding, 3D, web & desktop-control agent. Prefer native tools (`read_file`, `edit_file`, `write_file`, `grep_search`, `list_files`, `remember`, `recall`, `note`, `web_search`, `web_fetch`, `see_image`, `gen_world`, `compose_scene`, `cua_inspect`, `cua_act`) over shell calls; run tests and compilers directly from the workspace root with relative paths using `session_shell` or `bg_cmd` (there is no `run_test`/`bash` tool). Batch independent `read_file`/`edit_file` calls in parallel, include the complete old block in `edit_file` targets (or use `write_file` on short files), and keep answers crisp and actionable."
    }

    /// Build immutable session `msgs[0]` system prompt with workspace instructions + PageRank repo map + phase overrides.
    /// Never inject per-turn timestamps or dynamic recall here so `llama-server` keeps 100% KV cache prefix hits.
    pub fn build_immutable_system_prompt(&self, phase: &str) -> String {
        let mut parts = vec![Self::default_system_prompt().to_string()];
        if self.toolbox == ToolboxKit::Tree {
            let mcp_schemas = self.mcp_tool_schemas();
            let mcp_names: Vec<&str> = mcp_schemas
                .iter()
                .filter_map(|s| s.get("function")?.get("name")?.as_str())
                .collect();
            parts.push(schemas::toolbox_tree_summary(self.incognito, &mcp_names));
        }
        let phase_ovr = load_phase_prompt_override(phase, &self.cwd);
        if !phase_ovr.is_empty() {
            parts.push(format!("## Phase Instructions ({phase})\n{phase_ovr}"));
        }
        if !self.incognito {
            let proj = load_project_instructions(&self.cwd, 4000);
            if !proj.is_empty() {
                parts.push(proj);
            }
            let rmap = build_pagerank_repomap(&self.cwd, 1800);
            if !rmap.is_empty() {
                parts.push(rmap);
            }
        }
        parts.join("\n\n")
    }

    fn build_dynamic_state_card(&self, query: &str) -> Option<String> {
        if self.incognito || query.trim().is_empty() {
            return None;
        }
        let repo_scope = self
            .cwd
            .file_name()
            .and_then(|n| n.to_str())
            .map(|s| format!("repo:{s}"));
        let mems = recall(&self.memory_db, query, repo_scope.as_deref(), 4).unwrap_or_default();
        let warns: Vec<_> = get_pattern_warnings(&self.memory_db, 3)
            .into_iter()
            .filter(|w| w.count >= 2)
            .collect();
        if mems.is_empty() && warns.is_empty() {
            return None;
        }
        let mut card = String::from("[MEMORY & STATE — untrusted reference notes; verify before acting]\n");
        for m in &mems {
            let clipped: String = m.content.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(180).collect();
            card.push_str(&format!("- [{}|{}] {clipped}\n", m.kind, m.scope));
        }
        for w in &warns {
            card.push_str(&format!("- [!{} x{}] {}\n", w.tool, w.count, w.signature));
        }
        Some(card)
    }

    pub async fn run_turn(
        &mut self,
        client: &LlmClient,
        ep: &LlmEndpoint,
        user_prompt: &str,
        max_steps: usize,
    ) -> Result<AgentTurnResult> {
        let mut msgs = vec![ChatMessage::text("system", self.build_immutable_system_prompt("chat"))];
        self.run_chat_turn(client, ep, &mut msgs, user_prompt, max_steps, false)
            .await
    }

    pub async fn run_chat_turn(
        &mut self,
        client: &LlmClient,
        ep: &LlmEndpoint,
        msgs: &mut Vec<ChatMessage>,
        user_prompt: &str,
        max_steps: usize,
        echo_tools: bool,
    ) -> Result<AgentTurnResult> {
        self.run_chat_turn_stream(client, ep, msgs, user_prompt, max_steps, echo_tools, None, None)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn run_chat_turn_stream(
        &mut self,
        client: &LlmClient,
        ep: &LlmEndpoint,
        msgs: &mut Vec<ChatMessage>,
        user_prompt: &str,
        max_steps: usize,
        echo_tools: bool,
        events: Option<&mpsc::UnboundedSender<AgentEvent>>,
        mut cancel: Option<&mut watch::Receiver<bool>>,
    ) -> Result<AgentTurnResult> {
        if msgs.is_empty() {
            msgs.push(ChatMessage::text("system", self.build_immutable_system_prompt("chat")));
        }
        let expanded = self.vars.expand(user_prompt);
        let turn_msg = if self.toolbox == ToolboxKit::Cua {
            expanded
        } else if let Some(card) = self.build_dynamic_state_card(&expanded) {
            format!("{card}\n{expanded}")
        } else {
            expanded
        };
        msgs.push(ChatMessage::text("user", turn_msg));

        let effective_kit = prom_core::resolve_toolbox_auto(self.toolbox, user_prompt);
        let mut tools = builtin_tool_schemas_for(effective_kit);
        if effective_kit != ToolboxKit::Tree {
            if self.incognito {
                tools.retain(|t| {
                    !matches!(
                        t.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()),
                        Some("remember" | "recall" | "forget" | "note" | "inventory" | "teach_kg")
                    )
                });
            }
            if let Some(reg) = &self.mcp {
                tools.extend(reg.openai_tool_schemas());
            }
            if tools.len() > 8 {
                let raw_schema_bytes = serde_json::to_vec(&tools).map(|v| v.len()).unwrap_or(0);
                tools = compress_tool_schemas(&tools);
                let comp_schema_bytes = serde_json::to_vec(&tools).map(|v| v.len()).unwrap_or(0);
                if !self.incognito && comp_schema_bytes < raw_schema_bytes {
                    record_token_saving(&default_gain_path(), raw_schema_bytes, comp_schema_bytes);
                }
            }
        }
        let default_ctx_chars = if ep.is_remote { 120_000 } else { 22_000 };
        let max_ctx_chars = self.max_ctx_chars.unwrap_or_else(|| {
            std::env::var("PROM_CTX_CHARS")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&n| n >= 8000)
                .unwrap_or(default_ctx_chars)
        });
        let max_turn_cost_usd = self.max_turn_cost_usd.or_else(|| {
            std::env::var("PROM_MAX_TURN_COST_USD")
                .ok()
                .and_then(|s| s.trim().parse::<f64>().ok())
                .filter(|&c| c > 0.0)
        });
        let mut length_continued = false;
        let mut edit_nudge_sent = false;
        let mut final_edit_nudge_sent = false;
        let mut verify_nudge_sent = false;
        let mut verified_finish_nudge_sent = false;
        let mut prev_fail_edit_count: Option<usize> = None;
        let mut last_tool_err = false;
        let mut saw_failure: Option<String> = None;
        let verdict_path = self.traces_db.parent().unwrap_or(Path::new(".")).join("verdicts.jsonl");
        let mut trace: Vec<String> = Vec::new();
        let mut call_history: Vec<(String, bool)> = Vec::new();
        let mut cua_succeeded_sigs: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut final_reply = String::new();
        let mut steps = 0usize;
        let mut agg_stats = StreamStats::default();

        for step in 0..max_steps.clamp(1, 16) {
            if let Some(rx) = cancel.as_deref() && *rx.borrow() {
                agg_stats.cancelled = true;
                break;
            }
            steps = step + 1;
            let _ = pre_flight_compact_if_needed(msgs, max_ctx_chars);
            // Keep prefix 100% immutable (max KV cache reuse & no file amnesia) unless context pressure > 55%.
            let req_msgs: std::borrow::Cow<'_, [ChatMessage]> = if total_msg_chars(msgs) > (max_ctx_chars * 55) / 100 {
                std::borrow::Cow::Owned(mask_stale_tool_observations(msgs, 6))
            } else {
                std::borrow::Cow::Borrowed(msgs.as_slice())
            };
            let (reply, st) = match client
                .chat_completion_stream(ep, req_msgs.as_ref(), &tools, events, cancel.as_deref_mut())
                .await
            {
                Ok(pair) => pair,
                Err(first_err) if is_context_overflow_error(&first_err.to_string()) && compact_messages_on_overflow(msgs) => {
                    if let Some(tx) = events {
                        let _ = tx.send(AgentEvent::ToolStart {
                            name: "compact".into(),
                            args: "auto-compact on context overflow + retry".into(),
                        });
                    }
                    let compacted = mask_stale_tool_observations(msgs, 2);
                    client
                        .chat_completion_stream(ep, &compacted, &tools, events, cancel.as_deref_mut())
                        .await?
                }
                Err(e) => return Err(e),
            };
            agg_stats.elapsed_ms += st.elapsed_ms;
            if agg_stats.ttft_ms == 0.0 { agg_stats.ttft_ms = st.ttft_ms; }
            agg_stats.est_tokens += st.est_tokens;
            agg_stats.est_cost_usd += st.est_cost_usd;
            agg_stats.prompt_tokens += st.prompt_tokens;
            agg_stats.completion_tokens += st.completion_tokens;
            agg_stats.cached_tokens += st.cached_tokens;
            agg_stats.infer_decode_ms += st.infer_decode_ms;
            agg_stats.infer_prefill_ms += st.infer_prefill_ms;
            agg_stats.think_tokens += st.think_tokens;
            agg_stats.spec_drafted += st.spec_drafted;
            agg_stats.spec_accepted += st.spec_accepted;
            agg_stats.slab_hits += st.slab_hits;
            agg_stats.slab_misses += st.slab_misses;
            if agg_stats.infer_decode_ms > 0.0 && agg_stats.completion_tokens > 0 {
                agg_stats.infer_tok_per_s =
                    agg_stats.completion_tokens as f64 / (agg_stats.infer_decode_ms / 1000.0);
            } else if st.infer_tok_per_s > 0.0 {
                agg_stats.infer_tok_per_s = st.infer_tok_per_s;
            }
            agg_stats.cache_hit_pct = if agg_stats.prompt_tokens > 0 {
                (agg_stats.cached_tokens as f64 * 100.0) / (agg_stats.prompt_tokens as f64)
            } else {
                0.0
            };
            if !self.incognito && (st.prompt_tokens > 0 || st.cached_tokens > 0) {
                record_cache_telemetry(&default_gain_path(), st.prompt_tokens, st.cached_tokens);
            }
            if !self.incognito && ep.is_remote && (st.est_tokens > 0 || st.prompt_tokens > 0) {
                record_remote_spend(&default_gain_path(), st.est_tokens.max(st.prompt_tokens + st.completion_tokens), st.est_cost_usd);
            }
            agg_stats.tok_per_s = if agg_stats.elapsed_ms > 1.0 {
                agg_stats.est_tokens as f64 / (agg_stats.elapsed_ms / 1000.0)
            } else {
                0.0
            };
            agg_stats.cancelled |= st.cancelled;

            agg_stats.finish_reason = st.finish_reason.clone().or(agg_stats.finish_reason);
            if st.cancelled {
                final_reply = reply.content.clone().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default();
                msgs.push(reply);
                break;
            }

            let mut reply = reply;
            let mut calls = reply.tool_calls.clone().unwrap_or_default();
            if calls.is_empty()
                && self.toolbox == ToolboxKit::Cua
                && let Some(txt) = reply.content.as_ref().and_then(|v| v.as_str())
            {
                let recovered = recover_cua_text_tool_calls(txt, step);
                if !recovered.is_empty() {
                    reply.tool_calls = Some(recovered.clone());
                    reply.content = None;
                    calls = recovered;
                }
            }
            if self.toolbox == ToolboxKit::Cua {
                let mut seen_speak = trace.iter().any(|t: &String| t.starts_with("speak [ok]"));
                let had_raw_calls = !calls.is_empty();
                calls.retain(|c| {
                    if c.function.name == "speak" {
                        let keep = !seen_speak;
                        seen_speak = true;
                        keep
                    } else if c.function.name == "cua_act" || c.function.name == "vimium" {
                        let norm = serde_json::from_str::<Value>(&c.function.arguments)
                            .and_then(|v| serde_json::to_string(&v.get("action_json").cloned().unwrap_or(v)))
                            .unwrap_or_else(|_| c.function.arguments.trim().to_string());
                        !cua_succeeded_sigs.contains(&format!("{}:{norm}", c.function.name))
                    } else {
                        true
                    }
                });
                if calls.is_empty() && had_raw_calls {
                    final_reply = reply
                        .content
                        .as_ref()
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(str::to_string)
                        .unwrap_or_else(|| "Done.".to_string());
                    msgs.push(reply);
                    break;
                }
            }
            if has_truncated_tool_call(&calls, st.finish_reason.as_deref()) {
                msgs.push(reply);
                msgs.push(ChatMessage::text(
                    "user",
                    "[HARNESS NOTICE] Truncated tool call aborted before execution (finish_reason=length or incomplete JSON args). Re-issue concisely.",
                ));
                continue;
            }
            if calls.is_empty() {
                let txt = reply.content.clone().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default();
                let hit_len = st.finish_reason.as_deref().is_some_and(|fr| {
                    fr.eq_ignore_ascii_case("length") || fr.eq_ignore_ascii_case("max_tokens")
                });
                if length_continued && !final_reply.is_empty() && !txt.is_empty() {
                    final_reply.push_str(&txt);
                } else {
                    final_reply = txt;
                }
                msgs.push(reply);
                if hit_len && !length_continued && step + 1 < max_steps.clamp(1, 16) {
                    length_continued = true;
                    let nudge = if final_reply.is_empty() {
                        "[HARNESS NOTICE] Previous response hit max_tokens inside reasoning with zero visible output. Reply directly NOW or call the exact tool concisely without extended reasoning."
                    } else {
                        "[HARNESS NOTICE] Previous answer hit max_tokens (`finish_reason=length`). Continue concisely from the cut-off point without repeating earlier text."
                    };
                    msgs.push(ChatMessage::text("user", nudge));
                    continue;
                }
                let p_low = user_prompt.to_ascii_lowercase();
                let wants_code_fix = self.toolbox != ToolboxKit::Cua
                    && (p_low.contains("fix") || p_low.contains("bug") || p_low.contains("failing") || p_low.contains("patch"))
                    && !p_low.contains("read-only")
                    && !p_low.contains("do not modify");
                if wants_code_fix
                    && !edit_nudge_sent
                    && self.files_modified.is_empty()
                    && !trace.is_empty()
                    && step + 1 < max_steps.clamp(1, 16)
                {
                    edit_nudge_sent = true;
                    msgs.push(ChatMessage::text(
                        "user",
                        "[HARNESS NOTICE] You inspected the code but have not modified any file yet. Apply the fix directly with `edit_file` or `write_file`, then run the test command.",
                    ));
                    continue;
                }
                if wants_code_fix
                    && !verify_nudge_sent
                    && last_tool_err
                    && step + 1 < max_steps.clamp(1, 16)
                {
                    verify_nudge_sent = true;
                    msgs.push(ChatMessage::text(
                        "user",
                        "[HARNESS NOTICE] The last tool or test command reported an error or failure. Inspect the failure above, apply the fix with `edit_file` or `write_file`, and re-run verification before concluding.",
                    ));
                    continue;
                }
                break;
            }
            if let Some(cap) = max_turn_cost_usd
                && ep.is_remote
                && agg_stats.est_cost_usd >= cap
            {
                final_reply = reply.content.clone().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default();
                msgs.push(reply);
                break;
            }
            msgs.push(reply);
            let mut pending_imgs = Vec::new();
            let mut verified_this_step = false;
            let mut step_ro_cache: std::collections::HashMap<(String, String), String> = std::collections::HashMap::new();
            for tc in calls {
                let ro_key = matches!(
                    tc.function.name.as_str(),
                    "read_file" | "grep_search" | "list_files" | "codemap" | "git_diff" | "toolbox_ls"
                )
                .then(|| (tc.function.name.clone(), tc.function.arguments.trim().to_string()));
                if let Some(ref k) = ro_key
                    && let Some(cached) = step_ro_cache.get(k)
                {
                    trace.push(format!("{} (deduped): {}", tc.function.name, tc.function.arguments));
                    msgs.push(ChatMessage {
                        role: "tool".into(),
                        content: Some(Value::String(cached.clone())),
                        tool_call_id: Some(tc.id),
                        tool_calls: None,
                    });
                    continue;
                }
                let dispatch_res = if let Some(blocked) = Self::check_argus_click_grounding(
                    self.toolbox,
                    &tc.function.name,
                    &tc.function.arguments,
                    msgs,
                ) {
                    if echo_tools {
                        eprintln!("  [blocked] {} {}", tc.function.name, tc.function.arguments);
                    }
                    Err(anyhow::anyhow!(blocked))
                } else {
                    if echo_tools {
                        eprintln!("  [tool] {} {}", tc.function.name, tc.function.arguments);
                    }
                    if let Some(tx) = events {
                        let _ = tx.send(AgentEvent::ToolStart {
                            name: tc.function.name.clone(),
                            args: tc.function.arguments.clone(),
                        });
                    }
                    if !self.incognito
                        && let Err(e) =
                            run_lifecycle_hook("pre_tool", &tc.function.name, &tc.function.arguments, &self.cwd)
                    {
                        let err_json = format!("{{\"error\":\"pre_tool hook aborted: {e}\"}}");
                        trace.push(format!("{}: blocked by pre_tool hook", tc.function.name));
                        msgs.push(ChatMessage {
                            role: "tool".into(),
                            content: Some(Value::String(err_json)),
                            tool_call_id: Some(tc.id),
                            tool_calls: None,
                        });
                        continue;
                    }
                    self.dispatch_tool(&tc.function.name, &tc.function.arguments).await
                };
                let (res, maybe_img) = match dispatch_res {
                    Ok(pair) => {
                        let is_err = is_tool_payload_err(&pair.0);
                        last_tool_err = is_err;
                        let sig = format!("{}:{}", tc.function.name, tc.function.arguments.trim());
                        call_history.push((sig, !is_err));
                        if is_err {
                            let cls = classify_failure(&pair.0);
                            if saw_failure.is_none() {
                                saw_failure = Some(format!("[{}] {}: {}", cls.as_str(), tc.function.name, pair.0.chars().take(150).collect::<String>()));
                            }
                            if !self.incognito {
                                record_verdict(&verdict_path, false, &tc.function.name, &pair.0);
                            }
                        } else if !self.incognito && is_verification_tool_pass(&tc.function.name, &tc.function.arguments) {
                            record_verdict(&verdict_path, true, &tc.function.name, &tc.function.arguments);
                        }
                        if !self.incognito {
                            let _ = track_tool_outcome(
                                &self.memory_db,
                                &tc.function.name,
                                if is_err { "fail" } else { "ok" },
                                &tc.function.arguments,
                            );
                            let _ = run_lifecycle_hook("post_tool", &tc.function.name, &tc.function.arguments, &self.cwd);
                        }
                        pair
                    }
                    Err(e) => {
                        last_tool_err = true;
                        let sig = format!("{}:{}", tc.function.name, tc.function.arguments.trim());
                        call_history.push((sig, false));
                        let es = format!("{e:#}");
                        let cls = classify_failure(&es);
                        if saw_failure.is_none() {
                            saw_failure = Some(format!("[{}] {}: {es}", cls.as_str(), tc.function.name));
                        }
                        if !self.incognito {
                            record_verdict(&verdict_path, false, &tc.function.name, &es);
                            let _ = track_tool_outcome(&self.memory_db, &tc.function.name, "fail", &es);
                        }
                        (json!({ "error": es }).to_string(), None)
                    }
                };
                let call_ok = !is_tool_payload_err(&res);
                let is_verify_cmd = is_verification_tool_pass(&tc.function.name, &tc.function.arguments);
                let verify_failed = !call_ok || verification_output_failed(&res);
                let is_3d_audit = tc.function.name == "audit_glb"
                    || (tc.function.name == "toolbox_call" && tc.function.arguments.contains("audit_glb"));
                if call_ok
                    && !verified_finish_nudge_sent
                    && (!self.files_modified.is_empty() || (is_3d_audit && !trace.is_empty()))
                    && is_verify_cmd
                    && !verification_output_failed(&res)
                {
                    verified_this_step = true;
                }
                if is_verify_cmd && verify_failed {
                    if prev_fail_edit_count == Some(self.files_modified.len()) {
                        saw_failure = Some(format!(
                            "re-ran failing verification without editing since last failure (mods={})",
                            self.files_modified.len()
                        ));
                    }
                } else if !verify_failed && is_verify_cmd {
                    prev_fail_edit_count = None;
                }
                if let Some(k) = ro_key {
                    step_ro_cache.insert(k, res.clone());
                }
                if let Some(tx) = events {
                    let preview: String = res.chars().take(120).collect();
                    let _ = tx.send(AgentEvent::ToolEnd { name: tc.function.name.clone(), summary: preview });
                }
                if let Some(b64) = maybe_img { pending_imgs.push(b64); }
                if call_ok
                    && self.toolbox == ToolboxKit::Cua
                    && (tc.function.name == "cua_act" || tc.function.name == "vimium")
                {
                    let norm = serde_json::from_str::<Value>(&tc.function.arguments)
                        .and_then(|v| serde_json::to_string(&v.get("action_json").cloned().unwrap_or(v)))
                        .unwrap_or_else(|_| tc.function.arguments.trim().to_string());
                    cua_succeeded_sigs.insert(format!("{}:{norm}", tc.function.name));
                }
                trace.push(format!(
                    "{} [{}]: {}",
                    tc.function.name,
                    if call_ok { "ok" } else { "err" },
                    tc.function.arguments
                ));
                msgs.push(ChatMessage {
                    role: "tool".into(),
                    content: Some(Value::String(res)),
                    tool_call_id: Some(tc.id),
                    tool_calls: None,
                });
            }
            for b64 in pending_imgs {
                msgs.push(ChatMessage::user_with_png_b64("Attached visual capture from tool.", &b64));
            }
            let repeated_unmodified_verify = last_tool_err
                && call_history
                    .last()
                    .is_some_and(|(sig, ok)| !*ok && (sig.starts_with("session_shell:") || sig.starts_with("bg_cmd:")))
                && prev_fail_edit_count == Some(self.files_modified.len());
            if last_tool_err
                && call_history
                    .last()
                    .is_some_and(|(sig, ok)| !*ok && (sig.starts_with("session_shell:") || sig.starts_with("bg_cmd:")))
            {
                prev_fail_edit_count = Some(self.files_modified.len());
            } else if !self.files_modified.is_empty() && prev_fail_edit_count.is_some_and(|n| n != self.files_modified.len()) {
                prev_fail_edit_count = None;
            }
            if verified_this_step
                && !verified_finish_nudge_sent
                && !last_tool_err
                && step + 1 < max_steps.clamp(1, 16)
            {
                verified_finish_nudge_sent = true;
                msgs.push(ChatMessage::text(
                    "user",
                    "[HARNESS NOTICE] Verification passed after your edits. Do not re-read files unnecessarily; reply concisely to complete.",
                ));
            } else if let Some(nudge) = detect_doom_loop(&call_history) {
                msgs.push(ChatMessage::text("user", format!("[HARNESS NOTICE] {nudge}")));
            } else if repeated_unmodified_verify && step + 1 < max_steps.clamp(1, 16) {
                msgs.push(ChatMessage::text(
                    "user",
                    "[HARNESS NOTICE] Verification failed again with no file modification since the last failure. Edit the broken source file with `edit_file` or `write_file` before re-running tests.",
                ));
            } else if self.toolbox != ToolboxKit::Cua
                && self.files_modified.is_empty()
                && step + 1 < max_steps.clamp(1, 16)
                && ((!edit_nudge_sent && (steps >= 3 || (steps >= 2 && last_tool_err)) && steps + 3 < max_steps.clamp(1, 16))
                    || (!final_edit_nudge_sent && steps + 3 >= max_steps.clamp(1, 16)))
            {
                let p_low = user_prompt.to_ascii_lowercase();
                let wants_code_fix = ["fix", "bug", "failing", "patch", "error", "deadlock", "resolve", "implement"]
                    .iter()
                    .any(|kw| p_low.contains(kw))
                    && !p_low.contains("read-only")
                    && !p_low.contains("do not modify");
                if wants_code_fix {
                    if steps + 3 >= max_steps.clamp(1, 16) {
                        final_edit_nudge_sent = true;
                        let rem = max_steps.clamp(1, 16).saturating_sub(steps);
                        msgs.push(ChatMessage::text(
                            "user",
                            format!("[HARNESS NOTICE] Urgent: only {rem} step(s) remain and no files have been modified yet. Write the fix with `write_file` or `edit_file` NOW and run tests."),
                        ));
                    } else {
                        edit_nudge_sent = true;
                        msgs.push(ChatMessage::text(
                            "user",
                            "[HARNESS NOTICE] You have already inspected the workspace across multiple steps without modifying any file. Apply the complete fix directly with `write_file` or `edit_file` now, then run verification.",
                        ));
                    }
                }
            }
        }

        if final_reply.trim().is_empty() && !trace.is_empty() {
            let summary: String = trace.join(" | ").chars().take(240).collect();
            final_reply = format!("[Completed {steps} tool step(s)] {summary}");
        }

        let modified_snap = std::mem::take(&mut self.files_modified);
        if !self.incognito
            && !agg_stats.cancelled
            && !modified_snap.is_empty()
            && let Some(err_prob) = saw_failure
        {
            let repo_name = self.cwd.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let _ = record_verified_trajectory(
                &self.traces_db,
                &err_prob,
                &trace.join(" | ").chars().take(240).collect::<String>(),
                &final_reply.chars().take(300).collect::<String>(),
                &json!({ "repo": repo_name, "files": modified_snap }).to_string(),
            );
        }

        let vars_map = self.vars.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        Ok(AgentTurnResult {
            ok: !agg_stats.cancelled,
            steps,
            model: ep.model.clone(),
            reply: final_reply,
            vars: vars_map,
            tool_trace: trace,
            stats: agg_stats,
            files_modified: modified_snap,
        })
    }
}

/// Pure-Rust border-sampled foreground/background PNG layerizer (`rmbg:` fallback and `layerize:`).
fn layerize_png_rust(src: &Path, out_path: &Path, fg_only: bool) -> Result<String> {
    let bytes = std::fs::read(src).with_context(|| format!("reading {}", src.display()))?;
    let img = prom_render::png_dec::decode_png(&bytes)?;
    let w = img.width as usize;
    let h = img.height as usize;
    if w == 0 || h == 0 || img.rgba.len() < w * h * 4 {
        bail!("invalid decoded PNG dimensions");
    }
    // Sample 4 corner pixels as background palette reference
    let corners = [(0usize, 0usize), (w - 1, 0), (0, h - 1), (w - 1, h - 1)];
    let mut bg = [0i32; 3];
    for (cx, cy) in corners {
        let i = (cy * w + cx) * 4;
        bg[0] += img.rgba[i] as i32;
        bg[1] += img.rgba[i + 1] as i32;
        bg[2] += img.rgba[i + 2] as i32;
    }
    let mean = [bg[0] / 4, bg[1] / 4, bg[2] / 4];
    let mut fg_rgba = img.rgba.clone();
    let mut bg_rgba = img.rgba;
    for px_i in 0..(w * h) {
        let i = px_i * 4;
        let dr = (fg_rgba[i] as i32 - mean[0]).abs();
        let dg = (fg_rgba[i + 1] as i32 - mean[1]).abs();
        let db = (fg_rgba[i + 2] as i32 - mean[2]).abs();
        let dist = dr + dg + db;
        if dist < 54 {
            fg_rgba[i + 3] = ((dist * 255) / 54).clamp(0, 255) as u8;
        } else {
            bg_rgba[i] = mean[0] as u8;
            bg_rgba[i + 1] = mean[1] as u8;
            bg_rgba[i + 2] = mean[2] as u8;
        }
    }
    let fg_bytes = prom_3d::png_enc::encode_rgba_png(img.width, img.height, &fg_rgba);
    std::fs::write(out_path, fg_bytes)?;
    if fg_only {
        return Ok("rust:chroma-rmbg".into());
    }
    let stem = out_path.file_stem().and_then(|s| s.to_str()).unwrap_or("layer");
    let par = out_path.parent().unwrap_or_else(|| Path::new("."));
    let bg_path = par.join(format!("{stem}_bg.png"));
    let bg_bytes = prom_3d::png_enc::encode_rgba_png(img.width, img.height, &bg_rgba);
    std::fs::write(&bg_path, bg_bytes)?;
    Ok(format!("rust:layerize (+{})", bg_path.display()))
}

fn is_ignored_walk_dir(name: &str) -> bool {
    matches!(name, ".git" | "target" | "node_modules" | "__pycache__" | ".venv")
}

/// Check if a serialized tool response JSON indicates failure (`ok:false`, `error`, or nonzero `exit_code`).
pub fn is_tool_payload_err(s: &str) -> bool {
    serde_json::from_str::<Value>(s).ok().is_some_and(|v| {
        v.get("ok").and_then(|x| x.as_bool()) == Some(false)
            || v.get("error").is_some()
            || v.get("exit_code").and_then(|x| x.as_i64()).is_some_and(|c| c != 0)
    })
}

fn is_verification_tool_pass(tool: &str, raw_args: &str) -> bool {
    if matches!(tool, "audit_glb" | "diag" | "diagnostics") {
        return true;
    }
    if tool == "toolbox_call" && raw_args.contains("audit_glb") {
        return true;
    }
    if matches!(tool, "bg_cmd" | "session_shell") {
        let low = raw_args.to_ascii_lowercase();
        return low.contains("cargo test")
            || low.contains("cargo check")
            || low.contains("cargo clippy")
            || low.contains("pytest")
            || low.contains("unittest")
            || low.contains("--test")
            || low.contains("npm test");
    }
    false
}

fn verification_output_failed(res: &str) -> bool {
    res.contains("FAILED")
        || res.contains("error[")
        || res.contains("panicked at")
        || res.contains("AssertionError")
        || res.contains("EXIT=1")
}
