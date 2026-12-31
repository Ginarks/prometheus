//! Native zero-GIL Rust Prometheus Agent Core (`prom-agent`).
//!
//! Connects `prom_core`, `prom_3d`, `prom_render`, and `prom_cua` into one unified async
//! OpenAI-compatible tool-calling loop with SSE streaming, `reasoning_effort` fallback,
//! live cancel, privacy scrubbing, NanoGPT `/models` + balance + web search + image gen,
//! file checkpoint undo, `bwrap` sandboxing, and 15 native tools.

pub mod lsp;
pub mod mcp;
pub mod shell;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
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

static RUSTLS_INIT: OnceLock<()> = OnceLock::new();

#[allow(deprecated)]
fn ensure_rustls_ring_provider() {
    RUSTLS_INIT.get_or_init(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
}

fn strip_html_text(raw: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_chars + 64));
    let mut in_tag = false;
    let mut skip_block = false;
    let lower = raw.to_ascii_lowercase();
    let bytes = raw.as_bytes();
    let lbytes = lower.as_bytes();
    let mut i = 0;
    while i < bytes.len() && out.chars().count() < max_chars {
        if !in_tag && (lbytes[i..].starts_with(b"<script") || lbytes[i..].starts_with(b"<style")) {
            skip_block = true;
            in_tag = true;
        } else if skip_block
            && (lbytes[i..].starts_with(b"</script") || lbytes[i..].starts_with(b"</style"))
        {
            skip_block = false;
            in_tag = true;
        }
        let ch = raw[i..].chars().next().unwrap_or(' ');
        if ch == '<' {
            in_tag = true;
        } else if ch == '>' {
            in_tag = false;
            if !out.ends_with(' ') && !out.ends_with('\n') {
                out.push(' ');
            }
        } else if !in_tag && !skip_block {
            if ch.is_whitespace() {
                if !out.ends_with(' ') {
                    out.push(' ');
                }
            } else {
                out.push(ch);
            }
        }
        i += ch.len_utf8();
    }
    out.trim().to_string()
}

/// Scrub sensitive local paths, `.env`/env API keys, PEM keys, URL credentials, and common token
/// formats before logging or sending messages to non-TEE remote endpoints (mask BEFORE truncating).
pub fn scrub_sensitive_text(input: &str) -> String {
    static RE_PEM: OnceLock<Regex> = OnceLock::new();
    static RE_BEARER: OnceLock<Regex> = OnceLock::new();
    static RE_TOKENS: OnceLock<Regex> = OnceLock::new();
    static RE_URL_CRED: OnceLock<Regex> = OnceLock::new();
    static RE_KV: OnceLock<Regex> = OnceLock::new();

    let mut out = RE_PEM
        .get_or_init(|| {
            Regex::new(r#"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|"|\z)"#)
                .expect("PEM regex")
        })
        .replace_all(input, |caps: &regex::Captures<'_>| {
            if caps[0].ends_with('"') {
                "[REDACTED_KEY]\"".to_string()
            } else {
                "[REDACTED_KEY]".to_string()
            }
        })
        .into_owned();
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        out = out.replace(&home, "~");
    }
    if let Some(dotenv_key) = resolve_remote_api_key()
        && dotenv_key.len() >= 8
    {
        out = out.replace(&dotenv_key, "[REDACTED_KEY]");
    }
    for env_key in ["GIN_REMOTE_API_KEY", "NANOGPT_API_KEY", "OPENAI_API_KEY"] {
        if let Ok(secret) = std::env::var(env_key)
            && secret.len() >= 8
        {
            out = out.replace(&secret, "[REDACTED_KEY]");
        }
    }
    out = RE_BEARER
        .get_or_init(|| Regex::new(r#"(?i)Bearer\s+[^\s"']+"#).expect("bearer regex"))
        .replace_all(&out, "Bearer [REDACTED_KEY]")
        .into_owned();
    out = RE_URL_CRED
        .get_or_init(|| Regex::new(r#"(?i)([a-z][a-z0-9+.-]*://[^\s:/@"']+:)[^\s/@"']+@"#).expect("url cred regex"))
        .replace_all(&out, "${1}[REDACTED_KEY]@")
        .into_owned();
    out = RE_TOKENS
        .get_or_init(|| {
            Regex::new(
                r"\b(?:sk-[a-zA-Z0-9\-_]{8,}|gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|xox[abposr]-[A-Za-z0-9-]{10,}|(?:AKIA|ASIA)[0-9A-Z]{16}|eyJ[A-Za-z0-9_-]{5,}\.eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]*)",
            )
            .expect("tokens regex")
        })
        .replace_all(&out, "[REDACTED_KEY]")
        .into_owned();
    RE_KV
        .get_or_init(|| {
            Regex::new(r#"(?i)\b(password|passwd|api[_-]?key|secret|private[_-]?key)\s*[:=]\s*[^\s"',;]+"#)
                .expect("kv regex")
        })
        .replace_all(&out, "$1=[REDACTED_KEY]")
        .into_owned()
}

/// Strip ANSI CSI and OSC terminal escape sequences before token compression or analysis (`rtk`).
pub fn strip_ansi_codes(raw: &str) -> String {
    static RE_ANSI: OnceLock<Regex> = OnceLock::new();
    RE_ANSI
        .get_or_init(|| Regex::new(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))").expect("ansi regex"))
        .replace_all(raw, "")
        .into_owned()
}

/// Mask secrets before clipping long strings so a secret across a boundary cannot slip through.
pub fn mask_before_truncate(raw: &str, max_chars: usize) -> String {
    let scrubbed = scrub_sensitive_text(raw);
    let mut clipped: String = scrubbed.chars().take(max_chars).collect();
    if scrubbed.chars().count() > max_chars {
        clipped.push_str("...[truncated]");
    }
    clipped
}

/// Recursively redact secret keys and nested JSON strings (`epic-harness` `mask_json_secrets`).
pub fn scrub_json_secrets(val: &Value) -> Value {
    static SECRET_KEY: OnceLock<Regex> = OnceLock::new();
    let key_re = SECRET_KEY.get_or_init(|| {
        Regex::new(r"(?i)(?:password|passwd|token|api[_-]?key|secret|private[_-]?key|authorization|cookie|set-cookie|access_token|refresh_token)").expect("secret key regex")
    });
    match val {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                if key_re.is_match(k) {
                    out.insert(k.clone(), Value::String("[REDACTED_KEY]".into()));
                } else {
                    out.insert(k.clone(), scrub_json_secrets(v));
                }
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(scrub_json_secrets).collect()),
        Value::String(s) => {
            let trimmed = s.trim();
            if (trimmed.starts_with('{') || trimmed.starts_with('['))
                && let Ok(parsed) = serde_json::from_str::<Value>(trimmed)
                && let Ok(reserialized) = serde_json::to_string(&scrub_json_secrets(&parsed))
            {
                return Value::String(reserialized);
            }
            Value::String(scrub_sensitive_text(s))
        }
        other => other.clone(),
    }
}

/// Compress noisy CLI / JSON / diff output (`rtk` + `headroom` patterns: ANSI strip, cargo/pytest fold, git context fold, JSON array crunch, Tee-on-failure log).
pub fn compress_cli_output(raw: &str, max_chars: usize) -> String {
    let clean = strip_ansi_codes(raw);
    let scrubbed = scrub_sensitive_text(&clean);
    let trimmed = scrubbed.trim();
    if (trimmed.starts_with('[') && scrubbed.chars().count() > max_chars)
        && let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(trimmed)
        && arr.len() > 12
    {
        let head = arr[..4].iter().map(Value::to_string).collect::<Vec<_>>().join(", ");
        let tail = arr[arr.len() - 2..].iter().map(Value::to_string).collect::<Vec<_>>().join(", ");
        let omitted = arr.len() - 6;
        let crushed = format!("[{head}, \"...({omitted} omitted JSON items)...\", {tail}]");
        if crushed.chars().count() <= max_chars.max(256) {
            return crushed;
        }
    }

    let lines: Vec<&str> = scrubbed.lines().collect();
    if lines.len() <= 24 && scrubbed.len() <= max_chars {
        return scrubbed;
    }
    let is_git_diff = scrubbed.contains("diff --git ");
    let mut kept = Vec::new();
    let mut skipped_compiling = 0usize;
    let mut skipped_ok_tests = 0usize;
    let mut skipped_diff_ctx = 0usize;
    for l in &lines {
        let t = l.trim_start();
        if t.starts_with("Compiling ")
            || t.starts_with("Checking ")
            || t.starts_with("Downloading ")
            || t.starts_with("Fresh ")
        {
            skipped_compiling += 1;
            continue;
        }
        if (t.starts_with("test ") && t.ends_with(" ... ok")) || t.ends_with(" PASSED") {
            skipped_ok_tests += 1;
            continue;
        }
        if is_git_diff && l.starts_with(' ') && scrubbed.len() > max_chars {
            skipped_diff_ctx += 1;
            continue;
        }
        kept.push(*l);
    }
    let mut notes = Vec::new();
    if skipped_compiling > 2 {
        notes.push(format!("compressed {skipped_compiling} Compiling/Checking lines"));
    }
    if skipped_ok_tests > 3 {
        notes.push(format!("folded {skipped_ok_tests} passing test lines"));
    }
    if skipped_diff_ctx > 6 {
        notes.push(format!("omitted {skipped_diff_ctx} unchanged diff context lines"));
    }
    let mut out = if !notes.is_empty() {
        format!("[{}]\n{}", notes.join(", "), kept.join("\n"))
    } else {
        kept.join("\n")
    };
    let is_failure = scrubbed.contains("FAILED") || scrubbed.contains("error[") || scrubbed.contains("panicked at");
    if out.chars().count() > max_chars {
        let head: String = out.chars().take(max_chars / 2).collect();
        let tail_start = out.char_indices().rev().nth(max_chars / 2 - 1).map(|(i, _)| i).unwrap_or(0);
        out = format!("{head}\n...[omitted middle]...\n{}", &out[tail_start..]);
    }
    if (is_failure && scrubbed.len() >= 1536) || out.len() + 512 < scrubbed.len() {
        let tee_p = prom_temp_path(&format!("prom_tee_{}.log", unix_now_secs()));
        if std::fs::write(&tee_p, &scrubbed).is_ok() {
            out.push_str(&format!("\n[raw log: {}]", tee_p.display()));
        }
    }
    out
}

fn compact_schema_descriptions(node: &mut Value) {
    let Some(obj) = node.as_object_mut() else {
        return;
    };
    if let Some(props) = obj.get_mut("properties").and_then(|v| v.as_object_mut()) {
        for (_, prop_schema) in props.iter_mut() {
            if let Some(pobj) = prop_schema.as_object_mut()
                && let Some(Value::String(pdesc)) = pobj.get_mut("description")
                && pdesc.chars().count() > 72
            {
                let short: String = pdesc.chars().take(69).collect();
                *pdesc = format!("{short}...");
            }
            compact_schema_descriptions(prop_schema);
        }
    }
    if let Some(items) = obj.get_mut("items") {
        compact_schema_descriptions(items);
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = obj.get_mut(key).and_then(|v| v.as_array_mut()) {
            for sub in arr.iter_mut() {
                compact_schema_descriptions(sub);
            }
        }
    }
}

/// Compact verbose MCP/OpenAI tool schema descriptions while preserving names, types, enums, `$defs`, strict schemas & required fields (`caveman` + `headroom`).
pub fn compress_tool_schemas(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            let mut cloned = tool.clone();
            if let Some(func) = cloned.get_mut("function").and_then(|f| f.as_object_mut()) {
                if func.get("strict").and_then(|v| v.as_bool()) == Some(true) {
                    return cloned;
                }
                if let Some(Value::String(desc)) = func.get_mut("description")
                    && desc.chars().count() > 110
                {
                    let short: String = desc.chars().take(107).collect();
                    *desc = format!("{short}...");
                }
                if let Some(params) = func.get_mut("parameters") {
                    compact_schema_descriptions(params);
                }
            }
            cloned
        })
        .collect()
}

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

fn compute_stream_cost(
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

fn tool_schema(name: &str, desc: &str, props: Value, required: &[&str]) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required
            }
        }
    })
}

pub fn builtin_tool_schemas() -> Vec<Value> {
    builtin_tool_schemas_for(ToolboxKit::All)
}

/// Return modular tool schemas filtered by `ToolboxKit` to save KV/context tokens.
pub fn builtin_tool_schemas_for(kit: ToolboxKit) -> Vec<Value> {
    let code_tools = vec![
        tool_schema("read_file", "Read a file or line range (`start_line`, `end_line`)", json!({
            "path": { "type": "string" },
            "start_line": { "type": "integer" },
            "end_line": { "type": "integer" }
        }), &["path"]),
        tool_schema("write_file", "Write/create a file (captures automatic undo checkpoint)", json!({
            "path": { "type": "string" },
            "content": { "type": "string" }
        }), &["path", "content"]),
        tool_schema("edit_file", "Replace `target` text with `replacement` in a file (captures undo checkpoint; optional exact=true)", json!({
            "path": { "type": "string" },
            "target": { "type": "string" },
            "replacement": { "type": "string" },
            "exact": { "type": "boolean" }
        }), &["path", "target", "replacement"]),
        tool_schema("grep_search", "Search text/regex across files in workspace", json!({
            "pattern": { "type": "string" },
            "path": { "type": "string" }
        }), &["pattern"]),
        tool_schema("list_files", "List files in a directory (depth <= 3)", json!({
            "path": { "type": "string" }
        }), &[]),
        tool_schema("diag", "Run language/compiler diagnostics (cargo check / py_compile / tsc / ruff) on workspace", json!({
            "files": { "type": "array", "items": { "type": "string" } }
        }), &[]),
        tool_schema("read_sym", "Read exact definition block(s) of a function/struct/class/trait symbol", json!({
            "symbol": { "type": "string" },
            "path": { "type": "string" }
        }), &["symbol"]),
        tool_schema("refs", "Find non-comment call sites / references of a symbol across workspace", json!({
            "symbol": { "type": "string" },
            "path": { "type": "string" }
        }), &["symbol"]),
    ];

    let web_tools = vec![
        tool_schema("web_fetch", "Fetch an http/https URL headlessly and return clean readable text", json!({
            "url": { "type": "string" }
        }), &["url"]),
        tool_schema("web_search", "Search the web (NanoGPT /api/web or DuckDuckGo fallback)", json!({
            "query": { "type": "string" }
        }), &["query"]),
        tool_schema("scrape_urls", "Batch-scrape one or more http/https URLs via NanoGPT /api/scrape-urls", json!({
            "urls": { "type": "array", "items": { "type": "string" } }
        }), &["urls"]),
        tool_schema("rerank_docs", "Rerank candidate passages/docs by relevance to a query", json!({
            "query": { "type": "string" },
            "docs": { "type": "array", "items": { "type": "string" } }
        }), &["query", "docs"]),
    ];

    let threed_tools = vec![
        tool_schema("gen_world", "Generate a hydraulic-eroded multi-biome 3D world GLB + .world.json", json!({
            "out_glb": { "type": "string" },
            "biome": { "type": "string", "enum": ["island","temperate","alpine","desert","volcanic","forest","cyber"] },
            "seed": { "type": "integer" },
            "size_m": { "type": "number" }
        }), &["out_glb"]),
        tool_schema("compose_scene", "Ground and compose actor GLBs onto a terrain GLB losslessly", json!({
            "world_glb": { "type": "string" },
            "actor_glb": { "type": "string" },
            "out_glb": { "type": "string" },
            "x": { "type": "number" },
            "z": { "type": "number" },
            "yaw_deg": { "type": "number" }
        }), &["world_glb", "actor_glb", "out_glb"]),
        tool_schema("audit_glb", "QA-audit a 3D world or actor GLB (`$LAST_3D` supported)", json!({
            "path": { "type": "string" }
        }), &["path"]),
        tool_schema("render_4panel", "Render 4 camera angles on Vulkan GPU into a PNG (`$LAST_3D` supported)", json!({
            "glb_path": { "type": "string" },
            "out_png": { "type": "string" },
            "shader": { "type": "string" }
        }), &["glb_path", "out_png"]),
        tool_schema("see_image", "Inspect an image (.png/.jpg) or 3D .glb (auto-rendered via Vulkan) with multimodal vision", json!({
            "path": { "type": "string" },
            "question": { "type": "string" }
        }), &["path"]),
    ];

    let cua_tools = vec![
        tool_schema("cua_inspect", "Inspect Wayland/X11 computer-use capabilities, live windows & Dory/VL presets", json!({}), &[]),
        tool_schema("cua_act", "Execute a desktop GUI action (`launch`, `focus_window`, `screenshot`, `click`, `type`, `key`)", json!({
            "action_json": { "type": "object" }
        }), &["action_json"]),
    ];

    let memory_tools = vec![
        tool_schema("remember", "Persist a durable fact, preference, or convention in long-term FTS5 memory", json!({
            "content": { "type": "string" },
            "kind": { "type": "string", "enum": ["fact", "preference", "convention", "lesson"] },
            "scope": { "type": "string" },
            "key": { "type": "string" }
        }), &["content"]),
        tool_schema("recall", "Search long-term FTS5 memories relevant to a query", json!({
            "query": { "type": "string" },
            "scope": { "type": "string" },
            "limit": { "type": "integer" }
        }), &["query"]),
        tool_schema("forget", "Delete a stored memory matching an ID or text fragment", json!({
            "id_or_query": { "type": "string" }
        }), &["id_or_query"]),
        tool_schema("note", "Manage persistent markdown/FTS5 project notes (`add`, `find`, `read`, `rm`)", json!({
            "action": { "type": "string", "enum": ["add", "find", "read", "rm"] },
            "slug": { "type": "string" },
            "title": { "type": "string" },
            "body": { "type": "string" },
            "query": { "type": "string" }
        }), &["action"]),
        tool_schema("inventory", "Manage structured key/category/value records in `inventory.db`", json!({
            "action": { "type": "string", "enum": ["put", "get", "find", "rm"] },
            "key": { "type": "string" },
            "category": { "type": "string" },
            "value": { "type": "string" },
            "query": { "type": "string" }
        }), &["action"]),
        tool_schema("teach_kg", "Manage LearnHarness pedagogical Knowledge Graph (`probe`, `upsert_concept`, `add_edge`, `add_proposition`, `review`, `due`, `plan_path`, `stats`)", json!({
            "action": { "type": "string", "enum": ["probe", "upsert_concept", "add_edge", "add_proposition", "review", "due", "plan_path", "stats"] },
            "slug": { "type": "string" },
            "title": { "type": "string" },
            "domain": { "type": "string" },
            "mastery": { "type": "number" },
            "confidence": { "type": "number" },
            "from_prereq": { "type": "string" },
            "to_target": { "type": "string" },
            "statement": { "type": "string" },
            "status": { "type": "string", "enum": ["held", "shaky", "misconception"] },
            "reasoning_chain": { "type": "string" },
            "grade": { "type": "string", "enum": ["again", "hard", "good", "easy"] }
        }), &["action"]),
    ];

    let bg_tool = tool_schema("bg_cmd", "Run a shell command cleanly with optional GPU lock / bwrap sandbox", json!({
        "cmd": { "type": "string" },
        "gpu": { "type": "boolean" }
    }), &["cmd"]);
    let session_shell_tool = tool_schema(
        "session_shell",
        "Run command inside persistent stateful shell (keeps cwd, exported env & venvs across turns; pass reset:true to clear state)",
        json!({ "cmd": { "type": "string" }, "reset": { "type": "boolean" } }),
        &["cmd"],
    );

    match kit {
        ToolboxKit::Min => vec![code_tools[0].clone(), bg_tool],
        ToolboxKit::Code => {
            let mut v = code_tools;
            v.extend(memory_tools);
            v.push(bg_tool);
            v.push(session_shell_tool);
            v
        }
        ToolboxKit::ThreeD => {
            let mut v = threed_tools;
            v.push(code_tools[0].clone());
            v.extend(memory_tools);
            v
        }
        ToolboxKit::Cua => {
            let mut v = cua_tools;
            v.extend(web_tools);
            v.extend(memory_tools);
            v.push(bg_tool);
            v
        }
        ToolboxKit::Web => web_tools,
        ToolboxKit::All | ToolboxKit::Auto => {
            let mut v = Vec::new();
            v.extend(code_tools);
            v.extend(web_tools);
            v.extend(threed_tools);
            v.extend(cua_tools);
            v.extend(memory_tools);
            v.push(bg_tool);
            v.push(session_shell_tool);
            v
        }
    }
}

fn is_blocked_ssrf_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let [a, b, ..] = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_multicast()
                || v4.is_broadcast()
                || a == 0
                || (a == 100 && (64..=127).contains(&b))
                || (a == 192 && b == 0)
                || (a == 198 && (b == 18 || b == 19))
        }
        std::net::IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_blocked_ssrf_ip(std::net::IpAddr::V4(mapped));
            }
            let segs = v6.segments();
            if segs[0] == 0x0064 && segs[1] == 0xff9b {
                let embedded = std::net::Ipv4Addr::new(
                    (segs[6] >> 8) as u8,
                    segs[6] as u8,
                    (segs[7] >> 8) as u8,
                    segs[7] as u8,
                );
                return is_blocked_ssrf_ip(std::net::IpAddr::V4(embedded));
            }
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (segs[0] & 0xfe00) == 0xfc00
                || (segs[0] & 0xffc0) == 0xfe80
        }
    }
}

/// Validate that a web tool target uses `http(s)://` and is not localhost, metadata, private IP, or NAT64 SSRF (`deer-flow`/`deepagents`).
pub fn validate_public_http_url(raw_url: &str) -> Result<()> {
    let tr = raw_url.trim();
    let rest = tr
        .strip_prefix("https://")
        .or_else(|| tr.strip_prefix("http://"))
        .ok_or_else(|| anyhow::anyhow!("SSRF guard: URL must start with http:// or https://"))?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit_once('@').map(|(_, h)| h).unwrap_or(authority);
    let host = if let Some(h) = host_port.strip_prefix('[') {
        h.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    }
    .trim_end_matches('.')
    .to_ascii_lowercase();
    if host.is_empty()
        || host == "localhost"
        || host.ends_with(".localhost")
        || host.ends_with(".local")
        || host.ends_with(".internal")
    {
        bail!("SSRF guard: blocked local/internal host `{host}`");
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>()
        && is_blocked_ssrf_ip(ip)
    {
        bail!("SSRF guard: blocked non-public IP `{ip}`");
    }
    if let Some(hex_digits) = host.strip_prefix("0x")
        && let Ok(n) = u32::from_str_radix(hex_digits, 16)
    {
        let ip = std::net::Ipv4Addr::from(n);
        if is_blocked_ssrf_ip(std::net::IpAddr::V4(ip)) {
            bail!("SSRF guard: blocked hex IP `{ip}`");
        }
    } else if host.bytes().all(|b| b.is_ascii_digit())
        && let Ok(n) = host.parse::<u32>()
    {
        let ip = std::net::Ipv4Addr::from(n);
        if is_blocked_ssrf_ip(std::net::IpAddr::V4(ip)) {
            bail!("SSRF guard: blocked decimal IP `{ip}`");
        }
    }
    Ok(())
}

#[derive(Clone)]
pub struct LlmClient {
    http: reqwest::Client,
}

impl LlmClient {
    pub fn new() -> Result<Self> {
        ensure_rustls_ring_provider();
        let timeout_secs = std::env::var("PROM_HTTP_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|n| n.clamp(30, 1800))
            .unwrap_or(300);
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(timeout_secs))
            .build()?;
        Ok(Self { http })
    }

    pub async fn probe_health(&self, base_url: &str) -> bool {
        let trimmed = base_url.trim_end_matches('/');
        let root = trimmed.strip_suffix("/v1").unwrap_or(trimmed);
        let url = format!("{root}/health");
        if let Ok(resp) = self
            .http
            .get(&url)
            .timeout(Duration::from_millis(500))
            .send()
            .await
            && resp.status().is_success()
        {
            return true;
        }
        false
    }

    pub async fn probe_server_model(&self, base_url: &str) -> Option<String> {
        let trimmed = base_url.trim_end_matches('/');
        let v1 = if trimmed.ends_with("/v1") {
            trimmed.to_string()
        } else {
            format!("{trimmed}/v1")
        };
        let resp = self
            .http
            .get(format!("{v1}/models"))
            .timeout(Duration::from_millis(700))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let val: Value = resp.json().await.ok()?;
        val.get("data")
            .and_then(|d| d.as_array())
            .and_then(|a| a.first())
            .and_then(|m| m.get("id"))
            .and_then(|s| s.as_str())
            .map(str::to_string)
    }

    fn check_remote_vpn_for_url(&self, base_url: &str) -> Result<VpnMode> {
        let vpn = resolve_vpn_mode();
        let low = base_url.to_ascii_lowercase();
        let is_local = low.contains("127.0.0.1") || low.contains("localhost") || low.contains("[::1]");
        if !is_local && vpn != VpnMode::Off {
            let (ok, msg) = verify_vpn_guard(vpn);
            if !ok {
                bail!("VPN privacy guard blocked remote call: {msg}");
            }
        }
        Ok(vpn)
    }

    pub async fn fetch_nanogpt_models(
        &self,
        base_url: &str,
        api_key: Option<&str>,
        lane_filter: &str,
        tools_only: bool,
        limit: usize,
        persist_cache: bool,
    ) -> Result<Vec<RemoteModelEntry>> {
        let vpn = self.check_remote_vpn_for_url(base_url)?;
        let low = base_url.to_ascii_lowercase();
        let effective_base = if vpn == VpnMode::Tor && !low.contains("127.0.0.1") && !low.contains("localhost") {
            resolve_vpn_aware_base_url(vpn)
        } else {
            base_url.trim_end_matches('/').to_string()
        };
        let clean = effective_base.trim_end_matches('/');
        let v1 = if clean.ends_with("/v1") {
            clean.to_string()
        } else {
            format!("{clean}/v1")
        };
        let mut last_err: Option<anyhow::Error> = None;
        for suffix in ["/models?detailed=true", "/models"] {
            let url = format!("{v1}{suffix}");
            let mut req = self
                .http
                .get(&url)
                .header("Accept", "application/json")
                .header("User-Agent", "prometheus-rs/0.1")
                .timeout(Duration::from_secs(15));
            if let Some(k) = api_key
                && !k.trim().is_empty()
            {
                req = req.bearer_auth(k.trim());
            }
            match req.send().await {
                Ok(resp) if resp.status().is_success() => {
                    let val: Value = resp.json().await.context("decoding NanoGPT /models JSON")?;
                    let ranked = parse_nanogpt_models_payload(&val, lane_filter, tools_only, limit);
                    if persist_cache && !ranked.is_empty() {
                        let _ = save_ranked_remote_models(&default_remote_cache_path(), &ranked);
                    }
                    return Ok(ranked);
                }
                Ok(resp) => last_err = Some(anyhow::anyhow!("GET {url} returned HTTP {}", resp.status())),
                Err(e) => last_err = Some(anyhow::anyhow!("GET {url} failed: {e}")),
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("failed to fetch remote models")))
    }

    /// Query NanoGPT prepaid USD balance (`POST /api/check-balance`) with VPN guard check.
    pub async fn fetch_nanogpt_balance(&self, api_key: &str) -> Result<Value> {
        let vpn = self.check_remote_vpn_for_url("https://nano-gpt.com")?;
        let base = resolve_vpn_aware_base_url(vpn);
        let root = base.strip_suffix("/v1").unwrap_or(&base);
        let resp = self
            .http
            .post(format!("{root}/check-balance"))
            .bearer_auth(api_key.trim())
            .header("x-api-key", api_key.trim())
            .json(&json!({}))
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .context("POST check-balance")?;
        let st = resp.status();
        let val: Value = resp.json().await.context("decoding check-balance JSON")?;
        if !st.is_success() {
            bail!("NanoGPT check-balance HTTP {st}: {val}");
        }
        Ok(val)
    }

    /// Search the web via NanoGPT `/api/web` when key is available, or DuckDuckGo HTML fallback.
    pub async fn web_search(&self, query: &str, api_key: Option<&str>) -> Result<Value> {
        let vpn = self.check_remote_vpn_for_url("https://nano-gpt.com")?;
        if let Some(key) = api_key
            && !key.trim().is_empty()
        {
            let base = resolve_vpn_aware_base_url(vpn);
            let root = base.strip_suffix("/v1").unwrap_or(&base);
            let url = format!("{root}/web");
            if let Ok(resp) = self
                .http
                .post(&url)
                .bearer_auth(key.trim())
                .header("x-api-key", key.trim())
                .json(&json!({ "query": query, "depth": "standard" }))
                .timeout(Duration::from_secs(20))
                .send()
                .await
                && resp.status().is_success()
                && let Ok(val) = resp.json::<Value>().await
            {
                return Ok(json!({ "provider": "nanogpt-web", "result": val }));
            }
        }
        let encoded: String = query
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c.to_string() } else if c == ' ' { "+".into() } else { format!("%{:02X}", c as u8) })
            .collect();
        let url = format!("https://html.duckduckgo.com/html/?q={encoded}");
        let (st, txt) = self.fetch_url_text(&url, 5000).await?;
        Ok(json!({ "provider": "duckduckgo-html", "status": st, "text": txt }))
    }

    /// Generate a 2D image via NanoGPT/OpenAI `/images/generations` with VPN guard check.
    pub async fn generate_remote_image(
        &self,
        prompt: &str,
        out_path: &Path,
        model: Option<&str>,
        api_key: &str,
    ) -> Result<String> {
        let vpn = self.check_remote_vpn_for_url("https://nano-gpt.com")?;
        let base = resolve_vpn_aware_base_url(vpn);
        let v1 = if base.ends_with("/v1") { base } else { format!("{base}/v1") };
        let eff_model = model.unwrap_or("blackforestlabs/flux-schnell");
        let resp = self
            .http
            .post(format!("{v1}/images/generations"))
            .bearer_auth(api_key.trim())
            .json(&json!({
                "model": eff_model,
                "prompt": prompt,
                "size": "1024x1024",
                "response_format": "b64_json",
                "n": 1
            }))
            .timeout(Duration::from_secs(90))
            .send()
            .await
            .context("POST /images/generations")?;
        let st = resp.status();
        let val: Value = resp.json().await.context("decoding image response")?;
        if !st.is_success() {
            bail!("image generation HTTP {st}: {val}");
        }
        let first = val
            .get("data")
            .and_then(|d| d.as_array())
            .and_then(|a| a.first())
            .ok_or_else(|| anyhow::anyhow!("empty image data in {val}"))?;
        let bytes = if let Some(b64) = first.get("b64_json").and_then(|v| v.as_str()) {
            STANDARD.decode(b64)?
        } else if let Some(url) = first.get("url").and_then(|v| v.as_str()) {
            validate_public_http_url(url)?;
            let img_resp = self.http.get(url).send().await?;
            validate_public_http_url(img_resp.url().as_str())?;
            img_resp.bytes().await?.to_vec()
        } else {
            bail!("image response missing b64_json/url");
        };
        atomic_write_bytes(out_path, &bytes)?;
        Ok(eff_model.to_string())
    }

    pub async fn fetch_url_text(&self, url: &str, max_chars: usize) -> Result<(u16, String)> {
        validate_public_http_url(url)?;
        let resp = self
            .http
            .get(url)
            .header("User-Agent", "Mozilla/5.0 Prometheus-RS/0.1")
            .timeout(Duration::from_secs(12))
            .send()
            .await
            .with_context(|| format!("GET {url}"))?;
        validate_public_http_url(resp.url().as_str())?;
        let status = resp.status().as_u16();
        let raw = resp.text().await.unwrap_or_default();
        Ok((status, strip_html_text(&raw, max_chars)))
    }

    pub async fn chat_completion(
        &self,
        ep: &LlmEndpoint,
        messages: &[ChatMessage],
        tools: &[Value],
    ) -> Result<ChatMessage> {
        if ep.is_remote && ep.vpn_mode != VpnMode::Off {
            let (ok, msg) = verify_vpn_guard(ep.vpn_mode);
            if !ok {
                bail!("VPN privacy guard blocked remote call: {msg}");
            }
        }
        let safe_msgs = sanitize_messages_for_endpoint(ep, messages);
        let url = format!("{}/chat/completions", ep.base_url);
        let mut body = json!({
            "model": ep.model,
            "messages": safe_msgs,
            "temperature": 0.2
        });
        if !tools.is_empty() {
            body["tools"] = Value::Array(tools.to_vec());
        }
        if let Some(re) = &ep.reasoning_effort {
            body["reasoning_effort"] = Value::String(re.clone());
        }
        let mut req = self.http.post(&url).json(&body);
        if let Some(key) = &ep.api_key {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await.with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let val: Value = resp.json().await.context("decoding OpenAI JSON response")?;
        if !status.is_success() {
            bail!("LLM endpoint HTTP {status}: {val}");
        }
        let msg_val = val
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .and_then(|c| c.get("message"))
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("missing choices[0].message in {val}"))?;
        let msg: ChatMessage = serde_json::from_value(msg_val)?;
        Ok(msg)
    }

    pub async fn chat_completion_stream(
        &self,
        ep: &LlmEndpoint,
        messages: &[ChatMessage],
        tools: &[Value],
        events: Option<&mpsc::UnboundedSender<AgentEvent>>,
        mut cancel: Option<&mut watch::Receiver<bool>>,
    ) -> Result<(ChatMessage, StreamStats)> {
        if ep.is_remote && ep.vpn_mode != VpnMode::Off {
            let (ok, msg) = verify_vpn_guard(ep.vpn_mode);
            if !ok {
                bail!("VPN privacy guard blocked remote call: {msg}");
            }
        }
        let safe_msgs = sanitize_messages_for_endpoint(ep, messages);
        let url = format!("{}/chat/completions", ep.base_url);
        let mut body = json!({
            "model": ep.model,
            "messages": safe_msgs,
            "temperature": 0.2,
            "stream": true,
            "stream_options": { "include_usage": true }
        });
        if !tools.is_empty() {
            body["tools"] = Value::Array(tools.to_vec());
        }
        if let Some(re) = &ep.reasoning_effort {
            body["reasoning_effort"] = Value::String(re.clone());
        }

        if ep.is_remote && (ep.vpn_mode == VpnMode::Tor || ep.base_url.contains(".onion")) {
            return self
                .chat_completion_tor_stream(&url, ep.api_key.as_deref(), &body, events, cancel)
                .await;
        }

        let t0 = Instant::now();
        let mut resp = {
            let mut attempt = 0u32;
            loop {
                let mut req = self.http.post(&url).header("Accept", "text/event-stream").json(&body);
                if let Some(key) = &ep.api_key {
                    req = req.bearer_auth(key);
                }
                let candidate = req.send().await.with_context(|| format!("POST {url}"))?;
                let code = candidate.status().as_u16();
                if matches!(code, 429 | 502 | 503 | 504) && attempt < 2 {
                    let wait_ms = candidate
                        .headers()
                        .get("retry-after")
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.trim().parse::<u64>().ok())
                        .map(|secs| (secs * 1000).clamp(150, 2000))
                        .unwrap_or_else(|| 250u64 << attempt);
                    attempt += 1;
                    if let Some(rx) = cancel.as_deref_mut() {
                        tokio::select! {
                            biased;
                            _ = rx.changed() => {
                                if *rx.borrow() {
                                    bail!("cancelled during HTTP {code} backoff");
                                }
                            }
                            _ = tokio::time::sleep(Duration::from_millis(wait_ms)) => {}
                        }
                    } else {
                        tokio::time::sleep(Duration::from_millis(wait_ms)).await;
                    }
                    continue;
                }
                break candidate;
            }
        };
        // Graceful 400/422 fallback when endpoint rejects `reasoning_effort` or `stream_options`
        if matches!(resp.status().as_u16(), 400 | 422) {
            if let Some(obj) = body.as_object_mut() {
                obj.remove("reasoning_effort");
                obj.remove("stream_options");
            }
            let mut retry = self.http.post(&url).header("Accept", "text/event-stream").json(&body);
            if let Some(key) = &ep.api_key {
                retry = retry.bearer_auth(key);
            }
            resp = retry.send().await.with_context(|| format!("POST {url} (retry)"))?;
        }

        let status = resp.status();
        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            bail!("LLM endpoint HTTP {status}: {}", text.chars().take(600).collect::<String>());
        }

        if !content_type.contains("event-stream") {
            let val: Value = resp.json().await.context("decoding OpenAI JSON fallback")?;
            let first_choice = val
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("missing choices[0] in {val}"))?;
            let finish_reason = first_choice
                .get("finish_reason")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let msg_val = first_choice
                .get("message")
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("missing choices[0].message in {val}"))?;
            let msg: ChatMessage = serde_json::from_value(msg_val)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let text = msg.content.as_ref().and_then(|v| v.as_str()).unwrap_or("").to_string();
            let est_tokens = (text.chars().count() / 4).max(usize::from(!text.is_empty()));
            let tok_per_s = if elapsed_ms > 1.0 { est_tokens as f64 / (elapsed_ms / 1000.0) } else { 0.0 };
            if let Some(tx) = events && !text.is_empty() {
                let _ = tx.send(AgentEvent::Token(text.clone()));
                let _ = tx.send(AgentEvent::Stats { ttft_ms: elapsed_ms, tok_per_s, chars: text.len() });
            }
            let (prompt_tokens, completion_tokens, cached_tokens) = extract_usage_tokens(&val);
            let cache_hit_pct = if prompt_tokens > 0 {
                (cached_tokens as f64 * 100.0) / (prompt_tokens as f64)
            } else {
                0.0
            };
            let est_cost_usd = compute_stream_cost(ep, est_tokens, prompt_tokens, completion_tokens);
            return Ok((msg, StreamStats {
                ttft_ms: elapsed_ms,
                elapsed_ms,
                est_tokens,
                tok_per_s,
                cancelled: false,
                finish_reason,
                est_cost_usd,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                cache_hit_pct,
            }));
        }

        let idle_secs = std::env::var("PROM_STREAM_IDLE_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|n| n.clamp(5, 300))
            .unwrap_or(45);
        let mut stream = resp.bytes_stream();
        static STREAM_CALL_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let stream_seq = STREAM_CALL_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut raw_buf: Vec<u8> = Vec::new();
        let mut content_acc = String::new();
        let mut tool_acc: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut ttft_ms: Option<f64> = None;
        let mut stream_chars = 0usize;
        let mut cancelled = false;
        let mut finish_reason: Option<String> = None;
        let mut usage_prompt = 0usize;
        let mut usage_comp = 0usize;
        let mut usage_cached = 0usize;
        let mut last_stats_emit = Instant::now();

        let mut handle_sse_line = |raw_line: &str| -> bool {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with(':') {
                return false;
            }
            let Some(payload) = trimmed.strip_prefix("data:") else {
                return false;
            };
            let data = payload.trim();
            if data.is_empty() {
                return false;
            }
            if data == "[DONE]" {
                return true;
            }
            let Ok(ev) = serde_json::from_str::<Value>(data) else {
                return false;
            };
            let (up, uc, uca) = extract_usage_tokens(&ev);
            if up > 0 || uc > 0 || uca > 0 {
                usage_prompt = usage_prompt.max(up);
                usage_comp = usage_comp.max(uc);
                usage_cached = usage_cached.max(uca);
            }
            let Some(choice) = ev.get("choices").and_then(|c| c.as_array()).and_then(|a| a.first()) else {
                return false;
            };
            if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str())
                && !fr.is_empty()
            {
                finish_reason = Some(fr.to_string());
            }
            let Some(delta) = choice.get("delta") else {
                return false;
            };
            if let Some(rc) = delta.get("reasoning_content").or_else(|| delta.get("reasoning")).and_then(|v| v.as_str())
                && !rc.is_empty()
            {
                if ttft_ms.is_none() { ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0); }
                stream_chars += rc.len();
                if let Some(tx) = events { let _ = tx.send(AgentEvent::Thinking(rc.to_string())); }
            }
            if let Some(tok) = delta.get("content").and_then(|v| v.as_str())
                && !tok.is_empty()
            {
                if ttft_ms.is_none() { ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0); }
                content_acc.push_str(tok);
                stream_chars += tok.len();
                if let Some(tx) = events { let _ = tx.send(AgentEvent::Token(tok.to_string())); }
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let entry = tool_acc.entry(idx).or_insert_with(|| (format!("call_{stream_seq}_{idx}"), String::new(), String::new()));
                    if let Some(id) = tc.get("id").and_then(|v| v.as_str())
                        && !id.trim().is_empty()
                    {
                        entry.0 = id.to_string();
                    }
                    if let Some(fn_obj) = tc.get("function") {
                        if let Some(name) = fn_obj.get("name").and_then(|v| v.as_str())
                            && !name.is_empty()
                        {
                            if ttft_ms.is_none() { ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0); }
                            stream_chars += name.len();
                            entry.1.push_str(name);
                        }
                        if let Some(args) = fn_obj.get("arguments").and_then(|v| v.as_str())
                            && !args.is_empty()
                        {
                            if ttft_ms.is_none() { ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0); }
                            stream_chars += args.len();
                            entry.2.push_str(args);
                        }
                    }
                }
            }
            if let Some(tx) = events && last_stats_emit.elapsed() >= Duration::from_millis(120) {
                last_stats_emit = Instant::now();
                let elapsed_s = t0.elapsed().as_secs_f64().max(0.001);
                let _ = tx.send(AgentEvent::Stats {
                    ttft_ms: ttft_ms.unwrap_or(elapsed_s * 1000.0),
                    tok_per_s: (stream_chars / 4) as f64 / elapsed_s,
                    chars: stream_chars,
                });
            }
            false
        };

        'stream_loop: loop {
            let idle_dur = Duration::from_secs(idle_secs);
            let next_chunk = if let Some(rx) = cancel.as_deref_mut() {
                tokio::select! {
                    biased;
                    _ = rx.changed() => {
                        if *rx.borrow() {
                            cancelled = true;
                            if let Some(tx) = events { let _ = tx.send(AgentEvent::Cancelled); }
                            break;
                        }
                        continue;
                    }
                    timed = tokio::time::timeout(idle_dur, stream.next()) => {
                        timed.context("SSE stream chunk idle timeout")?
                    }
                }
            } else {
                tokio::time::timeout(idle_dur, stream.next())
                    .await
                    .context("SSE stream chunk idle timeout")?
            };

            let Some(chunk_res) = next_chunk else { break; };
            let bytes = chunk_res.context("reading SSE stream chunk")?;
            raw_buf.extend_from_slice(&bytes);

            while let Some(nl) = raw_buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = raw_buf.drain(..=nl).collect();
                let raw_line = String::from_utf8_lossy(&line_bytes);
                if handle_sse_line(raw_line.trim_end_matches(['\r', '\n'])) {
                    raw_buf.clear();
                    break 'stream_loop;
                }
            }
        }
        if !cancelled && !raw_buf.is_empty() {
            let tail_line = String::from_utf8_lossy(&raw_buf);
            let _ = handle_sse_line(tail_line.trim_end_matches(['\r', '\n']));
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let est_tokens = (stream_chars / 4).max(usize::from(stream_chars > 0));
        let tok_per_s = est_tokens as f64 / (elapsed_ms / 1000.0).max(0.001);
        let eff_ttft = ttft_ms.unwrap_or(elapsed_ms);
        if let Some(tx) = events {
            let _ = tx.send(AgentEvent::Stats { ttft_ms: eff_ttft, tok_per_s, chars: stream_chars });
        }

        let tool_calls: Vec<ToolCall> = tool_acc
            .into_values()
            .filter(|(_, name, _)| !name.is_empty())
            .map(|(id, name, arguments)| ToolCall { id, call_type: "function".to_string(), function: ToolCallFn { name, arguments } })
            .collect();

        let msg = ChatMessage {
            role: "assistant".to_string(),
            content: if content_acc.is_empty() && !tool_calls.is_empty() { None } else { Some(Value::String(content_acc)) },
            tool_call_id: None,
            tool_calls: if tool_calls.is_empty() { None } else { Some(tool_calls) },
        };
        let est_cost_usd = compute_stream_cost(ep, est_tokens, usage_prompt, usage_comp);
        let cache_hit_pct = if usage_prompt > 0 {
            (usage_cached as f64 * 100.0) / (usage_prompt as f64)
        } else {
            0.0
        };
        Ok((msg, StreamStats {
            ttft_ms: eff_ttft,
            elapsed_ms,
            est_tokens,
            tok_per_s,
            cancelled,
            finish_reason,
            est_cost_usd,
            prompt_tokens: usage_prompt,
            completion_tokens: usage_comp,
            cached_tokens: usage_cached,
            cache_hit_pct,
        }))
    }

    async fn chat_completion_tor_stream(
        &self,
        url: &str,
        api_key: Option<&str>,
        body: &Value,
        events: Option<&mpsc::UnboundedSender<AgentEvent>>,
        _cancel: Option<&mut watch::Receiver<bool>>,
    ) -> Result<(ChatMessage, StreamStats)> {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        let t0 = Instant::now();
        let (socks_host, socks_port) = parse_tor_proxy_host_port();
        let socks_arg = format!("{socks_host}:{socks_port}");
        let mut cmd = tokio::process::Command::new("curl");
        cmd.args([
            "-sS",
            "--no-buffer",
            "--socks5-hostname",
            &socks_arg,
            "-X",
            "POST",
            url,
            "-H",
            "Content-Type: application/json",
            "-H",
            "Accept: text/event-stream",
            "-d",
            "@-",
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
        if let Some(key) = api_key
            && !key.trim().is_empty()
        {
            cmd.args(["-H", &format!("Authorization: Bearer {}", key.trim())]);
        }
        let mut child = cmd.spawn().context("spawning curl --socks5-hostname for Tor .onion")?;
        let body_bytes = serde_json::to_vec(body)?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&body_bytes).await?;
            stdin.shutdown().await?;
        }
        let stdout = child.stdout.take().context("curl stdout missing")?;
        let mut lines = BufReader::new(stdout).lines();
        let mut content_acc = String::new();
        let mut tool_acc: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut ttft_ms: Option<f64> = None;
        let mut stream_chars = 0usize;
        let mut finish_reason: Option<String> = None;
        let mut usage_prompt = 0usize;
        let mut usage_comp = 0usize;
        let mut usage_cached = 0usize;

        while let Some(line) = lines.next_line().await? {
            let tr = line.trim();
            if !tr.starts_with("data:") {
                continue;
            }
            let payload = tr[5..].trim();
            if payload == "[DONE]" {
                break;
            }
            let Ok(chunk) = serde_json::from_str::<Value>(payload) else { continue };
            let (up, uc, uca) = extract_usage_tokens(&chunk);
            if up > 0 || uc > 0 || uca > 0 {
                usage_prompt = usage_prompt.max(up);
                usage_comp = usage_comp.max(uc);
                usage_cached = usage_cached.max(uca);
            }
            let Some(choice) = chunk.get("choices").and_then(|c| c.as_array()).and_then(|a| a.first()) else {
                continue;
            };
            if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str())
                && !fr.is_empty()
            {
                finish_reason = Some(fr.to_string());
            }
            let Some(delta) = choice.get("delta") else { continue };
            if let Some(tok) = delta.get("content").and_then(|v| v.as_str()) && !tok.is_empty() {
                if ttft_ms.is_none() { ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0); }
                content_acc.push_str(tok);
                stream_chars += tok.len();
                if let Some(tx) = events { let _ = tx.send(AgentEvent::Token(tok.to_string())); }
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let entry = tool_acc.entry(idx).or_insert_with(|| (format!("call_{idx}"), String::new(), String::new()));
                    if let Some(id) = tc.get("id").and_then(|v| v.as_str()) && !id.is_empty() { entry.0 = id.to_string(); }
                    if let Some(fn_obj) = tc.get("function") {
                        if let Some(n) = fn_obj.get("name").and_then(|v| v.as_str()) { entry.1.push_str(n); }
                        if let Some(a) = fn_obj.get("arguments").and_then(|v| v.as_str()) { entry.2.push_str(a); }
                    }
                }
            }
        }
        let status = child.wait().await?;
        if !status.success() && content_acc.is_empty() && tool_acc.is_empty() {
            bail!("Tor curl request exited with {status}");
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let est_tokens = (stream_chars / 4).max(usize::from(stream_chars > 0));
        let tok_per_s = est_tokens as f64 / (elapsed_ms / 1000.0).max(0.001);
        let tcs: Vec<ToolCall> = tool_acc.into_values().filter(|(_, n, _)| !n.is_empty())
            .map(|(id, name, arguments)| ToolCall { id, call_type: "function".into(), function: ToolCallFn { name, arguments } })
            .collect();
        let msg = ChatMessage {
            role: "assistant".into(),
            content: if content_acc.is_empty() && !tcs.is_empty() { None } else { Some(Value::String(content_acc)) },
            tool_call_id: None,
            tool_calls: if tcs.is_empty() { None } else { Some(tcs) },
        };
        let unit = lookup_remote_model_price_per_m(&default_remote_cache_path(), "");
        let est_cost_usd = if usage_prompt > 0 || usage_comp > 0 {
            ((usage_prompt + usage_comp) as f64 / 1_000_000.0) * unit
        } else {
            (est_tokens as f64 / 1_000_000.0) * unit
        };
        let cache_hit_pct = if usage_prompt > 0 {
            (usage_cached as f64 * 100.0) / (usage_prompt as f64)
        } else {
            0.0
        };
        Ok((msg, StreamStats {
            ttft_ms: ttft_ms.unwrap_or(elapsed_ms),
            elapsed_ms,
            est_tokens,
            tok_per_s,
            cancelled: false,
            finish_reason,
            est_cost_usd,
            prompt_tokens: usage_prompt,
            completion_tokens: usage_comp,
            cached_tokens: usage_cached,
            cache_hit_pct,
        }))
    }

    /// Generate TTS audio via NanoGPT `/audio/speech` and save to `out_path`.
    pub async fn cloud_tts(
        &self,
        text: &str,
        out_path: &Path,
        api_key: &str,
        vpn: VpnMode,
    ) -> Result<()> {
        let (ok, msg) = verify_vpn_guard(vpn);
        if !ok {
            bail!("VPN privacy guard blocked cloud_tts: {msg}");
        }
        let base = resolve_vpn_aware_base_url(vpn);
        let v1 = if base.ends_with("/v1") { base } else { format!("{base}/v1") };
        let resp = self
            .http
            .post(format!("{v1}/audio/speech"))
            .bearer_auth(api_key.trim())
            .json(&json!({ "model": "tts-1", "input": text, "voice": "alloy" }))
            .timeout(Duration::from_secs(30))
            .send()
            .await?;
        if !resp.status().is_success() {
            bail!("cloud_tts HTTP {}", resp.status());
        }
        let bytes = resp.bytes().await?;
        if let Some(p) = out_path.parent() { std::fs::create_dir_all(p)?; }
        std::fs::write(out_path, bytes)?;
        Ok(())
    }

    /// Probe llama-server (`:8080`), Ollama (`:11434`), and LM Studio (`:1234`) backends asynchronously.
    pub async fn probe_local_backends(&self, llama_url: &str) -> Vec<LocalBackendInfo> {
        let mut out = Vec::new();
        match self.probe_server_props(llama_url).await {
            Ok(p) => out.push(LocalBackendInfo {
                kind: "llama-server".into(),
                url: llama_url.to_string(),
                online: true,
                detail: format!("model={} slots={} ctx={}", p.model_alias, p.total_slots, p.n_ctx),
            }),
            Err(_) => out.push(LocalBackendInfo {
                kind: "llama-server".into(),
                url: llama_url.to_string(),
                online: false,
                detail: "offline".into(),
            }),
        }
        let ol = self.http.get("http://127.0.0.1:11434/api/tags").timeout(Duration::from_millis(450)).send().await;
        let (ol_ok, ol_det) = match ol {
            Ok(r) if r.status().is_success() => {
                let n = r.json::<Value>().await.ok().and_then(|v| v.get("models").and_then(|m| m.as_array()).map(|a| a.len())).unwrap_or(0);
                (true, format!("{n} model(s)"))
            }
            _ => (false, "offline".into()),
        };
        out.push(LocalBackendInfo { kind: "ollama".into(), url: "http://127.0.0.1:11434".into(), online: ol_ok, detail: ol_det });

        let lm = self.http.get("http://127.0.0.1:1234/v1/models").timeout(Duration::from_millis(450)).send().await;
        let (lm_ok, lm_det) = match lm {
            Ok(r) if r.status().is_success() => {
                let n = r.json::<Value>().await.ok().and_then(|v| v.get("data").and_then(|m| m.as_array()).map(|a| a.len())).unwrap_or(0);
                (true, format!("{n} model(s)"))
            }
            _ => (false, "offline".into()),
        };
        out.push(LocalBackendInfo { kind: "lm-studio".into(), url: "http://127.0.0.1:1234/v1".into(), online: lm_ok, detail: lm_det });
        out
    }

    /// Extended `/img` supporting `local:<prompt>` (`sd-cli`), `rmbg:<png>`, `layerize:<png>`,
    /// `skybox:<prompt>`, `sprite:<prompt>`, `tile:<prompt>`, `edit:<png> | <prompt>`, or NanoGPT.
    pub async fn generate_or_transform_image(
        &self,
        spec: &str,
        out_path: &Path,
        api_key: Option<&str>,
    ) -> Result<String> {
        let tr = spec.trim();
        if let Some(local_p) = tr.strip_prefix("local:").map(str::trim) {
            let out = tokio::process::Command::new("sd-cli")
                .args(["-p", local_p, "-o", &out_path.to_string_lossy()])
                .output()
                .await
                .context("spawning local `sd-cli`")?;
            if !out.status.success() {
                bail!("sd-cli failed: {}", String::from_utf8_lossy(&out.stderr).trim());
            }
            return Ok("local:sd-cli".into());
        }
        if let Some(src) = tr.strip_prefix("rmbg:").map(str::trim) {
            let out = tokio::process::Command::new("rembg")
                .args(["i", src, &out_path.to_string_lossy()])
                .output()
                .await;
            if let Ok(o) = out && o.status.success() {
                return Ok("rembg".into());
            }
            return layerize_png_rust(Path::new(src), out_path, true);
        }
        if let Some(src) = tr
            .strip_prefix("layerize:")
            .or_else(|| tr.strip_prefix("layerize "))
            .map(str::trim)
        {
            return layerize_png_rust(Path::new(src), out_path, false);
        }
        let key = api_key.filter(|k| !k.trim().is_empty()).context("NanoGPT API key required")?;
        let prompt = if let Some(tile_p) = tr.strip_prefix("tile:").map(str::trim) {
            format!("seamless repeating tileable game texture, orthogonal top-down, no borders: {tile_p}")
        } else if let Some(sky_p) = tr
            .strip_prefix("skybox:")
            .or_else(|| tr.strip_prefix("skybox "))
            .map(str::trim)
        {
            format!("360 degree equirectangular seamless HDRI skybox panorama, horizontal wrap continuous: {sky_p}")
        } else if let Some(spr_p) = tr
            .strip_prefix("sprite:")
            .or_else(|| tr.strip_prefix("sprite "))
            .map(str::trim)
        {
            format!("isolated clean 2D game sprite sheet character asset centered on flat neutral backdrop, crisp silhouette: {spr_p}")
        } else if let Some(edit_rest) = tr
            .strip_prefix("edit:")
            .or_else(|| tr.strip_prefix("edit "))
            .map(str::trim)
        {
            format!("edited image variation keeping structure: {edit_rest}")
        } else if let Some(gen_rest) = tr.strip_prefix("gen ").map(str::trim) {
            gen_rest.to_string()
        } else {
            tr.to_string()
        };
        self.generate_remote_image(&prompt, out_path, None, key).await
    }

    /// Probe live local `llama-server` `/props` (`total_slots`, `n_ctx`, `model_alias`).
    pub async fn probe_server_props(&self, base_url: &str) -> Result<LlamaServerProps> {
        let trimmed = base_url.trim_end_matches('/');
        let root = trimmed.strip_suffix("/v1").unwrap_or(trimmed);
        let resp = self
            .http
            .get(format!("{root}/props"))
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .context("GET /props")?;
        if !resp.status().is_success() {
            bail!("GET /props returned HTTP {}", resp.status());
        }
        let val: Value = resp.json().await?;
        Ok(parse_llama_server_props(&val))
    }

    /// Query NanoGPT subscription usage (`/api/subscription/v1/usage`) with VPN guard check.
    pub async fn fetch_subscription_usage(&self, api_key: &str, vpn: VpnMode) -> Result<Value> {
        let (ok, msg) = verify_vpn_guard(vpn);
        if !ok {
            bail!("VPN privacy guard blocked subscription query: {msg}");
        }
        let resp = self
            .http
            .get(NANOGPT_SUBSCRIPTION_USAGE_URL)
            .bearer_auth(api_key.trim())
            .header("x-api-key", api_key.trim())
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .context("GET /api/subscription/v1/usage")?;
        let st = resp.status();
        let val: Value = resp.json().await?;
        if !st.is_success() {
            bail!("subscription usage HTTP {st}: {val}");
        }
        Ok(val)
    }

    /// Scrape clean readable markdown/text from URLs via NanoGPT `/api/scrape-urls`.
    pub async fn scrape_urls(&self, urls: &[String], api_key: &str, vpn: VpnMode) -> Result<Value> {
        let (ok, msg) = verify_vpn_guard(vpn);
        if !ok {
            bail!("VPN privacy guard blocked scrape_urls: {msg}");
        }
        let base = resolve_vpn_aware_base_url(vpn);
        let root = base.strip_suffix("/v1").unwrap_or(&base);
        let resp = self
            .http
            .post(format!("{root}/scrape-urls"))
            .bearer_auth(api_key.trim())
            .header("x-api-key", api_key.trim())
            .json(&json!({ "urls": urls }))
            .timeout(Duration::from_secs(25))
            .send()
            .await?;
        let st = resp.status();
        let val: Value = resp.json().await?;
        if !st.is_success() {
            bail!("scrape-urls HTTP {st}: {val}");
        }
        Ok(val)
    }

    /// Rerank candidate documents via NanoGPT `/api/v1/rerank`.
    pub async fn rerank_docs(
        &self,
        query: &str,
        docs: &[String],
        model: Option<&str>,
        api_key: &str,
        vpn: VpnMode,
    ) -> Result<Value> {
        let (ok, msg) = verify_vpn_guard(vpn);
        if !ok {
            bail!("VPN privacy guard blocked rerank: {msg}");
        }
        let base = resolve_vpn_aware_base_url(vpn);
        let v1 = if base.ends_with("/v1") { base } else { format!("{base}/v1") };
        let resp = self
            .http
            .post(format!("{v1}/rerank"))
            .bearer_auth(api_key.trim())
            .json(&json!({
                "model": model.unwrap_or("BAAI/bge-reranker-v2-m3"),
                "query": query,
                "documents": docs,
                "top_n": docs.len().min(10)
            }))
            .timeout(Duration::from_secs(20))
            .send()
            .await?;
        let st = resp.status();
        let val: Value = resp.json().await?;
        if !st.is_success() {
            bail!("rerank HTTP {st}: {val}");
        }
        Ok(val)
    }

    /// Run strictly local-only memory & verified trajectory consolidation against `:8080`.
    pub async fn consolidate_local(
        &self,
        local_base_url: &str,
        model: &str,
        cwd: &Path,
        memory_db: &Path,
        traces_db: &Path,
        dry_run: bool,
    ) -> Result<ConsolidationReport> {
        validate_local_consolidation_url(local_base_url)?;
        let (trajectories, memories) = collect_consolidation_inputs(
            traces_db,
            memory_db,
            prom_core::DEFAULT_CONSOLIDATION_LIMIT,
        )?;
        let mut plan = ConsolidationPlan::default();
        let mut llm_called = false;
        let mut extra_notes = Vec::new();

        if !trajectories.is_empty() || memories.len() >= 2 {
            let prompt = build_consolidation_prompt(&trajectories, &memories);
            let ep = LlmEndpoint::local(local_base_url, model);
            let msgs = vec![
                ChatMessage::text(
                    "system",
                    "Respond ONLY with valid JSON matching lesson_candidates and memory_merges.",
                ),
                ChatMessage::text("user", prompt),
            ];
            match self.chat_completion(&ep, &msgs, &[]).await {
                Ok(reply) => {
                    llm_called = true;
                    let raw = reply
                        .content
                        .as_ref()
                        .and_then(|v| v.as_str())
                        .unwrap_or("{}");
                    match parse_consolidation_plan(raw) {
                        Ok(parsed) => plan = parsed,
                        Err(e) => extra_notes.push(format!("LLM JSON parse warning: {e}")),
                    }
                }
                Err(e) => {
                    if !dry_run && !trajectories.is_empty() {
                        bail!("local consolidation LLM unreachable at {local_base_url}: {e}");
                    }
                    extra_notes.push(format!(
                        "local LLM unavailable ({e}); ran deterministic duplicate analysis only"
                    ));
                }
            }
        } else {
            extra_notes.push("nothing new to consolidate".to_string());
        }

        let mut report = apply_consolidation_plan(
            memory_db,
            cwd,
            &trajectories,
            &memories,
            &plan,
            dry_run,
            llm_called,
        )?;
        report.notes.extend(extra_notes);
        Ok(report)
    }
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
    pub mcp: Option<Arc<mcp::McpRegistry>>,
    pub approval_tx: Option<mpsc::UnboundedSender<ApprovalRequest>>,
    pub lsp_pool: Arc<lsp::LspPool>,
    shell_session: Option<Arc<shell::PersistentShellSession>>,
    http: Option<LlmClient>,
    renderer: Mutex<Option<HeadlessRenderer>>,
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
                let s = args.get("start_line").and_then(|v| v.as_u64());
                let e = args.get("end_line").and_then(|v| v.as_u64());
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
                let path = self.resolve_path(p_raw);
                self.ensure_workspace_write_safe(&path)?;
                self.undo.capture(&path, "write_file");
                atomic_write_bytes(&path, content.as_bytes())?;
                let disp = path.display().to_string();
                self.files_modified.push(disp.clone());
                let sw = lsp::quick_syntax_check(&path);
                let mut res = json!({ "ok": true, "path": disp, "bytes": content.len() });
                if !sw.is_empty() {
                    res["syntax_warnings"] = json!(sw);
                }
                Ok((serde_json::to_string(&res)?, None))
            }
            "edit_file" => {
                let p_raw = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
                let target = args.get("target").and_then(|v| v.as_str()).unwrap_or("");
                let repl = args.get("replacement").and_then(|v| v.as_str()).unwrap_or("");
                let exact_only = args.get("exact").and_then(|v| v.as_bool()).unwrap_or(false);
                let path = self.resolve_path(p_raw);
                self.ensure_workspace_write_safe(&path)?;
                let orig = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
                let (updated, match_mode) = fuzzy_edit_replace_opts(&orig, target, repl, exact_only)
                    .with_context(|| format!("edit failed in {}", path.display()))?;
                self.undo.capture(&path, "edit_file");
                atomic_write_bytes(&path, updated.as_bytes())?;
                let disp = path.display().to_string();
                self.files_modified.push(disp.clone());
                let sw = lsp::quick_syntax_check(&path);
                let mut res = json!({ "ok": true, "path": disp, "match_mode": match_mode });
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
                Ok((serde_json::to_string(&json!({ "capabilities": detect_capabilities(), "windows": windows, "brains": cua_brain_presets(), "policy": self.cua_policy }))?, None))
            }
            "cua_act" => {
                let act_val = match args.get("action_json") {
                    Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| json!({})),
                    Some(v) => v.clone(),
                    None => args,
                };
                let act: CuaAction = serde_json::from_value(act_val)?;
                let mut res = execute_cua_action(&act, self.cua_policy)?;
                let img_b64 = res.as_object_mut().and_then(|m| m.remove("image_base64")).and_then(|v| v.as_str().map(str::to_string));
                Ok((serde_json::to_string(&res)?, img_b64))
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
                Ok((serde_json::to_string(&snap)?, None))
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
                Ok((
                    json!({ "ok": res.exit_code == 0, "exit_code": res.exit_code, "output": comp }).to_string(),
                    None,
                ))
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
                if let Some(reg) = &self.mcp
                    && reg.has_tool(other)
                {
                    let res = reg.call(other, args)?;
                    return Ok((serde_json::to_string(&res)?, None));
                }
                bail!("unknown tool '{other}'")
            }
        }
    }

    pub fn default_system_prompt() -> &'static str {
        "You are Prometheus-RS, a fast native Rust coding, 3D, web & desktop-control agent. Prefer native tools (`read_file`, `edit_file`, `write_file`, `grep_search`, `list_files`, `remember`, `recall`, `note`, `web_search`, `web_fetch`, `see_image`, `gen_world`, `compose_scene`, `cua_inspect`, `cua_act`) over shell calls. Keep answers crisp and actionable."
    }

    /// Build immutable session `msgs[0]` system prompt with workspace instructions + PageRank repo map + phase overrides.
    /// Never inject per-turn timestamps or dynamic recall here so `llama-server` keeps 100% KV cache prefix hits.
    pub fn build_immutable_system_prompt(&self, phase: &str) -> String {
        let mut parts = vec![Self::default_system_prompt().to_string()];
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
        let turn_msg = if let Some(card) = self.build_dynamic_state_card(&expanded) {
            format!("{card}\n{expanded}")
        } else {
            expanded
        };
        msgs.push(ChatMessage::text("user", turn_msg));

        let effective_kit = prom_core::resolve_toolbox_auto(self.toolbox, user_prompt);
        let mut tools = builtin_tool_schemas_for(effective_kit);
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
        let max_ctx_chars = self.max_ctx_chars.unwrap_or_else(|| {
            std::env::var("PROM_CTX_CHARS")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&n| n >= 8000)
                .unwrap_or(120_000)
        });
        let max_turn_cost_usd = self.max_turn_cost_usd.or_else(|| {
            std::env::var("PROM_MAX_TURN_COST_USD")
                .ok()
                .and_then(|s| s.trim().parse::<f64>().ok())
                .filter(|&c| c > 0.0)
        });
        let mut length_continued = false;
        let mut saw_failure: Option<String> = None;
        let verdict_path = self.traces_db.parent().unwrap_or(Path::new(".")).join("verdicts.jsonl");
        let mut trace = Vec::new();
        let mut call_history: Vec<(String, bool)> = Vec::new();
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
            let req_msgs = mask_stale_tool_observations(msgs, 3);
            let (reply, st) = match client
                .chat_completion_stream(ep, &req_msgs, &tools, events, cancel.as_deref_mut())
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

            let calls = reply.tool_calls.clone().unwrap_or_default();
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
                if !final_reply.is_empty() && !txt.is_empty() {
                    final_reply.push_str(&txt);
                } else {
                    final_reply = txt;
                }
                msgs.push(reply);
                if hit_len && !length_continued && step + 1 < max_steps.clamp(1, 16) {
                    length_continued = true;
                    msgs.push(ChatMessage::text(
                        "user",
                        "[HARNESS NOTICE] Previous answer hit max_tokens (`finish_reason=length`). Continue concisely from the cut-off point without repeating earlier text.",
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
            let mut step_ro_cache: std::collections::HashMap<(String, String), String> = std::collections::HashMap::new();
            for tc in calls {
                let ro_key = matches!(
                    tc.function.name.as_str(),
                    "read_file" | "grep_search" | "list_files" | "codemap" | "git_diff"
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
                if echo_tools { eprintln!("  [tool] {} {}", tc.function.name, tc.function.arguments); }
                if let Some(tx) = events {
                    let _ = tx.send(AgentEvent::ToolStart { name: tc.function.name.clone(), args: tc.function.arguments.clone() });
                }
                if !self.incognito
                    && let Err(e) = run_lifecycle_hook("pre_tool", &tc.function.name, &tc.function.arguments, &self.cwd)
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
                let (res, maybe_img) = match self.dispatch_tool(&tc.function.name, &tc.function.arguments).await {
                    Ok(pair) => {
                        let is_err = pair.0.contains("\"ok\":false") || pair.0.contains("\"error\"");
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
                        let sig = format!("{}:{}", tc.function.name, tc.function.arguments.trim());
                        call_history.push((sig, false));
                        let es = e.to_string();
                        let cls = classify_failure(&es);
                        if saw_failure.is_none() {
                            saw_failure = Some(format!("[{}] {}: {es}", cls.as_str(), tc.function.name));
                        }
                        if !self.incognito {
                            record_verdict(&verdict_path, false, &tc.function.name, &es);
                            let _ = track_tool_outcome(&self.memory_db, &tc.function.name, "fail", &es);
                        }
                        (format!("{{\"error\":\"{e}\"}}"), None)
                    }
                };
                if let Some(k) = ro_key {
                    step_ro_cache.insert(k, res.clone());
                }
                if let Some(tx) = events {
                    let preview: String = res.chars().take(120).collect();
                    let _ = tx.send(AgentEvent::ToolEnd { name: tc.function.name.clone(), summary: preview });
                }
                if let Some(b64) = maybe_img { pending_imgs.push(b64); }
                trace.push(format!("{}: {}", tc.function.name, tc.function.arguments));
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
            if let Some(nudge) = detect_doom_loop(&call_history) {
                msgs.push(ChatMessage::text("user", format!("[HARNESS NOTICE] {nudge}")));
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

/// 3-tier `edit_file` matcher for local MoE reliability:
/// (1) exact substring, (2) trailing-whitespace line normalized, (3) indent-agnostic unique line match.
pub fn fuzzy_edit_replace(orig: &str, target: &str, replacement: &str) -> Result<(String, &'static str)> {
    fuzzy_edit_replace_opts(orig, target, replacement, false)
}

/// Variant of `fuzzy_edit_replace` supporting opt-in `exact_only` mode & duplicate-hunk ambiguity checks.
pub fn fuzzy_edit_replace_opts(
    orig: &str,
    target: &str,
    replacement: &str,
    exact_only: bool,
) -> Result<(String, &'static str)> {
    if target.is_empty() {
        bail!("empty edit target");
    }
    let exact_count = orig.match_indices(target).count();
    if exact_count == 1 {
        return Ok((orig.replacen(target, replacement, 1), "exact"));
    }
    if exact_count > 1 {
        bail!("ambiguous edit target matched {exact_count} times; provide more surrounding context");
    }
    if exact_only {
        bail!("exact edit target not found (exact=true)");
    }
    let norm_line = |s: &str, strip_indent: bool| -> String {
        if strip_indent {
            s.trim().to_string()
        } else {
            s.trim_end().to_string()
        }
    };
    let t_lines: Vec<&str> = target.lines().collect();
    if t_lines.is_empty() {
        bail!("empty edit target lines");
    }
    // Line byte spans `(start_byte, end_byte_including_newline_if_present)`
    let mut spans = Vec::new();
    let mut pos = 0usize;
    for chunk in orig.split_inclusive('\n') {
        spans.push((pos, pos + chunk.len(), chunk.trim_end_matches(['\r', '\n'])));
        pos += chunk.len();
    }
    if pos < orig.len() {
        spans.push((pos, orig.len(), &orig[pos..]));
    }
    for (mode, strip_indent) in [("trim_end", false), ("indent_agnostic", true)] {
        if spans.len() < t_lines.len() {
            continue;
        }
        let mut hit: Option<(usize, usize)> = None;
        let mut hit_count = 0usize;
        for i in 0..=spans.len() - t_lines.len() {
            let matches_all = t_lines.iter().enumerate().all(|(j, tl)| {
                norm_line(spans[i + j].2, strip_indent) == norm_line(tl, strip_indent)
            });
            if matches_all {
                let sb = spans[i].0;
                let eb = spans[i + t_lines.len() - 1].1;
                hit = Some((sb, eb));
                hit_count += 1;
            }
        }
        if hit_count > 1 {
            bail!("ambiguous `{mode}` edit target matched {hit_count} times");
        }
        if hit_count == 1
            && let Some((sb, eb)) = hit
        {
            let mut out = String::with_capacity(orig.len() + replacement.len());
            out.push_str(&orig[..sb]);
            out.push_str(replacement);
            if orig[sb..eb].ends_with('\n') && !replacement.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&orig[eb..]);
            return Ok((out, mode));
        }
    }
    bail!("target not found (tried exact, trim_end, and indent_agnostic)")
}

/// Compact older `role == "tool"` observations outside the last `keep_recent_tools` entries on request copies.
pub fn mask_stale_tool_observations(msgs: &[ChatMessage], keep_recent_tools: usize) -> Vec<ChatMessage> {
    let tool_indices: Vec<usize> = msgs
        .iter()
        .enumerate()
        .filter(|(_, m)| m.role == "tool")
        .map(|(i, _)| i)
        .collect();
    if tool_indices.len() <= keep_recent_tools {
        return msgs.to_vec();
    }
    let cutoff = tool_indices[tool_indices.len() - keep_recent_tools];
    msgs.iter()
        .enumerate()
        .map(|(i, m)| {
            if i < cutoff
                && m.role == "tool"
                && let Some(Value::String(s)) = &m.content
                && s.len() > 260
            {
                let head: String = s.chars().take(180).collect();
                let masked = format!("{head}...[masked {} older chars for KV/context budget]", s.len() - 180);
                let mut cloned = m.clone();
                cloned.content = Some(Value::String(masked));
                return cloned;
            }
            m.clone()
        })
        .collect()
}

/// Detect exact-repeat or A-B-A-B cyclical tool loops and emit a deterministic harness nudge.
pub fn detect_doom_loop(history: &[(String, bool)]) -> Option<&'static str> {
    let n = history.len();
    if n >= 2 && !history[n - 1].1 && !history[n - 2].1 && history[n - 1].0 == history[n - 2].0 {
        return Some(
            "HARNESS NUDGE (Doom-Loop Breaker): Your last 2 identical tool calls failed. Stop retrying unchanged arguments; inspect the source/error with `read_file` or `diag` before editing again.",
        );
    }
    if n >= 4
        && history[n - 1].0 == history[n - 3].0
        && history[n - 2].0 == history[n - 4].0
        && history[n - 1].0 != history[n - 2].0
        && (!history[n - 1].1 || !history[n - 2].1)
    {
        return Some(
            "HARNESS NUDGE (Oscillation Detected): You are alternating between two repeating steps (A-B-A-B). Step back, summarize what failed, and try a different approach.",
        );
    }
    if n >= 3
        && !history[n - 1].1
        && !history[n - 2].1
        && history[n - 3].1
        && (history[n - 3].0.starts_with("edit_file:") || history[n - 3].0.starts_with("write_file:"))
        && (history[n - 1].0.starts_with("diag:") || history[n - 1].0.starts_with("bg_cmd:"))
    {
        return Some(
            "HARNESS NUDGE (Fix-Then-Break Detected): Edits succeeded, followed by repeated check failures. Re-read the modified lines and failure traceback before further edits.",
        );
    }
    None
}

/// Reject truncated streamed tool calls (`finish_reason == "length"` / `max_tokens` or incomplete JSON arguments) before execution (`deer-flow` guard).
pub fn has_truncated_tool_call(calls: &[ToolCall], finish_reason: Option<&str>) -> bool {
    if calls.is_empty() {
        return false;
    }
    if finish_reason.is_some_and(|fr| {
        fr.eq_ignore_ascii_case("length") || fr.eq_ignore_ascii_case("max_tokens")
    }) {
        return true;
    }
    calls.iter().any(|tc| {
        let trimmed = tc.function.arguments.trim();
        !trimmed.is_empty() && serde_json::from_str::<Value>(trimmed).is_err()
    })
}

fn msg_approx_chars(m: &ChatMessage) -> usize {
    match &m.content {
        Some(Value::String(s)) => s.len() + 64,
        Some(Value::Array(arr)) => {
            let mut sum = 64usize;
            for part in arr {
                if let Some(txt) = part.get("text").and_then(|v| v.as_str()) {
                    sum += txt.len();
                } else if part.get("image_url").is_some() {
                    sum += 2048;
                }
            }
            sum
        }
        _ => 64,
    }
}

/// Strip older multimodal base64 image payloads down to text placeholders (`AstrBot` fallback).
pub fn strip_historical_images_in_place(msgs: &mut [ChatMessage], keep_tail: usize) -> usize {
    let limit = msgs.len().saturating_sub(keep_tail);
    let mut stripped = 0usize;
    for m in msgs.iter_mut().take(limit).skip(1) {
        if let Some(Value::Array(parts)) = &mut m.content
            && parts.iter().any(|p| p.get("image_url").is_some())
        {
            let text_only: String = parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|v| v.as_str()))
                .collect::<Vec<_>>()
                .join("\n");
            let label = if text_only.trim().is_empty() {
                "[compacted historical image]".to_string()
            } else {
                format!("{text_only}\n[compacted historical image]")
            };
            m.content = Some(Value::String(label));
            stripped += 1;
        }
    }
    stripped
}

/// Detect genuine context-window overflow errors while excluding HTTP 429 / TPM rate limits (`deepchat #2898`).
pub fn is_context_overflow_error(msg: &str) -> bool {
    let low = msg.to_ascii_lowercase();
    if low.contains("rate limit")
        || low.contains("rate_limit")
        || low.contains("per minute")
        || low.contains("per second")
        || low.contains("tpm")
        || low.contains("rpm")
        || low.contains("status 429")
        || low.contains("http 429")
    {
        return false;
    }
    low.contains("context length")
        || low.contains("context size")
        || low.contains("context_length_exceeded")
        || low.contains("maximum context")
        || low.contains("too many tokens")
}

/// Group `slice` into atomic turn ranges so an `assistant(tool_calls)` message and all its
/// immediately following `role == "tool"` replies stay together (`deer-flow #9569`).
fn split_atomic_turn_groups(slice: &[ChatMessage]) -> Vec<(usize, usize)> {
    let mut groups = Vec::new();
    let mut i = 0usize;
    while i < slice.len() {
        if slice[i].role == "tool" {
            i += 1;
            continue;
        }
        let mut end = i + 1;
        if slice[i].role == "assistant"
            && slice[i].tool_calls.as_ref().is_some_and(|v| !v.is_empty())
        {
            while end < slice.len() && slice[end].role == "tool" {
                end += 1;
            }
        }
        groups.push((i, end));
        i = end;
    }
    groups
}

fn select_tail_group_start(groups: &[(usize, usize)]) -> usize {
    let mut tail_groups = 0usize;
    let mut tail_msgs = 0usize;
    for &(s, e) in groups.iter().rev() {
        if tail_groups >= 1 && tail_msgs + (e - s) > 4 {
            break;
        }
        tail_groups += 1;
        tail_msgs += e - s;
        if tail_groups >= groups.len().saturating_sub(1) {
            break;
        }
    }
    groups.len().saturating_sub(tail_groups.max(1))
}

/// Remove any orphaned `role == "tool"` messages or unpaired `assistant(tool_calls)` groups.
pub fn sanitize_tool_call_pair_boundaries(msgs: &mut Vec<ChatMessage>) {
    if msgs.is_empty() {
        return;
    }
    let mut out = Vec::with_capacity(msgs.len());
    out.push(msgs[0].clone());
    let mut active_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut i = 1usize;
    while i < msgs.len() {
        let m = &msgs[i];
        if m.role == "tool" {
            if let Some(tid) = &m.tool_call_id
                && active_ids.contains(tid)
            {
                out.push(m.clone());
            }
            i += 1;
            continue;
        }
        active_ids.clear();
        if m.role == "assistant"
            && let Some(tcs) = &m.tool_calls
            && !tcs.is_empty()
        {
            let expected: std::collections::HashSet<String> = tcs.iter().map(|t| t.id.clone()).collect();
            let mut j = i + 1;
            let mut seen = std::collections::HashSet::new();
            while j < msgs.len() && msgs[j].role == "tool" {
                if let Some(tid) = &msgs[j].tool_call_id {
                    seen.insert(tid.clone());
                }
                j += 1;
            }
            if !expected.is_subset(&seen) {
                i = j;
                continue;
            }
            active_ids = expected;
        }
        out.push(m.clone());
        i += 1;
    }
    *msgs = out;
}

/// Determine anchor index (`2` when `msgs[1]` is the pinned initial `user` goal, else `1`).
fn compaction_anchor_end(msgs: &[ChatMessage]) -> usize {
    if msgs.len() > 7
        && let Some(m1) = msgs.get(1)
        && m1.role == "user"
        && m1.tool_calls.is_none()
        && msg_approx_chars(m1) <= 4096
        && !m1
            .content
            .as_ref()
            .and_then(|v| v.as_str())
            .is_some_and(|s| s.starts_with("[HARNESS NOTICE]"))
    {
        2
    } else {
        1
    }
}

/// Drop middle turns cleanly while keeping `msgs[0]`, pinned user prompt, and recent tail turns (preserving atomic `tool_calls`/`tool` pairs).
pub fn compact_messages_on_overflow(msgs: &mut Vec<ChatMessage>) -> bool {
    let _ = strip_historical_images_in_place(msgs, 2);
    if msgs.len() <= 6 {
        return false;
    }
    let anchor_end = compaction_anchor_end(msgs);
    let groups = split_atomic_turn_groups(&msgs[anchor_end..]);
    if groups.len() <= 2 {
        return false;
    }
    let split_group_idx = select_tail_group_start(&groups);
    if split_group_idx == 0 {
        return false;
    }
    let drop_end = anchor_end + groups[split_group_idx].0;
    let dropped = drop_end - anchor_end;
    let prefix = msgs[..anchor_end].to_vec();
    let tail = msgs[drop_end..].to_vec();
    msgs.clear();
    msgs.extend(prefix);
    msgs.push(ChatMessage::text(
        "user",
        format!("[HARNESS NOTICE] Auto-compacted {dropped} older turns on context-window overflow"),
    ));
    msgs.extend(tail);
    sanitize_tool_call_pair_boundaries(msgs);
    true
}

/// Pre-flight hysteresis compaction (`browser-use` / `learn-claude-code`): triggers at 82% of
/// `max_ctx_chars` and shrinks middle turns cleanly down toward <= 58% without splitting `tool_calls` pairs.
pub fn pre_flight_compact_if_needed(msgs: &mut Vec<ChatMessage>, max_ctx_chars: usize) -> bool {
    let _ = strip_historical_images_in_place(msgs, 3);
    let char_count = |list: &[ChatMessage]| -> usize { list.iter().map(msg_approx_chars).sum() };
    let high_watermark = (max_ctx_chars * 82) / 100;
    let low_watermark = (max_ctx_chars * 58) / 100;
    if msgs.len() <= 7 || char_count(msgs) <= high_watermark {
        return false;
    }
    let anchor_end = compaction_anchor_end(msgs);
    let groups = split_atomic_turn_groups(&msgs[anchor_end..]);
    if groups.len() <= 2 {
        return false;
    }
    let tail_group_start = select_tail_group_start(&groups);
    if tail_group_start == 0 {
        return false;
    }
    let prefix = msgs[..anchor_end].to_vec();
    let tail_start = anchor_end + groups[tail_group_start].0;
    let mut kept_groups = Vec::new();
    let mut dropped = 0usize;
    let mut tail_budget: usize = char_count(&msgs[tail_start..]) + char_count(&prefix);
    for &(s, e) in groups[..tail_group_start].iter().rev() {
        let g_slice = &msgs[anchor_end + s..anchor_end + e];
        let sz = char_count(g_slice);
        if tail_budget + sz <= low_watermark {
            tail_budget += sz;
            kept_groups.push(g_slice.to_vec());
        } else {
            dropped += e - s;
        }
    }
    if dropped == 0 {
        return false;
    }
    kept_groups.reverse();
    let tail = msgs[tail_start..].to_vec();
    msgs.clear();
    msgs.extend(prefix);
    msgs.push(ChatMessage::text(
        "user",
        format!("[HARNESS NOTICE] Pre-flight hysteresis compacted {dropped} older turns to preserve context budget"),
    ));
    for g in kept_groups {
        msgs.extend(g);
    }
    msgs.extend(tail);
    sanitize_tool_call_pair_boundaries(msgs);
    true
}
