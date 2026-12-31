//! Native zero-GIL Rust Prometheus Agent Core (`prom-agent`).
//!
//! Connects `prom_core`, `prom_3d`, `prom_render`, and `prom_cua` into one unified async
//! OpenAI-compatible tool-calling loop with multimodal Set-of-Marks desktop vision injection.

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, bail};
use prom_core::{BackgroundTaskManager, ConvVars, RouteDecision};
use prom_cua::{CuaAction, CuaSafetyPolicy, cua_brain_presets, detect_capabilities, execute_cua_action};
use prom_render::{HeadlessRenderer, RenderOptions};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

static RUSTLS_INIT: OnceLock<()> = OnceLock::new();

#[allow(deprecated)] // uses offline-cached pure-Rust+ring provider cleanly without aws-lc-rs
fn ensure_rustls_ring_provider() {
    RUSTLS_INIT.get_or_init(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmEndpoint {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
}

impl LlmEndpoint {
    /// Derive concrete OpenAI-compatible endpoint from a `RouteDecision`.
    pub fn from_route(route: &RouteDecision, api_key: Option<String>) -> Self {
        if route.is_remote {
            let base = std::env::var("GIN_REMOTE_URL")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "https://api.nano-gpt.com/api/v1".to_string());
            Self {
                base_url: base.trim_end_matches('/').to_string(),
                model: route.model.id.clone(),
                api_key,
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
            }
        }
    }
}

pub fn builtin_tool_schemas() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "gen_world",
                "description": "Generate a hydraulic-eroded multi-biome 3D world GLB + .world.json",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "out_glb": { "type": "string" },
                        "biome": { "type": "string", "enum": ["island","temperate","alpine","desert","volcanic","forest","cyber"] },
                        "seed": { "type": "integer" },
                        "size_m": { "type": "number" }
                    },
                    "required": ["out_glb"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "audit_glb",
                "description": "QA-audit a 3D world or actor GLB (`$LAST_3D` supported)",
                "parameters": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "render_4panel",
                "description": "Render 4 camera angles on Vulkan GPU into a PNG (`$LAST_3D` supported)",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "glb_path": { "type": "string" },
                        "out_png": { "type": "string" },
                        "shader": { "type": "string" }
                    },
                    "required": ["glb_path", "out_png"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "cua_inspect",
                "description": "Inspect Wayland/X11 computer-use capabilities, window list & Dory/VL presets",
                "parameters": { "type": "object", "properties": {} }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "cua_act",
                "description": "Execute a desktop GUI action (`screenshot` with `with_grid:true` attaches visual frame)",
                "parameters": {
                    "type": "object",
                    "properties": { "action_json": { "type": "object" } },
                    "required": ["action_json"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "bg_cmd",
                "description": "Run a shell command cleanly with optional GPU semaphore",
                "parameters": {
                    "type": "object",
                    "properties": { "cmd": { "type": "string" }, "gpu": { "type": "boolean" } },
                    "required": ["cmd"]
                }
            }
        }),
    ]
}

pub struct LlmClient {
    http: reqwest::Client,
}

impl LlmClient {
    pub fn new() -> Result<Self> {
        ensure_rustls_ring_provider();
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(90))
            .build()?;
        Ok(Self { http })
    }

    pub async fn chat_completion(
        &self,
        ep: &LlmEndpoint,
        messages: &[ChatMessage],
        tools: &[Value],
    ) -> Result<ChatMessage> {
        let url = format!("{}/chat/completions", ep.base_url);
        let body = json!({
            "model": ep.model,
            "messages": messages,
            "tools": tools,
            "temperature": 0.2
        });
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
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentTurnResult {
    pub ok: bool,
    pub steps: usize,
    pub model: String,
    pub reply: String,
    pub vars: std::collections::BTreeMap<String, String>,
    pub tool_trace: Vec<String>,
}

pub struct AgentRuntime {
    pub vars: ConvVars,
    pub bg: BackgroundTaskManager,
    pub cua_policy: CuaSafetyPolicy,
    renderer: Mutex<Option<HeadlessRenderer>>,
}

impl AgentRuntime {
    pub fn new(cua_policy: CuaSafetyPolicy) -> Self {
        Self {
            vars: ConvVars::new(),
            bg: BackgroundTaskManager::new("/tmp/gin_tasks"),
            cua_policy,
            renderer: Mutex::new(None),
        }
    }

    pub async fn dispatch_tool(
        &mut self,
        name: &str,
        raw_args: &str,
    ) -> Result<(String, Option<String>)> {
        let expanded = self.vars.expand(raw_args);
        let args: Value = serde_json::from_str(&expanded).unwrap_or_else(|_| json!({}));
        match name {
            "gen_world" => {
                let out_glb = args
                    .get("out_glb")
                    .and_then(|v| v.as_str())
                    .unwrap_or("/tmp/agent_world.glb");
                let biome = args
                    .get("biome")
                    .and_then(|v| v.as_str())
                    .unwrap_or("island");
                let seed = args.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
                let size_m = args.get("size_m").and_then(|v| v.as_f64()).unwrap_or(64.0) as f32;
                let meta = prom_3d::generate_world_glb(
                    &PathBuf::from(out_glb),
                    biome,
                    seed,
                    size_m,
                    96,
                    512,
                    0.14,
                )?;
                let _ = self.vars.set("LAST_3D", out_glb);
                Ok((serde_json::to_string(&meta)?, None))
            }
            "audit_glb" => {
                let p = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("/tmp/agent_world.glb");
                let audit = prom_3d::audit_world_glb(&PathBuf::from(p))?;
                Ok((serde_json::to_string(&audit)?, None))
            }
            "render_4panel" => {
                let glb_p = args
                    .get("glb_path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("/tmp/agent_world.glb");
                let out_p = args
                    .get("out_png")
                    .and_then(|v| v.as_str())
                    .unwrap_or("/tmp/agent_4panel.png");
                let shader = args
                    .get("shader")
                    .and_then(|v| v.as_str())
                    .unwrap_or("default");
                let doc = prom_3d::parse_glb(&PathBuf::from(glb_p))?;
                let mut guard = self.renderer.lock().unwrap();
                if guard.is_none() {
                    *guard = Some(HeadlessRenderer::new()?);
                }
                let r = guard.as_mut().unwrap();
                let res = r.render_world_4panel_png(
                    &doc,
                    &RenderOptions {
                        width: 640,
                        height: 440,
                        shader: shader.to_string(),
                        ..Default::default()
                    },
                    &PathBuf::from(out_p),
                )?;
                let _ = self.vars.set("LAST_PREVIEW", out_p);
                Ok((
                    serde_json::to_string(&json!({
                        "ok": true,
                        "out_png": out_p,
                        "elapsed_ms": res.elapsed_ms,
                        "shader": res.shader,
                    }))?,
                    None,
                ))
            }
            "cua_inspect" => Ok((
                serde_json::to_string(&json!({
                    "capabilities": detect_capabilities(),
                    "brains": cua_brain_presets(),
                    "policy": self.cua_policy,
                }))?,
                None,
            )),
            "cua_act" => {
                let act_val = args.get("action_json").cloned().unwrap_or(args);
                let act: CuaAction = serde_json::from_value(act_val)?;
                let mut res = execute_cua_action(&act, self.cua_policy)?;
                let img_b64 = res
                    .as_object_mut()
                    .and_then(|m| m.remove("image_base64"))
                    .and_then(|v| v.as_str().map(str::to_string));
                Ok((serde_json::to_string(&res)?, img_b64))
            }
            "bg_cmd" => {
                let cmd = args.get("cmd").and_then(|v| v.as_str()).unwrap_or("true");
                let gpu = args.get("gpu").and_then(|v| v.as_bool()).unwrap_or(false);
                let snap = self.bg.start_cmd(cmd, None, gpu, 10_000).await?;
                Ok((serde_json::to_string(&snap)?, None))
            }
            other => bail!("unknown tool '{other}'"),
        }
    }

    pub async fn run_turn(
        &mut self,
        client: &LlmClient,
        ep: &LlmEndpoint,
        user_prompt: &str,
        max_steps: usize,
    ) -> Result<AgentTurnResult> {
        let tools = builtin_tool_schemas();
        let mut msgs = vec![
            ChatMessage::text(
                "system",
                "You are Prometheus-RS, a fast native Rust 3D & desktop-control agent. Use tools directly and reference `$LAST_3D` when inspecting generated worlds.",
            ),
            ChatMessage::text("user", self.vars.expand(user_prompt)),
        ];

        let mut trace = Vec::new();
        let mut final_reply = String::new();
        let mut steps = 0usize;

        for step in 0..max_steps.clamp(1, 16) {
            steps = step + 1;
            let reply = client.chat_completion(ep, &msgs, &tools).await?;
            let calls = reply.tool_calls.clone().unwrap_or_default();
            if calls.is_empty() {
                final_reply = reply
                    .content
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or_default();
                break;
            }
            msgs.push(reply);
            let mut pending_imgs = Vec::new();
            for tc in calls {
                let (res, maybe_img) = match self
                    .dispatch_tool(&tc.function.name, &tc.function.arguments)
                    .await
                {
                    Ok(pair) => pair,
                    Err(e) => (format!("{{\"error\":\"{e}\"}}"), None),
                };
                if let Some(b64) = maybe_img {
                    pending_imgs.push(b64);
                }
                trace.push(format!("{}: {}", tc.function.name, tc.function.arguments));
                msgs.push(ChatMessage {
                    role: "tool".into(),
                    content: Some(Value::String(res)),
                    tool_call_id: Some(tc.id),
                    tool_calls: None,
                });
            }
            for b64 in pending_imgs {
                msgs.push(ChatMessage::user_with_png_b64(
                    "Attached labeled desktop screenshot (`A1..D3` Set-of-Marks anchors) from `cua_act`.",
                    &b64,
                ));
            }
        }

        let vars_map = self
            .vars
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();

        Ok(AgentTurnResult {
            ok: true,
            steps,
            model: ep.model.clone(),
            reply: final_reply,
            vars: vars_map,
            tool_trace: trace,
        })
    }
}
