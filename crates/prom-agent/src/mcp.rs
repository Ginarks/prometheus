//! Native stdio MCP (Model Context Protocol) JSON-RPC 2.0 client.
//!
//! Reads `.mcp.json` (workspace) and `~/.config/prometheus/mcp.json`, connects over
//! newline-delimited stdin/stdout JSON-RPC, initializes servers, lists tools, and calls them.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub allowed_tools: Vec<String>,
    #[serde(default)]
    pub denied_tools: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct McpToolSpec {
    pub full_name: String,
    pub server_name: String,
    pub tool_name: String,
    pub description: String,
    pub input_schema: Value,
}

fn sanitize_ident(raw: &str) -> String {
    let mut s: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    while s.contains("__") {
        s = s.replace("__", "_");
    }
    s.trim_matches('_').to_string()
}

/// Discover configured MCP servers from workspace `.mcp.json` and `~/.config/prometheus/mcp.json`.
pub fn load_mcp_configs(cwd: &Path) -> Vec<McpServerConfig> {
    let mut paths = vec![cwd.join(".mcp.json")];
    if let Some(cfg_dir) = prom_core::prometheus_config_dir() {
        paths.push(cfg_dir.join("mcp.json"));
    }

    let mut seen = BTreeMap::new();
    for p in paths {
        let Ok(raw) = std::fs::read_to_string(&p) else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        for section in ["mcpServers", "mcp"] {
            let Some(obj) = val.get(section).and_then(|v| v.as_object()) else {
                continue;
            };
            for (srv_name, cfg) in obj {
                if cfg.get("enabled").and_then(|v| v.as_bool()) == Some(false) {
                    continue;
                }
                let Some(cmd) = cfg.get("command").and_then(|v| v.as_str()).map(str::trim) else {
                    continue;
                };
                if cmd.is_empty() {
                    continue;
                }
                let args = cfg
                    .get("args")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                let mut env = BTreeMap::new();
                if let Some(eobj) = cfg.get("env").and_then(|v| v.as_object()) {
                    for (k, v) in eobj {
                        if let Some(s) = v.as_str() {
                            env.insert(k.clone(), s.to_string());
                        }
                    }
                }
                let parse_list = |key: &str| -> Vec<String> {
                    cfg.get(key)
                        .and_then(|v| v.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string)).collect())
                        .unwrap_or_default()
                };
                let clean = sanitize_ident(srv_name);
                if !clean.is_empty() {
                    seen.insert(
                        clean.clone(),
                        McpServerConfig {
                            name: clean,
                            command: cmd.to_string(),
                            args,
                            env,
                            cwd: cfg
                                .get("cwd")
                                .and_then(|v| v.as_str())
                                .map(str::to_string),
                            allowed_tools: parse_list("allowed_tools"),
                            denied_tools: parse_list("denied_tools"),
                        },
                    );
                }
            }
        }
    }
    seen.into_values().collect()
}

pub struct McpClient {
    pub config: McpServerConfig,
    child: Mutex<Child>,
    stdin: Mutex<ChildStdin>,
    lines_rx: Mutex<mpsc::Receiver<std::io::Result<String>>>,
    next_id: Mutex<u64>,
}

impl McpClient {
    pub fn spawn(config: McpServerConfig) -> Result<Self> {
        let mut cmd = Command::new(&config.command);
        cmd.args(&config.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        if let Some(dir) = &config.cwd
            && !dir.trim().is_empty()
        {
            cmd.current_dir(dir);
        }
        for (k, v) in &config.env {
            cmd.env(k, v);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| anyhow::anyhow!("spawning MCP server '{}': {}", config.name, crate::scrub_sensitive_text(&e.to_string())))?;
        let stdin = child.stdin.take().context("MCP stdin missing")?;
        let stdout = child.stdout.take().context("MCP stdout missing")?;
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        if tx.send(Ok(line.clone())).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                }
            }
        });
        let client = Self {
            config,
            child: Mutex::new(child),
            stdin: Mutex::new(stdin),
            lines_rx: Mutex::new(rx),
            next_id: Mutex::new(1),
        };
        let _ = client.request(
            "initialize",
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "prometheus-rs", "version": "0.1.0" }
            }),
            Duration::from_secs(6),
        )?;
        client.notify("notifications/initialized", json!({}))?;
        Ok(client)
    }

    fn notify(&self, method: &str, params: Value) -> Result<()> {
        let msg = json!({ "jsonrpc": "2.0", "method": method, "params": params });
        let line = format!("{}\n", serde_json::to_string(&msg)?);
        let mut st = self.stdin.lock().map_err(|_| anyhow::anyhow!("MCP stdin mutex poisoned"))?;
        st.write_all(line.as_bytes())?;
        st.flush()?;
        Ok(())
    }

    pub fn request(&self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        let req_id = {
            let mut g = self.next_id.lock().map_err(|_| anyhow::anyhow!("MCP id mutex poisoned"))?;
            let id = *g;
            *g += 1;
            id
        };
        let msg = json!({ "jsonrpc": "2.0", "id": req_id, "method": method, "params": params });
        let payload = format!("{}\n", serde_json::to_string(&msg)?);
        {
            let mut st = self.stdin.lock().map_err(|_| anyhow::anyhow!("MCP stdin mutex poisoned"))?;
            st.write_all(payload.as_bytes())?;
            st.flush()?;
        }

        let deadline = Instant::now() + timeout;
        let rx = self.lines_rx.lock().map_err(|_| anyhow::anyhow!("MCP stdout mutex poisoned"))?;
        loop {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                bail!("MCP request '{method}' timed out after {}ms", timeout.as_millis());
            }
            let line = match rx.recv_timeout(rem) {
                Ok(Ok(l)) => l,
                Ok(Err(e)) => return Err(e.into()),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    bail!("MCP request '{method}' timed out after {}ms", timeout.as_millis());
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    bail!("MCP server '{}' closed stdout unexpectedly", self.config.name);
                }
            };
            let Ok(val) = serde_json::from_str::<Value>(line.trim()) else {
                continue;
            };
            if val.get("id").and_then(|v| v.as_u64()) != Some(req_id) {
                continue;
            }
            if let Some(err) = val.get("error") {
                let clean = crate::scrub_sensitive_text(&err.to_string());
                bail!("MCP error from '{}': {clean}", self.config.name);
            }
            return Ok(val.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    pub fn list_tools(&self) -> Result<Vec<McpToolSpec>> {
        let res = self.request("tools/list", json!({}), Duration::from_secs(6))?;
        let arr = res
            .get("tools")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let mut out = Vec::new();
        for t in arr {
            let Some(tname) = t.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let clean_tool = sanitize_ident(tname);
            let full_name = format!("mcp_{}_{clean_tool}", self.config.name);
            let description = t
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("MCP tool")
                .to_string();
            let input_schema = t
                .get("inputSchema")
                .cloned()
                .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
            out.push(McpToolSpec {
                full_name,
                server_name: self.config.name.clone(),
                tool_name: tname.to_string(),
                description,
                input_schema,
            });
        }
        Ok(out)
    }

    pub fn call_tool(&self, tool_name: &str, arguments: Value) -> Result<Value> {
        self.request(
            "tools/call",
            json!({ "name": tool_name, "arguments": arguments }),
            Duration::from_secs(20),
        )
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        if let Ok(mut ch) = self.child.lock() {
            #[cfg(unix)]
            {
                let pgid = ch.id();
                let _ = std::process::Command::new("kill")
                    .args(["-KILL", &format!("-{pgid}")])
                    .status();
            }
            let _ = ch.kill();
            let _ = ch.wait();
        }
    }
}

#[derive(Default)]
pub struct McpRegistry {
    clients: BTreeMap<String, Arc<McpClient>>,
    tools: BTreeMap<String, McpToolSpec>,
}

fn filter_server_tools(cfg: &McpServerConfig, tools: Vec<McpToolSpec>) -> Vec<McpToolSpec> {
    tools
        .into_iter()
        .filter(|t| {
            let allow_ok = cfg.allowed_tools.is_empty()
                || cfg
                    .allowed_tools
                    .iter()
                    .any(|a| a == "*" || a.eq_ignore_ascii_case(&t.tool_name));
            let denied = cfg
                .denied_tools
                .iter()
                .any(|d| d.eq_ignore_ascii_case(&t.tool_name));
            allow_ok && !denied
        })
        .collect()
}

impl McpRegistry {
    pub fn connect_all(cwd: &Path) -> (Self, Vec<String>) {
        let mut reg = Self::default();
        let mut notes = Vec::new();
        for cfg in load_mcp_configs(cwd) {
            let name = cfg.name.clone();
            match McpClient::spawn(cfg) {
                Ok(cli) => {
                    let arc = Arc::new(cli);
                    match arc.list_tools() {
                        Ok(list) => {
                            let filtered = filter_server_tools(&arc.config, list);
                            let cnt = filtered.len();
                            for spec in filtered {
                                reg.tools.insert(spec.full_name.clone(), spec);
                            }
                            reg.clients.insert(name.clone(), arc);
                            notes.push(format!("mcp `{name}`: {cnt} tool(s)"));
                        }
                        Err(e) => notes.push(format!("mcp `{name}` tools/list failed: {}", crate::scrub_sensitive_text(&e.to_string()))),
                    }
                }
                Err(e) => notes.push(format!("mcp `{name}` spawn failed: {}", crate::scrub_sensitive_text(&e.to_string()))),
            }
        }
        (reg, notes)
    }

    pub fn openai_tool_schemas(&self) -> Vec<Value> {
        self.tools
            .values()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.full_name,
                        "description": format!("[MCP:{}] {}", t.server_name, t.description),
                        "parameters": t.input_schema,
                    }
                })
            })
            .collect()
    }

    pub fn has_tool(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    pub fn call(&self, full_name: &str, args: Value) -> Result<Value> {
        let spec = self
            .tools
            .get(full_name)
            .with_context(|| format!("MCP tool '{full_name}' not registered"))?;
        let cli = self
            .clients
            .get(&spec.server_name)
            .with_context(|| format!("MCP server '{}' not connected", spec.server_name))?;
        cli.call_tool(&spec.tool_name, args)
    }

    pub fn summary(&self) -> Vec<String> {
        self.tools
            .values()
            .map(|t| format!("{} -> {}:{}", t.full_name, t.server_name, t.tool_name))
            .collect()
    }

    /// Deterministic SHA-256 fingerprint of registered tool schemas (`github-mcp-server #3407` cache guard).
    pub fn schema_fingerprint(&self) -> String {
        let schemas = self.openai_tool_schemas();
        let bytes = serde_json::to_vec(&schemas).unwrap_or_default();
        prom_core::sha256_hex(&bytes)
    }

    /// Re-query `tools/list` on already connected MCP servers to invalidate stale tool caches (`holaOS`).
    pub fn refresh_all(&mut self) -> Vec<String> {
        let mut next_tools = BTreeMap::new();
        let mut notes = Vec::new();
        for (srv, cli) in &self.clients {
            match cli.list_tools() {
                Ok(list) => {
                    let filtered = filter_server_tools(&cli.config, list);
                    let cnt = filtered.len();
                    for spec in filtered {
                        next_tools.insert(spec.full_name.clone(), spec);
                    }
                    notes.push(format!("refreshed mcp `{srv}`: {cnt} tool(s)"));
                }
                Err(e) => notes.push(format!("refresh mcp `{srv}` failed: {}", crate::scrub_sensitive_text(&e.to_string()))),
            }
        }
        self.tools = next_tools;
        notes
    }

    /// Filter discovered tool specs directly against `cfg.allowed_tools` / `cfg.denied_tools` (`pi-mcp-adapter`).
    pub fn apply_server_tool_filter(cfg: &McpServerConfig, tools: Vec<McpToolSpec>) -> Vec<McpToolSpec> {
        filter_server_tools(cfg, tools)
    }
}
