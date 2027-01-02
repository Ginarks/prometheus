//! Persistent stdio LSP client (`rust-analyzer`, `pyright-langserver`, `typescript-language-server`)
//! plus fast compiler/lint diagnostics runner (`cargo check`, `py_compile`).

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticItem {
    pub file: String,
    pub line: usize,
    pub level: String,
    pub message: String,
}

/// Lightweight stdio JSON-RPC LSP client (`Content-Length` framed) with real wall-clock timeouts.
pub struct StdioLspClient {
    child: Child,
    stdin: std::process::ChildStdin,
    frames_rx: mpsc::Receiver<Result<Value>>,
    next_id: u64,
}

fn read_lsp_frame(reader: &mut BufReader<std::process::ChildStdout>) -> Result<Value> {
    let mut content_len = 0usize;
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            bail!("LSP stdout closed");
        }
        let tr = line.trim();
        if tr.is_empty() {
            break;
        }
        if let Some((k, v)) = tr.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
            && let Ok(parsed) = v.trim().parse::<usize>()
        {
            content_len = parsed;
        }
    }
    if content_len == 0 || content_len > 8 * 1024 * 1024 {
        bail!("invalid LSP frame length {content_len}");
    }
    let mut buf = vec![0u8; content_len];
    reader.read_exact(&mut buf)?;
    Ok(serde_json::from_slice(&buf)?)
}

impl StdioLspClient {
    pub fn spawn(bin: &str, args: &[&str], root: &Path) -> Result<Self> {
        let mut cmd = Command::new(bin);
        cmd.args(args)
            .current_dir(root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawning LSP `{bin}`"))?;
        let stdin = child.stdin.take().context("LSP stdin missing")?;
        let stdout = child.stdout.take().context("LSP stdout missing")?;
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                match read_lsp_frame(&mut reader) {
                    Ok(v) => {
                        if tx.send(Ok(v)).is_err() {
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
        let mut cli = Self {
            child,
            stdin,
            frames_rx: rx,
            next_id: 1,
        };
        let root_uri = format!("file://{}", root.display());
        let _ = cli.send_request(
            "initialize",
            json!({
                "processId": std::process::id(),
                "rootUri": root_uri,
                "capabilities": {}
            }),
            Duration::from_secs(4),
        )?;
        cli.send_notification("initialized", json!({}))?;
        Ok(cli)
    }

    fn write_frame(&mut self, val: &Value) -> Result<()> {
        let body = serde_json::to_string(val)?;
        let header = format!("Content-Length: {}\r\n\r\n", body.len());
        self.stdin.write_all(header.as_bytes())?;
        self.stdin.write_all(body.as_bytes())?;
        self.stdin.flush()?;
        Ok(())
    }

    fn read_frame_until(&self, deadline: Instant) -> Result<Value> {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            bail!("LSP frame read timed out");
        }
        match self.frames_rx.recv_timeout(rem) {
            Ok(Ok(v)) => Ok(v),
            Ok(Err(e)) => Err(e),
            Err(mpsc::RecvTimeoutError::Timeout) => bail!("LSP frame read timed out"),
            Err(mpsc::RecvTimeoutError::Disconnected) => bail!("LSP stdout closed"),
        }
    }

    pub fn send_notification(&mut self, method: &str, params: Value) -> Result<()> {
        self.write_frame(&json!({ "jsonrpc": "2.0", "method": method, "params": params }))
    }

    pub fn send_request(&mut self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        let id = self.next_id;
        self.next_id += 1;
        self.write_frame(&json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }))?;
        let deadline = Instant::now() + timeout;
        loop {
            let msg = self.read_frame_until(deadline)?;
            if msg.get("id").and_then(|v| v.as_u64()) == Some(id) {
                return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
            }
        }
    }

    /// Open a document and collect `publishDiagnostics` notifications if emitted within `wait`.
    pub fn check_file(&mut self, path: &Path, lang_id: &str, wait: Duration) -> Vec<DiagnosticItem> {
        let Ok(text) = std::fs::read_to_string(path) else {
            return Vec::new();
        };
        let uri = format!("file://{}", path.display());
        if self
            .send_notification(
                "textDocument/didOpen",
                json!({
                    "textDocument": {
                        "uri": uri,
                        "languageId": lang_id,
                        "version": 1,
                        "text": text
                    }
                }),
            )
            .is_err()
        {
            return Vec::new();
        }
        let mut out = Vec::new();
        let deadline = Instant::now() + wait;
        while Instant::now() < deadline {
            let Ok(msg) = self.read_frame_until(deadline) else { break };
            if msg.get("method").and_then(|m| m.as_str()) == Some("textDocument/publishDiagnostics")
                && let Some(diags) = msg.pointer("/params/diagnostics").and_then(|d| d.as_array())
            {
                let file_s = path.display().to_string();
                for d in diags.iter().take(20) {
                    let sev = match d.get("severity").and_then(|s| s.as_u64()) {
                        Some(1) => "error",
                        Some(2) => "warning",
                        _ => "info",
                    };
                    let ln = d.pointer("/range/start/line").and_then(|l| l.as_u64()).unwrap_or(0) as usize + 1;
                    let txt = d.get("message").and_then(|m| m.as_str()).unwrap_or("").to_string();
                    out.push(DiagnosticItem {
                        file: file_s.clone(),
                        line: ln,
                        level: sev.into(),
                        message: txt,
                    });
                }
                break;
            }
        }
        out
    }
}

impl Drop for StdioLspClient {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            let pgid = self.child.id();
            let _ = std::process::Command::new("kill")
                .args(["-KILL", &format!("-{pgid}")])
                .status();
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Warm pooled stdio LSP clients keyed by `(workspace_root, language_id)` (`opencode` warm LSP).
#[derive(Default)]
pub struct LspPool {
    clients: Mutex<BTreeMap<(PathBuf, String), StdioLspClient>>,
}

impl LspPool {
    fn server_for_lang(lang_id: &str) -> Option<(&'static str, &'static [&'static str])> {
        match lang_id {
            "rust" => Some(("rust-analyzer", &[])),
            "typescript" => Some(("typescript-language-server", &["--stdio"])),
            "python" => Some(("pyright-langserver", &["--stdio"])),
            _ => None,
        }
    }

    pub fn active_servers(&self) -> usize {
        self.clients.lock().map(|g| g.len()).unwrap_or(0)
    }

    /// Collect warm LSP diagnostics for a file, spawning and pooling the server lazily if installed.
    pub fn check_file_warm(&self, root: &Path, path: &Path, wait: Duration) -> Vec<DiagnosticItem> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let lang = match ext.as_str() {
            "rs" => "rust",
            "ts" | "tsx" => "typescript",
            "py" => "python",
            _ => return Vec::new(),
        };
        let Some((bin, args)) = Self::server_for_lang(lang) else {
            return Vec::new();
        };
        if !prom_core::find_bin(bin) {
            return Vec::new();
        }
        let key = (root.to_path_buf(), lang.to_string());
        let mut map = match self.clients.lock() {
            Ok(g) => g,
            Err(_) => return Vec::new(),
        };
        if !map.contains_key(&key)
            && let Ok(cli) = StdioLspClient::spawn(bin, args, root)
        {
            map.insert(key.clone(), cli);
        }
        map.get_mut(&key)
            .map(|cli| cli.check_file(path, lang, wait))
            .unwrap_or_default()
    }
}

fn collect_cargo_check_diagnostics(
    cargo_dir: &Path,
    include_tests: bool,
    timeout_ms: u64,
) -> Vec<DiagnosticItem> {
    let mut cmd = Command::new("cargo");
    cmd.arg("check").arg("--offline");
    if include_tests {
        cmd.arg("--tests");
    }
    cmd.args(["--message-format=json", "-q"])
        .current_dir(cargo_dir)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    let Ok(mut child) = cmd.spawn() else {
        return Vec::new();
    };
    let stdout_pipe = child.stdout.take();
    let reader = std::thread::spawn(move || {
        let mut buf = String::new();
        if let Some(mut s) = stdout_pipe {
            let _ = std::io::Read::read_to_string(&mut s, &mut buf);
        }
        buf
    });
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if start.elapsed() > Duration::from_millis(timeout_ms) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader.join();
                return Vec::new();
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(15)),
            Err(_) => {
                let _ = reader.join();
                return Vec::new();
            }
        }
    }
    let stdout = reader.join().unwrap_or_default();
    let mut out = Vec::new();
    for line in stdout.lines() {
        let Ok(v) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if v.get("reason").and_then(|r| r.as_str()) != Some("compiler-message") {
            continue;
        }
        let Some(msg) = v.get("message") else { continue };
        let level = msg.get("level").and_then(|l| l.as_str()).unwrap_or("note").to_string();
        if level != "error" && level != "warning" {
            continue;
        }
        let text = msg.get("message").and_then(|m| m.as_str()).unwrap_or("").to_string();
        let (file, line_no) = msg
            .get("spans")
            .and_then(|s| s.as_array())
            .and_then(|a| a.first())
            .map(|sp| {
                (
                    sp.get("file_name").and_then(|f| f.as_str()).unwrap_or("").to_string(),
                    sp.get("line_start").and_then(|l| l.as_u64()).unwrap_or(0) as usize,
                )
            })
            .unwrap_or_default();
        out.push(DiagnosticItem { file, line: line_no, level, message: text });
        if out.len() >= 20 {
            break;
        }
    }
    out
}

/// Inspect workspace diagnostics cleanly for modified files (stdio LSP when available + JSON `cargo check` / `py_compile`).
pub fn collect_workspace_diagnostics(cwd: &Path, modified_files: &[String]) -> Vec<DiagnosticItem> {
    let mut out = Vec::new();
    let has_rs = modified_files.iter().any(|f| f.ends_with(".rs"))
        || cwd.join("Cargo.toml").is_file();
    let has_py = modified_files.iter().any(|f| f.ends_with(".py"));

    if has_rs && cwd.join("Cargo.toml").is_file() {
        out.extend(collect_cargo_check_diagnostics(cwd, false, 8_000));
    }

    if has_py {
        // Prefer pyright-langserver if present, fallback to py_compile
        let first_py = modified_files.iter().find(|f| f.ends_with(".py")).cloned();
        if let Some(rel_py) = first_py {
            let full_py = if rel_py.starts_with('/') { Path::new(&rel_py).to_path_buf() } else { cwd.join(&rel_py) };
            if full_py.is_file()
                && let Ok(mut lsp) = StdioLspClient::spawn("pyright-langserver", &["--stdio"], cwd)
            {
                out.extend(lsp.check_file(&full_py, "python", Duration::from_millis(1200)));
            }
        }
        for py in modified_files.iter().filter(|f| f.ends_with(".py")).take(5) {
            let p = if py.starts_with('/') { Path::new(py).to_path_buf() } else { cwd.join(py) };
            if !p.is_file() {
                continue;
            }
            if let Ok(res) = Command::new("python3")
                .args(["-m", "py_compile", &p.to_string_lossy()])
                .output()
                && !res.status.success()
            {
                out.push(DiagnosticItem {
                    file: py.clone(),
                    line: 0,
                    level: "error".into(),
                    message: String::from_utf8_lossy(&res.stderr).trim().to_string(),
                });
            }
        }
    }

    let has_ts = modified_files
        .iter()
        .any(|f| f.ends_with(".ts") || f.ends_with(".tsx"));
    if has_ts
        && cwd.join("tsconfig.json").is_file()
        && let Ok(res) = Command::new("tsc")
            .args(["--noEmit", "--pretty", "false"])
            .current_dir(cwd)
            .output()
        && !res.status.success()
    {
        for line in String::from_utf8_lossy(&res.stdout).lines().take(10) {
            if !line.trim().is_empty() {
                out.push(DiagnosticItem {
                    file: "tsconfig.json".into(),
                    line: 0,
                    level: "error".into(),
                    message: line.trim().to_string(),
                });
            }
        }
    }

    let has_go = modified_files.iter().any(|f| f.ends_with(".go"));
    if has_go
        && cwd.join("go.mod").is_file()
        && let Ok(res) = Command::new("go")
            .args(["vet", "./..."])
            .current_dir(cwd)
            .output()
        && !res.status.success()
    {
        let err = String::from_utf8_lossy(&res.stderr).trim().to_string();
        if !err.is_empty() {
            out.push(DiagnosticItem {
                file: "go.mod".into(),
                line: 0,
                level: "error".into(),
                message: err,
            });
        }
    }
    out
}

/// Fast (<50ms) inline post-edit syntax check (`opencode` pattern) for JSON/Python/Shell/brace balance.
pub fn quick_syntax_check(path: &Path) -> Vec<DiagnosticItem> {
    let mut out = Vec::new();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let fname = path.display().to_string();
    match ext.as_str() {
        "json" => {
            if let Ok(raw) = std::fs::read_to_string(path)
                && let Err(e) = serde_json::from_str::<Value>(&raw)
            {
                out.push(DiagnosticItem {
                    file: fname,
                    line: e.line(),
                    level: "error".into(),
                    message: format!("JSON syntax error: {e}"),
                });
            }
        }
        "py" => {
            if let Ok(res) = Command::new("python3")
                .args(["-m", "py_compile", &fname])
                .output()
                && !res.status.success()
            {
                out.push(DiagnosticItem {
                    file: fname,
                    line: 0,
                    level: "error".into(),
                    message: String::from_utf8_lossy(&res.stderr).trim().to_string(),
                });
            }
        }
        "sh" | "bash" => {
            if let Ok(res) = Command::new("bash").args(["-n", &fname]).output()
                && !res.status.success()
            {
                out.push(DiagnosticItem {
                    file: fname,
                    line: 0,
                    level: "error".into(),
                    message: String::from_utf8_lossy(&res.stderr).trim().to_string(),
                });
            }
        }
        "rs" => {
            // Standalone single-file Rust check catches syntax/escape/type errors on edit immediately
            // without running full Cargo when no Cargo.toml sits above the edited file.
            let cargo_root = path.ancestors().skip(1).take(6).find(|a| a.join("Cargo.toml").is_file());
            if let Some(root) = cargo_root {
                let mut diags = collect_cargo_check_diagnostics(root, true, 2_500);
                if diags.is_empty() {
                    push_curly_balance_warning(path, &fname, &mut diags);
                }
                out.extend(diags);
            } else {
                let raw = std::fs::read_to_string(path).unwrap_or_default();
                let target_flag = if raw.contains("#[test]") || raw.contains("#[cfg(test)]") {
                    "--test"
                } else {
                    "--crate-type=lib"
                };
                let rmeta = std::env::temp_dir().join(format!("prom_syntax_{}.rmeta", std::process::id()));
                if let Ok(res) = Command::new("rustc")
                    .args(["--edition", "2021", target_flag, "--emit=metadata", "-o"])
                    .arg(&rmeta)
                    .arg(path)
                    .output()
                {
                    let _ = std::fs::remove_file(&rmeta);
                    if !res.status.success() {
                        let msg = String::from_utf8_lossy(&res.stderr)
                            .lines()
                            .take(14)
                            .collect::<Vec<_>>()
                            .join(" | ");
                        out.push(DiagnosticItem {
                            file: fname.clone(),
                            line: 0,
                            level: "error".into(),
                            message: msg,
                        });
                    }
                }
            }
        }
        "ts" | "tsx" | "js" | "jsx" => {
            push_curly_balance_warning(path, &fname, &mut out);
        }
        _ => {}
    }
    out
}

fn push_curly_balance_warning(path: &Path, fname: &str, out: &mut Vec<DiagnosticItem>) {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return;
    };
    let mut braces: isize = 0;
    let mut in_str = false;
    let mut escape = false;
    for ch in raw.chars() {
        if escape {
            escape = false;
            continue;
        }
        if ch == '\\' && in_str {
            escape = true;
            continue;
        }
        if ch == '"' {
            in_str = !in_str;
            continue;
        }
        if !in_str {
            match ch {
                '{' => braces += 1,
                '}' => braces -= 1,
                _ => {}
            }
        }
    }
    if braces != 0 {
        out.push(DiagnosticItem {
            file: fname.to_string(),
            line: raw.lines().count(),
            level: "warning".into(),
            message: format!("unbalanced curly braces delta ({braces:+})"),
        });
    }
}

/// Discover candidate targeted test command for modified files.
pub fn suggest_targeted_test_cmd(cwd: &Path, modified_files: &[String]) -> Option<String> {
    if cwd.join("Cargo.toml").is_file()
        && modified_files.iter().any(|f| f.ends_with(".rs"))
    {
        return Some("cargo test --offline -q".to_string());
    }
    if cwd.join("go.mod").is_file() && modified_files.iter().any(|f| f.ends_with(".go")) {
        return Some("go test ./...".to_string());
    }
    if modified_files.iter().any(|f| f.ends_with(".py"))
        && (cwd.join("pytest.ini").is_file() || cwd.join("tests").is_dir())
    {
        return Some("pytest -q".to_string());
    }
    if cwd.join("package.json").is_file()
        && modified_files
            .iter()
            .any(|f| f.ends_with(".ts") || f.ends_with(".tsx") || f.ends_with(".js"))
    {
        return Some("npm test --silent".to_string());
    }
    None
}
