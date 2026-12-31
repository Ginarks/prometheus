//! Persistent stateful shell session (`session_shell` tool — `openai/codex` & `trycua/cua`).
//!
//! Keeps one sandbox-scoped `sh` process alive per `AgentRuntime` so `cd`, exported env vars,
//! virtualenvs, and multi-step tool workflows persist cleanly without leaking secrets.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use prom_core::{SECRET_ENV_KEYS, SandboxMode, build_bwrap_args, is_bwrap_available};

static SHELL_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
pub struct ShellExecResult {
    pub exit_code: i32,
    pub output: String,
}

struct InnerShell {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<std::process::ChildStdout>,
}

pub struct PersistentShellSession {
    cwd: PathBuf,
    sandbox_mode: SandboxMode,
    inner: Mutex<Option<InnerShell>>,
}

impl PersistentShellSession {
    pub fn new(cwd: &Path, sandbox_mode: SandboxMode) -> Self {
        Self {
            cwd: cwd.to_path_buf(),
            sandbox_mode,
            inner: Mutex::new(None),
        }
    }

    fn spawn_inner(&self) -> Result<InnerShell> {
        let mut cmd = if self.sandbox_mode == SandboxMode::Bwrap && is_bwrap_available() {
            let argv = build_bwrap_args(&["sh"], &self.cwd, true);
            let mut c = Command::new(&argv[0]);
            c.args(&argv[1..]);
            c
        } else {
            let mut c = Command::new("sh");
            c.current_dir(&self.cwd);
            c
        };
        for k in SECRET_ENV_KEYS {
            cmd.env_remove(k);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        // Redirect stderr into stdout inside the shell session itself after spawn via `exec 2>&1`
        let mut child = cmd.spawn().context("spawning persistent session_shell")?;
        let mut stdin = child.stdin.take().context("session_shell stdin missing")?;
        let stdout = child.stdout.take().context("session_shell stdout missing")?;
        writeln!(stdin, "exec 2>&1")?;
        stdin.flush()?;
        Ok(InnerShell {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }

    /// Execute `script` inside the persistent shell session and capture combined output + exit code.
    pub fn exec(&self, script: &str) -> Result<ShellExecResult> {
        let trimmed = script.trim();
        if trimmed.is_empty() {
            return Ok(ShellExecResult {
                exit_code: 0,
                output: String::new(),
            });
        }
        let mut guard = self.inner.lock().unwrap();
        if guard.is_none() {
            *guard = Some(self.spawn_inner()?);
        }
        let seq = SHELL_SEQ.fetch_add(1, Ordering::Relaxed);
        let sentinel = format!("__PROM_SHELL_DONE_{seq}__");
        let sh = guard.as_mut().unwrap();
        // Run user script, capture `$?`, restore prompt marker even if `false` was last cmd.
        let payload = format!("{trimmed}\n__prom_rc=$?\nprintf '\\n{sentinel}:%d\\n' \"$__prom_rc\"\n");
        if sh.stdin.write_all(payload.as_bytes()).is_err() || sh.stdin.flush().is_err() {
            *guard = Some(self.spawn_inner()?);
            let sh2 = guard.as_mut().unwrap();
            sh2.stdin.write_all(payload.as_bytes())?;
            sh2.stdin.flush()?;
        }
        let sh = guard.as_mut().unwrap();
        let mut lines = Vec::new();
        let mut line = String::new();
        let exit_code;
        loop {
            line.clear();
            let n = sh.stdout.read_line(&mut line)?;
            if n == 0 {
                *guard = None;
                bail!("persistent session_shell exited unexpectedly");
            }
            let trimmed_ln = line.trim_end_matches(['\r', '\n']);
            if let Some(rc_str) = trimmed_ln.strip_prefix(&format!("{sentinel}:")) {
                exit_code = rc_str.trim().parse::<i32>().unwrap_or(0);
                break;
            }
            lines.push(trimmed_ln.to_string());
        }
        Ok(ShellExecResult {
            exit_code,
            output: lines.join("\n"),
        })
    }
}

impl Drop for PersistentShellSession {
    fn drop(&mut self) {
        if let Ok(mut g) = self.inner.lock()
            && let Some(mut inner) = g.take()
        {
            let _ = inner.child.kill();
            let _ = inner.child.wait();
        }
    }
}
