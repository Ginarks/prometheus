//! Persistent stateful shell session (`session_shell` tool — `openai/codex` & `trycua/cua`).
//!
//! Keeps one sandbox-scoped `sh` process alive per `AgentRuntime` so `cd`, exported env vars,
//! virtualenvs, and multi-step tool workflows persist cleanly without leaking secrets or hanging.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use prom_core::{SECRET_ENV_KEYS, SandboxMode, build_bwrap_args, is_bwrap_available};

static SHELL_SEQ: AtomicU64 = AtomicU64::new(1);
const MAX_SHELL_OUTPUT_BYTES: usize = 512 * 1024;

#[derive(Debug, Clone)]
pub struct ShellExecResult {
    pub exit_code: i32,
    pub output: String,
    pub pwd: String,
}

struct InnerShell {
    child: Child,
    stdin: ChildStdin,
    lines_rx: Receiver<std::io::Result<String>>,
}

pub struct PersistentShellSession {
    cwd: PathBuf,
    sandbox_mode: SandboxMode,
    inner: Mutex<Option<InnerShell>>,
}

fn kill_child_process_group(child: &mut Child) {
    #[cfg(unix)]
    {
        let pgid = child.id();
        let _ = std::process::Command::new("kill")
            .args(["-KILL", &format!("-{pgid}")])
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

impl PersistentShellSession {
    pub fn new(cwd: &Path, sandbox_mode: SandboxMode) -> Self {
        Self {
            cwd: cwd.to_path_buf(),
            sandbox_mode,
            inner: Mutex::new(None),
        }
    }

    /// Terminate any live child shell process group cleanly so the next `exec()` starts fresh.
    pub fn reset(&self) {
        if let Ok(mut guard) = self.inner.lock()
            && let Some(mut old) = guard.take()
        {
            kill_child_process_group(&mut old.child);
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
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        for k in SECRET_ENV_KEYS {
            cmd.env_remove(k);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().context("spawning persistent session_shell")?;
        let mut stdin = child.stdin.take().context("session_shell stdin missing")?;
        let stdout = child.stdout.take().context("session_shell stdout missing")?;
        writeln!(stdin, "exec 2>&1")?;
        stdin.flush()?;

        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut buf = String::new();
            loop {
                buf.clear();
                match reader.read_line(&mut buf) {
                    Ok(0) => break,
                    Ok(_) => {
                        if tx.send(Ok(buf.clone())).is_err() {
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

        Ok(InnerShell {
            child,
            stdin,
            lines_rx: rx,
        })
    }

    /// Execute `script` inside the persistent shell session with deadline timeout guard.
    pub fn exec(&self, script: &str) -> Result<ShellExecResult> {
        if script.contains('\0') {
            bail!("persistent session_shell rejects NUL bytes in script");
        }
        let trimmed = script.trim();
        if trimmed.is_empty() {
            return Ok(ShellExecResult {
                exit_code: 0,
                output: String::new(),
                pwd: self.cwd.to_string_lossy().to_string(),
            });
        }
        let timeout_secs = std::env::var("PROM_SHELL_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|n| n.clamp(2, 600))
            .unwrap_or(30);

        let mut guard = self.inner.lock().unwrap();
        if guard.is_none() {
            *guard = Some(self.spawn_inner()?);
        }
        let seq = SHELL_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let nonce = nanos ^ ((std::process::id() as u64) << 16) ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let sentinel = format!("__PROM_SHELL_{nonce:016x}_{seq}__");
        let payload = format!("{trimmed}\n__prom_rc=$?\nprintf '\\n{sentinel}:%d:%s\\n' \"$__prom_rc\" \"$PWD\"\n");
        let sh = guard.as_mut().unwrap();
        if sh.stdin.write_all(payload.as_bytes()).is_err() || sh.stdin.flush().is_err() {
            if let Some(mut dead) = guard.take() {
                kill_child_process_group(&mut dead.child);
            }
            *guard = Some(self.spawn_inner()?);
            let sh2 = guard.as_mut().unwrap();
            sh2.stdin.write_all(payload.as_bytes())?;
            sh2.stdin.flush()?;
        }

        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        let mut lines = Vec::new();
        let mut captured_bytes: usize = 0;
        let mut truncated = false;
        let exit_code;
        let mut pwd = self.cwd.to_string_lossy().to_string();
        loop {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                if let Some(mut hung) = guard.take() {
                    kill_child_process_group(&mut hung.child);
                }
                bail!("persistent session_shell command timed out after {timeout_secs}s");
            }
            let next = {
                let sh = guard.as_mut().unwrap();
                sh.lines_rx.recv_timeout(rem)
            };
            match next {
                Ok(Ok(line)) => {
                    let trimmed_ln = line.trim_end_matches(['\r', '\n']);
                    if let Some(rest) = trimmed_ln.strip_prefix(&format!("{sentinel}:")) {
                        if let Some((rc_str, pwd_str)) = rest.split_once(':') {
                            exit_code = rc_str.trim().parse::<i32>().unwrap_or(0);
                            if !pwd_str.is_empty() {
                                pwd = pwd_str.to_string();
                            }
                        } else {
                            exit_code = rest.trim().parse::<i32>().unwrap_or(0);
                        }
                        break;
                    }
                    if !truncated {
                        if captured_bytes + trimmed_ln.len() < MAX_SHELL_OUTPUT_BYTES {
                            captured_bytes += trimmed_ln.len() + 1;
                            lines.push(trimmed_ln.to_string());
                        } else {
                            truncated = true;
                            lines.push("[output truncated at 512 KiB]".to_string());
                        }
                    }
                }
                Ok(Err(e)) => {
                    if let Some(mut broken) = guard.take() {
                        kill_child_process_group(&mut broken.child);
                    }
                    return Err(e.into());
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Some(mut hung) = guard.take() {
                        kill_child_process_group(&mut hung.child);
                    }
                    bail!("persistent session_shell command timed out after {timeout_secs}s");
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    *guard = None;
                    bail!("persistent session_shell exited unexpectedly");
                }
            }
        }
        Ok(ShellExecResult {
            exit_code,
            output: lines.join("\n"),
            pwd,
        })
    }
}

impl Drop for PersistentShellSession {
    fn drop(&mut self) {
        self.reset();
    }
}
