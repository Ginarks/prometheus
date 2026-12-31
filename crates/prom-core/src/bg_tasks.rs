//! Native zero-GIL async `BackgroundTaskManager` using `tokio` + GPU VRAM semaphore.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::fs::{self, File};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::{Notify, Semaphore, broadcast};

use crate::links::term_link;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TaskStatus {
    Queued,
    Running,
    Done,
    Failed,
    Killed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskSnapshot {
    pub ok: bool,
    pub task_id: String,
    pub status: TaskStatus,
    pub rc: Option<i32>,
    pub gpu: bool,
    pub elapsed_s: f64,
    pub cmd: String,
    pub log_path: String,
    pub log_link: String,
    pub tail: String,
}

struct TaskEntry {
    task_id: String,
    cmd: String,
    log_path: PathBuf,
    gpu: bool,
    status: TaskStatus,
    rc: Option<i32>,
    started_at: Option<Instant>,
    ended_at: Option<Instant>,
    kill_tx: Option<tokio::sync::oneshot::Sender<()>>,
    stdin_tx: Option<tokio::sync::mpsc::UnboundedSender<String>>,
    done_notify: Arc<Notify>,
}

impl TaskEntry {
    fn elapsed_s(&self) -> f64 {
        match (self.started_at, self.ended_at) {
            (Some(s), Some(e)) => (e - s).as_secs_f64(),
            (Some(s), None) => s.elapsed().as_secs_f64(),
            _ => 0.0,
        }
    }
}

pub struct BackgroundTaskManager {
    log_dir: PathBuf,
    gpu_sem: Arc<Semaphore>,
    tasks: Arc<Mutex<BTreeMap<String, TaskEntry>>>,
    seen_done: Arc<Mutex<HashSet<String>>>,
    seq: Arc<Mutex<u64>>,
    events_tx: broadcast::Sender<TaskSnapshot>,
}

impl BackgroundTaskManager {
    pub fn new(log_dir: impl Into<PathBuf>) -> Self {
        let (events_tx, _) = broadcast::channel(128);
        Self {
            log_dir: log_dir.into(),
            gpu_sem: Arc::new(Semaphore::new(1)),
            tasks: Arc::new(Mutex::new(BTreeMap::new())),
            seen_done: Arc::new(Mutex::new(HashSet::new())),
            seq: Arc::new(Mutex::new(0)),
            events_tx,
        }
    }

    pub fn subscribe(&self) -> broadcast::Receiver<TaskSnapshot> {
        self.events_tx.subscribe()
    }

    pub async fn start_cmd(
        &self,
        cmd: &str,
        cwd: Option<&Path>,
        gpu: bool,
        wait_ms: u64,
    ) -> anyhow::Result<TaskSnapshot> {
        fs::create_dir_all(&self.log_dir).await?;
        let tid = {
            let mut s = self.seq.lock().unwrap();
            *s += 1;
            format!("task-{}", *s)
        };
        let log_path = self.log_dir.join(format!("{tid}.log"));
        let notify = Arc::new(Notify::new());
        let (kill_tx, mut kill_rx) = tokio::sync::oneshot::channel::<()>();
        let (stdin_tx, mut stdin_rx) = tokio::sync::mpsc::unbounded_channel::<String>();

        {
            let mut map = self.tasks.lock().unwrap();
            map.insert(
                tid.clone(),
                TaskEntry {
                    task_id: tid.clone(),
                    cmd: cmd.to_string(),
                    log_path: log_path.clone(),
                    gpu,
                    status: TaskStatus::Queued,
                    rc: None,
                    started_at: None,
                    ended_at: None,
                    kill_tx: Some(kill_tx),
                    stdin_tx: Some(stdin_tx),
                    done_notify: notify.clone(),
                },
            );
        }

        let cmd_owned = cmd.to_string();
        let cwd_owned = cwd.map(Path::to_path_buf);
        let log_owned = log_path.clone();
        let tasks_ref = self.tasks.clone();
        let sem_ref = self.gpu_sem.clone();
        let ev_tx = self.events_tx.clone();
        let tid_task = tid.clone();

        tokio::spawn(async move {
            let _permit = if gpu {
                Some(sem_ref.acquire().await.ok())
            } else {
                None
            };
            {
                let mut map = tasks_ref.lock().unwrap();
                if let Some(t) = map.get_mut(&tid_task) {
                    if t.status == TaskStatus::Killed {
                        t.done_notify.notify_waiters();
                        return;
                    }
                    t.status = TaskStatus::Running;
                    t.started_at = Some(Instant::now());
                }
            }

            let mut command = Command::new("sh");
            command.arg("-c").arg(&cmd_owned);
            for secret_env in crate::system::SECRET_ENV_KEYS {
                command.env_remove(secret_env);
            }
            if let Some(dir) = cwd_owned {
                command.current_dir(dir);
            }
            #[cfg(unix)]
            command.process_group(0);
            command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());

            let rc_res: Result<i32, String> = match command.spawn() {
                Ok(mut child) => {
                    let mut log_f = File::create(&log_owned).await.ok();
                    let mut child_stdin = child.stdin.take();
                    let mut out_pipe = child.stdout.take();
                    let mut err_pipe = child.stderr.take();

                    let stdin_fut = tokio::spawn(async move {
                        if let Some(mut si) = child_stdin.take() {
                            while let Some(msg) = stdin_rx.recv().await {
                                if si.write_all(msg.as_bytes()).await.is_err() {
                                    break;
                                }
                                let _ = si.flush().await;
                            }
                        }
                    });

                    const MAX_BG_LOG_BYTES: usize = 8 * 1024 * 1024;
                    let mut log_written: usize = 0;
                    let mut log_capped = false;
                    let mut buf_out = [0u8; 4096];
                    let mut buf_err = [0u8; 4096];
                    let mut out_done = out_pipe.is_none();
                    let mut err_done = err_pipe.is_none();
                    let mut killed = false;

                    async fn write_capped_log(
                        f: &mut Option<File>,
                        chunk: &[u8],
                        written: &mut usize,
                        capped: &mut bool,
                    ) {
                        if let Some(file) = f.as_mut() && !*capped {
                            let rem = MAX_BG_LOG_BYTES.saturating_sub(*written);
                            if chunk.len() <= rem {
                                let _ = file.write_all(chunk).await;
                                *written += chunk.len();
                            } else {
                                if rem > 0 {
                                    let _ = file.write_all(&chunk[..rem]).await;
                                }
                                let _ = file.write_all(b"\n[background log truncated at 8 MiB]\n").await;
                                *capped = true;
                            }
                        }
                    }

                    loop {
                        tokio::select! {
                            _ = &mut kill_rx, if !killed => {
                                killed = true;
                                #[cfg(unix)]
                                if let Some(pgid) = child.id() {
                                    let _ = std::process::Command::new("kill")
                                        .args(["-KILL", &format!("-{pgid}")])
                                        .status();
                                }
                                let _ = child.kill().await;
                            }
                            res = async { out_pipe.as_mut().unwrap().read(&mut buf_out).await }, if !out_done => {
                                match res {
                                    Ok(0) | Err(_) => out_done = true,
                                    Ok(n) => write_capped_log(&mut log_f, &buf_out[..n], &mut log_written, &mut log_capped).await,
                                }
                            }
                            res = async { err_pipe.as_mut().unwrap().read(&mut buf_err).await }, if !err_done => {
                                match res {
                                    Ok(0) | Err(_) => err_done = true,
                                    Ok(n) => write_capped_log(&mut log_f, &buf_err[..n], &mut log_written, &mut log_capped).await,
                                }
                            }
                            status = child.wait(), if out_done && err_done => {
                                stdin_fut.abort();
                                break status.map(|s| s.code().unwrap_or(-1)).map_err(|e| e.to_string());
                            }
                        }
                    }
                }
                Err(e) => Err(e.to_string()),
            };

            let snap = {
                let mut map = tasks_ref.lock().unwrap();
                if let Some(t) = map.get_mut(&tid_task) {
                    t.ended_at = Some(Instant::now());
                    t.kill_tx = None;
                    t.stdin_tx = None;
                    match rc_res {
                        Ok(code) => {
                            t.rc = Some(code);
                            if t.status != TaskStatus::Killed {
                                t.status = if code == 0 { TaskStatus::Done } else { TaskStatus::Failed };
                            }
                        }
                        Err(_) => {
                            t.rc = Some(-1);
                            if t.status != TaskStatus::Killed {
                                t.status = TaskStatus::Failed;
                            }
                        }
                    }
                    t.done_notify.notify_waiters();
                    Some(Self::entry_to_snapshot(t, 1200))
                } else {
                    None
                }
            };
            if let Some(s) = snap {
                let _ = ev_tx.send(s);
            }
        });

        if wait_ms > 0 {
            let _ = tokio::time::timeout(Duration::from_millis(wait_ms), notify.notified()).await;
        }
        Ok(self.status(&tid, 2400).unwrap())
    }

    fn read_tail(path: &Path, max_bytes: usize) -> String {
        let Ok(raw) = std::fs::read(path) else { return String::new() };
        let mut slice = if raw.len() > max_bytes { &raw[raw.len() - max_bytes..] } else { &raw[..] };
        while !slice.is_empty() && (slice[0] & 0b1100_0000) == 0b1000_0000 {
            slice = &slice[1..];
        }
        String::from_utf8_lossy(slice).into_owned()
    }

    fn entry_to_snapshot(t: &TaskEntry, tail_bytes: usize) -> TaskSnapshot {
        let lp = t.log_path.to_string_lossy().into_owned();
        let lbl = t.log_path.file_name().and_then(|s| s.to_str()).unwrap_or(&t.task_id);
        TaskSnapshot {
            ok: true,
            task_id: t.task_id.clone(),
            status: t.status,
            rc: t.rc,
            gpu: t.gpu,
            elapsed_s: (t.elapsed_s() * 100.0).round() / 100.0,
            cmd: t.cmd.clone(),
            log_link: term_link(lbl, &lp, None),
            log_path: lp,
            tail: Self::read_tail(&t.log_path, tail_bytes),
        }
    }

    pub fn status(&self, task_id: &str, tail_bytes: usize) -> Option<TaskSnapshot> {
        let map = self.tasks.lock().unwrap();
        map.get(task_id).map(|t| Self::entry_to_snapshot(t, tail_bytes))
    }

    pub fn list(&self) -> Vec<TaskSnapshot> {
        let map = self.tasks.lock().unwrap();
        map.values().map(|t| Self::entry_to_snapshot(t, 200)).collect()
    }

    pub fn kill(&self, task_id: &str) -> Option<TaskSnapshot> {
        let mut map = self.tasks.lock().unwrap();
        let t = map.get_mut(task_id)?;
        t.status = TaskStatus::Killed;
        if let Some(tx) = t.kill_tx.take() {
            let _ = tx.send(());
        }
        Some(Self::entry_to_snapshot(t, 400))
    }

    pub fn send_input(&self, task_id: &str, input: &str) -> Result<(), String> {
        let map = self.tasks.lock().unwrap();
        let t = map.get(task_id).ok_or_else(|| format!("unknown task {task_id}"))?;
        let tx = t.stdin_tx.as_ref().ok_or_else(|| format!("task {task_id} not running"))?;
        tx.send(input.to_string()).map_err(|e| e.to_string())
    }

    pub fn drain_completed(&self) -> Vec<TaskSnapshot> {
        let map = self.tasks.lock().unwrap();
        let mut seen = self.seen_done.lock().unwrap();
        let mut out = Vec::new();
        for (id, t) in map.iter() {
            if matches!(t.status, TaskStatus::Done | TaskStatus::Failed | TaskStatus::Killed)
                && seen.insert(id.clone())
            {
                out.push(Self::entry_to_snapshot(t, 800));
            }
        }
        out
    }
}
