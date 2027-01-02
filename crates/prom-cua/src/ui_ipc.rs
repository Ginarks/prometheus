//! Structured semantic UI snapshot, local Unix-socket IPC, and `wgpu` cockpit frame compositor (`prom-cua`).
//!
//! Lets Prometheus inspect and drive its own interface directly via typed nodes/actions (`UiSnapshot` / `UiAction`)
//! without pixel screenshots or coordinate guessing, while rendering matching `wgpu` RGB viewports seamlessly.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use prom_3d::GlbDoc;
use prom_render::{HeadlessRenderer, RenderOptions};
use serde::{Deserialize, Serialize};

use crate::osd::atomic_write_json;

pub const DEFAULT_UI_SNAPSHOT_PATH: &str = "/tmp/prom_ui_snapshot.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiNodeKind {
    Pane,
    Tab,
    Button,
    Input,
    List,
    Viewport3d,
    Badge,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiNode {
    pub id: String,
    pub kind: UiNodeKind,
    pub label: String,
    /// Pixel rectangle `[x, y, width, height]` on the cockpit surface.
    pub bounds: [u32; 4],
    #[serde(default)]
    pub value: Option<String>,
    pub focused: bool,
    pub enabled: bool,
    #[serde(default)]
    pub actions: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiSnapshot {
    pub ts_ms: u64,
    pub surface: String,
    pub width: u32,
    pub height: u32,
    pub layout: String,
    pub model: String,
    pub active_tab: String,
    pub activity: String,
    pub nodes: Vec<UiNode>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum UiAction {
    Focus {
        id: String,
    },
    Activate {
        id: String,
    },
    SetValue {
        id: String,
        value: String,
    },
    OrbitViewport {
        id: String,
        yaw_deg: f32,
        pitch_deg: f32,
        zoom: f32,
    },
    SetShader {
        id: String,
        shader: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum UiIpcRequest {
    GetSnapshot,
    Dispatch { action: UiAction },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiIpcResponse {
    pub ok: bool,
    pub message: String,
    pub snapshot: UiSnapshot,
}

/// Default shared UI IPC Unix socket (`$PROM_UI_SOCKET`, `$XDG_RUNTIME_DIR/prom_ui.sock`, or `/tmp/prom_ui.sock`).
pub fn default_ui_socket_path() -> PathBuf {
    if let Ok(custom) = std::env::var("PROM_UI_SOCKET")
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom.trim());
    }
    if let Some(rt) = std::env::var_os("XDG_RUNTIME_DIR")
        && !rt.is_empty()
    {
        return PathBuf::from(rt).join("prom_ui.sock");
    }
    std::env::temp_dir().join("prom_ui.sock")
}

/// Persist the live semantic cockpit snapshot atomically for zero-latency inspection.
pub fn write_ui_snapshot(snap: &UiSnapshot) {
    atomic_write_json(Path::new(DEFAULT_UI_SNAPSHOT_PATH), snap);
}

/// Persist a semantic snapshot to a specific path (for isolated tests / multi-surface apps).
pub fn write_ui_snapshot_to(path: &Path, snap: &UiSnapshot) {
    atomic_write_json(path, snap);
}

/// Read the latest live semantic cockpit snapshot from disk if present.
pub fn read_ui_snapshot() -> Result<UiSnapshot> {
    read_ui_snapshot_from(Path::new(DEFAULT_UI_SNAPSHOT_PATH))
}

/// Read a semantic cockpit snapshot from a specific path.
pub fn read_ui_snapshot_from(path: &Path) -> Result<UiSnapshot> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading UI snapshot {}", path.display()))?;
    serde_json::from_str(&raw).with_context(|| format!("parsing UI snapshot {}", path.display()))
}

/// Apply a structured `UiAction` cleanly against an in-memory `UiSnapshot`.
pub fn apply_ui_action(snap: &mut UiSnapshot, action: &UiAction) -> Result<String> {
    match action {
        UiAction::Focus { id } => {
            if !snap.nodes.iter().any(|n| n.id == *id) {
                bail!("unknown UI node `{id}`");
            }
            for n in &mut snap.nodes {
                n.focused = n.id == *id;
            }
            Ok(format!("focused `{id}`"))
        }
        UiAction::Activate { id } => {
            let idx = snap
                .nodes
                .iter()
                .position(|n| n.id == *id)
                .ok_or_else(|| anyhow::anyhow!("unknown UI node `{id}`"))?;
            if !snap.nodes[idx].enabled {
                bail!("UI node `{id}` is disabled");
            }
            for n in &mut snap.nodes {
                n.focused = n.id == *id;
            }
            if snap.nodes[idx].kind == UiNodeKind::Tab {
                snap.active_tab = snap.nodes[idx].label.clone();
            }
            Ok(format!("activated `{id}`"))
        }
        UiAction::SetValue { id, value } => {
            let node = snap
                .nodes
                .iter_mut()
                .find(|n| n.id == *id)
                .ok_or_else(|| anyhow::anyhow!("unknown UI node `{id}`"))?;
            if !node.enabled {
                bail!("UI node `{id}` is disabled");
            }
            node.value = Some(value.clone());
            Ok(format!("updated value on `{id}`"))
        }
        UiAction::OrbitViewport {
            id,
            yaw_deg,
            pitch_deg,
            zoom,
        } => {
            let node = snap
                .nodes
                .iter_mut()
                .find(|n| n.id == *id && n.kind == UiNodeKind::Viewport3d)
                .ok_or_else(|| anyhow::anyhow!("unknown 3D viewport `{id}`"))?;
            let shader = extract_kv(node.value.as_deref(), "shader").unwrap_or("default");
            node.value = Some(format!(
                "shader={shader};yaw={yaw_deg:.1};pitch={pitch_deg:.1};zoom={zoom:.2}"
            ));
            Ok(format!("orbited `{id}`"))
        }
        UiAction::SetShader { id, shader } => {
            let node = snap
                .nodes
                .iter_mut()
                .find(|n| n.id == *id && n.kind == UiNodeKind::Viewport3d)
                .ok_or_else(|| anyhow::anyhow!("unknown 3D viewport `{id}`"))?;
            let yaw = extract_kv(node.value.as_deref(), "yaw").unwrap_or("35.0");
            let pitch = extract_kv(node.value.as_deref(), "pitch").unwrap_or("25.0");
            let zoom = extract_kv(node.value.as_deref(), "zoom").unwrap_or("1.00");
            node.value = Some(format!(
                "shader={};yaw={yaw};pitch={pitch};zoom={zoom}",
                shader.trim()
            ));
            Ok(format!("set shader `{}` on `{id}`", shader.trim()))
        }
    }
}

fn extract_kv<'a>(val: Option<&'a str>, key: &str) -> Option<&'a str> {
    let raw = val?;
    for part in raw.split(';') {
        if let Some((k, v)) = part.split_once('=')
            && k.trim() == key
        {
            return Some(v.trim());
        }
    }
    None
}

/// Non-blocking Unix Domain Socket JSON-line server exposing a live `UiSnapshot` + `UiAction` reducer.
#[cfg(unix)]
pub struct UiIpcServer {
    sock_path: PathBuf,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

#[cfg(unix)]
impl UiIpcServer {
    pub fn bind(sock_path: impl AsRef<Path>, state: Arc<Mutex<UiSnapshot>>) -> Result<Self> {
        Self::bind_with_events(sock_path, state, None)
    }

    pub fn bind_with_events(
        sock_path: impl AsRef<Path>,
        state: Arc<Mutex<UiSnapshot>>,
        on_dispatch: Option<std::sync::mpsc::Sender<UiAction>>,
    ) -> Result<Self> {
        use std::os::unix::net::UnixListener;
        let path = sock_path.as_ref().to_path_buf();
        if path.exists() {
            let _ = std::fs::remove_file(&path);
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let listener = UnixListener::bind(&path)
            .with_context(|| format!("binding UI IPC socket {}", path.display()))?;
        listener.set_nonblocking(true)?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_c = stop.clone();
        let handle = std::thread::spawn(move || {
            while !stop_c.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
                        let mut line = String::new();
                        let ok_read = {
                            let mut reader = BufReader::new(&stream);
                            reader.read_line(&mut line).is_ok()
                        };
                        if !ok_read || line.trim().is_empty() {
                            continue;
                        }
                        let resp = match serde_json::from_str::<UiIpcRequest>(line.trim()) {
                            Ok(UiIpcRequest::GetSnapshot) => {
                                let snap = state.lock().unwrap().clone();
                                UiIpcResponse {
                                    ok: true,
                                    message: "ok".into(),
                                    snapshot: snap,
                                }
                            }
                            Ok(UiIpcRequest::Dispatch { action }) => {
                                let mut guard = state.lock().unwrap();
                                match apply_ui_action(&mut guard, &action) {
                                    Ok(msg) => {
                                        if let Some(ref tx) = on_dispatch {
                                            let _ = tx.send(action.clone());
                                        }
                                        UiIpcResponse {
                                            ok: true,
                                            message: msg,
                                            snapshot: guard.clone(),
                                        }
                                    }
                                    Err(e) => UiIpcResponse {
                                        ok: false,
                                        message: e.to_string(),
                                        snapshot: guard.clone(),
                                    },
                                }
                            }
                            Err(e) => {
                                let snap = state.lock().unwrap().clone();
                                UiIpcResponse {
                                    ok: false,
                                    message: format!("invalid UI IPC JSON: {e}"),
                                    snapshot: snap,
                                }
                            }
                        };
                        if let Ok(mut wire) = serde_json::to_string(&resp) {
                            wire.push('\n');
                            let _ = stream.write_all(wire.as_bytes());
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(8));
                    }
                    Err(_) => break,
                }
            }
        });
        Ok(Self {
            sock_path: path,
            stop,
            handle: Some(handle),
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.sock_path
    }
}

#[cfg(unix)]
impl Drop for UiIpcServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let _ = std::fs::remove_file(&self.sock_path);
    }
}

/// Send a single `UiIpcRequest` to a live cockpit Unix socket and decode the updated `UiIpcResponse`.
#[cfg(unix)]
pub fn request_ui_ipc(sock_path: &Path, req: &UiIpcRequest) -> Result<UiIpcResponse> {
    use std::os::unix::net::UnixStream;
    let mut stream = UnixStream::connect(sock_path)
        .with_context(|| format!("connecting to UI IPC socket {}", sock_path.display()))?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    let mut wire = serde_json::to_string(req)?;
    wire.push('\n');
    stream.write_all(wire.as_bytes())?;
    stream.flush()?;
    let mut line = String::new();
    BufReader::new(stream).read_line(&mut line)?;
    serde_json::from_str(line.trim()).context("parsing UiIpcResponse")
}

fn fill_rect_rgb(buf: &mut [u8], cw: u32, ch: u32, rect: [u32; 4], rgb: [u8; 3]) {
    let [x, y, w, h] = rect;
    let x1 = x.saturating_add(w).min(cw);
    let y1 = y.saturating_add(h).min(ch);
    for yy in y.min(ch)..y1 {
        let row = (yy * cw) as usize;
        for xx in x.min(cw)..x1 {
            let off = (row + xx as usize) * 3;
            buf[off..off + 3].copy_from_slice(&rgb);
        }
    }
}

fn stroke_rect_rgb(buf: &mut [u8], cw: u32, ch: u32, rect: [u32; 4], rgb: [u8; 3]) {
    let [x, y, w, h] = rect;
    if w == 0 || h == 0 {
        return;
    }
    fill_rect_rgb(buf, cw, ch, [x, y, w, 2], rgb);
    fill_rect_rgb(buf, cw, ch, [x, y.saturating_add(h).saturating_sub(2), w, 2], rgb);
    fill_rect_rgb(buf, cw, ch, [x, y, 2, h], rgb);
    fill_rect_rgb(buf, cw, ch, [x.saturating_add(w).saturating_sub(2), y, 2, h], rgb);
}

/// Render a composite RGB frame for a semantic `UiSnapshot`, embedding real `wgpu` 3D viewports directly
/// inside `UiNodeKind::Viewport3d` regions so semantic coordinates and rendered pixels match 1:1.
pub fn render_cockpit_frame_rgb(
    renderer: &mut HeadlessRenderer,
    snap: &UiSnapshot,
    glb_opt: Option<&GlbDoc>,
) -> Result<Vec<u8>> {
    let cw = snap.width.max(64);
    let ch = snap.height.max(64);
    let mut canvas = vec![0u8; (cw * ch * 3) as usize];
    // Dark slate background (#0f172a)
    for px in canvas.as_chunks_mut::<3>().0 {
        *px = [15, 23, 42];
    }
    for node in &snap.nodes {
        let [nx, ny, nw, nh] = node.bounds;
        if nw < 4 || nh < 4 {
            continue;
        }
        let panel_bg = if node.enabled { [30, 41, 59] } else { [20, 27, 40] };
        let border = if node.focused { [56, 189, 248] } else { [71, 85, 105] };
        fill_rect_rgb(&mut canvas, cw, ch, node.bounds, panel_bg);
        stroke_rect_rgb(&mut canvas, cw, ch, node.bounds, border);
        // Header strip
        fill_rect_rgb(&mut canvas, cw, ch, [nx + 2, ny + 2, nw.saturating_sub(4), 4], border);

        if node.kind == UiNodeKind::Viewport3d
            && let Some(glb) = glb_opt
        {
            let vx = nx.saturating_add(3);
            let vy = ny.saturating_add(8);
            let vw = nw.saturating_sub(6).min(cw.saturating_sub(vx));
            let vh = nh.saturating_sub(11).min(ch.saturating_sub(vy));
            if vw >= 16 && vh >= 16 {
                let shader = extract_kv(node.value.as_deref(), "shader")
                    .unwrap_or("default")
                    .to_string();
                let res = renderer.render_glb(
                    glb,
                    &RenderOptions {
                        width: vw,
                        height: vh,
                        shader,
                        ..Default::default()
                    },
                )?;
                let rw = res.width.min(vw);
                let rh = res.height.min(vh);
                for yy in 0..rh {
                    let src_row = (yy * res.width * 3) as usize;
                    let dst_row = (((vy + yy) * cw + vx) * 3) as usize;
                    let bytes = (rw * 3) as usize;
                    canvas[dst_row..dst_row + bytes].copy_from_slice(&res.rgb[src_row..src_row + bytes]);
                }
            }
        }
    }
    Ok(canvas)
}
