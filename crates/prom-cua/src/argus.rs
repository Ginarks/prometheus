//! **Argus** — All-seeing live desktop, voice-ready, and semantic UI observer (`prom-cua`).
//!
//! Unifies:
//! - Prometheus internal `UiSnapshot` tree over Unix socket IPC (`prom live` / `prom cockpit`)
//! - Hyprland desktop active window, client tree, and cursor position (`hyprctl`)
//! - Fast sampled change detection (`state_fingerprint` / `fingerprint_rgb_bytes`)
//! - Atomic overlay HUD cue emission (`/tmp/prom_argus_overlay.json` + optional Hyprland notify)

use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::osd::{atomic_write_json, now_unix_ms, push_osd_toast};
use crate::ui_ipc::{UiSnapshot, default_ui_socket_path, read_ui_snapshot};
use crate::{BackendCapabilities, detect_capabilities, query_hyprland_windows};

pub const DEFAULT_ARGUS_OVERLAY_PATH: &str = "/tmp/prom_argus_overlay.json";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArgusWindow {
    pub class: String,
    pub title: String,
    pub workspace: i64,
    pub at: [i32; 2],
    pub size: [i32; 2],
    pub focused: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArgusObservation {
    pub ts_ms: u64,
    pub capabilities: BackendCapabilities,
    pub ui_socket: String,
    pub ui_snapshot: Option<UiSnapshot>,
    pub active_window: Option<ArgusWindow>,
    pub windows: Vec<ArgusWindow>,
    pub cursor: Option<[i32; 2]>,
    pub state_hash: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArgusOverlayCue {
    pub ts_ms: u64,
    pub active: bool,
    pub mode: String,
    pub label: String,
    pub bounds: Option<[i32; 4]>,
    pub cursor: Option<[i32; 2]>,
    pub action: Option<String>,
}

/// Write an Argus visual overlay cue atomically to `/tmp/prom_argus_overlay.json` (or `path`).
pub fn write_argus_overlay_cue_to(path: &Path, cue: &ArgusOverlayCue) {
    atomic_write_json(path, cue);
}

/// Write an Argus visual overlay cue to the default path and optionally emit a Hyprland OSD toast.
pub fn emit_argus_cue(cue: &ArgusOverlayCue, notify_desktop: bool) {
    write_argus_overlay_cue_to(Path::new(DEFAULT_ARGUS_OVERLAY_PATH), cue);
    if notify_desktop && cue.active && !cue.label.trim().is_empty() {
        push_osd_toast(&format!("[Argus] {}", cue.label.trim()), 1800);
    }
}

/// Parse `"X, Y"` output from `hyprctl cursorpos` cleanly.
pub fn parse_hyprctl_cursorpos(raw: &str) -> Option<[i32; 2]> {
    let mut parts = raw.trim().split(',');
    let x = parts.next()?.trim().parse::<i32>().ok()?;
    let y = parts.next()?.trim().parse::<i32>().ok()?;
    Some([x, y])
}

/// Query current Hyprland cursor coordinates (`hyprctl cursorpos`), returning `None` off-Hyprland.
pub fn query_hyprland_cursor() -> Option<[i32; 2]> {
    if !crate::find_bin("hyprctl") {
        return None;
    }
    let out = Command::new("hyprctl").arg("cursorpos").output().ok()?;
    if !out.status.success() {
        return None;
    }
    parse_hyprctl_cursorpos(&String::from_utf8_lossy(&out.stdout))
}

fn parse_window_value(v: &serde_json::Value) -> Option<ArgusWindow> {
    let at_arr = v.get("at")?.as_array()?;
    let sz_arr = v.get("size")?.as_array()?;
    if at_arr.len() < 2 || sz_arr.len() < 2 {
        return None;
    }
    Some(ArgusWindow {
        class: v.get("class").and_then(|x| x.as_str()).unwrap_or("").to_string(),
        title: v.get("title").and_then(|x| x.as_str()).unwrap_or("").to_string(),
        workspace: v
            .pointer("/workspace/id")
            .and_then(|x| x.as_i64())
            .unwrap_or(0),
        at: [
            at_arr[0].as_i64().unwrap_or(0) as i32,
            at_arr[1].as_i64().unwrap_or(0) as i32,
        ],
        size: [
            sz_arr[0].as_i64().unwrap_or(0) as i32,
            sz_arr[1].as_i64().unwrap_or(0) as i32,
        ],
        focused: v.get("focusHistoryID").and_then(|x| x.as_i64()) == Some(0),
    })
}

/// Parse Hyprland window array JSON into compact `ArgusWindow` entries.
pub fn parse_hyprland_windows(val: &serde_json::Value, limit: usize) -> Vec<ArgusWindow> {
    val.as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(parse_window_value)
                .take(limit)
                .collect()
        })
        .unwrap_or_default()
}

/// Compute a fast FNV-1a sampled fingerprint over an RGB pixel buffer (`step` pixel stride).
pub fn fingerprint_rgb_bytes(rgb: &[u8], stride_px: usize) -> u64 {
    let step = stride_px.max(1) * 3;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0usize;
    while i + 2 < rgb.len() {
        for b in [rgb[i], rgb[i + 1], rgb[i + 2]] {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        i += step;
    }
    h
}

/// Compute a deterministic state fingerprint across UI nodes and desktop windows (ignoring timestamps).
pub fn compute_observation_hash(
    ui: Option<&UiSnapshot>,
    windows: &[ArgusWindow],
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |hash: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *hash ^= b as u64;
            *hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        *hash ^= 0xff;
        *hash = hash.wrapping_mul(0x0100_0000_01b3);
    };
    if let Some(u) = ui {
        mix(&mut h, u.surface.as_bytes());
        mix(&mut h, u.layout.as_bytes());
        mix(&mut h, u.active_tab.as_bytes());
        mix(&mut h, u.activity.as_bytes());
        for n in &u.nodes {
            mix(&mut h, n.id.as_bytes());
            mix(&mut h, n.value.as_deref().unwrap_or("").as_bytes());
            mix(&mut h, if n.focused { b"1" } else { b"0" });
        }
    }
    for w in windows {
        mix(&mut h, w.class.as_bytes());
        mix(&mut h, w.title.as_bytes());
        mix(&mut h, if w.focused { b"1" } else { b"0" });
        for coord in [w.at[0], w.at[1], w.size[0], w.size[1]] {
            mix(&mut h, &coord.to_le_bytes());
        }
    }
    h
}

/// Capture one unified Argus observation from Prometheus live UI IPC + Hyprland desktop state.
pub fn capture_argus_observation() -> ArgusObservation {
    let caps = detect_capabilities();
    let sock = default_ui_socket_path();

    #[cfg(unix)]
    let ui_snapshot = crate::request_ui_ipc(&sock, &crate::UiIpcRequest::GetSnapshot)
        .ok()
        .filter(|r| r.ok)
        .map(|r| r.snapshot)
        .or_else(|| read_ui_snapshot().ok());
    #[cfg(not(unix))]
    let ui_snapshot = read_ui_snapshot().ok();

    let windows = query_hyprland_windows()
        .map(|v| parse_hyprland_windows(&v, 24))
        .unwrap_or_default();
    let active_window = windows.iter().find(|w| w.focused).cloned();
    let cursor = query_hyprland_cursor();
    let state_hash = compute_observation_hash(ui_snapshot.as_ref(), &windows);

    ArgusObservation {
        ts_ms: now_unix_ms(),
        capabilities: caps,
        ui_socket: sock.display().to_string(),
        ui_snapshot,
        active_window,
        windows,
        cursor,
        state_hash,
    }
}

/// Resolve `[x, y, w, h]` bounds for either a semantic Prometheus `UiNode` or a Hyprland window target.
pub fn resolve_target_bounds(obs: &ArgusObservation, target: &str) -> Option<[i32; 4]> {
    let q = target.trim().to_ascii_lowercase();
    if q.is_empty() {
        return None;
    }
    if let Some(ui) = &obs.ui_snapshot {
        for n in &ui.nodes {
            if n.id.eq_ignore_ascii_case(&q) || n.label.to_ascii_lowercase().contains(&q) {
                return Some([
                    n.bounds[0] as i32,
                    n.bounds[1] as i32,
                    n.bounds[2] as i32,
                    n.bounds[3] as i32,
                ]);
            }
        }
    }
    for w in &obs.windows {
        if w.class.eq_ignore_ascii_case(&q)
            || w.title.to_ascii_lowercase().contains(&q)
            || w.class.to_ascii_lowercase().contains(&q)
        {
            return Some([w.at[0], w.at[1], w.size[0], w.size[1]]);
        }
    }
    None
}

/// Focused, low-token system prompt for `prom argus` voice/UI/desktop turns.
pub fn argus_system_prompt() -> &'static str {
    "You are Argus, Prometheus's live voice, UI, and desktop controller.\n\
    Rules:\n\
    1. If the user's utterance is conversational, a greeting, or a mic check, reply in 1 short sentence with ZERO tool calls.\n\
    2. NEVER touch unrelated UI nodes (like viewport shaders or tabs) unless explicitly asked.\n\
    3. For Prometheus UI actions via `cua_act`, pass `action_json` with `{\"op\":\"focus|activate|set_value|set_shader\",\"id\":\"<node_id>\",...}`.\n\
    4. For opening/launching desktop apps or websites via `cua_act`, pass `action_json` with `{\"action\":\"launch\",\"target\":\"<installed_app_or_url>\"}` (use key `target`, NOT `window`, and NEVER `web_search` for app names).\n\
    5. Answer briefly once done."
}

/// Format an `ArgusObservation` + user goal into a compact, token-efficient agent prompt.
pub fn build_argus_prompt_context(obs: &ArgusObservation, goal: &str) -> String {
    let apps = crate::detect_installed_apps();
    let app_summary: Vec<String> = apps
        .desktop_apps
        .iter()
        .take(20)
        .map(|a| format!("{}={}", a.name, a.exec))
        .collect();
    let mut lines = vec![
        format!("ARGUS WATCHER GOAL: {}", goal.trim()),
        format!(
            "Capabilities: session={:?} capture={:?} windows={:?} input={:?}",
            obs.capabilities.session,
            obs.capabilities.capture_tool,
            obs.capabilities.window_tool,
            obs.capabilities.input_tool
        ),
        format!(
            "Installed apps: default_browser={:?} browsers={:?} password_manager={:?} terminal={:?} desktop=[{}]",
            apps.default_browser,
            apps.browsers,
            apps.password_manager,
            apps.terminal,
            app_summary.join(", ")
        ),
    ];
    if let Some(cur) = obs.cursor {
        lines.push(format!("Cursor: [{}, {}]", cur[0], cur[1]));
    }
    if let Some(ui) = &obs.ui_snapshot {
        lines.push(format!(
            "Prometheus UI (socket={}, surface={}, layout={}, tab={}, activity={}):",
            obs.ui_socket, ui.surface, ui.layout, ui.active_tab, ui.activity
        ));
        for n in &ui.nodes {
            lines.push(format!(
                "  - id={} kind={:?} label=\"{}\" focused={} value={:?} bounds={:?} actions={:?}",
                n.id, n.kind, n.label, n.focused, n.value, n.bounds, n.actions
            ));
        }
    } else {
        lines.push(format!("Prometheus UI: offline (socket={})", obs.ui_socket));
    }
    if obs.windows.is_empty() {
        lines.push("Desktop windows: none detected".to_string());
    } else {
        lines.push("Desktop windows:".to_string());
        for w in obs.windows.iter().take(12) {
            lines.push(format!(
                "  - class=\"{}\" title=\"{}\" ws={} focused={} at={:?} size={:?}",
                w.class, w.title, w.workspace, w.focused, w.at, w.size
            ));
        }
    }
    lines.push(
        "Use `cua_act` with {\"op\":...} for Prometheus UI nodes, or {\"action\":...} for Hyprland desktop control; use `cua_inspect` if state changes."
            .to_string(),
    );
    lines.join("\n")
}

/// Stateful desktop/UI change watcher for continuous `prom argus --watch` loops.
#[derive(Debug, Default)]
pub struct ArgusWatcher {
    pub prev_hash: Option<u64>,
    pub polls: usize,
    pub changes_seen: usize,
}

impl ArgusWatcher {
    pub fn new() -> Self {
        Self::default()
    }

    /// Observe current state and report `(observation, changed_since_last_poll)`.
    pub fn observe_step(&mut self) -> (ArgusObservation, bool) {
        let obs = capture_argus_observation();
        let changed = self.check_hash(obs.state_hash);
        (obs, changed)
    }

    /// Track hash delta deterministically (also testable directly without desktop fixtures).
    pub fn check_hash(&mut self, hash: u64) -> bool {
        self.polls += 1;
        let changed = self.prev_hash.is_none_or(|p| p != hash);
        if changed {
            self.changes_seen += 1;
        }
        self.prev_hash = Some(hash);
        changed
    }
}
