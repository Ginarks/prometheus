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
pub const DEFAULT_ARGUS_EPISODES_PATH: &str = "/tmp/prom_argus_episodes.jsonl";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AtspiElement {
    pub app: String,
    pub role: String,
    pub name: String,
    pub bounds: Option<[i32; 4]>,
    pub focused: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArgusEpisode {
    pub ts_ms: u64,
    pub active_window: Option<String>,
    pub active_tab: Option<String>,
    pub goal: String,
    pub outcome: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArgusWindow {
    #[serde(default)]
    pub address: String,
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
    pub atspi_elements: Vec<AtspiElement>,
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
        address: v.get("address").and_then(|x| x.as_str()).unwrap_or("").to_string(),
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

/// Query interactive UI elements from desktop apps via AT-SPI2 (`gi.repository.Atspi`),
/// enabling `org.a11y.Status.IsEnabled` on the session bus and searching up to depth 12.
pub fn query_atspi_elements(max_elems: usize) -> Vec<AtspiElement> {
    if std::env::var_os("WAYLAND_DISPLAY").is_none() && std::env::var_os("DISPLAY").is_none() {
        return Vec::new();
    }
    let limit = max_elems.clamp(4, 48);
    let script = r#"import json, sys
limit = int(sys.argv[1])
try:
    import gi
    gi.require_version("Atspi", "2.0")
    from gi.repository import Atspi, Gio, GLib
    try:
        bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        bus.call_sync(
            "org.a11y.Bus",
            "/org/a11y/bus",
            "org.freedesktop.DBus.Properties",
            "Set",
            GLib.Variant("(ssv)", ("org.a11y.Status", "IsEnabled", GLib.Variant("b", True))),
            None,
            Gio.DBusCallFlags.NONE,
            500,
            None,
        )
    except Exception:
        pass
except Exception:
    print("[]")
    sys.exit(0)
desktop = Atspi.get_desktop(0)
out = []
roles = {"push button", "toggle button", "check box", "radio button", "text", "password text", "entry", "combo box", "link", "menu item", "page tab"}
def walk(acc, app_name, depth):
    if len(out) >= limit or depth > 12:
        return
    try:
        r = (acc.get_role_name() or "").lower()
        n = (acc.get_name() or "").strip()
        if r in roles and n:
            bounds = None
            try:
                comp = acc.get_component_iface()
                if comp is not None:
                    ext = comp.get_extents(Atspi.CoordType.SCREEN)
                    if ext.width > 0 and ext.height > 0:
                        bounds = [int(ext.x), int(ext.y), int(ext.width), int(ext.height)]
            except Exception:
                pass
            focused = False
            try:
                st = acc.get_state_set()
                focused = bool(st and st.contains(Atspi.StateType.FOCUSED))
            except Exception:
                pass
            if bounds is not None or focused:
                out.append({"app": app_name, "role": r, "name": n[:80], "bounds": bounds, "focused": focused})
        cnt = min(acc.get_child_count(), 36)
        for i in range(cnt):
            ch = acc.get_child_at_index(i)
            if ch is not None:
                walk(ch, app_name, depth + 1)
    except Exception:
        pass
for i in range(min(desktop.get_child_count(), 14)):
    if len(out) >= limit:
        break
    app = desktop.get_child_at_index(i)
    if app is None:
        continue
    app_name = ""
    try:
        app_name = (app.get_name() or "").strip()
    except Exception:
        pass
    if app_name:
        walk(app, app_name, 0)
print(json.dumps(out))"#;
    let Ok(out) = Command::new("python3")
        .args(["-c", script, &limit.to_string()])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    serde_json::from_slice(&out.stdout).unwrap_or_default()
}

/// Append a compact Screenpipe-style episodic event to `/tmp/prom_argus_episodes.jsonl` (capped at ~64 KB).
pub fn append_argus_episode(path: &Path, ep: &ArgusEpisode) {
    use std::io::Write;
    if let Ok(meta) = std::fs::metadata(path)
        && meta.len() > 65_536
        && let Ok(raw) = std::fs::read_to_string(path)
    {
        let tail: Vec<&str> = raw.lines().rev().take(25).collect::<Vec<_>>().into_iter().rev().collect();
        let _ = std::fs::write(path, format!("{}\n", tail.join("\n")));
    }
    if let Ok(line) = serde_json::to_string(ep)
        && let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path)
    {
        let _ = writeln!(f, "{line}");
    }
}

/// Read the last `limit` recorded `ArgusEpisode` entries.
pub fn read_recent_argus_episodes(path: &Path, limit: usize) -> Vec<ArgusEpisode> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    raw.lines()
        .rev()
        .take(limit)
        .filter_map(|l| serde_json::from_str::<ArgusEpisode>(l).ok())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect()
}

/// Capture one unified Argus observation from Prometheus live UI IPC + Hyprland desktop state + AT-SPI tree.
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
    let atspi_elements = query_atspi_elements(20);
    let cursor = query_hyprland_cursor();
    let state_hash = compute_observation_hash(ui_snapshot.as_ref(), &windows);

    ArgusObservation {
        ts_ms: now_unix_ms(),
        capabilities: caps,
        ui_socket: sock.display().to_string(),
        ui_snapshot,
        active_window,
        windows,
        atspi_elements,
        cursor,
        state_hash,
    }
}

/// Resolve `[x, y, w, h]` bounds for a semantic Prometheus `UiNode`, AT-SPI element, or Hyprland window target.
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
    for el in &obs.atspi_elements {
        if (el.name.to_ascii_lowercase().contains(&q) || el.app.eq_ignore_ascii_case(&q))
            && let Some(b) = el.bounds
        {
            return Some(b);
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
    "You are Argus, Prometheus's live voice, UI, and desktop controller (NOT a coding assistant).\n\
    Rules:\n\
    1. NEVER mention files, directories, git, or modifying code.\n\
    2. Act in 1 step whenever possible (`focus_window`, `focus_workspace`, `launch`, `click`, `type`, `key`). NEVER call `cua_inspect` after acting and NEVER re-focus a window that is already the `Active window`.\n\
    3. Use `cua_act` `{\"op\":\"focus|activate|set_value|set_shader\",\"id\":\"<ui_node_id>\"}` ONLY for Prometheus `UiNode` IDs (`pane.*`, `input.*`, `viewport.*`).\n\
    4. For Hyprland workspaces/apps: `focus_workspace` (`\"2\"`, `\"next\"`, `\"prev\"`) switches workspace; `focus_window` (`\"chromium\"`, `\"firefox\"`, `\"keepassxc\"`) focuses app + workspace. For web searches, call `launch` with `<browser> https://duckduckgo.com/?q=<query>`.\n\
    5. To click a UI button/popup whose coordinates are NOT under AT-SPI controls, call `screen_locate` with the button label first, then `click` those returned `(x, y)` coordinates (never guess window center). For typing/keys, call `type` or `key` (`Tab`, `space`, `Return`).\n\
    6. Do NOT call `speak` to narrate steps; simply return 1 short plain-English confirmation when done."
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
    if let Some(aw) = &obs.active_window {
        lines.push(format!(
            "Active workspace: {} | Active window: class=\"{}\" title=\"{}\" addr={}",
            aw.workspace, aw.class, aw.title, aw.address
        ));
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
    if !obs.atspi_elements.is_empty() {
        lines.push("AT-SPI UI controls (use center=[x,y] for click):".to_string());
        for el in obs.atspi_elements.iter().take(18) {
            let center = el
                .bounds
                .map(|b| format!("[{}, {}]", b[0] + b[2] / 2, b[1] + b[3] / 2))
                .unwrap_or_else(|| "none".into());
            lines.push(format!(
                "  - app=\"{}\" role={} name=\"{}\" center={center} focused={}",
                el.app, el.role, el.name, el.focused
            ));
        }
    }
    let recent = read_recent_argus_episodes(Path::new(DEFAULT_ARGUS_EPISODES_PATH), 3);
    if !recent.is_empty() {
        lines.push("Recent episodes:".to_string());
        for ep in recent {
            lines.push(format!("  - \"{}\" -> {}", ep.goal, ep.outcome));
        }
    }
    lines.push(
        "Execute via `cua_act` (`launch`, `focus_workspace`, `focus_window`, `click`, `type`, `key`, `scroll`) or `screen_locate` if AT-SPI controls are absent."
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
