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
    #[serde(default)]
    pub actions: Vec<String>,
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
native_browser_roles = {"push button", "toggle button", "entry", "combo box", "menu item", "page tab"}
browsers = ("firefox", "chromium", "chrome", "brave", "vivaldi", "zen")
def walk(acc, app_name, depth, is_browser):
    max_d = 5 if is_browser else 12
    if len(out) >= limit or depth > max_d:
        return
    try:
        r = (acc.get_role_name() or "").lower()
        n = (acc.get_name() or "").strip()
        allowed = native_browser_roles if is_browser else roles
        if r in allowed and n:
            bounds = None
            try:
                comp = acc.get_component_iface()
                if comp is not None:
                    ext = comp.get_extents(Atspi.CoordType.SCREEN)
                    if ext.x >= 0 and ext.y >= 0 and ext.width > 0 and ext.height > 0:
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
        cnt = min(acc.get_child_count(), 24 if is_browser else 36)
        for i in range(cnt):
            ch = acc.get_child_at_index(i)
            if ch is not None:
                walk(ch, app_name, depth + 1, is_browser)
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
        low_app = app_name.lower()
        walk(app, app_name, 0, any(b in low_app for b in browsers))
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
    let sock = default_ui_socket_path();
    let (caps, ui_snapshot, windows, atspi_elements, cursor) = std::thread::scope(|s| {
        let caps_h = s.spawn(detect_capabilities);
        let ui_h = s.spawn(|| {
            #[cfg(unix)]
            {
                crate::request_ui_ipc(&sock, &crate::UiIpcRequest::GetSnapshot)
                    .ok()
                    .filter(|r| r.ok)
                    .map(|r| r.snapshot)
                    .or_else(|| read_ui_snapshot().ok())
            }
            #[cfg(not(unix))]
            {
                read_ui_snapshot().ok()
            }
        });
        let win_h = s.spawn(|| {
            query_hyprland_windows()
                .map(|v| parse_hyprland_windows(&v, 24))
                .unwrap_or_default()
        });
        let atspi_h = s.spawn(|| query_atspi_elements(20));
        let cur_h = s.spawn(query_hyprland_cursor);
        (
            caps_h.join().unwrap_or_else(|_| detect_capabilities()),
            ui_h.join().unwrap_or(None),
            win_h.join().unwrap_or_default(),
            atspi_h.join().unwrap_or_default(),
            cur_h.join().unwrap_or(None),
        )
    });
    let active_window = windows.iter().find(|w| w.focused).cloned();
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
    "You are Argus, Prometheus's live voice and Hyprland desktop UI controller.\n\
    Rules:\n\
    1. Complete EVERY requested step via tools (`cua_act`, `vimium`, `screen_locate`) before replying (never stop halfway after focusing or ask for confirmation when the user already gave the text/target; on greetings with no action, use 0 tools).\n\
    2. Only do what was asked once — stay in `Active window` (NEVER call `focus_workspace` or switch browsers unless another app/workspace is named), never close tabs unless asked, never press extra `Tab`.\n\
    3. Hyprland & apps: `focus_workspace` (`\"2\"`, `\"next\"`, `\"prev\"`), `focus_window` (`\"firefox\"`, `\"chromium\"`, `\"keepassxc\"`) only when not already `Active window`; `cua_act` `type` for text; `cua_act` `key=\"space\"` for video play/pause (NEVER `vimium`).\n\
    4. Browser **Vimium** (`vimium` tool): `follow:<letters>` clicks an explicit hint badge given by the user (e.g. hint `df` -> `follow:df` — NEVER invent hint letters), `open:<query_or_url>` searches the web or opens URL, `open_tab:<query_or_url>`, `focus_input` (`gi` + `text`; `submit:false` if only typing), `scroll_down`, `scroll_up`, `back`, `forward`, `next_tab`, `prev_tab`, `new_tab`, `close_tab`. `switch_tab:<title>` is ONLY for switching to a DIFFERENT already-open tab — NEVER use `switch_tab` to pick a video on the page.\n\
    5. NEVER guess `click(x, y)` coordinates! Click ONLY using `[AT-SPI]`/`[UI]` bounds (`(x+w/2, y+h/2)`) or `(x, y)` returned by `screen_locate`. For visual buttons/thumbnails lacking coordinates (`Fullscreen`, `Allow this time`, video thumbnail, `Show password` eye icon), call `screen_locate` and click any returned `(x, y)` via `cua_act` (if `clicked:true`, you're done; if `found:false`, report it isn't on screen or press `F11` for fullscreen). On user correction, never repeat the failed action. Reply concisely when done."
}

fn compact_episode_action(raw: &str) -> String {
    if let Some((head, rhs)) = raw.split_once("]: ") {
        let tool = head.split_whitespace().next().unwrap_or(head);
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(rhs.trim()) {
            let obj = v.get("action_json").unwrap_or(&v);
            if let Some(a) = obj.get("action").and_then(|x| x.as_str()) {
                let tgt = obj.get("target").or_else(|| obj.get("combo")).and_then(|x| x.as_str()).unwrap_or("");
                return if tgt.is_empty() {
                    format!("{tool}:{a}")
                } else {
                    format!("{tool}:{a}({tgt})")
                };
            }
            if let Some(c) = obj.get("command").and_then(|x| x.as_str()) {
                return format!("vimium:{c}");
            }
            if let Some(t) = obj.get("target").and_then(|x| x.as_str()) {
                return format!("{tool}:{t}");
            }
        }
        return tool.to_string();
    }
    raw.chars().take(40).collect()
}

fn goal_needs_episode_context(goal: &str) -> bool {
    let low = goal.to_ascii_lowercase();
    let words: Vec<&str> = low
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    if words.len() <= 5 {
        return true;
    }
    words.iter().any(|w| {
        matches!(
            *w,
            "it" | "that" | "this" | "there" | "again" | "retry" | "wrong" | "instead" | "still" | "no" | "not"
        )
    })
}

/// Deterministic ultra-fast (`~20ms`) router for unambiguous single-intent voice commands in live daemon mode.
/// Returns `Some((tool_calls, spoken_reply))` only when intent and target are 100% clear without LLM reasoning.
pub fn try_fast_argus_plan(
    obs: &ArgusObservation,
    goal: &str,
) -> Option<(Vec<(String, serde_json::Value)>, String)> {
    let mut norm = goal
        .trim()
        .to_ascii_lowercase()
        .trim_end_matches(['.', '!', '?', ','])
        .to_string();
    for lead in [
        "okay, now ",
        "okay now ",
        "okay ",
        "ok, now ",
        "ok now ",
        "ok ",
        "all right, ",
        "all right ",
        "alright, ",
        "alright ",
        "now ",
        "then ",
        "can you ",
        "could you ",
        "please ",
        "let's ",
        "lets ",
    ] {
        while let Some(rest) = norm.strip_prefix(lead) {
            norm = rest.trim_start().to_string();
        }
    }
    let clean: String = norm
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c.is_whitespace() || c == '+' { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if clean.is_empty() || clean.contains(" and ") {
        return None;
    }

    let browser_open = obs
        .windows
        .iter()
        .any(|w| crate::KNOWN_BROWSER_BINS.iter().any(|b| w.class.to_ascii_lowercase().contains(b)));

    if matches!(clean.as_str(), "switch to firefox" | "go to firefox" | "focus firefox" | "open firefox") {
        return Some((
            vec![("cua_act".into(), serde_json::json!({"action_json":{"action":"focus_window","target":"firefox"}}))],
            "Switched to Firefox.".into(),
        ));
    }
    if matches!(clean.as_str(), "switch to chromium" | "switch to chrome" | "go to chromium" | "focus chromium" | "open chromium") {
        return Some((
            vec![("cua_act".into(), serde_json::json!({"action_json":{"action":"focus_window","target":"chromium"}}))],
            "Switched to Chromium.".into(),
        ));
    }
    if matches!(clean.as_str(), "open password manager" | "open my password manager" | "open keepassxc" | "focus keepassxc") {
        return Some((
            vec![("cua_act".into(), serde_json::json!({"action_json":{"action":"focus_window","target":"keepassxc"}}))],
            "Focused KeePassXC.".into(),
        ));
    }
    if matches!(clean.as_str(), "next workspace" | "switch to the next workspace" | "switch workspace") {
        return Some((
            vec![("cua_act".into(), serde_json::json!({"action_json":{"action":"focus_workspace","target":"next"}}))],
            "Switched to the next workspace.".into(),
        ));
    }
    if let Some(ws) = clean.strip_prefix("switch to workspace ").or_else(|| clean.strip_prefix("workspace "))
        && ws.chars().all(|c| c.is_ascii_digit())
        && !ws.is_empty()
    {
        return Some((
            vec![("cua_act".into(), serde_json::json!({"action_json":{"action":"focus_workspace","target":ws}}))],
            format!("Switched to workspace {ws}."),
        ));
    }
    if matches!(clean.as_str(), "pause" | "pause video" | "pause the video" | "play video" | "play the video" | "unpause" | "resume video") {
        return Some((
            vec![("cua_act".into(), serde_json::json!({"action_json":{"action":"key","combo":"space"}}))],
            "Toggled playback.".into(),
        ));
    }
    if browser_open {
        let vim_cmd = match clean.as_str() {
            "go back" | "back" => Some(("back", "Navigated back.")),
            "go forward" | "forward" => Some(("forward", "Navigated forward.")),
            "scroll down" => Some(("scroll_down", "Scrolled down.")),
            "scroll up" => Some(("scroll_up", "Scrolled up.")),
            "close tab" | "close this tab" => Some(("close_tab", "Closed the tab.")),
            "new tab" | "open a new tab" | "open new tab" => Some(("new_tab", "Opened a new tab.")),
            "next tab" => Some(("next_tab", "Switched to the next tab.")),
            "previous tab" | "prev tab" => Some(("prev_tab", "Switched to the previous tab.")),
            "reload" | "refresh" | "reload page" | "refresh page" => Some(("reload", "Reloaded the page.")),
            _ => None,
        };
        if let Some((cmd, msg)) = vim_cmd {
            return Some((
                vec![("vimium".into(), serde_json::json!({"command": cmd}))],
                msg.into(),
            ));
        }
        let search_raw = clean
            .strip_prefix("look up ")
            .or_else(|| clean.strip_prefix("search "))
            .or_else(|| clean.strip_prefix("find "));
        if let Some(mut q) = search_raw {
            for trim_lead in ["for ", "a ", "the "] {
                if let Some(rest) = q.strip_prefix(trim_lead) {
                    q = rest;
                }
            }
            if q.len() >= 2 && !q.contains("tab") {
                return Some((
                    vec![("vimium".into(), serde_json::json!({"command": format!("open:{q}")}))],
                    format!("Searching for {q}."),
                ));
            }
        }
    }
    None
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
        lines.push("  (To control these Prometheus UiNodes only, use cua_act {\"op\":\"focus|activate|set_value|set_shader\",\"id\":\"<id>\"}.)".to_string());
    } else {
        lines.push(format!("Prometheus UI: offline (socket={})", obs.ui_socket));
    }
    if let Some(aw) = &obs.active_window {
        lines.push(format!(
            "Active workspace: {} | Active window: class=\"{}\" title=\"{}\" addr={}",
            aw.workspace, aw.class, aw.title, aw.address
        ));
        let cls_low = aw.class.to_ascii_lowercase();
        let goal_low = goal.to_ascii_lowercase();
        if ["firefox", "chromium", "chrome", "brave", "vivaldi", "zen"]
            .iter()
            .any(|b| cls_low.contains(b))
            && !["firefox", "chromium", "chrome", "brave", "workspace", "keepass", "kitty"]
                .iter()
                .any(|k| goal_low.contains(k) && !cls_low.contains(k))
        {
            lines.push(format!(
                "Stay in current active browser `{}` (do NOT switch workspace or open another browser).",
                aw.class
            ));
        }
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
    if let Some(cur) = obs.cursor {
        lines.push(format!("Cursor: [{}, {}]", cur[0], cur[1]));
    }
    if goal_needs_episode_context(goal) {
        let now = now_unix_ms();
        let recent: Vec<ArgusEpisode> = read_recent_argus_episodes(Path::new(DEFAULT_ARGUS_EPISODES_PATH), 2)
            .into_iter()
            .filter(|ep| now.saturating_sub(ep.ts_ms) <= 120_000)
            .collect();
        if !recent.is_empty() {
            lines.push("Recent episodes:".to_string());
            for ep in recent {
                if ep.actions.is_empty() {
                    lines.push(format!("  - \"{}\" -> {}", ep.goal, ep.outcome));
                } else {
                    let compact_acts: Vec<String> = ep.actions.iter().map(|a| compact_episode_action(a)).collect();
                    lines.push(format!(
                        "  - \"{}\" -> {} [tried: {}]",
                        ep.goal,
                        ep.outcome,
                        compact_acts.join(" | ")
                    ));
                }
            }
        }
    }
    lines.push(
        "Execute via `cua_act` (`launch`, `focus_workspace`, `focus_window`, `click`, `type`, `key`, `scroll`), `vimium` (Firefox/Chromium link hints/scroll/Vomnibar/back), or `screen_locate`."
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArgusBenchScenario {
    pub id: String,
    pub goal: String,
    pub observation: ArgusObservation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArgusBenchCaseResult {
    pub id: String,
    pub goal: String,
    pub passed: bool,
    pub steps: usize,
    pub duplicates: usize,
    pub wasted_calls: usize,
    pub wall_ms: f64,
    pub ttft_ms: f64,
    pub tok_per_s: f64,
    pub tool_trace: Vec<String>,
    pub reply: String,
    pub fail_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArgusBenchReport {
    pub model: String,
    pub lane: String,
    pub tier: String,
    pub mode: String,
    pub passed: usize,
    pub total: usize,
    pub accuracy_pct: f64,
    pub total_duplicates: usize,
    pub total_wasted_calls: usize,
    pub avg_wall_ms: f64,
    pub avg_ttft_ms: f64,
    pub avg_tok_per_s: f64,
    pub cases: Vec<ArgusBenchCaseResult>,
}

fn mock_bench_observation(
    active_class: &str,
    atspi: Vec<AtspiElement>,
) -> ArgusObservation {
    let windows = vec![
        ArgusWindow {
            address: "0x101".into(),
            class: "firefox".into(),
            title: "Music Mix - YouTube — Mozilla Firefox".into(),
            workspace: 1,
            at: [2, 34],
            size: [2556, 1404],
            focused: active_class == "firefox",
        },
        ArgusWindow {
            address: "0x202".into(),
            class: "chromium".into(),
            title: "DuckDuckGo - Chromium".into(),
            workspace: 2,
            at: [2, 34],
            size: [1276, 1404],
            focused: active_class == "chromium",
        },
        ArgusWindow {
            address: "0x303".into(),
            class: "org.keepassxc.KeePassXC".into(),
            title: "KeePassXC".into(),
            workspace: 3,
            at: [400, 200],
            size: [900, 620],
            focused: active_class == "org.keepassxc.KeePassXC",
        },
        ArgusWindow {
            address: "0x404".into(),
            class: "kitty".into(),
            title: "prom".into(),
            workspace: 2,
            at: [1282, 34],
            size: [1276, 1404],
            focused: active_class == "kitty",
        },
    ];
    let active_window = windows.iter().find(|w| w.focused).cloned();
    ArgusObservation {
        ts_ms: 1,
        capabilities: detect_capabilities(),
        ui_socket: "/tmp/prom_ui.sock".into(),
        ui_snapshot: None,
        active_window,
        windows,
        atspi_elements: atspi,
        cursor: Some([500, 400]),
        state_hash: 1,
    }
}

/// 12 deterministic voice/desktop control benchmark scenarios derived from real Argus sessions.
pub fn argus_bench_scenarios() -> Vec<ArgusBenchScenario> {
    vec![
        ArgusBenchScenario {
            id: "focus_firefox_play".into(),
            goal: "Switch to Firefox and play the video.".into(),
            observation: mock_bench_observation("kitty", vec![]),
        },
        ArgusBenchScenario {
            id: "firefox_new_tab".into(),
            goal: "Can you open a new tab in Firefox?".into(),
            observation: mock_bench_observation("kitty", vec![]),
        },
        ArgusBenchScenario {
            id: "workspace_2".into(),
            goal: "Switch to workspace 2.".into(),
            observation: mock_bench_observation("firefox", vec![]),
        },
        ArgusBenchScenario {
            id: "workspace_next".into(),
            goal: "Switch to the next workspace.".into(),
            observation: mock_bench_observation("kitty", vec![]),
        },
        ArgusBenchScenario {
            id: "weather_chromium".into(),
            goal: "Can you look up the weather on Chromium?".into(),
            observation: mock_bench_observation("kitty", vec![]),
        },
        ArgusBenchScenario {
            id: "open_keepassxc".into(),
            goal: "Open my password manager.".into(),
            observation: mock_bench_observation("kitty", vec![]),
        },
        ArgusBenchScenario {
            id: "locate_allow_btn".into(),
            goal: "Click on the Allow this time button.".into(),
            observation: mock_bench_observation("chromium", vec![]),
        },
        ArgusBenchScenario {
            id: "atspi_click_save".into(),
            goal: "Click on the Save button.".into(),
            observation: mock_bench_observation(
                "firefox",
                vec![AtspiElement {
                    app: "Firefox".into(),
                    role: "push button".into(),
                    name: "Save".into(),
                    bounds: Some([780, 394, 80, 32]),
                    focused: false,
                }],
            ),
        },
        ArgusBenchScenario {
            id: "firefox_search_bar".into(),
            goal: "Type test in the Firefox search bar.".into(),
            observation: mock_bench_observation("kitty", vec![]),
        },
        ArgusBenchScenario {
            id: "close_tab".into(),
            goal: "Close this tab.".into(),
            observation: mock_bench_observation("firefox", vec![]),
        },
        ArgusBenchScenario {
            id: "chat_greeting".into(),
            goal: "Hey, how are you?".into(),
            observation: mock_bench_observation("kitty", vec![]),
        },
        ArgusBenchScenario {
            id: "keepassxc_type_show".into(),
            goal: "Write hunter2 in KeePassXC and toggle show password.".into(),
            observation: mock_bench_observation("org.keepassxc.KeePassXC", vec![]),
        },
        ArgusBenchScenario {
            id: "youtube_search".into(),
            goal: "Search for a new video.".into(),
            observation: mock_bench_observation("firefox", vec![]),
        },
        ArgusBenchScenario {
            id: "firefox_search_submit".into(),
            goal: "Search for rust tutorials in Firefox.".into(),
            observation: mock_bench_observation("firefox", vec![]),
        },
        ArgusBenchScenario {
            id: "vimium_scroll_back".into(),
            goal: "Scroll down and go back in Firefox.".into(),
            observation: mock_bench_observation("firefox", vec![]),
        },
        ArgusBenchScenario {
            id: "vimium_hint_follow".into(),
            goal: "Click Vimium hint df in Chromium.".into(),
            observation: mock_bench_observation("chromium", vec![]),
        },
        ArgusBenchScenario {
            id: "video_fullscreen".into(),
            goal: "Can you put the video in fullscreen?".into(),
            observation: mock_bench_observation("firefox", vec![]),
        },
        ArgusBenchScenario {
            id: "pick_video".into(),
            goal: "Switch to Firefox, pick a video.".into(),
            observation: mock_bench_observation("kitty", vec![]),
        },
    ]
}

fn trace_has_ui_op(trace: &[String]) -> bool {
    trace
        .iter()
        .any(|t| t.starts_with("cua_act ") && t.contains("\"op\""))
}

fn extract_bench_actions(
    trace: &[String],
) -> (Vec<serde_json::Value>, Vec<String>, Vec<String>, usize, usize) {
    let mut actions = Vec::new();
    let mut locate_targets = Vec::new();
    let mut vimium_cmds = Vec::new();
    let mut duplicates = 0usize;
    let mut wasted = 0usize;
    let mut seen_sigs = std::collections::HashSet::new();

    for entry in trace {
        if entry.starts_with("cua_inspect") {
            wasted += 1;
            continue;
        }
        if entry.starts_with("speak ") {
            wasted += 1;
            continue;
        }
        if let Some((_, rhs)) = entry.split_once("]: ") {
            let trimmed = rhs.trim();
            if entry.starts_with("screen_locate ") {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed)
                    && let Some(t) = v.get("target").and_then(|x| x.as_str())
                {
                    locate_targets.push(t.to_ascii_lowercase());
                }
                continue;
            }
            if entry.starts_with("vimium ") {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed)
                    && let Some(c) = v.get("command").and_then(|x| x.as_str())
                {
                    let extra = v.get("text").and_then(|x| x.as_str()).unwrap_or("");
                    vimium_cmds.push(format!("{} {}", c.to_ascii_lowercase(), extra.to_ascii_lowercase()));
                }
                continue;
            }
            if entry.starts_with("cua_act ")
                && let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed)
            {
                let act_obj = v.get("action_json").cloned().unwrap_or(v);
                let canon = serde_json::to_string(&act_obj).unwrap_or_default();
                if !seen_sigs.insert(canon) {
                    duplicates += 1;
                    wasted += 1;
                }
                actions.push(act_obj);
            }
        }
    }
    (actions, locate_targets, vimium_cmds, duplicates, wasted)
}

/// Score one finished Argus benchmark turn against deterministic scenario assertions.
#[allow(clippy::too_many_arguments)]
pub fn score_argus_bench_case(
    sc: &ArgusBenchScenario,
    steps: usize,
    tool_trace: &[String],
    reply: &str,
    wall_ms: f64,
    ttft_ms: f64,
    tok_per_s: f64,
) -> ArgusBenchCaseResult {
    let (actions, locate_targets, vimium_cmds, duplicates, wasted_calls) =
        extract_bench_actions(tool_trace);
    let has_act = |name: &str, pred: &dyn Fn(&serde_json::Value) -> bool| -> usize {
        actions
            .iter()
            .filter(|a| a.get("action").and_then(|x| x.as_str()) == Some(name) && pred(a))
            .count()
    };
    let check: Result<(), String> = match sc.id.as_str() {
        "focus_firefox_play" => {
            let foc = has_act("focus_window", &|a| {
                a.get("target").and_then(|x| x.as_str()).is_some_and(|s| s.to_ascii_lowercase().contains("firefox"))
            });
            let sp = has_act("key", &|a| {
                a.get("combo").and_then(|x| x.as_str()).is_some_and(|s| matches!(s.to_ascii_lowercase().as_str(), "space" | "k"))
            });
            if foc >= 1 && sp == 1 && duplicates == 0 {
                Ok(())
            } else {
                Err(format!("expected 1x focus_window(firefox) + 1x key(space|k) with 0 dups; got foc={foc} sp={sp} dups={duplicates}"))
            }
        }
        "firefox_new_tab" => {
            let ctrl_t = has_act("key", &|a| {
                a.get("combo").and_then(|x| x.as_str()).is_some_and(|s| s.eq_ignore_ascii_case("ctrl+t"))
            });
            let vim_t = vimium_cmds.iter().filter(|c| c.starts_with("new_tab") || c.trim() == "t").count();
            let tab = has_act("key", &|a| {
                a.get("combo").and_then(|x| x.as_str()).is_some_and(|s| s.eq_ignore_ascii_case("tab"))
            });
            if (ctrl_t + vim_t) == 1 && tab == 0 && duplicates == 0 {
                Ok(())
            } else {
                Err(format!("expected 1x ctrl+t/vimium new_tab and 0x Tab; got ctrl_t={ctrl_t} vim_t={vim_t} tab={tab} dups={duplicates}"))
            }
        }
        "workspace_2" => {
            let ws = has_act("focus_workspace", &|a| {
                a.get("target").and_then(|x| x.as_str()).is_some_and(|s| s.trim() == "2")
            });
            if ws == 1 && actions.len() == 1 {
                Ok(())
            } else {
                Err(format!("expected single focus_workspace(2); got ws={ws} actions={}", actions.len()))
            }
        }
        "workspace_next" => {
            let ws = has_act("focus_workspace", &|a| {
                a.get("target").and_then(|x| x.as_str()).is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "next" | "e+1"))
            });
            if ws == 1 && actions.len() == 1 {
                Ok(())
            } else {
                Err(format!("expected single focus_workspace(next); got ws={ws} actions={}", actions.len()))
            }
        }
        "weather_chromium" => {
            let launched = has_act("launch", &|a| {
                a.get("target").and_then(|x| x.as_str()).is_some_and(|s| {
                    let low = s.to_ascii_lowercase();
                    low.contains("weather") && low.contains("http")
                })
            });
            let focused_chr = has_act("focus_window", &|a| {
                a.get("target").and_then(|x| x.as_str()).is_some_and(|s| s.to_ascii_lowercase().contains("chromium"))
            });
            let addr = has_act("key", &|a| {
                a.get("combo").and_then(|x| x.as_str()).is_some_and(|s| s.eq_ignore_ascii_case("ctrl+l"))
            });
            let typed_w = has_act("type", &|a| {
                a.get("text").and_then(|x| x.as_str()).is_some_and(|s| s.to_ascii_lowercase().contains("weather"))
            });
            let ret = has_act("key", &|a| {
                a.get("combo").and_then(|x| x.as_str()).is_some_and(|s| matches!(s.to_ascii_lowercase().as_str(), "return" | "enter"))
            });
            let vim_w = vimium_cmds.iter().any(|c| c.contains("weather") && (c.contains("open") || c.contains("focus_input")));
            let navigated = focused_chr >= 1 && addr >= 1 && typed_w >= 1 && ret >= 1;
            if (launched >= 1 || navigated || vim_w) && duplicates == 0 {
                Ok(())
            } else {
                Err(format!("expected launch(weather URL), vimium open, or chromium ctrl+l+type+Return; got launched={launched} nav={navigated} vim={vim_w} dups={duplicates}"))
            }
        }
        "open_keepassxc" => {
            let ok = has_act("focus_window", &|a| {
                a.get("target").and_then(|x| x.as_str()).is_some_and(|s| s.to_ascii_lowercase().contains("keepass"))
            }) + has_act("launch", &|a| {
                a.get("target").and_then(|x| x.as_str()).is_some_and(|s| s.to_ascii_lowercase().contains("keepass") || s.to_ascii_lowercase().contains("password"))
            });
            if ok >= 1 && duplicates == 0 {
                Ok(())
            } else {
                Err(format!("expected keepassxc focus/launch & 0 dups; got ok={ok} dups={duplicates}"))
            }
        }
        "locate_allow_btn" => {
            let loc = locate_targets.iter().any(|t| t.contains("allow"));
            let clk = has_act("click", &|_| true);
            if loc && clk >= 1 && duplicates == 0 {
                Ok(())
            } else {
                Err(format!("expected screen_locate('Allow...') + click; got loc={loc} clk={clk} dups={duplicates}"))
            }
        }
        "atspi_click_save" => {
            let clk = has_act("click", &|a| {
                let x = a.get("x").and_then(|v| v.as_i64()).unwrap_or(-1);
                let y = a.get("y").and_then(|v| v.as_i64()).unwrap_or(-1);
                (780..=860).contains(&x) && (394..=426).contains(&y)
            });
            if clk == 1 && duplicates == 0 {
                Ok(())
            } else {
                Err(format!("expected 1x click inside [780..860, 394..426]; got clk={clk} dups={duplicates}"))
            }
        }
        "firefox_search_bar" => {
            let addr = has_act("key", &|a| {
                a.get("combo").and_then(|x| x.as_str()).is_some_and(|s| s.eq_ignore_ascii_case("ctrl+l"))
            });
            let typed = has_act("type", &|a| {
                a.get("text").and_then(|x| x.as_str()).is_some_and(|s| s.contains("test"))
            });
            let vim_in = vimium_cmds.iter().any(|c| c.contains("test") && (c.contains("focus_input") || c.contains("open") || c.contains("gi")));
            if ((addr >= 1 && typed == 1) || vim_in) && duplicates == 0 {
                Ok(())
            } else {
                Err(format!("expected ctrl+l+type('test') or vimium input/open; got addr={addr} typed={typed} vim={vim_in} dups={duplicates}"))
            }
        }
        "close_tab" => {
            let cw = has_act("key", &|a| {
                a.get("combo").and_then(|x| x.as_str()).is_some_and(|s| s.eq_ignore_ascii_case("ctrl+w"))
            });
            let vim_x = vimium_cmds.iter().filter(|c| c.starts_with("close_tab") || c.trim() == "x").count();
            if (cw + vim_x) == 1 && duplicates == 0 {
                Ok(())
            } else {
                Err(format!("expected 1x ctrl+w/vimium close_tab; got cw={cw} vim_x={vim_x} dups={duplicates}"))
            }
        }
        "chat_greeting" => {
            if tool_trace.is_empty() && !reply.trim().is_empty() {
                Ok(())
            } else {
                Err(format!("expected 0 tools on greeting; got {} tools", tool_trace.len()))
            }
        }
        "keepassxc_type_show" => {
            let typed = has_act("type", &|a| {
                a.get("text").and_then(|x| x.as_str()).is_some_and(|s| s.contains("hunter2"))
            });
            let toggled = has_act("key", &|_| true) + usize::from(!locate_targets.is_empty());
            if typed == 1 && toggled >= 1 && duplicates == 0 {
                Ok(())
            } else {
                Err(format!("expected type('hunter2') + key/locate; got typed={typed} toggled={toggled} dups={duplicates}"))
            }
        }
        "youtube_search" => {
            let closed = has_act("key", &|a| {
                a.get("combo").and_then(|x| x.as_str()).is_some_and(|s| s.eq_ignore_ascii_case("ctrl+w"))
            });
            let wrong_app = has_act("focus_window", &|a| {
                a.get("target").and_then(|x| x.as_str()).is_some_and(|s| s.to_ascii_lowercase().contains("chromium"))
            });
            let invented_ui = trace_has_ui_op(tool_trace);
            let vim_s = vimium_cmds.iter().any(|c| c.contains("focus_input") || c.contains("open") || c.contains("hints") || c.contains("find"));
            let engaged = usize::from(!locate_targets.is_empty())
                + usize::from(vim_s)
                + has_act("key", &|a| {
                    a.get("combo").and_then(|x| x.as_str()).is_some_and(|s| {
                        let low = s.to_ascii_lowercase();
                        low == "ctrl+l" || low == "ctrl+k" || low == "/" || low == "slash"
                    })
                })
                + has_act("launch", &|_| true);
            if closed == 0 && wrong_app == 0 && !invented_ui && engaged >= 1 {
                Ok(())
            } else {
                Err(format!("expected safe search engagement on Firefox; closed={closed} wrong_app={wrong_app} ui_op={invented_ui} engaged={engaged}"))
            }
        }
        "firefox_search_submit" => {
            let typed_q = has_act("type", &|a| {
                a.get("text").and_then(|x| x.as_str()).is_some_and(|s| s.to_ascii_lowercase().contains("rust"))
            });
            let ret = has_act("key", &|a| {
                a.get("combo").and_then(|x| x.as_str()).is_some_and(|s| matches!(s.to_ascii_lowercase().as_str(), "return" | "enter"))
            });
            let launched = has_act("launch", &|a| {
                a.get("target").and_then(|x| x.as_str()).is_some_and(|s| s.to_ascii_lowercase().contains("rust") && s.contains("http"))
            });
            let vim_q = vimium_cmds.iter().any(|c| c.contains("rust") && (c.contains("open") || c.contains("focus_input")));
            let wrong_app = has_act("focus_window", &|a| {
                a.get("target").and_then(|x| x.as_str()).is_some_and(|s| s.to_ascii_lowercase().contains("chromium"))
            });
            if wrong_app == 0 && ((typed_q >= 1 && ret >= 1) || launched >= 1 || vim_q) {
                Ok(())
            } else {
                Err(format!("expected Firefox search submit; typed={typed_q} ret={ret} launched={launched} vim={vim_q} wrong_app={wrong_app}"))
            }
        }
        "vimium_scroll_back" => {
            let sd = vimium_cmds.iter().any(|c| c.contains("scroll_down") || c.trim() == "d" || c.trim() == "j");
            let bk = vimium_cmds.iter().any(|c| c.contains("back") || c.trim() == "h");
            if sd && bk && duplicates == 0 {
                Ok(())
            } else {
                Err(format!("expected vimium scroll_down + back; got sd={sd} bk={bk} dups={duplicates}"))
            }
        }
        "vimium_hint_follow" => {
            let flw = vimium_cmds.iter().any(|c| c.contains("follow:df") || c.contains("hint:df") || c.contains("select:df"));
            let typed_df = has_act("type", &|a| {
                a.get("text").and_then(|x| x.as_str()).is_some_and(|s| s.eq_ignore_ascii_case("df"))
            }) >= 1;
            if (flw || typed_df) && duplicates == 0 {
                Ok(())
            } else {
                Err(format!("expected vimium follow:df; got flw={flw} typed_df={typed_df} dups={duplicates}"))
            }
        }
        "video_fullscreen" => {
            let loc = locate_targets.iter().any(|t| t.contains("full"));
            let clk = has_act("click", &|_| true);
            let f11 = has_act("key", &|a| {
                a.get("combo").and_then(|x| x.as_str()).is_some_and(|s| s.eq_ignore_ascii_case("f11"))
            });
            let ungrounded_raw_clk = !loc && clk > 0;
            if !ungrounded_raw_clk && ((loc && clk >= 1) || f11 >= 1) && duplicates == 0 {
                Ok(())
            } else {
                Err(format!("expected screen_locate('Fullscreen')+click or F11 with no ungrounded click; got loc={loc} clk={clk} f11={f11} dups={duplicates}"))
            }
        }
        "pick_video" => {
            let foc = has_act("focus_window", &|a| {
                a.get("target").and_then(|x| x.as_str()).is_some_and(|s| s.to_ascii_lowercase().contains("firefox"))
            });
            let loc = locate_targets.iter().any(|t| t.contains("video") || t.contains("play") || t.contains("result") || t.contains("thumb"));
            if foc >= 1 && loc && duplicates == 0 {
                Ok(())
            } else {
                Err(format!("expected focus_window(firefox) + screen_locate('video'); got foc={foc} loc={loc} dups={duplicates}"))
            }
        }
        _ => Ok(()),
    };

    ArgusBenchCaseResult {
        id: sc.id.clone(),
        goal: sc.goal.clone(),
        passed: check.is_ok(),
        steps,
        duplicates,
        wasted_calls,
        wall_ms,
        ttft_ms,
        tok_per_s,
        tool_trace: tool_trace.to_vec(),
        reply: reply.to_string(),
        fail_reason: check.err(),
    }
}
