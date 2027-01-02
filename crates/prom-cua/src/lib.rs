//! Operator/Skydive-style Computer-Use Agent primitives (`prom-cua`).
//!
//! Supports Linux Wayland/Hyprland (`grim`, `hyprctl`, `ydotool`, `wtype`) and X11 (`scrot`, `xdotool`),
//! pure-Rust Set-of-Marks coordinate grid overlays (including PNG decode -> SoM overlay -> PNG + base64),
//! and dual brain presets pairing `Dory 2.0 4B` (window-tree text-to-action) with VLMs.

pub mod argus;
pub mod osd;
pub mod overlay;
pub mod ui_ipc;
pub mod uinput;
pub mod vimium;
pub use argus::{
    ArgusBenchCaseResult, ArgusBenchReport, ArgusBenchScenario, ArgusEpisode, ArgusObservation,
    ArgusOverlayCue, ArgusWatcher, ArgusWindow, AtspiElement, DEFAULT_ARGUS_EPISODES_PATH,
    DEFAULT_ARGUS_OVERLAY_PATH, append_argus_episode, argus_bench_scenarios, argus_system_prompt,
    build_argus_prompt_context, capture_argus_observation, compute_observation_hash,
    emit_argus_cue, fingerprint_rgb_bytes, parse_hyprctl_cursorpos, parse_hyprland_windows,
    query_atspi_elements, query_hyprland_cursor, read_recent_argus_episodes,
    resolve_target_bounds, score_argus_bench_case, try_fast_argus_plan,
    write_argus_overlay_cue_to,
};
pub use overlay::{ArgusOverlayGuard, overlay_script_source, overlay_supported};
pub use osd::{
    DEFAULT_OSD_STATUS_PATH, OsdStatus, now_unix_ms, push_osd_toast, spawn_detached_terminal,
    write_osd_status,
};
pub use ui_ipc::{
    DEFAULT_UI_SNAPSHOT_PATH, UiAction, UiIpcRequest, UiIpcResponse, UiNode, UiNodeKind,
    UiSnapshot, apply_ui_action, default_ui_socket_path, read_ui_snapshot, read_ui_snapshot_from,
    render_cockpit_frame_rgb, write_ui_snapshot, write_ui_snapshot_to,
};
#[cfg(unix)]
pub use ui_ipc::{UiIpcServer, request_ui_ipc};

use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use prom_3d::png_enc::encode_rgb_png;
use prom_render::png_dec::decode_png;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DisplaySession {
    WaylandHyprland,
    WaylandGeneric,
    X11,
    Headless,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendCapabilities {
    pub session: DisplaySession,
    pub capture_tool: Option<String>,
    pub window_tool: Option<String>,
    pub input_tool: Option<String>,
    pub can_capture: bool,
    pub can_inject_input: bool,
    pub missing_hints: Vec<String>,
}

pub(crate) fn find_bin(name: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).any(|dir| dir.join(name).is_file()))
        .unwrap_or(false)
}

/// Inspect active Linux display session and available GUI capture/window/input backends.
pub fn detect_capabilities() -> BackendCapabilities {
    let wayland = std::env::var_os("WAYLAND_DISPLAY").is_some();
    let hypr = std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() || find_bin("hyprctl");
    let x11 = std::env::var_os("DISPLAY").is_some();

    let session = if wayland && hypr {
        DisplaySession::WaylandHyprland
    } else if wayland {
        DisplaySession::WaylandGeneric
    } else if x11 {
        DisplaySession::X11
    } else {
        DisplaySession::Headless
    };

    let capture_tool = ["grim", "scrot", "import", "maim"]
        .into_iter()
        .find(|b| find_bin(b))
        .map(str::to_string);

    let window_tool = if hypr && find_bin("hyprctl") {
        Some("hyprctl".to_string())
    } else if find_bin("kdotool") {
        Some("kdotool".to_string())
    } else if find_bin("xdotool") {
        Some("xdotool".to_string())
    } else {
        None
    };

    let external_input = if wayland {
        ["ydotool", "wtype", "dotool"]
            .into_iter()
            .find(|b| find_bin(b))
            .map(str::to_string)
    } else {
        ["xdotool", "ydotool"]
            .into_iter()
            .find(|b| find_bin(b))
            .map(str::to_string)
    };
    let input_tool = external_input.or_else(|| {
        uinput::uinput_available().then(|| "builtin-uinput".to_string())
    });

    let mut missing_hints = Vec::new();
    if capture_tool.is_none() {
        missing_hints.push("install `grim` (Wayland) or `scrot` (X11) for screenshots".into());
    }
    if input_tool.is_none() {
        missing_hints.push(
            "install `ydotool` or `wtype` (Wayland) / `xdotool` (X11), or grant `/dev/uinput` RW access"
                .into(),
        );
    }

    BackendCapabilities {
        session,
        can_capture: capture_tool.is_some(),
        can_inject_input: input_tool.is_some() || window_tool.as_deref() == Some("hyprctl"),
        capture_tool,
        window_tool,
        input_tool,
        missing_hints,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum CuaAction {
    Screenshot {
        #[serde(default)]
        out_path: Option<String>,
        #[serde(default)]
        with_grid: bool,
    },
    ListWindows,
    Move {
        x: i32,
        y: i32,
    },
    Click {
        x: i32,
        y: i32,
        #[serde(default = "default_left_btn")]
        button: String,
    },
    DoubleClick {
        x: i32,
        y: i32,
    },
    Drag {
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
    },
    Type {
        text: String,
    },
    Key {
        combo: String,
    },
    Scroll {
        x: i32,
        y: i32,
        dy: i32,
    },
    FocusWindow {
        target: String,
    },
    FocusWorkspace {
        target: String,
    },
    Launch {
        target: String,
    },
    Wait {
        ms: u64,
    },
    Done {
        summary: String,
    },
}

fn default_left_btn() -> String {
    "left".to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CuaSafetyPolicy {
    DryRun,
    ReadOnly,
    AllowInput,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CuaBrainProfile {
    pub name: String,
    pub mode: String,
    pub model_id: String,
    pub approx_latency_ms: u32,
    pub notes: String,
}

pub fn cua_brain_presets() -> Vec<CuaBrainProfile> {
    vec![
        CuaBrainProfile {
            name: "dory-fast-dom".into(),
            mode: "structured-window-tree".into(),
            model_id: "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF:Q4_K_M#loops=2".into(),
            approx_latency_ms: 25,
            notes: "Ultra-fast local text-to-action over Hyprland window/title/bbox JSON (~25ms via llama.cpp-dory)".into(),
        },
        CuaBrainProfile {
            name: "qwen3-vl-local".into(),
            mode: "vision-som-grid".into(),
            model_id: "qwen3-vl:4b".into(),
            approx_latency_ms: 180,
            notes: "Fast local pixel screenshot grounding using Set-of-Marks (A1..H6) labeled PNG grids".into(),
        },
        CuaBrainProfile {
            name: "nanogpt-vl-xl".into(),
            mode: "vision-som-grid".into(),
            model_id: "Qwen/Qwen2.5-VL-72B-Instruct".into(),
            approx_latency_ms: 950,
            notes: "High-accuracy remote vision escalation for dense multi-app desktop workflows".into(),
        },
    ]
}

const BLOCKED_TYPED_PATTERNS: &[&str] = &[
    "rm -rf",
    "mkfs.",
    "dd if=",
    ":(){ :|:& };:",
    "chmod -R 777 /",
    "shutdown",
    "poweroff",
];

/// Validate safety constraints (policy gating, dangerous shell strings, and key-combo blocks).
pub fn validate_action_safety(action: &CuaAction, policy: CuaSafetyPolicy) -> Result<()> {
    match action {
        CuaAction::Screenshot { .. }
        | CuaAction::ListWindows
        | CuaAction::Done { .. } => Ok(()),
        CuaAction::Wait { ms } => {
            if *ms > 30_000 {
                bail!("wait duration {ms}ms exceeds maximum 30000ms bound");
            }
            Ok(())
        }
        CuaAction::Type { text } => {
            if policy == CuaSafetyPolicy::ReadOnly {
                bail!("ReadOnly CUA policy forbids keyboard typing");
            }
            if text.contains('\0') {
                bail!("refusing NUL byte in typed text");
            }
            if text.chars().count() > 4096 {
                bail!("typed text exceeds 4096-char safety bound");
            }
            let low = text.to_ascii_lowercase();
            if let Some(bad) = BLOCKED_TYPED_PATTERNS.iter().find(|p| low.contains(**p)) {
                bail!("refusing unsafe desktop input pattern '{bad}'");
            }
            Ok(())
        }
        CuaAction::Key { combo } => {
            if policy == CuaSafetyPolicy::ReadOnly {
                bail!("ReadOnly CUA policy forbids key injection");
            }
            let trim_k = combo.trim();
            if trim_k.is_empty()
                || trim_k.starts_with('-')
                || combo.contains('\0')
                || trim_k.chars().any(|c| c.is_whitespace() || c.is_control())
            {
                bail!("refusing malformed key combo '{combo}'");
            }
            let low = trim_k.to_ascii_lowercase();
            if low.contains("ctrl+alt+del") || low.contains("super+shift+q") {
                bail!("refusing destructive system key combo '{combo}'");
            }
            Ok(())
        }
        CuaAction::Move { x, y }
        | CuaAction::Click { x, y, .. }
        | CuaAction::DoubleClick { x, y }
        | CuaAction::Scroll { x, y, .. } => {
            if policy == CuaSafetyPolicy::ReadOnly {
                bail!("ReadOnly CUA policy forbids pointer/focus actions");
            }
            if *x < 0 || *y < 0 || *x > 16384 || *y > 16384 {
                bail!("pointer coordinates ({x}, {y}) out of valid screen bounds 0..=16384");
            }
            Ok(())
        }
        CuaAction::Drag { x1, y1, x2, y2 } => {
            if policy == CuaSafetyPolicy::ReadOnly {
                bail!("ReadOnly CUA policy forbids pointer/focus actions");
            }
            for (x, y) in [(*x1, *y1), (*x2, *y2)] {
                if x < 0 || y < 0 || x > 16384 || y > 16384 {
                    bail!("drag coordinates ({x}, {y}) out of valid screen bounds 0..=16384");
                }
            }
            Ok(())
        }
        CuaAction::FocusWindow { target } => {
            if policy == CuaSafetyPolicy::ReadOnly {
                bail!("ReadOnly CUA policy forbids pointer/focus actions");
            }
            if target.trim().is_empty() || target.contains('\0') {
                bail!("focus_window target must be non-empty without NUL bytes");
            }
            Ok(())
        }
        CuaAction::FocusWorkspace { target } => {
            if policy == CuaSafetyPolicy::ReadOnly {
                bail!("ReadOnly CUA policy forbids workspace switching");
            }
            let t = target.trim();
            if t.is_empty() || t.chars().any(|c| c.is_control()) {
                bail!("focus_workspace target must be non-empty without control characters");
            }
            Ok(())
        }
        CuaAction::Launch { target } => {
            if policy == CuaSafetyPolicy::ReadOnly {
                bail!("ReadOnly CUA policy forbids launching apps or URLs");
            }
            let t = target.trim();
            if t.is_empty() || t.chars().any(|c| c.is_control()) {
                bail!("launch target must not be empty or contain control characters");
            }
            if [";", "&&", "||", "|", "`", "$(", "\n", "\r"]
                .iter()
                .any(|tok| t.contains(tok))
            {
                bail!("refusing shell metacharacters in launch target '{t}'");
            }
            if !t.contains(char::is_whitespace)
                && let Some(colon) = t.find("://")
            {
                let scheme = &t[..colon];
                if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
                    bail!("refusing non-HTTP(S) launch URL scheme '{scheme}'");
                }
                return Ok(());
            }
            for tok in t.split_whitespace().skip(1) {
                if let Some(colon) = tok.find("://") {
                    let scheme = &tok[..colon];
                    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
                        bail!("refusing non-HTTP(S) launch URL scheme '{scheme}'");
                    }
                }
            }
            let prog = t.split_whitespace().next().unwrap_or("");
            if prog.starts_with('-') || prog.contains(['/', '\\']) {
                bail!("refusing path/flag launch binary '{prog}'");
            }
            let low_prog = prog.to_ascii_lowercase();
            if matches!(
                low_prog.as_str(),
                "sh" | "bash"
                    | "zsh"
                    | "dash"
                    | "fish"
                    | "python"
                    | "python3"
                    | "perl"
                    | "ruby"
                    | "sudo"
                    | "su"
                    | "doas"
                    | "pkexec"
                    | "env"
                    | "eval"
                    | "exec"
                    | "curl"
                    | "wget"
                    | "rm"
                    | "chmod"
                    | "chown"
                    | "mv"
                    | "dd"
                    | "mkfs"
            ) {
                bail!("refusing restricted shell/system binary '{prog}' in CUA Launch");
            }
            Ok(())
        }
    }
}

fn bitmap_glyph_3x5(ch: char) -> [u8; 5] {
    match ch {
        '0' | 'O' => [0b111, 0b101, 0b101, 0b101, 0b111],
        '1' => [0b010, 0b110, 0b010, 0b010, 0b111],
        '2' => [0b111, 0b001, 0b111, 0b100, 0b111],
        '3' => [0b111, 0b001, 0b111, 0b001, 0b111],
        '4' => [0b101, 0b101, 0b111, 0b001, 0b001],
        '5' => [0b111, 0b100, 0b111, 0b001, 0b111],
        '6' => [0b111, 0b100, 0b111, 0b101, 0b111],
        '7' => [0b111, 0b001, 0b001, 0b010, 0b010],
        '8' => [0b111, 0b101, 0b111, 0b101, 0b111],
        '9' => [0b111, 0b101, 0b111, 0b001, 0b111],
        'A' => [0b010, 0b101, 0b111, 0b101, 0b101],
        'B' => [0b110, 0b101, 0b110, 0b101, 0b110],
        'C' => [0b111, 0b100, 0b100, 0b100, 0b111],
        'D' => [0b110, 0b101, 0b101, 0b101, 0b110],
        'E' => [0b111, 0b100, 0b110, 0b100, 0b111],
        'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
        'G' => [0b111, 0b100, 0b101, 0b101, 0b111],
        'H' => [0b101, 0b101, 0b111, 0b101, 0b101],
        _ => [0b000; 5],
    }
}

fn draw_char_scaled(rgb: &mut [u8], w: u32, h: u32, ox: u32, oy: u32, ch: char, col: [u8; 3]) {
    let rows = bitmap_glyph_3x5(ch);
    for (ry, bits) in rows.iter().enumerate() {
        for rx in 0..3u32 {
            if (bits >> (2 - rx)) & 1 == 1 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let px = ox + rx * 2 + dx;
                        let py = oy + (ry as u32) * 2 + dy;
                        if px < w && py < h {
                            let idx = ((py * w + px) * 3) as usize;
                            rgb[idx] = col[0];
                            rgb[idx + 1] = col[1];
                            rgb[idx + 2] = col[2];
                        }
                    }
                }
            }
        }
    }
}

/// Overlay a crisp Set-of-Marks (SoM) labeled grid (`A1`, `B1`, ...) onto an RGB8 buffer
/// and return `(cell_label, center_x, center_y)` anchors for fast vision/OCR targeting.
pub fn draw_som_grid(
    rgb: &mut [u8],
    width: u32,
    height: u32,
    cols: u32,
    rows: u32,
) -> Vec<(String, i32, i32)> {
    let c = cols.clamp(1, 8);
    let r = rows.clamp(1, 9);
    if width < 32 || height < 32 || rgb.len() < (width * height * 3) as usize {
        return Vec::new();
    }

    let cell_w = width / c;
    let cell_h = height / r;

    for gx in 1..c {
        let x = gx * cell_w;
        for y in 0..height {
            let idx = ((y * width + x) * 3) as usize;
            rgb[idx] = (rgb[idx] / 2).saturating_add(10);
            rgb[idx + 1] = (rgb[idx + 1] / 2).saturating_add(110);
            rgb[idx + 2] = (rgb[idx + 2] / 2).saturating_add(127);
        }
    }
    for gy in 1..r {
        let y = gy * cell_h;
        for x in 0..width {
            let idx = ((y * width + x) * 3) as usize;
            rgb[idx] = (rgb[idx] / 2).saturating_add(10);
            rgb[idx + 1] = (rgb[idx + 1] / 2).saturating_add(110);
            rgb[idx + 2] = (rgb[idx + 2] / 2).saturating_add(127);
        }
    }

    let mut anchors = Vec::with_capacity((c * r) as usize);
    for gy in 0..r {
        for gx in 0..c {
            let x0 = gx * cell_w;
            let y0 = gy * cell_h;
            let label = format!("{}{}", (b'A' + gx as u8) as char, gy + 1);
            for py in (y0 + 2)..(y0 + 16).min(height) {
                for px in (x0 + 2)..(x0 + 22).min(width) {
                    let idx = ((py * width + px) * 3) as usize;
                    rgb[idx] = 16;
                    rgb[idx + 1] = 20;
                    rgb[idx + 2] = 28;
                }
            }
            for (ci, ch) in label.chars().enumerate() {
                draw_char_scaled(
                    rgb,
                    width,
                    height,
                    x0 + 4 + (ci as u32) * 8,
                    y0 + 4,
                    ch,
                    [255, 224, 64],
                );
            }
            anchors.push((label, (x0 + cell_w / 2) as i32, (y0 + cell_h / 2) as i32));
        }
    }
    anchors
}

/// Result of annotating a screenshot with a Set-of-Marks grid: `(anchors, base64_png)`.
pub type SomGridAnnotation = (Vec<(String, i32, i32)>, String);

/// Apply Set-of-Marks grid (`cols x rows`) directly onto a PNG file on disk, saving `out_png` and
/// returning `(anchors, base64_png)`.
pub fn annotate_png_with_som_grid(
    in_png: &Path,
    out_png: &Path,
    cols: u32,
    rows: u32,
) -> Result<SomGridAnnotation> {
    let raw = std::fs::read(in_png).with_context(|| format!("reading {}", in_png.display()))?;
    let dec = decode_png(&raw)?;
    let mut rgb = Vec::with_capacity((dec.width as usize) * (dec.height as usize) * 3);
    for px in dec.rgba.as_chunks::<4>().0 {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }
    let anchors = draw_som_grid(&mut rgb, dec.width, dec.height, cols, rows);
    let out_bytes = encode_rgb_png(dec.width, dec.height, &rgb);
    std::fs::write(out_png, &out_bytes)?;
    Ok((anchors, STANDARD.encode(&out_bytes)))
}

fn lua_quote_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Detect whether running Hyprland (>= 0.57) uses Lua `hl.dsp.*` dispatchers instead of legacy `movecursor`/`focuswindow`.
pub fn hyprctl_is_lua() -> bool {
    static IS_LUA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *IS_LUA.get_or_init(|| {
        if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_none() || !find_bin("hyprctl") {
            return false;
        }
        Command::new("hyprctl")
            .args(["repl", "return 1"])
            .output()
            .map(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).trim() == "1")
            .unwrap_or(false)
    })
}

pub fn build_hypr_move_args(x: i32, y: i32, lua: bool) -> Vec<String> {
    if lua {
        vec![
            "dispatch".into(),
            format!("hl.dsp.cursor.move({{ x = {x}, y = {y} }})"),
        ]
    } else {
        vec!["dispatch".into(), "movecursor".into(), x.to_string(), y.to_string()]
    }
}

pub fn build_hypr_workspace_args(target: &str, lua: bool) -> Vec<String> {
    let mut clean = target.trim();
    for prefix in ["workspace ", "ws "] {
        if clean.len() > prefix.len() && clean[..prefix.len()].eq_ignore_ascii_case(prefix) {
            clean = clean[prefix.len()..].trim();
            break;
        }
    }
    let norm = match clean.to_ascii_lowercase().as_str() {
        "next" | "right" => "e+1".to_string(),
        "prev" | "previous" | "left" => "e-1".to_string(),
        _ => clean.to_string(),
    };
    if lua {
        let val = if let Ok(id) = norm.parse::<i64>() {
            id.to_string()
        } else {
            lua_quote_str(&norm)
        };
        vec![
            "dispatch".into(),
            format!("hl.dsp.focus({{ workspace = {val} }})"),
        ]
    } else {
        vec!["dispatch".into(), "workspace".into(), norm]
    }
}

/// Extract `class="foo"` or `title="bar"` style quoted fragments when an LLM copies observation formatting.
fn extract_quoted_field<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("{key}=\"");
    let idx = s.find(&pat)?;
    let rest = &s[idx + pat.len()..];
    let end = rest.find('"')?;
    Some(rest[..end].trim())
}

/// Resolve a window target against live Hyprland clients JSON so cross-workspace focus
/// switches workspace first and then focuses the matched window by exact `address:...`.
pub fn resolve_hypr_focus_plan(
    target: &str,
    lua: bool,
    clients: Option<&serde_json::Value>,
) -> Vec<Vec<String>> {
    let mut clean = target.trim();
    if let Some(t) = extract_quoted_field(clean, "title").filter(|s| !s.is_empty()) {
        clean = t;
    } else if let Some(c) = extract_quoted_field(clean, "class").filter(|s| !s.is_empty()) {
        clean = c;
    }
    if let Some(arr) = clients.and_then(|c| c.as_array()) {
        let (kind, needle) = if let Some(rest) = clean.strip_prefix("address:") {
            ("address", rest.trim())
        } else if let Some(rest) = clean.strip_prefix("class:") {
            ("class", rest.trim())
        } else if let Some(rest) = clean.strip_prefix("title:") {
            ("title", rest.trim())
        } else if let Some(rest) = clean.strip_prefix("pid:") {
            ("pid", rest.trim())
        } else {
            ("any", clean)
        };
        let low = needle.to_ascii_lowercase();
        let mut best: Option<(i64, String, i64)> = None;
        for w in arr {
            let addr = w.get("address").and_then(|x| x.as_str()).unwrap_or("");
            if addr.is_empty() {
                continue;
            }
            let ws_id = w.pointer("/workspace/id").and_then(|x| x.as_i64()).unwrap_or(0);
            let cls = w.get("class").and_then(|x| x.as_str()).unwrap_or("");
            let init_cls = w.get("initialClass").and_then(|x| x.as_str()).unwrap_or("");
            let title = w.get("title").and_then(|x| x.as_str()).unwrap_or("");
            let init_title = w.get("initialTitle").and_then(|x| x.as_str()).unwrap_or("");
            let pid_str = w
                .get("pid")
                .and_then(|x| x.as_i64())
                .map(|p| p.to_string())
                .unwrap_or_default();
            let rank = match kind {
                "address" if addr.eq_ignore_ascii_case(needle) => 0,
                "pid" if pid_str == needle => 0,
                "class" if cls.eq_ignore_ascii_case(&low) || init_cls.eq_ignore_ascii_case(&low) => 1,
                "class"
                    if cls.to_ascii_lowercase().contains(&low)
                        || init_cls.to_ascii_lowercase().contains(&low) =>
                {
                    2
                }
                "title" if title.eq_ignore_ascii_case(&low) || init_title.eq_ignore_ascii_case(&low) => 1,
                "title"
                    if title.to_ascii_lowercase().contains(&low)
                        || init_title.to_ascii_lowercase().contains(&low) =>
                {
                    2
                }
                "any" if addr.eq_ignore_ascii_case(needle) => 0,
                "any" if cls.eq_ignore_ascii_case(&low) || init_cls.eq_ignore_ascii_case(&low) => 1,
                "any" if title.eq_ignore_ascii_case(&low) => 2,
                "any"
                    if cls.to_ascii_lowercase().contains(&low)
                        || init_cls.to_ascii_lowercase().contains(&low)
                        || title.to_ascii_lowercase().contains(&low)
                        || init_title.to_ascii_lowercase().contains(&low) =>
                {
                    3
                }
                _ => continue,
            };
            let hist = w
                .get("focusHistoryID")
                .and_then(|x| x.as_i64())
                .unwrap_or(9999);
            let score = rank * 10_000 + hist;
            if best.as_ref().is_none_or(|b| score < b.0) {
                best = Some((score, addr.to_string(), ws_id));
            }
        }
        if let Some((_, addr, ws_id)) = best {
            let mut plan = Vec::new();
            if ws_id > 0 {
                plan.push(build_hypr_workspace_args(&ws_id.to_string(), lua));
            }
            plan.push(build_hypr_focus_args(&format!("address:{addr}"), lua));
            return plan;
        }
    }
    vec![build_hypr_focus_args(target, lua)]
}

pub fn build_hypr_focus_args(target: &str, lua: bool) -> Vec<String> {
    let clean = target.trim();
    let selector = if clean.starts_with("title:")
        || clean.starts_with("class:")
        || clean.starts_with("address:")
        || clean.starts_with("pid:")
    {
        clean.to_string()
    } else {
        format!("title:{clean}")
    };
    if lua {
        vec![
            "dispatch".into(),
            format!("hl.dsp.focus({{ window = {} }})", lua_quote_str(&selector)),
        ]
    } else {
        vec!["dispatch".into(), "focuswindow".into(), selector]
    }
}

pub fn build_hypr_exec_args(cmd_line: &str, lua: bool) -> Vec<String> {
    if lua {
        vec![
            "dispatch".into(),
            format!("hl.dsp.exec_cmd({})", lua_quote_str(cmd_line)),
        ]
    } else {
        vec!["dispatch".into(), "exec".into(), cmd_line.to_string()]
    }
}

/// Convert a combo string (`"ctrl+shift+t"`, `"alt+tab"`, `"Return"`) into Hyprland `send_shortcut` args.
pub fn build_hypr_shortcut_args(combo: &str) -> Vec<String> {
    let parts: Vec<&str> = combo
        .split('+')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let mut mods: Vec<&'static str> = Vec::new();
    let mut key = "";
    for (i, p) in parts.iter().enumerate() {
        let is_last = i + 1 == parts.len();
        if !is_last {
            match p.to_ascii_uppercase().as_str() {
                "CTRL" | "CONTROL" => mods.push("CTRL"),
                "ALT" => mods.push("ALT"),
                "SHIFT" => mods.push("SHIFT"),
                "SUPER" | "META" | "WIN" | "MOD4" => mods.push("SUPER"),
                _ => key = p,
            }
        } else {
            key = p;
        }
    }
    let norm_key = match key.to_ascii_lowercase().as_str() {
        "enter" => "Return".to_string(),
        "esc" => "Escape".to_string(),
        "bs" => "BackSpace".to_string(),
        _ if key.len() == 1 => key.to_ascii_uppercase(),
        _ => key.to_string(),
    };
    vec![
        "dispatch".into(),
        format!(
            "hl.dsp.send_shortcut({{ mods = {}, key = {} }})",
            lua_quote_str(&mods.join(" ")),
            lua_quote_str(&norm_key)
        ),
    ]
}

/// Build the concrete shell command `(binary, args)` for any GUI input action under `caps`.
pub fn build_input_commands(
    action: &CuaAction,
    caps: &BackendCapabilities,
) -> Result<Vec<(String, Vec<String>)>> {
    let inj = caps.input_tool.as_deref();
    let has_hypr = caps.window_tool.as_deref() == Some("hyprctl");
    let use_lua = has_hypr && hyprctl_is_lua();
    let mut cmds = Vec::new();

    match action {
        CuaAction::Move { x, y } => {
            if has_hypr {
                cmds.push(("hyprctl".into(), build_hypr_move_args(*x, *y, use_lua)));
            } else if inj == Some("ydotool") {
                cmds.push((
                    "ydotool".into(),
                    vec!["mousemove".into(), "--absolute".into(), "-x".into(), x.to_string(), "-y".into(), y.to_string()],
                ));
            } else if inj == Some("xdotool") {
                cmds.push(("xdotool".into(), vec!["mousemove".into(), x.to_string(), y.to_string()]));
            } else {
                bail!("pointer move requires `hyprctl`, `ydotool`, or `xdotool`");
            }
        }
        CuaAction::Click { x, y, button } => {
            let ybtn = match button.as_str() {
                "right" => "0xC1",
                "middle" => "0xC2",
                _ => "0xC0",
            };
            let xbtn = match button.as_str() {
                "right" => "3",
                "middle" => "2",
                _ => "1",
            };
            match inj {
                Some("builtin-uinput") => {
                    if has_hypr {
                        cmds.push(("hyprctl".into(), build_hypr_move_args(*x, *y, use_lua)));
                    }
                    cmds.push(uinput::encode_uinput_plan(&uinput::UinputOp::Click {
                        button: button.clone(),
                        count: 1,
                    }));
                }
                Some("ydotool") => {
                    if has_hypr {
                        cmds.push(("hyprctl".into(), build_hypr_move_args(*x, *y, use_lua)));
                    } else {
                        cmds.push((
                            "ydotool".into(),
                            vec!["mousemove".into(), "--absolute".into(), "-x".into(), x.to_string(), "-y".into(), y.to_string()],
                        ));
                    }
                    cmds.push(("ydotool".into(), vec!["click".into(), ybtn.into()]));
                }
                Some("xdotool") => {
                    cmds.push((
                        "xdotool".into(),
                        vec!["mousemove".into(), x.to_string(), y.to_string(), "click".into(), xbtn.into()],
                    ));
                }
                _ => bail!(
                    "click injection requires `builtin-uinput`, `ydotool` (Wayland), or `xdotool` (X11); {}",
                    caps.missing_hints.join("; ")
                ),
            }
        }
        CuaAction::DoubleClick { x, y } => {
            if inj == Some("builtin-uinput") {
                if has_hypr {
                    cmds.push(("hyprctl".into(), build_hypr_move_args(*x, *y, use_lua)));
                }
                cmds.push(uinput::encode_uinput_plan(&uinput::UinputOp::Click {
                    button: "left".into(),
                    count: 2,
                }));
            } else {
                let single = build_input_commands(
                    &CuaAction::Click {
                        x: *x,
                        y: *y,
                        button: "left".into(),
                    },
                    caps,
                )?;
                cmds.extend(single.clone());
                if let Some(last) = single.last() {
                    cmds.push(last.clone());
                }
            }
        }
        CuaAction::Drag { x1, y1, x2, y2 } => {
            if has_hypr {
                cmds.push(("hyprctl".into(), build_hypr_move_args(*x1, *y1, use_lua)));
            }
            match inj {
                Some("builtin-uinput") => {
                    cmds.push(uinput::encode_uinput_plan(&uinput::UinputOp::DragButtons { down: true }));
                    if has_hypr {
                        cmds.push(("hyprctl".into(), build_hypr_move_args(*x2, *y2, use_lua)));
                    }
                    cmds.push(uinput::encode_uinput_plan(&uinput::UinputOp::DragButtons { down: false }));
                }
                Some("xdotool") => {
                    cmds.push((
                        "xdotool".into(),
                        vec![
                            "mousemove".into(), "--sync".into(), x1.to_string(), y1.to_string(),
                            "mousedown".into(), "1".into(),
                            "mousemove".into(), "--sync".into(), x2.to_string(), y2.to_string(),
                            "mouseup".into(), "1".into(),
                        ],
                    ));
                }
                Some("ydotool") => {
                    cmds.push(("ydotool".into(), vec!["mousemove".into(), "--absolute".into(), "-x".into(), x1.to_string(), "-y".into(), y1.to_string()]));
                    cmds.push(("ydotool".into(), vec!["click".into(), "0x40".into()]));
                    cmds.push(("ydotool".into(), vec!["mousemove".into(), "--absolute".into(), "-x".into(), x2.to_string(), "-y".into(), y2.to_string()]));
                    cmds.push(("ydotool".into(), vec!["click".into(), "0x80".into()]));
                }
                _ => bail!("drag requires `builtin-uinput`, `ydotool`, or `xdotool`"),
            }
        }
        CuaAction::Type { text } => match inj {
            Some("builtin-uinput") => cmds.push(uinput::encode_uinput_plan(&uinput::UinputOp::TypeText { text: text.clone() })),
            Some("wtype") => cmds.push(("wtype".into(), vec!["--".into(), text.clone()])),
            Some("ydotool") => cmds.push(("ydotool".into(), vec!["type".into(), "--".into(), text.clone()])),
            Some("xdotool") => cmds.push(("xdotool".into(), vec!["type".into(), "--clearmodifiers".into(), "--".into(), text.clone()])),
            _ => bail!("typing requires `builtin-uinput`, `wtype`, `ydotool`, or `xdotool`"),
        },
        CuaAction::Key { combo } => {
            if use_lua {
                cmds.push(("hyprctl".into(), build_hypr_shortcut_args(combo)));
            } else {
                match inj {
                    Some("builtin-uinput") => cmds.push(uinput::encode_uinput_plan(&uinput::UinputOp::KeyCombo { combo: combo.clone() })),
                    Some("wtype") => cmds.push(("wtype".into(), vec!["-k".into(), combo.clone()])),
                    Some("xdotool") => cmds.push(("xdotool".into(), vec!["key".into(), combo.clone()])),
                    Some("ydotool") => cmds.push(("ydotool".into(), vec!["key".into(), combo.clone()])),
                    _ => bail!("key injection requires `builtin-uinput`, `wtype`, `ydotool`, or `xdotool`"),
                }
            }
        }
        CuaAction::Scroll { x, y, dy } => {
            if has_hypr {
                cmds.push(("hyprctl".into(), build_hypr_move_args(*x, *y, use_lua)));
            }
            match inj {
                Some("builtin-uinput") => cmds.push(uinput::encode_uinput_plan(&uinput::UinputOp::Scroll { dy: *dy })),
                Some("xdotool") => {
                    let btn = if *dy >= 0 { "4" } else { "5" };
                    let rep = dy.unsigned_abs().clamp(1, 20).to_string();
                    cmds.push(("xdotool".into(), vec!["click".into(), "--repeat".into(), rep, btn.into()]));
                }
                Some("ydotool") => {
                    cmds.push(("ydotool".into(), vec!["mousemove".into(), "-w".into(), "--".into(), "0".into(), dy.to_string()]));
                }
                _ => bail!("scroll requires `ydotool` or `xdotool`"),
            }
        }
        CuaAction::FocusWindow { target } => {
            if has_hypr {
                let clients = query_hyprland_windows().ok();
                for args in resolve_hypr_focus_plan(target, use_lua, clients.as_ref()) {
                    cmds.push(("hyprctl".into(), args));
                }
            } else {
                bail!("FocusWindow requires `hyprctl`");
            }
        }
        CuaAction::FocusWorkspace { target } => {
            if has_hypr {
                cmds.push(("hyprctl".into(), build_hypr_workspace_args(target, use_lua)));
            } else {
                bail!("FocusWorkspace requires `hyprctl`");
            }
        }
        CuaAction::Launch { target } => {
            let (prog, args_list) = resolve_launch_target(target)?;
            cmds.push((prog, args_list));
        }
        _ => {}
    }
    Ok(cmds)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesktopAppEntry {
    pub name: String,
    pub exec: String,
    pub generic: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InstalledDesktopApps {
    pub default_browser: Option<String>,
    pub browsers: Vec<String>,
    pub password_manager: Option<String>,
    pub terminal: Option<String>,
    pub desktop_apps: Vec<DesktopAppEntry>,
}

const KNOWN_BROWSER_BINS: &[&str] = &[
    "chromium",
    "firefox",
    "brave",
    "google-chrome",
    "zen-browser",
    "vivaldi",
    "qutebrowser",
    "epiphany",
];

const KNOWN_TERMINAL_BINS: &[&str] = &["kitty", "ghostty", "foot", "alacritty", "wezterm"];

const KNOWN_PASSWORD_BINS: &[&str] = &["keepassxc", "bitwarden-desktop", "1password", "seahorse"];

/// Parse a `.desktop` file into `(Name, Exec binary, GenericName)` when runnable and user-visible.
pub fn parse_desktop_entry(raw: &str) -> Option<DesktopAppEntry> {
    let mut in_main = false;
    let mut name = String::new();
    let mut exec_raw = String::new();
    let mut generic = String::new();
    let mut no_display = false;
    let mut is_app = false;
    for line in raw.lines() {
        let t = line.trim();
        if t.starts_with('[') && t.ends_with(']') {
            in_main = t == "[Desktop Entry]";
            continue;
        }
        if !in_main || t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(v) = t.strip_prefix("Type=") {
            is_app = v.trim() == "Application";
        } else if let Some(v) = t.strip_prefix("NoDisplay=") {
            no_display |= v.trim().eq_ignore_ascii_case("true");
        } else if let Some(v) = t.strip_prefix("Hidden=") {
            no_display |= v.trim().eq_ignore_ascii_case("true");
        } else if let Some(v) = t.strip_prefix("Name=") && name.is_empty() {
            name = v.trim().to_string();
        } else if let Some(v) = t.strip_prefix("GenericName=") && generic.is_empty() {
            generic = v.trim().to_string();
        } else if let Some(v) = t.strip_prefix("Exec=") && exec_raw.is_empty() {
            exec_raw = v.trim().to_string();
        }
    }
    if !is_app || no_display || name.is_empty() || exec_raw.is_empty() {
        return None;
    }
    let mut tok = exec_raw.split_whitespace().next()?.trim_matches('"').to_string();
    if tok == "env" {
        tok = exec_raw
            .split_whitespace()
            .skip(1)
            .find(|s| !s.contains('=') && !s.starts_with('-'))?
            .trim_matches('"')
            .to_string();
    }
    let bin = std::path::Path::new(&tok)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&tok)
        .to_string();
    if bin.is_empty() || matches!(bin.as_str(), "sh" | "bash" | "xdg-open" | "gio") {
        return None;
    }
    Some(DesktopAppEntry {
        name,
        exec: bin,
        generic,
    })
}

fn scan_desktop_entries() -> Vec<DesktopAppEntry> {
    let mut dirs = vec![std::path::PathBuf::from("/usr/share/applications")];
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(std::path::PathBuf::from(home).join(".local/share/applications"));
    }
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for dir in dirs {
        let Ok(rd) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) != Some("desktop") {
                continue;
            }
            let Ok(raw) = std::fs::read_to_string(&p) else {
                continue;
            };
            if let Some(app) = parse_desktop_entry(&raw)
                && find_bin(&app.exec)
                && seen.insert(app.exec.clone())
            {
                out.push(app);
            }
        }
    }
    out.sort_by_key(|a| a.name.to_ascii_lowercase());
    out.truncate(32);
    out
}

/// Query `xdg-settings get default-web-browser`, `.desktop` apps, and browser/terminal binaries on `PATH`.
/// Results are cached in RAM for 60s so voice/Argus turns avoid repeating `.desktop` scans.
pub fn detect_installed_apps() -> InstalledDesktopApps {
    type AppsCache = (std::time::Instant, InstalledDesktopApps);
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Option<AppsCache>>> =
        std::sync::OnceLock::new();
    let lock = CACHE.get_or_init(|| std::sync::Mutex::new(None));
    if let Ok(guard) = lock.lock()
        && let Some((ts, ref cached)) = *guard
        && ts.elapsed() < std::time::Duration::from_secs(60)
    {
        return cached.clone();
    }

    let mut default_browser = Command::new("xdg-settings")
        .args(["get", "default-web-browser"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| {
            let raw = String::from_utf8_lossy(&o.stdout).trim().to_ascii_lowercase();
            let stem = raw.strip_suffix(".desktop").unwrap_or(&raw);
            let stem = stem.strip_suffix("-browser").unwrap_or(stem);
            KNOWN_BROWSER_BINS
                .iter()
                .find(|&&b| stem == b || raw.contains(b))
                .map(|s| (*s).to_string())
        });

    let browsers: Vec<String> = KNOWN_BROWSER_BINS
        .iter()
        .copied()
        .filter(|b| find_bin(b))
        .map(str::to_string)
        .collect();
    if default_browser.is_none() {
        default_browser = browsers.first().cloned();
    }
    let password_manager = KNOWN_PASSWORD_BINS
        .iter()
        .copied()
        .find(|b| find_bin(b))
        .map(str::to_string);
    let terminal = KNOWN_TERMINAL_BINS
        .iter()
        .copied()
        .find(|b| find_bin(b))
        .map(str::to_string);
    let desktop_apps = scan_desktop_entries();
    let apps = InstalledDesktopApps {
        default_browser,
        browsers,
        password_manager,
        terminal,
        desktop_apps,
    };
    if let Ok(mut guard) = lock.lock() {
        *guard = Some((std::time::Instant::now(), apps.clone()));
    }
    apps
}

/// Resolve a safe `CuaAction::Launch` target (`URL`, `"web browser"`, `"password manager"`, `"terminal"`, `.desktop` name, or binary).
pub fn resolve_launch_target(target: &str) -> Result<(String, Vec<String>)> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        bail!("empty launch target");
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Ok(("xdg-open".into(), vec![trimmed.to_string()]));
    }
    let low = trimmed.to_ascii_lowercase();
    if matches!(
        low.as_str(),
        "browser" | "web browser" | "webbrowser" | "default browser" | "internet" | "web"
    ) {
        let apps = detect_installed_apps();
        if let Some(b) = apps.default_browser {
            return Ok((b, Vec::new()));
        }
        return Ok(("xdg-open".into(), vec!["https://duckduckgo.com".into()]));
    }
    if (low.contains("password") || low == "keepass" || low == "keepassxc")
        && let Some(pw) = KNOWN_PASSWORD_BINS.iter().copied().find(|b| find_bin(b))
    {
        return Ok((pw.to_string(), Vec::new()));
    }
    if matches!(low.as_str(), "terminal" | "term" | "console")
        && let Some(term) = detect_installed_apps().terminal
    {
        return Ok((term, Vec::new()));
    }
    let mut parts = trimmed.split_whitespace();
    let prog = parts.next().ok_or_else(|| anyhow::anyhow!("empty launch target"))?;
    let eff_prog = if find_bin(prog) {
        prog.to_string()
    } else {
        let lp = prog.to_ascii_lowercase();
        if find_bin(&lp) {
            lp
        } else {
            let apps = detect_installed_apps();
            if let Some(found) = apps.desktop_apps.iter().find(|a| {
                a.name.eq_ignore_ascii_case(trimmed)
                    || a.name.to_ascii_lowercase().contains(&low)
                    || (!a.generic.is_empty() && a.generic.to_ascii_lowercase().contains(&low))
            }) {
                return Ok((found.exec.clone(), Vec::new()));
            }
            prog.to_string()
        }
    };
    let args_list: Vec<String> = parts.map(str::to_string).collect();
    Ok((eff_prog, args_list))
}

/// Query open windows via `hyprctl clients -j` when running on Hyprland.
pub fn query_hyprland_windows() -> Result<serde_json::Value> {
    let out = Command::new("hyprctl").args(["clients", "-j"]).output()?;
    if !out.status.success() {
        bail!("hyprctl clients failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    let clients: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    Ok(clients)
}

/// Execute (or dry-run validate) a `CuaAction` under strict safety policy checks.
pub fn execute_cua_action(action: &CuaAction, policy: CuaSafetyPolicy) -> Result<serde_json::Value> {
    validate_action_safety(action, policy)?;
    let caps = detect_capabilities();

    if policy == CuaSafetyPolicy::DryRun {
        let planned = build_input_commands(action, &caps).ok();
        return Ok(serde_json::json!({
            "ok": true,
            "dry_run": true,
            "action": action,
            "session": caps.session,
            "planned_commands": planned,
            "can_capture": caps.can_capture,
            "can_inject_input": caps.can_inject_input,
        }));
    }

    match action {
        CuaAction::Screenshot {
            out_path,
            with_grid,
        } => {
            let target = out_path
                .as_deref()
                .map(Path::new)
                .unwrap_or_else(|| Path::new("/tmp/prom_cua_screen.png"));
            let tool = caps
                .capture_tool
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("no capture backend available (`grim`/`scrot`)"))?;
            let status = Command::new(tool).arg(target).status()?;
            if !status.success() {
                bail!("screenshot command '{tool}' exited with {status}");
            }
            if *with_grid {
                let grid_path = target.with_extension("grid.png");
                let (anchors, b64) = annotate_png_with_som_grid(target, &grid_path, 4, 3)?;
                return Ok(serde_json::json!({
                    "ok": true,
                    "path": target.display().to_string(),
                    "grid_path": grid_path.display().to_string(),
                    "anchors": anchors,
                    "image_base64": b64,
                    "tool": tool,
                }));
            }
            let b64 = STANDARD.encode(std::fs::read(target)?);
            Ok(serde_json::json!({
                "ok": true,
                "path": target.display().to_string(),
                "image_base64": b64,
                "tool": tool,
            }))
        }
        CuaAction::ListWindows => {
            let clients = query_hyprland_windows().unwrap_or_else(|_| serde_json::json!([]));
            Ok(serde_json::json!({ "ok": true, "windows": clients }))
        }
        CuaAction::Wait { ms } => {
            std::thread::sleep(std::time::Duration::from_millis((*ms).min(5000)));
            Ok(serde_json::json!({ "ok": true, "waited_ms": (*ms).min(5000) }))
        }
        CuaAction::Done { summary } => Ok(serde_json::json!({ "ok": true, "done": summary })),
        launch @ CuaAction::Launch { .. } => {
            let cmds = build_input_commands(launch, &caps)?;
            let use_hypr = caps.session == DisplaySession::WaylandHyprland
                && caps.window_tool.as_deref() == Some("hyprctl");
            for (bin, args) in &cmds {
                if bin != "xdg-open" && !find_bin(bin) {
                    bail!("application or executable '{bin}' not found on PATH or desktop entries");
                }
                if use_hypr {
                    let mut eff_args = args.clone();
                    if matches!(bin.as_str(), "chromium" | "google-chrome" | "brave")
                        && !eff_args.iter().any(|a| a == "--force-renderer-accessibility")
                    {
                        eff_args.insert(0, "--force-renderer-accessibility".into());
                    }
                    let quoted: Vec<String> = eff_args
                        .iter()
                        .map(|a| {
                            if a.contains(' ') || a.contains('\'') || a.contains('"') {
                                format!("'{}'", a.replace('\'', "'\\''"))
                            } else {
                                a.clone()
                            }
                        })
                        .collect();
                    let dispatch_line = if quoted.is_empty() {
                        bin.clone()
                    } else {
                        format!("{bin} {}", quoted.join(" "))
                    };
                    let hypr_args = build_hypr_exec_args(&dispatch_line, hyprctl_is_lua());
                    if Command::new("hyprctl")
                        .args(&hypr_args)
                        .stdin(std::process::Stdio::null())
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .spawn()
                        .is_ok()
                    {
                        if !args.is_empty() && KNOWN_BROWSER_BINS.contains(&bin.as_str()) {
                            let clients = query_hyprland_windows().ok();
                            let plan = resolve_hypr_focus_plan(bin, hyprctl_is_lua(), clients.as_ref());
                            if plan.len() == 2 {
                                for fa in plan {
                                    let _ = Command::new("hyprctl").args(&fa).output();
                                }
                            }
                        }
                        continue;
                    }
                }
                Command::new(bin)
                    .args(args)
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn()
                    .with_context(|| format!("spawning '{bin}'"))?;
            }
            Ok(serde_json::json!({
                "ok": true,
                "launched": cmds,
            }))
        }
        other => {
            let mut cmds = build_input_commands(other, &caps)?;
            if matches!(other, CuaAction::FocusWindow { .. }) && cmds.len() == 1 {
                std::thread::sleep(std::time::Duration::from_millis(220));
                cmds = build_input_commands(other, &caps)?;
            }
            for (bin, args) in &cmds {
                if bin == "builtin-uinput" {
                    uinput::execute_uinput_args(args)?;
                    continue;
                }
                let out = Command::new(bin).args(args).output()?;
                let combined = format!(
                    "{}\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                let low_out = combined.to_ascii_lowercase();
                if !out.status.success()
                    || (bin == "hyprctl"
                        && (low_out.contains("window not found")
                            || low_out.contains("no such entity")
                            || low_out.contains("error:")))
                {
                    let detail = combined.trim();
                    if detail.is_empty() {
                        bail!("input command '{bin}' exited with {}", out.status);
                    }
                    bail!("input command '{bin}' failed: {detail}");
                }
            }
            Ok(serde_json::json!({
                "ok": true,
                "executed": cmds,
            }))
        }
    }
}
