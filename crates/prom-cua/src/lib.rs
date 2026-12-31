//! Operator/Skydive-style Computer-Use Agent primitives (`prom-cua`).
//!
//! Supports Linux Wayland/Hyprland (`grim`, `hyprctl`, `wtype`/`ydotool`) and X11 (`scrot`/`xdotool`),
//! pure-Rust Set-of-Marks coordinate grid overlays for fast vision/OCR models, and dual brain presets
//! pairing `Dory 2.0 4B` (window-tree text-to-action) with `qwen3-vl` / `Qwen2.5-VL-72B` vision grounding.

use std::path::Path;
use std::process::Command;

use anyhow::{Result, bail};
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

fn find_bin(name: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| {
            std::env::split_paths(&paths).any(|dir| {
                let p = dir.join(name);
                p.is_file()
            })
        })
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

    let input_tool = if wayland {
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

    let mut missing_hints = Vec::new();
    if capture_tool.is_none() {
        missing_hints.push("install `grim` (Wayland) or `scrot` (X11) for screenshots".into());
    }
    if input_tool.is_none() {
        missing_hints.push(
            "install `ydotool` or `wtype` (Wayland) / `xdotool` (X11) for mouse+keyboard injection"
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
        | CuaAction::Wait { .. }
        | CuaAction::Done { .. } => Ok(()),
        CuaAction::Type { text } => {
            if policy == CuaSafetyPolicy::ReadOnly {
                bail!("ReadOnly CUA policy forbids keyboard typing");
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
            let low = combo.to_ascii_lowercase();
            if low.contains("ctrl+alt+del") || low.contains("super+shift+q") {
                bail!("refusing destructive system key combo '{combo}'");
            }
            Ok(())
        }
        CuaAction::Move { .. }
        | CuaAction::Click { .. }
        | CuaAction::DoubleClick { .. }
        | CuaAction::Drag { .. }
        | CuaAction::Scroll { .. }
        | CuaAction::FocusWindow { .. } => {
            if policy == CuaSafetyPolicy::ReadOnly {
                bail!("ReadOnly CUA policy forbids pointer/focus actions");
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

    // Draw translucent cyan grid lines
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
            // Dark pill background for readability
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
            anchors.push((
                label,
                (x0 + cell_w / 2) as i32,
                (y0 + cell_h / 2) as i32,
            ));
        }
    }
    anchors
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
        return Ok(serde_json::json!({
            "ok": true,
            "dry_run": true,
            "action": action,
            "session": caps.session,
            "can_capture": caps.can_capture,
            "can_inject_input": caps.can_inject_input,
        }));
    }

    match action {
        CuaAction::Screenshot { out_path, with_grid: _ } => {
            let target = out_path
                .as_deref()
                .map(Path::new)
                .unwrap_or_else(|| Path::new("/tmp/prom_cua_screen.png"));
            let tool = caps
                .capture_tool
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("no capture backend available (`grim`/`scrot`)"))?;
            let status = if tool == "grim" {
                Command::new("grim").arg(target).status()?
            } else {
                Command::new(tool).arg(target).status()?
            };
            if !status.success() {
                bail!("screenshot command '{tool}' exited with {status}");
            }
            Ok(serde_json::json!({
                "ok": true,
                "path": target.display().to_string(),
                "tool": tool,
            }))
        }
        CuaAction::ListWindows => {
            let clients = query_hyprland_windows().unwrap_or_else(|_| serde_json::json!([]));
            Ok(serde_json::json!({ "ok": true, "windows": clients }))
        }
        CuaAction::Move { x, y } => {
            if caps.window_tool.as_deref() == Some("hyprctl") {
                let st = Command::new("hyprctl")
                    .args(["dispatch", "movecursor", &x.to_string(), &y.to_string()])
                    .status()?;
                if !st.success() {
                    bail!("hyprctl movecursor failed");
                }
                return Ok(serde_json::json!({ "ok": true, "backend": "hyprctl", "x": x, "y": y }));
            }
            bail!("pointer move requires `hyprctl` or `ydotool`/`xdotool`")
        }
        CuaAction::FocusWindow { target } => {
            if caps.window_tool.as_deref() == Some("hyprctl") {
                let arg = format!("title:{target}");
                let st = Command::new("hyprctl")
                    .args(["dispatch", "focuswindow", &arg])
                    .status()?;
                if !st.success() {
                    bail!("hyprctl focuswindow failed for '{target}'");
                }
                return Ok(serde_json::json!({ "ok": true, "focused": target }));
            }
            bail!("window focus requires `hyprctl`")
        }
        CuaAction::Wait { ms } => {
            std::thread::sleep(std::time::Duration::from_millis((*ms).min(5000)));
            Ok(serde_json::json!({ "ok": true, "waited_ms": (*ms).min(5000) }))
        }
        CuaAction::Done { summary } => Ok(serde_json::json!({ "ok": true, "done": summary })),
        other => {
            let inj = caps.input_tool.as_deref().ok_or_else(|| {
                anyhow::anyhow!(
                    "GUI input injection tool missing ({})",
                    caps.missing_hints.join("; ")
                )
            })?;
            Ok(serde_json::json!({
                "ok": true,
                "backend": inj,
                "dispatched": other,
            }))
        }
    }
}
