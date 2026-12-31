//! Declarative Prometheus macros (`~/.config/prometheus/macros/*.json`).
//!
//! Chains CUA actions, prompts (routed to `main` or `worker`), shell commands, waits, OSD banners,
//! and non-blocking 3D viewer pops in one repeatable JSON definition.

use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MacroStep {
    /// Send a prompt to either `main` or a right-pane `worker` (optionally pinning a model/lane).
    Prompt {
        text: String,
        #[serde(default = "default_target")]
        target: String,
        #[serde(default)]
        model: Option<String>,
    },
    /// Execute a `prom-cua` action JSON object (`launch`, `click`, `type`, `key`, `screenshot`, etc.).
    Cua { action: Value },
    /// Run a background shell command (optionally holding the GPU lock).
    Cmd {
        cmd: String,
        #[serde(default)]
        gpu: bool,
    },
    /// Pause for `ms` milliseconds (clamped cleanly in runner).
    Wait { ms: u64 },
    /// Pop out a non-blocking `prom view <glb> [shader]` window.
    View {
        glb: String,
        #[serde(default = "default_shader")]
        shader: String,
    },
    /// Show a live desktop OSD status banner.
    Osd { text: String },
}

fn default_target() -> String {
    "main".to_string()
}

fn default_shader() -> String {
    "default".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MacroSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub hotkey: Option<String>,
    pub steps: Vec<MacroStep>,
}

/// Default user macro directory (`~/.config/prometheus/macros`).
pub fn default_macros_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg.trim()).join("prometheus/macros");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join(".config/prometheus/macros");
    }
    PathBuf::from("macros")
}

/// Curated starter macros always available out-of-the-box until overridden on disk.
pub fn builtin_macros() -> Vec<MacroSpec> {
    vec![
        MacroSpec {
            name: "screen-check".into(),
            description: "List Hyprland windows & capture labeled SoM screenshot".into(),
            hotkey: Some("F5".into()),
            steps: vec![
                MacroStep::Osd {
                    text: "Macro: screen-check".into(),
                },
                MacroStep::Cua {
                    action: serde_json::json!({ "action": "list_windows" }),
                },
                MacroStep::Cua {
                    action: serde_json::json!({
                        "action": "screenshot",
                        "with_grid": true,
                        "out_path": "/tmp/prom_cua_screen.png"
                    }),
                },
            ],
        },
        MacroSpec {
            name: "dual-scout".into(),
            description: "Ask Main to summarize current task & Worker to review fast".into(),
            hotkey: Some("F6".into()),
            steps: vec![
                MacroStep::Osd {
                    text: "Macro: dual-scout".into(),
                },
                MacroStep::Prompt {
                    target: "worker".into(),
                    model: None,
                    text: "Inspect active project status concisely and list top 3 risks.".into(),
                },
                MacroStep::Prompt {
                    target: "main".into(),
                    model: None,
                    text: "Summarize next concrete step for this session in 3 bullets.".into(),
                },
            ],
        },
        MacroSpec {
            name: "world-preview".into(),
            description: "Generate a quick island GLB and pop it open in a live viewer window".into(),
            hotkey: Some("F7".into()),
            steps: vec![
                MacroStep::Osd {
                    text: "Macro: world-preview".into(),
                },
                MacroStep::Prompt {
                    target: "main".into(),
                    model: None,
                    text: "Call gen_world to write /tmp/prom_macro_island.glb with biome=island seed=7 size_m=48, then confirm.".into(),
                },
                MacroStep::View {
                    glb: "/tmp/prom_macro_island.glb".into(),
                    shader: "default".into(),
                },
            ],
        },
    ]
}

/// Load user macros from `dir` merged over `builtin_macros()` (user macros win on name clash).
pub fn load_macros(dir: &Path) -> Vec<MacroSpec> {
    let mut macros = builtin_macros();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return macros;
    };
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    files.sort();
    for path in files {
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(spec) = serde_json::from_str::<MacroSpec>(&raw) else {
            continue;
        };
        if let Some(pos) = macros.iter().position(|m| m.name == spec.name) {
            macros[pos] = spec;
        } else {
            macros.push(spec);
        }
    }
    macros
}

/// Save a macro JSON definition to `<dir>/<sanitized-name>.json`.
pub fn save_macro(dir: &Path, spec: &MacroSpec) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let safe: String = spec
        .name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let path = dir.join(format!("{safe}.json"));
    std::fs::write(&path, format!("{}\n", serde_json::to_string_pretty(spec)?))?;
    Ok(path)
}
