//! Live desktop On-Screen Display (OSD) & detached terminal spawner for `prom live`.
//!
//! Writes structured status JSON to `/tmp/prom_osd.json` (tail-able by Waybar/Eww/Quickshell),
//! optionally flashes non-blocking `hyprctl notify` / `notify-send` alerts, and pops out
//! `prom view` in a separate terminal window without hijacking the main live chat TTY.

use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail};
use serde::Serialize;

pub const DEFAULT_OSD_STATUS_PATH: &str = "/tmp/prom_osd.json";

#[derive(Debug, Clone, Serialize)]
pub struct OsdStatus {
    pub ts_ms: u64,
    pub mode: String,
    pub model: String,
    pub cua_policy: String,
    pub activity: String,
    pub tok_per_s: f64,
    pub active_workers: usize,
}

/// Write live Prometheus status snapshot to `/tmp/prom_osd.json` atomically.
pub fn write_osd_status(status: &OsdStatus) {
    let p = Path::new(DEFAULT_OSD_STATUS_PATH);
    let tmp = Path::new("/tmp/prom_osd.json.tmp");
    if let Ok(json) = serde_json::to_string_pretty(status)
        && std::fs::write(tmp, json).is_ok()
    {
        let _ = std::fs::rename(tmp, p);
    }
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn find_bin(name: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).any(|dir| dir.join(name).is_file()))
        .unwrap_or(false)
}

/// Send a non-blocking, best-effort desktop OSD toast (`hyprctl notify` -> `notify-send`).
pub fn push_osd_toast(text: &str, timeout_ms: u64) {
    let clean = text.trim();
    if clean.is_empty() {
        return;
    }
    let has_hypr =
        std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() && find_bin("hyprctl");
    if has_hypr {
        let _ = Command::new("hyprctl")
            .args([
                "notify",
                "5",
                &timeout_ms.clamp(800, 6000).to_string(),
                "rgb(38bdf8)",
                clean,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
        return;
    }
    if find_bin("notify-send") {
        let _ = Command::new("notify-send")
            .args([
                "-t",
                &timeout_ms.clamp(800, 6000).to_string(),
                "-a",
                "Prometheus",
                "Prometheus Live",
                clean,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
}

/// Launch a command in a detached desktop terminal window (`kitty`, `foot`, `ghostty`, `alacritty`, `wezterm`).
pub fn spawn_detached_terminal(title: &str, cmd_args: &[String]) -> Result<String> {
    if cmd_args.is_empty() {
        bail!("spawn_detached_terminal requires at least one executable arg");
    }
    let term_candidates: &[(&str, &[&str])] = &[
        ("kitty", &["--title"]),
        ("ghostty", &["--title"]),
        ("foot", &["-T"]),
        ("alacritty", &["-T"]),
        ("wezterm", &["start", "--"]),
    ];

    for (term, prefix) in term_candidates {
        if !find_bin(term) {
            continue;
        }
        let mut full_args: Vec<String> = Vec::new();
        if *term == "wezterm" {
            full_args.extend(prefix.iter().map(|s| s.to_string()));
        } else {
            full_args.push(prefix[0].to_string());
            full_args.push(title.to_string());
            full_args.push(if *term == "foot" { "--" } else { "-e" }.to_string());
        }
        full_args.extend(cmd_args.iter().cloned());

        let has_hypr =
            std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() && find_bin("hyprctl");
        if has_hypr {
            let escaped: Vec<String> = full_args
                .iter()
                .map(|a| {
                    if a.contains(' ') || a.contains('"') || a.contains('\'') {
                        format!("'{}'", a.replace('\'', "'\\''"))
                    } else {
                        a.clone()
                    }
                })
                .collect();
            let dispatch_cmd = format!("{term} {}", escaped.join(" "));
            let st = Command::new("hyprctl")
                .args(["dispatch", "exec", &dispatch_cmd])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn();
            if st.is_ok() {
                return Ok(format!("hyprctl exec {term}"));
            }
        }
        Command::new(term)
            .args(&full_args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        return Ok(term.to_string());
    }
    bail!("no supported terminal emulator found (`kitty`, `ghostty`, `foot`, `alacritty`, `wezterm`)");
}
