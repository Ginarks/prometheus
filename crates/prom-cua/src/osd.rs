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

static OSD_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Write any serializable JSON payload atomically via unique sibling temp file + rename.
pub(crate) fn atomic_write_json<T: Serialize>(p: &Path, val: &T) {
    use std::io::Write;
    let seq = OSD_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("prom.json");
    let tmp = p.with_file_name(format!(".{fname}.{}.{seq}.tmp", std::process::id()));
    let Ok(json) = serde_json::to_string_pretty(val) else {
        return;
    };
    let ok = (|| -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        f.write_all(json.as_bytes())?;
        Ok(())
    })();
    if ok.is_ok() {
        if std::fs::rename(&tmp, p).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    } else {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// Write live Prometheus status snapshot to `/tmp/prom_osd.json` atomically.
pub fn write_osd_status(status: &OsdStatus) {
    atomic_write_json(Path::new(DEFAULT_OSD_STATUS_PATH), status);
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Send a non-blocking, best-effort desktop OSD toast (`hyprctl notify` -> `notify-send`), reaping the child cleanly.
pub fn push_osd_toast(text: &str, timeout_ms: u64) {
    let clean: String = text
        .trim()
        .chars()
        .filter(|c| !c.is_control() || *c == ' ')
        .take(240)
        .collect();
    if clean.is_empty() {
        return;
    }
    let dur_s = timeout_ms.clamp(800, 6000).to_string();
    let has_hypr =
        std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() && crate::find_bin("hyprctl");
    let has_notify = crate::find_bin("notify-send");
    if !has_hypr && !has_notify {
        return;
    }
    std::thread::spawn(move || {
        let child = if has_hypr {
            Command::new("hyprctl")
                .args(["notify", "5", &dur_s, "rgb(38bdf8)", &clean])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
        } else {
            Command::new("notify-send")
                .args(["-t", &dur_s, "-a", "Prometheus", "--", "Prometheus Live", &clean])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
        };
        if let Ok(mut ch) = child {
            let _ = ch.wait();
        }
    });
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
        if !crate::find_bin(term) {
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
            std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() && crate::find_bin("hyprctl");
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
            let hypr_args = crate::build_hypr_exec_args(&dispatch_cmd, crate::hyprctl_is_lua());
            let st = Command::new("hyprctl")
                .args(&hypr_args)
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
