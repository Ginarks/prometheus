//! System controls & safety primitives: Linux AMDGPU/Ryzen power telemetry, bubblewrap (`bwrap`)
//! sandboxing, file-edit undo checkpoints, modular toolboxes, autonomy/reasoning gears, and
//! persistent Rust-native UI settings.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::process::CommandExt;

use anyhow::{Context, Result, bail};
use regex::Regex;
use serde::{Deserialize, Serialize};

// --------------------------------------------------------------------------- Power Telemetry

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PowerSnapshot {
    pub gpu_present: bool,
    pub gpu_cap_w: Option<u32>,
    pub gpu_min_w: Option<u32>,
    pub gpu_default_w: Option<u32>,
    pub gpu_max_w: Option<u32>,
    pub gpu_avg_w: Option<u32>,
    pub gpu_temp_edge_c: Option<i32>,
    pub gpu_temp_junc_c: Option<i32>,
    pub gpu_dpm: String,
    pub gpu_profile: String,
    pub cpu_governor: String,
    pub cpu_epp: String,
    pub cpu_boost: Option<bool>,
}

impl PowerSnapshot {
    pub fn compact_label(&self) -> String {
        let mut parts = Vec::new();
        if let Some(w) = self.gpu_avg_w {
            if let Some(cap) = self.gpu_cap_w {
                parts.push(format!("{w}/{cap}W"));
            } else {
                parts.push(format!("{w}W"));
            }
        } else if let Some(cap) = self.gpu_cap_w {
            parts.push(format!("cap {cap}W"));
        }
        if let Some(t) = self.gpu_temp_edge_c {
            parts.push(format!("{t}°C"));
        }
        if !self.cpu_epp.is_empty() {
            parts.push(self.cpu_epp.clone());
        }
        if parts.is_empty() {
            "n/a".to_string()
        } else {
            parts.join(" · ")
        }
    }
}

fn read_sysfs_str(p: &Path) -> String {
    std::fs::read_to_string(p)
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

fn read_watts(p: &Path) -> Option<u32> {
    let raw = read_sysfs_str(p).parse::<u64>().ok()?;
    Some(((raw + 500_000) / 1_000_000) as u32)
}

fn read_temp_c(p: &Path) -> Option<i32> {
    let raw = read_sysfs_str(p).parse::<i64>().ok()?;
    Some(((raw + 500) / 1000) as i32)
}

fn find_amdgpu_dirs(drm_root: &Path) -> Option<(PathBuf, PathBuf)> {
    let entries = std::fs::read_dir(drm_root).ok()?;
    let mut cards: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with("card") && !n.contains('-'))
                .unwrap_or(false)
        })
        .collect();
    cards.sort();
    for card in cards {
        let dev = card.join("device");
        let hwmon_dir = dev.join("hwmon");
        let Ok(hms) = std::fs::read_dir(&hwmon_dir) else {
            continue;
        };
        for hm in hms.flatten().map(|e| e.path()) {
            if read_sysfs_str(&hm.join("name")) == "amdgpu" && hm.join("power1_cap").exists() {
                return Some((dev, hm));
            }
        }
    }
    None
}

/// Read live Linux AMDGPU + cpufreq telemetry from sysfs.
pub fn read_power_snapshot() -> Option<PowerSnapshot> {
    read_power_snapshot_from(Path::new("/sys/class/drm"), Path::new("/sys/devices/system/cpu"))
}

pub fn read_power_snapshot_from(drm_root: &Path, cpu_root: &Path) -> Option<PowerSnapshot> {
    let amd = find_amdgpu_dirs(drm_root);
    let cpu0 = cpu_root.join("cpu0/cpufreq");
    let cpu_governor = read_sysfs_str(&cpu0.join("scaling_governor"));
    let cpu_epp = read_sysfs_str(&cpu0.join("energy_performance_preference"));
    let boost_raw = read_sysfs_str(&cpu_root.join("cpufreq/boost"));
    let cpu_boost = match boost_raw.as_str() {
        "1" => Some(true),
        "0" => Some(false),
        _ => None,
    };
    if amd.is_none() && cpu_governor.is_empty() && cpu_epp.is_empty() {
        return None;
    }
    if let Some((dev, hm)) = amd {
        let raw_prof = read_sysfs_str(&dev.join("pp_power_profile_mode"));
        let gpu_profile = raw_prof
            .lines()
            .find(|l| l.contains('*'))
            .map(|l| {
                l.split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .replace("*:", "")
                    .replace('*', "")
                    .trim()
                    .to_string()
            })
            .unwrap_or_default();
        Some(PowerSnapshot {
            gpu_present: true,
            gpu_cap_w: read_watts(&hm.join("power1_cap")),
            gpu_min_w: read_watts(&hm.join("power1_cap_min")),
            gpu_default_w: read_watts(&hm.join("power1_cap_default")),
            gpu_max_w: read_watts(&hm.join("power1_cap_max")),
            gpu_avg_w: read_watts(&hm.join("power1_average")),
            gpu_temp_edge_c: read_temp_c(&hm.join("temp1_input")),
            gpu_temp_junc_c: read_temp_c(&hm.join("temp2_input")),
            gpu_dpm: read_sysfs_str(&dev.join("power_dpm_force_performance_level")),
            gpu_profile,
            cpu_governor,
            cpu_epp,
            cpu_boost,
        })
    } else {
        Some(PowerSnapshot {
            gpu_present: false,
            cpu_governor,
            cpu_epp,
            cpu_boost,
            ..Default::default()
        })
    }
}

/// Apply `eco`, `overnight`, or `auto` power profile using `~/.gintools/scripts/power_tune.sh` if present.
pub fn apply_power_profile(mode: &str) -> Result<String> {
    let norm = match mode.trim().to_ascii_lowercase().as_str() {
        "eco" | "balanced" | "sweetspot" => "eco",
        "overnight" | "night" | "low" => "overnight",
        "auto" | "stock" | "reset" | "default" => "auto",
        other => bail!("unknown power mode '{other}' (use eco|overnight|auto|status)"),
    };
    let home = std::env::var("HOME").unwrap_or_default();
    let script = PathBuf::from(home).join(".gintools/scripts/power_tune.sh");
    if !script.is_file() {
        bail!("power_tune.sh not found at {}", script.display());
    }
    let out = Command::new("bash")
        .arg(&script)
        .arg(norm)
        .output()
        .with_context(|| format!("running {}", script.display()))?;
    let mut txt = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
    if !err.is_empty() {
        if !txt.is_empty() {
            txt.push('\n');
        }
        txt.push_str(&err);
    }
    if !out.status.success() {
        bail!("power_tune.sh exited {}: {txt}", out.status);
    }
    Ok(if txt.is_empty() {
        format!("Applied power profile '{norm}'.")
    } else {
        txt
    })
}

// --------------------------------------------------------------------------- Sandboxes (Bubblewrap & Docker/Podman)

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SandboxMode {
    #[default]
    Off,
    Bwrap,
    Docker,
    DockerOffline,
    Podman,
    PodmanOffline,
}

impl SandboxMode {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bwrap" | "bubblewrap" => SandboxMode::Bwrap,
            "docker" => SandboxMode::Docker,
            "docker-offline" | "docker-isolated" => SandboxMode::DockerOffline,
            "podman" => SandboxMode::Podman,
            "podman-offline" | "podman-isolated" => SandboxMode::PodmanOffline,
            _ => SandboxMode::Off,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            SandboxMode::Off => "off",
            SandboxMode::Bwrap => "bwrap",
            SandboxMode::Docker => "docker",
            SandboxMode::DockerOffline => "docker-offline",
            SandboxMode::Podman => "podman",
            SandboxMode::PodmanOffline => "podman-offline",
        }
    }

    pub fn container_runtime(self) -> Option<(&'static str, bool)> {
        match self {
            SandboxMode::Docker => Some(("docker", false)),
            SandboxMode::DockerOffline => Some(("docker", true)),
            SandboxMode::Podman => Some(("podman", false)),
            SandboxMode::PodmanOffline => Some(("podman", true)),
            _ => None,
        }
    }
}

/// Return true when an executable named `name` exists on `PATH`.
pub fn find_bin(name: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).any(|d| d.join(name).is_file()))
        .unwrap_or(false)
}

/// Resolve Prometheus per-user config directory (`$XDG_CONFIG_HOME/prometheus` or `$HOME/.config/prometheus`).
pub fn prometheus_config_dir() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
        && !xdg.trim().is_empty()
    {
        return Some(PathBuf::from(xdg.trim()).join("prometheus"));
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return Some(PathBuf::from(home).join(".config/prometheus"));
    }
    None
}

pub fn is_bwrap_available() -> bool {
    find_bin("bwrap")
}

pub fn is_container_available(runtime: &str) -> bool {
    find_bin(runtime)
}

/// Secret environment variables stripped before running agent shell subprocesses or hooks.
pub const SECRET_ENV_KEYS: &[&str] = &[
    "GIN_REMOTE_API_KEY",
    "NANOGPT_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "PROM_VAULT_PASSPHRASE",
    "AWS_SECRET_ACCESS_KEY",
];

fn workspace_secret_env_files(resolved_cwd: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(resolved_cwd) else {
        return out;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if !p.is_file() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let low = name.to_ascii_lowercase();
        let is_template = matches!(
            low.as_str(),
            ".env.example" | ".env.template" | ".env.sample" | ".env.dist"
        );
        if (low == ".env" || (low.starts_with(".env.") && !is_template)) && !is_template {
            out.push(p);
        }
    }
    out.sort();
    out
}

/// Build hardened ephemeral Docker/Podman argv scoping writes strictly to `/workspace`.
pub fn build_container_args(
    runtime: &str,
    shell_cmd: &str,
    cwd: &Path,
    network_none: bool,
) -> Vec<String> {
    let resolved_cwd = cwd.canonicalize().unwrap_or_else(|_| cwd.to_path_buf());
    let is_host_root = resolved_cwd == Path::new("/");
    let image = std::env::var("PROM_SANDBOX_IMAGE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "alpine:latest".to_string());
    let mut argv = vec![
        runtime.to_string(),
        "run".into(),
        "--rm".into(),
        "--cap-drop".into(),
        "ALL".into(),
        "--security-opt".into(),
        "no-new-privileges".into(),
        "--pids-limit".into(),
        "256".into(),
    ];
    if network_none {
        argv.push("--network".into());
        argv.push("none".into());
    }
    if is_host_root {
        argv.extend(["--tmpfs".into(), "/workspace:rw".into()]);
    } else {
        argv.extend([
            "-v".into(),
            format!("{}:/workspace:rw", resolved_cwd.display()),
        ]);
        if resolved_cwd.join(".git/hooks").is_dir() {
            argv.extend([
                "-v".into(),
                format!("{}:/workspace/.git/hooks:ro", resolved_cwd.join(".git/hooks").display()),
            ]);
        }
        for env_file in workspace_secret_env_files(&resolved_cwd) {
            if let Some(name) = env_file.file_name().and_then(|s| s.to_str()) {
                argv.extend(["-v".into(), format!("/dev/null:/workspace/{name}:ro")]);
            }
        }
    }
    argv.extend([
        "-w".into(),
        "/workspace".into(),
        image,
        "sh".into(),
        "-c".into(),
        shell_cmd.to_string(),
    ]);
    argv
}

/// Build `bwrap` isolation argv: read-only root `/`, writable `cwd`, sensitive dotfiles & `.git/hooks` protected.
pub fn build_bwrap_args(inner_argv: &[&str], cwd: &Path, hide_sensitive: bool) -> Vec<String> {
    let resolved_cwd = cwd.canonicalize().unwrap_or_else(|_| cwd.to_path_buf());
    let mut argv = vec![
        "bwrap".to_string(),
        "--die-with-parent".into(),
        "--ro-bind".into(),
        "/".into(),
        "/".into(),
        "--dev".into(),
        "/dev".into(),
        "--proc".into(),
        "/proc".into(),
        "--tmpfs".into(),
        "/tmp".into(),
    ];
    if hide_sensitive && let Ok(home_raw) = std::env::var("HOME") {
        let home = PathBuf::from(home_raw);
        for rel in [".ssh", ".gnupg", ".aws", ".kube", ".docker", ".config/gh"] {
            let cand = home.join(rel);
            if cand.is_dir() && !resolved_cwd.starts_with(&cand) {
                argv.push("--tmpfs".into());
                argv.push(cand.display().to_string());
            }
        }
        for rel in [
            ".netrc",
            ".git-credentials",
            ".npmrc",
            ".pypirc",
            ".gintools/.env",
            ".config/prometheus/.env",
        ] {
            let env_file = home.join(rel);
            if env_file.is_file() {
                argv.push("--ro-bind".into());
                argv.push("/dev/null".into());
                argv.push(env_file.display().to_string());
            }
        }
    }
    let cwd_str = resolved_cwd.display().to_string();
    argv.push("--bind".into());
    argv.push(cwd_str.clone());
    argv.push(cwd_str.clone());
    if hide_sensitive {
        for ws_env in workspace_secret_env_files(&resolved_cwd) {
            argv.extend(["--ro-bind".into(), "/dev/null".into(), ws_env.display().to_string()]);
        }
        let hooks_dir = resolved_cwd.join(".git/hooks");
        if hooks_dir.is_dir() {
            let hd = hooks_dir.display().to_string();
            argv.extend(["--ro-bind".into(), hd.clone(), hd]);
        }
    }
    argv.push("--chdir".into());
    argv.push(cwd_str);
    argv.push("--".into());
    for a in inner_argv {
        argv.push((*a).to_string());
    }
    argv
}

// --------------------------------------------------------------------------- Undo Checkpoints

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileCheckpoint {
    pub path: PathBuf,
    pub existed: bool,
    pub previous_bytes: Vec<u8>,
    pub label: String,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct UndoStack {
    entries: Vec<FileCheckpoint>,
}

pub fn default_undo_journal_path() -> PathBuf {
    prometheus_config_dir()
        .map(|d| d.join("undo_journal.json"))
        .unwrap_or_else(|| PathBuf::from("undo_journal.json"))
}

impl UndoStack {
    pub fn load_from_file(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str::<Self>(&s).ok())
            .unwrap_or_default()
    }

    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        if let Some(par) = path.parent() {
            std::fs::create_dir_all(par)?;
        }
        let clipped = Self {
            entries: self.entries.iter().rev().take(24).cloned().rev().collect(),
        };
        atomic_write_bytes_with_mode(path, serde_json::to_string(&clipped)?.as_bytes(), Some(0o600))?;
        Ok(())
    }
    pub fn capture(&mut self, path: &Path, label: impl Into<String>) {
        if let Ok(meta) = std::fs::symlink_metadata(path)
            && meta.len() > 2 * 1024 * 1024
        {
            return;
        }
        let (existed, previous_bytes) = match std::fs::read(path) {
            Ok(b) => (true, b),
            Err(_) => (false, Vec::new()),
        };
        self.entries.push(FileCheckpoint {
            path: path.to_path_buf(),
            existed,
            previous_bytes,
            label: label.into(),
        });
        if self.entries.len() > 64 {
            self.entries.remove(0);
        }
    }

    pub fn list(&self) -> Vec<String> {
        self.entries
            .iter()
            .enumerate()
            .rev()
            .map(|(i, c)| {
                format!(
                    "#{} [{}] {}",
                    i + 1,
                    if c.existed { "mod" } else { "new" },
                    c.path.display()
                )
            })
            .collect()
    }

    pub fn restore_last(&mut self) -> Result<String> {
        let cp = self
            .entries
            .pop()
            .ok_or_else(|| anyhow::anyhow!("no file checkpoints to undo"))?;
        Self::apply_cp(&cp)
    }

    /// Restore the newest checkpoint whose path lives inside `cwd` (`Twigpine/zero` cross-folder safety).
    pub fn restore_last_in_scope(&mut self, cwd: &Path) -> Result<String> {
        let canon_cwd = cwd.canonicalize().unwrap_or_else(|_| cwd.to_path_buf());
        let pos = self
            .entries
            .iter()
            .rposition(|cp| {
                let p = cp.path.canonicalize().unwrap_or_else(|_| cp.path.clone());
                p.starts_with(&canon_cwd) || cp.path.starts_with(cwd)
            })
            .ok_or_else(|| anyhow::anyhow!("no file checkpoints inside {}", cwd.display()))?;
        let cp = self.entries.remove(pos);
        Self::apply_cp(&cp)
    }

    pub fn restore_index(&mut self, one_based: usize) -> Result<String> {
        if one_based == 0 || one_based > self.entries.len() {
            bail!("checkpoint #{one_based} out of range (1..={})", self.entries.len());
        }
        let cp = self.entries.remove(one_based - 1);
        Self::apply_cp(&cp)
    }

    fn apply_cp(cp: &FileCheckpoint) -> Result<String> {
        if std::fs::symlink_metadata(&cp.path).is_ok_and(|m| m.file_type().is_symlink()) {
            bail!("refusing undo checkpoint restore/removal through symlink `{}`", cp.path.display());
        }
        if cp.existed {
            atomic_write_bytes(&cp.path, &cp.previous_bytes)?;
            Ok(format!("Restored {} ({})", cp.path.display(), cp.label))
        } else {
            if cp.path.exists() {
                std::fs::remove_file(&cp.path)?;
            }
            Ok(format!("Removed newly created {} ({})", cp.path.display(), cp.label))
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

// --------------------------------------------------------------------------- Gears, Toolboxes & Settings

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolboxKit {
    All,
    Auto,
    Tree,
    Code,
    ThreeD,
    Cua,
    Web,
    Min,
}

impl ToolboxKit {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => ToolboxKit::Auto,
            "tree" | "folders" => ToolboxKit::Tree,
            "code" | "coding" | "dev" => ToolboxKit::Code,
            "3d" | "threed" | "world" => ToolboxKit::ThreeD,
            "cua" | "desktop" | "gui" => ToolboxKit::Cua,
            "web" | "research" => ToolboxKit::Web,
            "min" | "minimal" | "none" => ToolboxKit::Min,
            _ => ToolboxKit::All,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ToolboxKit::All => "all",
            ToolboxKit::Auto => "auto",
            ToolboxKit::Tree => "tree",
            ToolboxKit::Code => "code",
            ToolboxKit::ThreeD => "3d",
            ToolboxKit::Cua => "cua",
            ToolboxKit::Web => "web",
            ToolboxKit::Min => "min",
        }
    }
}

/// Infer the leanest `ToolboxKit` for `prompt` when `kit == ToolboxKit::Auto`.
pub fn resolve_toolbox_auto(kit: ToolboxKit, prompt: &str) -> ToolboxKit {
    if kit != ToolboxKit::Auto {
        return kit;
    }
    let low = prompt.to_ascii_lowercase();
    let has_3d = ["glb", "world", "terrain", "biome", "3d", "render", "shader", "mesh", "actor", "scene", "compose"]
        .iter()
        .any(|k| low.contains(k));
    let has_cua = ["hyprland", "window", "screenshot", "click", "desktop", "cua", "gui", "launch "]
        .iter()
        .any(|k| low.contains(k));
    let has_web = ["http://", "https://", "scrape", "web_search", "docs", "rerank", "url", "search the web"]
        .iter()
        .any(|k| low.contains(k));
    match (has_3d, has_cua, has_web) {
        (true, false, false) => ToolboxKit::ThreeD,
        (false, true, false) => ToolboxKit::Cua,
        (false, false, true) => ToolboxKit::Web,
        (false, false, false) => ToolboxKit::Code,
        _ => ToolboxKit::All,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AutonomyMode {
    Prompt,
    Cautious,
    Unleashed,
}

impl AutonomyMode {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "prompt" | "ask" | "strict" => AutonomyMode::Prompt,
            "cautious" | "safe" => AutonomyMode::Cautious,
            _ => AutonomyMode::Unleashed,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            AutonomyMode::Prompt => "prompt",
            AutonomyMode::Cautious => "cautious",
            AutonomyMode::Unleashed => "unleashed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Auto,
    Low,
    High,
    Max,
    Off,
}

impl ReasoningEffort {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "low" | "fast" => ReasoningEffort::Low,
            "high" | "deep" => ReasoningEffort::High,
            "max" | "xhigh" => ReasoningEffort::Max,
            "off" | "none" | "0" => ReasoningEffort::Off,
            _ => ReasoningEffort::Auto,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::Auto => "auto",
            ReasoningEffort::Low => "low",
            ReasoningEffort::High => "high",
            ReasoningEffort::Max => "max",
            ReasoningEffort::Off => "off",
        }
    }

    pub fn api_value(self) -> Option<&'static str> {
        match self {
            ReasoningEffort::Low => Some("low"),
            ReasoningEffort::High => Some("high"),
            ReasoningEffort::Max => Some("high"),
            ReasoningEffort::Off => Some("none"),
            ReasoningEffort::Auto => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromSettings {
    #[serde(default = "d_layout")]
    pub layout: String,
    #[serde(default = "d_split")]
    pub split_pct: usize,
    #[serde(default = "d_true")]
    pub show_thoughts: bool,
    #[serde(default = "d_true")]
    pub verbose_tools: bool,
    #[serde(default = "d_true")]
    pub osd_enabled: bool,
    #[serde(default)]
    pub sandbox_bwrap: bool,
    #[serde(default)]
    pub sandbox_mode: SandboxMode,
    #[serde(default)]
    pub auto_test: bool,
    #[serde(default = "d_autonomy")]
    pub autonomy: AutonomyMode,
    #[serde(default = "d_reasoning")]
    pub reasoning: ReasoningEffort,
    #[serde(default = "d_toolbox")]
    pub toolbox: ToolboxKit,
    #[serde(default = "d_prefer")]
    pub prefer_moe: String,
    #[serde(default = "d_vpn")]
    pub vpn_mode: String,
}

fn d_layout() -> String { "split".into() }
fn d_split() -> usize { 56 }
fn d_true() -> bool { true }
fn d_autonomy() -> AutonomyMode { AutonomyMode::Unleashed }
fn d_reasoning() -> ReasoningEffort { ReasoningEffort::Auto }
fn d_toolbox() -> ToolboxKit { ToolboxKit::All }
fn d_prefer() -> String { "balanced".into() }
fn d_vpn() -> String { "off".into() }

impl Default for PromSettings {
    fn default() -> Self {
        Self {
            layout: d_layout(),
            split_pct: d_split(),
            show_thoughts: true,
            verbose_tools: true,
            osd_enabled: true,
            sandbox_bwrap: false,
            sandbox_mode: SandboxMode::Off,
            auto_test: false,
            autonomy: AutonomyMode::Unleashed,
            reasoning: ReasoningEffort::Auto,
            toolbox: ToolboxKit::All,
            prefer_moe: d_prefer(),
            vpn_mode: d_vpn(),
        }
    }
}

pub fn prom_settings_path() -> PathBuf {
    prometheus_config_dir()
        .map(|d| d.join("settings.json"))
        .unwrap_or_else(|| PathBuf::from("prom_settings.json"))
}

pub fn load_prom_settings() -> PromSettings {
    std::fs::read_to_string(prom_settings_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

/// Atomically write `bytes` to `path` via a sibling temp file + rename (`alphacode` persistence guard).
static TMP_WRITE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Return `true` when `path` points to a local secret/credential file (`.env*`, SSH keys, `.netrc`, `vault.bin`, etc.).
pub fn is_sensitive_credential_path(path: &Path) -> bool {
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if fname == ".env"
        || fname.starts_with(".env.")
        || matches!(
            fname.as_str(),
            "id_rsa"
                | "id_ed25519"
                | "id_ecdsa"
                | ".git-credentials"
                | ".netrc"
                | ".npmrc"
                | ".pypirc"
                | "credentials.json"
                | "vault.bin"
        )
    {
        return true;
    }
    matches!(
        path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref(),
        Some("pem" | "key" | "p12" | "pfx")
    )
}

/// Infallible `usize` clamp (`lo.min(hi)..=hi`) that never panics on narrow viewports.
pub fn safe_clamp(val: usize, lo: usize, hi: usize) -> usize {
    val.clamp(lo.min(hi), hi)
}

/// UTF-8 char-boundary safe string slice (`atuinsh/atuin` safe clipping).
pub fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Remove orphaned `.tmp` files older than `max_age_secs` inside `dir`.
pub fn cleanup_stale_tmp_files(dir: &Path, max_age_secs: u64) -> usize {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    let now = std::time::SystemTime::now();
    let mut removed = 0usize;
    for ent in rd.flatten() {
        let p = ent.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !(name.starts_with('.') && name.ends_with(".tmp")) || !p.is_file() {
            continue;
        }
        let stale = ent
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| now.duration_since(t).ok())
            .is_some_and(|d| d.as_secs() >= max_age_secs);
        if stale && std::fs::remove_file(&p).is_ok() {
            removed += 1;
        }
    }
    removed
}

pub fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    atomic_write_bytes_with_mode(path, bytes, None)
}

/// Crash-safe `create_new` + `sync_all` + optional Unix permission mode + atomic rename.
pub fn atomic_write_bytes_with_mode(path: &Path, bytes: &[u8], unix_mode: Option<u32>) -> Result<()> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("prom_tmp");
    let seq = TMP_WRITE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_file_name(format!(".{fname}.{}.{seq}.tmp", std::process::id()));
    let write_res = (|| -> Result<()> {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .with_context(|| format!("creating temp {}", tmp.display()))?;
        #[cfg(unix)]
        if let Some(mode) = unix_mode {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(mode));
        }
        #[cfg(not(unix))]
        let _ = unix_mode;
        f.write_all(bytes)
            .with_context(|| format!("writing {}", tmp.display()))?;
        f.sync_all()
            .with_context(|| format!("syncing {}", tmp.display()))?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("renaming {} -> {}", tmp.display(), path.display()));
    }
    Ok(())
}

pub fn save_prom_settings(s: &PromSettings) -> Result<()> {
    let p = prom_settings_path();
    let body = format!("{}\n", serde_json::to_string_pretty(s)?);
    atomic_write_bytes_with_mode(&p, body.as_bytes(), Some(0o600))
}

// --------------------------------------------------------------------------- Shell Risk Policy & Hooks

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShellRisk {
    Safe,
    NeedsApproval(String),
    Blocked(String),
}

const READ_ONLY_VERBS: &[&str] = &[
    "ls", "pwd", "cat", "head", "tail", "rg", "grep", "find", "wc", "sort", "uniq",
    "cut", "tr", "echo", "printf", "which", "stat", "file", "du", "df", "realpath",
    "readlink", "dirname", "basename", "uname", "date", "whoami", "id", "cargo", "pytest",
];

/// Classify a shell command under active `AutonomyMode` (parity with `core/policy.py`).
pub fn classify_shell_command(cmd: &str, mode: AutonomyMode) -> ShellRisk {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return ShellRisk::Safe;
    }
    let low = trimmed.to_ascii_lowercase();

    // Always block extreme system-destroying idioms unless explicitly unleashed.
    let kills_root = low.contains("rm -rf / ")
        || low.ends_with("rm -rf /")
        || low.contains("rm -fr / ")
        || low.ends_with("rm -fr /")
        || low.contains("rm -rf /*");
    if kills_root
        || ["mkfs", ":(){:|:&};:", "dd if="]
            .iter()
            .any(|cat| low.contains(cat))
    {
        return if mode == AutonomyMode::Unleashed {
            ShellRisk::Safe
        } else {
            ShellRisk::Blocked(format!("destructive system command blocked under {mode:?}"))
        };
    }
    if mode == AutonomyMode::Unleashed {
        return ShellRisk::Safe;
    }

    let first_tok = trimmed.split_whitespace().next().unwrap_or("");
    let verb = Path::new(first_tok)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(first_tok)
        .to_ascii_lowercase();

    for risky in [
        "sudo", "su", "doas", "pkexec", "shutdown", "reboot", "poweroff", "halt",
        "eval", "exec", "env", "xargs", "nohup",
    ] {
        if verb == risky || low.contains(&format!(" {risky} ")) {
            return ShellRisk::NeedsApproval(format!("privileged/wrapper verb '{risky}'"));
        }
    }
    if matches!(verb.as_str(), "sh" | "bash" | "zsh" | "dash" | "fish") {
        return ShellRisk::NeedsApproval(format!("nested shell invocation '{verb}'"));
    }
    if verb == "systemctl"
        && (low.contains(" start ")
            || low.contains(" stop ")
            || low.contains(" restart ")
            || low.contains(" disable ")
            || low.contains(" enable "))
    {
        return ShellRisk::NeedsApproval("mutating systemctl action".into());
    }
    if low.contains("git push") || low.contains("git reset --hard") || low.contains("rm ") {
        return ShellRisk::NeedsApproval("mutating/destructive workspace command".into());
    }
    if ["&&", "||", ";", "|", "$(", "<(", ">(", "`", "$'", ">", "<", "\n", "\r"]
        .iter()
        .any(|op| trimmed.contains(op))
    {
        return ShellRisk::NeedsApproval("compound/redirection/subshell shell expression".into());
    }

    if mode != AutonomyMode::Unleashed
        && [
            ".env",
            "id_rsa",
            "id_ed25519",
            "vault.enc",
            ".aws/credentials",
            ".netrc",
            ".npmrc",
            ".pypirc",
            ".git-credentials",
            "secrets.json",
        ]
            .iter()
            .any(|sec| low.contains(sec))
    {
        return ShellRisk::NeedsApproval("reading or referencing sensitive secret file".into());
    }
    if mode == AutonomyMode::Cautious && READ_ONLY_VERBS.contains(&verb.as_str()) {
        if verb == "git" {
            if [
                "core.sshcommand",
                "core.fsmonitor",
                "diff.external",
                "credential.helper",
                "alias.",
                "--upload-pack",
                "--exec",
            ]
            .iter()
            .any(|flag| low.contains(flag))
            {
                return ShellRisk::NeedsApproval("git external command configuration".into());
            }
            let sub = trimmed.split_whitespace().nth(1).unwrap_or("");
            if matches!(sub, "status" | "diff" | "log" | "branch" | "show" | "rev-parse") {
                return ShellRisk::Safe;
            }
            return ShellRisk::NeedsApproval(format!("git {sub}"));
        }
        return ShellRisk::Safe;
    }
    ShellRisk::NeedsApproval(format!("shell `{verb}` requires approval under {mode:?}"))
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HooksConfig {
    #[serde(default)]
    pub pre_tool: Vec<String>,
    #[serde(default)]
    pub post_tool: Vec<String>,
}

pub fn load_hooks_config(cwd: &Path) -> HooksConfig {
    let candidates = [
        cwd.join(".prometheus/hooks.json"),
        crate::memory::default_data_dir().join("hooks.json"),
    ];
    for p in candidates {
        if p.is_file()
            && let Ok(raw) = std::fs::read_to_string(&p)
            && let Ok(cfg) = serde_json::from_str::<HooksConfig>(&raw)
        {
            return cfg;
        }
    }
    HooksConfig::default()
}

/// Generate a systemd user service applying `power_tune.sh` automatically on boot.
pub fn generate_power_persist_unit(mode: &str) -> Result<String> {
    let norm = match mode.trim().to_ascii_lowercase().as_str() {
        "overnight" | "night" | "low" => "overnight",
        "auto" | "stock" | "default" => "auto",
        _ => "eco",
    };
    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/user".into());
    let script = PathBuf::from(&home).join(".gintools/scripts/power_tune.sh");
    Ok(format!(
        "[Unit]\nDescription=Prometheus Power Sweet-Spot ({norm})\nAfter=default.target\n\n[Service]\nType=oneshot\nExecStart=/usr/bin/bash {} {norm}\nRemainAfterExit=yes\n\n[Install]\nWantedBy=default.target\n",
        script.display()
    ))
}

pub fn install_power_persist_unit(mode: &str) -> Result<PathBuf> {
    let unit = generate_power_persist_unit(mode)?;
    let home = std::env::var("HOME").unwrap_or_default();
    let dir = PathBuf::from(home).join(".config/systemd/user");
    std::fs::create_dir_all(&dir)?;
    let dst = dir.join("prom-power.service");
    std::fs::write(&dst, unit)?;
    Ok(dst)
}

/// Portable temp path under `std::env::temp_dir()`.
pub fn prom_temp_path(file_name: &str) -> PathBuf {
    std::env::temp_dir().join(file_name)
}

/// Portable foreground GPU slot lock path (`<temp>/prom_fg_slot.lock`).
pub fn prom_fg_lock_path() -> PathBuf {
    prom_temp_path("prom_fg_slot.lock")
}

/// Foreground GPU slot lock (`<temp>/prom_fg_slot.lock`) for heartbeat coexistence.
pub fn try_acquire_fg_lock(owner: &str) -> bool {
    use std::io::Write;
    let p = prom_fg_lock_path();
    if let Ok(raw) = std::fs::read_to_string(&p) {
        let stale = match raw.lines().next().and_then(|s| s.trim().parse::<u32>().ok()) {
            Some(pid) if pid == std::process::id() => return true,
            Some(pid) => !Path::new(&format!("/proc/{pid}")).exists(),
            None => true,
        };
        if !stale {
            return false;
        }
        let _ = std::fs::remove_file(&p);
    }
    let body = format!("{}\n{}\n", std::process::id(), owner);
    let Ok(mut f) = std::fs::OpenOptions::new().write(true).create_new(true).open(&p) else {
        return false;
    };
    f.write_all(body.as_bytes()).is_ok()
}

pub fn release_fg_lock() {
    let p = prom_fg_lock_path();
    if let Ok(raw) = std::fs::read_to_string(&p)
        && raw.lines().next().and_then(|s| s.trim().parse::<u32>().ok()) == Some(std::process::id())
    {
        let _ = std::fs::remove_file(&p);
    }
}

/// RAII guard for the foreground GPU lock (`/tmp/prom_fg_slot.lock`).
pub struct FgLockGuard {
    pub acquired: bool,
}

impl FgLockGuard {
    pub fn enter(owner: &str) -> Self {
        Self {
            acquired: try_acquire_fg_lock(owner),
        }
    }
}

impl Drop for FgLockGuard {
    fn drop(&mut self) {
        if self.acquired {
            release_fg_lock();
        }
    }
}

/// Run configured `pre_tool` or `post_tool` shell hooks cleanly (best-effort, timeout-bounded, process-group reaped).
pub fn run_lifecycle_hook(phase: &str, tool: &str, args_preview: &str, cwd: &Path) -> Result<()> {
    let cfg = load_hooks_config(cwd);
    let cmds = match phase {
        "pre_tool" => &cfg.pre_tool,
        "post_tool" => &cfg.post_tool,
        _ => return Ok(()),
    };
    let timeout_secs = std::env::var("PROM_HOOK_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(15);
    let deadline_dur = Duration::from_secs(timeout_secs);

    for hook in cmds {
        if hook.trim().is_empty() {
            continue;
        }
        let mut proc_cmd = Command::new("sh");
        proc_cmd
            .args(["-c", hook])
            .current_dir(cwd)
            .env("PROM_HOOK_PHASE", phase)
            .env("PROM_TOOL", tool)
            .env("PROM_ARGS", args_preview)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        proc_cmd.process_group(0);
        for secret_env in SECRET_ENV_KEYS {
            proc_cmd.env_remove(secret_env);
        }
        let mut child = proc_cmd.spawn()?;
        let started = Instant::now();
        loop {
            match child.try_wait()? {
                Some(st) => {
                    if !st.success() {
                        let mut err_buf = Vec::new();
                        if let Some(se) = child.stderr.take() {
                            use std::io::Read;
                            let _ = se.take(4096).read_to_end(&mut err_buf);
                        }
                        let err = String::from_utf8_lossy(&err_buf);
                        bail!("hook '{hook}' failed ({phase}): {}", truncate_utf8(err.trim(), 600));
                    }
                    break;
                }
                None if started.elapsed() >= deadline_dur => {
                    #[cfg(unix)]
                    {
                        let _ = Command::new("kill")
                            .args(["-KILL", &format!("-{}", child.id())])
                            .stdin(Stdio::null())
                            .stdout(Stdio::null())
                            .stderr(Stdio::null())
                            .status();
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                    bail!("hook '{hook}' timed out after {timeout_secs}s ({phase})");
                }
                None => std::thread::sleep(Duration::from_millis(20)),
            }
        }
    }
    Ok(())
}

// --------------------------------------------------------------------------- Test-Guard Anti-Reward-Hacking Audit

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TestGuardFileDelta {
    pub file: String,
    pub tests_removed: i64,
    pub assertions_removed: i64,
    pub skips_added: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TestGuardReport {
    pub base: String,
    pub deleted_test_files: Vec<String>,
    pub tests_removed: i64,
    pub assertions_removed: i64,
    pub skips_added: i64,
    pub files: Vec<TestGuardFileDelta>,
    pub weakened: bool,
}

impl TestGuardReport {
    /// Format a concise one-line human summary when test weakening is detected.
    pub fn summary(&self) -> String {
        format!(
            "test-guard warning vs {}: deleted_test_files={}, tests_removed={}, assertions_removed={}, skips_added={}",
            self.base,
            self.deleted_test_files.len(),
            self.tests_removed,
            self.assertions_removed,
            self.skips_added
        )
    }
}

fn is_test_guard_comment(line: &str) -> bool {
    let t = line.trim_start();
    t.starts_with("//") || t.starts_with("/*") || t.starts_with('*') || (t.starts_with('#') && !t.starts_with("#["))
}

fn is_test_guard_non_code(path: &str) -> bool {
    matches!(
        path.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).as_deref(),
        Some("md" | "markdown" | "txt" | "rst" | "json" | "yaml" | "yml" | "toml" | "lock" | "csv" | "html")
    )
}

/// Inspect `git diff` in `repo` against `base_ref` (default `HEAD`) for deleted tests,
/// stripped assertions, or added test-skip markers (anti-reward-hacking gate).
pub fn audit_test_weakening(repo: &Path, base_ref: Option<&str>) -> TestGuardReport {
    let base = base_ref.unwrap_or("HEAD").to_string();
    let mut rep = TestGuardReport { base: base.clone(), ..Default::default() };

    let test_path_re = Regex::new(
        r"(?:^|/)(?:tests?|spec|__tests__)/|_test\.[A-Za-z]+$|\.(?:test|spec)\.[A-Za-z]+$|(?:^|/)test_[^/]+\.py$",
    ).expect("valid test_path_re");
    let test_def_re = Regex::new(
        r"#\[(?:\w+::)*test\b|#\[rstest\b|\bdef test_|\bfunc [Tt]est[A-Z_]|^\s*x?(?:it|test)\s*\(",
    ).expect("valid test_def_re");
    let assert_re = Regex::new(r"\bassert|(?:^|[^.\w])expect\(|\brequire\.|\bt\.(?:Error|Fatal)f?\(").expect("valid assert_re");
    let skip_re = Regex::new(
        r"#\[ignore\b|@pytest\.mark\.(?:skip|xfail)|@unittest\.skip|\b(?:it|test|describe)\.(?:skip|todo)\(",
    ).expect("valid skip_re");

    if let Ok(out) = Command::new("git")
        .args(["diff", "--name-status", &base])
        .current_dir(repo)
        .output()
        && out.status.success()
    {
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            let mut cols = line.splitn(2, '\t');
            let st = cols.next().unwrap_or("");
            let path = cols.next().unwrap_or("").trim();
            if st.starts_with('D') && test_path_re.is_match(path) {
                rep.deleted_test_files.push(path.to_string());
            }
        }
    }

    let Ok(diff_out) = Command::new("git")
        .args(["diff", "-U0", &base])
        .current_dir(repo)
        .output()
    else {
        return rep;
    };
    if !diff_out.status.success() {
        return rep;
    }

    // (added_tests, added_asserts, added_skips, removed_tests, removed_asserts)
    let mut map: BTreeMap<String, (i64, i64, i64, i64, i64)> = BTreeMap::new();
    let mut cur_file: Option<String> = None;
    let mut in_hunk = false;
    for line in String::from_utf8_lossy(&diff_out.stdout).lines() {
        if line.starts_with("diff --git ") {
            cur_file = None;
            in_hunk = false;
            continue;
        }
        if !in_hunk {
            if let Some(p) = line.strip_prefix("+++ b/") {
                cur_file = Some(p.to_string());
            } else if line.starts_with("@@") {
                in_hunk = true;
            }
            continue;
        }
        if line.starts_with("@@") {
            continue;
        }
        let Some(path) = cur_file.as_deref() else { continue; };
        if is_test_guard_non_code(path) {
            continue;
        }
        let e = map.entry(path.to_string()).or_default();
        if let Some(added) = line.strip_prefix('+')
            && !is_test_guard_comment(added)
        {
            e.0 += test_def_re.find_iter(added).count() as i64;
            e.1 += assert_re.find_iter(added).count() as i64;
            e.2 += skip_re.find_iter(added).count() as i64;
        } else if let Some(removed) = line.strip_prefix('-')
            && !is_test_guard_comment(removed)
        {
            e.3 += test_def_re.find_iter(removed).count() as i64;
            e.4 += assert_re.find_iter(removed).count() as i64;
        }
    }

    for (file, (at, aa, ask, rt, ra)) in map {
        let tr = (rt - at).max(0);
        let ar = (ra - aa).max(0);
        if tr > 0 || ar > 0 || ask > 0 {
            rep.tests_removed += tr;
            rep.assertions_removed += ar;
            rep.skips_added += ask;
            rep.files.push(TestGuardFileDelta { file, tests_removed: tr, assertions_removed: ar, skips_added: ask });
        }
    }
    rep.weakened = !rep.deleted_test_files.is_empty()
        || rep.tests_removed > 0
        || rep.assertions_removed > 0
        || rep.skips_added > 0;
    rep
}
