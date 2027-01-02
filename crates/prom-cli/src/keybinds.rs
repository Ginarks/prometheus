//! Legacy-compatible Vim/Emacs keybind registry, Ex `:` translator, Command Palette &
//! contextual action chips for `prom live` (ported from `engine/keybinds.py` & `ux_palette.py`).

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Result, bail};
use prom_core::{MacroSpec, RemoteModelEntry, default_settings_path};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputMode {
    Insert,
    Normal,
    Visual { linewise: bool },
    Leader,
    Command,
    Find { backward: bool },
    ReverseSearch,
    Palette,
}

impl InputMode {
    pub fn badge(self) -> &'static str {
        match self {
            InputMode::Insert => "\x1b[48;5;22m\x1b[1;37m INS \x1b[0m",
            InputMode::Normal => "\x1b[48;5;31m\x1b[1;37m NRM \x1b[0m",
            InputMode::Visual { linewise: false } => "\x1b[48;5;90m\x1b[1;37m VIS \x1b[0m",
            InputMode::Visual { linewise: true } => "\x1b[48;5;90m\x1b[1;37m VLN \x1b[0m",
            InputMode::Leader => "\x1b[48;5;58m\x1b[1;37m SPC \x1b[0m",
            InputMode::Command => "\x1b[48;5;91m\x1b[1;37m CMD \x1b[0m",
            InputMode::Find { .. } => "\x1b[48;5;130m\x1b[1;37m FND \x1b[0m",
            InputMode::ReverseSearch => "\x1b[48;5;58m\x1b[1;37m ^R  \x1b[0m",
            InputMode::Palette => "\x1b[48;5;25m\x1b[1;37m PAL \x1b[0m",
        }
    }
}

pub fn default_keybinds_path() -> PathBuf {
    prom_core::prometheus_config_dir()
        .map(|d| d.join("keybinds.json"))
        .unwrap_or_else(|| PathBuf::from("keybinds.json"))
}

/// Detect whether the user prefers Vim modal editing (reads `~/.gintools/data/settings.json`).
pub fn load_vim_preference() -> bool {
    let Ok(raw) = std::fs::read_to_string(default_settings_path()) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    val.get("keymap")
        .and_then(|v| v.as_str())
        .map(|s| s.eq_ignore_ascii_case("vim"))
        .unwrap_or(false)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KeybindRegistry {
    #[serde(default)]
    pub overrides: BTreeMap<String, BTreeMap<String, String>>,
}

impl KeybindRegistry {
    pub fn load() -> Self {
        let Ok(raw) = std::fs::read_to_string(default_keybinds_path()) else {
            return Self::default();
        };
        serde_json::from_str(&raw).unwrap_or_default()
    }

    pub fn save(&self) -> Result<()> {
        let p = default_keybinds_path();
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(p, format!("{}\n", serde_json::to_string_pretty(self)?))?;
        Ok(())
    }

    pub fn default_leader_map() -> BTreeMap<String, String> {
        let pairs = [
            ("<Space>", "open_palette"),
            ("1", "/1"),
            ("2", "/2"),
            ("3", "/3"),
            ("4", "/4"),
            ("a", "/actions"),
            ("b", "/bottom"),
            ("c", "/tab cua"),
            ("d", "/diff"),
            ("e", "/tab events"),
            ("f", "/tab files"),
            ("g", "/macros"),
            ("h", "/history"),
            ("l", "/var"),
            ("m", "/models"),
            ("n", "/new"),
            ("o", "/osd toggle"),
            ("p", "/tab plan"),
            ("r", "/resume latest"),
            ("s", "/status"),
            ("t", "/tab"),
            ("v", "/windows"),
            ("w", "/tab workers"),
            ("x", "/context"),
            ("z", "/zoom"),
            ("/", "/help"),
        ];
        pairs
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    pub fn normalize_key_token(raw: &str) -> String {
        let t = raw.trim();
        let low = t.to_ascii_lowercase();
        match low.as_str() {
            "space" | "<space>" | "spc" => "<Space>".into(),
            "esc" | "<esc>" | "escape" => "<Esc>".into(),
            "cr" | "<cr>" | "enter" | "<enter>" | "return" => "<CR>".into(),
            "tab" | "<tab>" => "<Tab>".into(),
            "s-tab" | "<s-tab>" | "backtab" | "<backtab>" => "<S-Tab>".into(),
            "bs" | "<bs>" | "backspace" => "<BS>".into(),
            "del" | "<del>" | "delete" => "<Del>".into(),
            "up" | "<up>" => "<Up>".into(),
            "down" | "<down>" => "<Down>".into(),
            "left" | "<left>" => "<Left>".into(),
            "right" | "<right>" => "<Right>".into(),
            "home" | "<home>" => "<Home>".into(),
            "end" | "<end>" => "<End>".into(),
            "pgup" | "<pgup>" | "pageup" => "<PgUp>".into(),
            "pgdn" | "<pgdn>" | "pagedown" => "<PgDn>".into(),
            _ if low.starts_with("<c-") && low.ends_with('>') && low.len() == 5 => {
                format!("<C-{}>", &low[3..4])
            }
            _ if (low.starts_with("<m-") || low.starts_with("<a-")) && low.ends_with('>') && low.len() == 5 => {
                format!("<M-{}>", &low[3..4])
            }
            _ => t.to_string(),
        }
    }

    pub fn lookup(&self, mode: &str, key: &str) -> Option<String> {
        let m = self.overrides.get(mode)?;
        if let Some(v) = m.get(key) {
            return Some(v.clone());
        }
        let norm = Self::normalize_key_token(key);
        if let Some(v) = m.get(&norm) {
            return Some(v.clone());
        }
        let low = norm.to_ascii_lowercase();
        m.iter()
            .find(|(k, _)| Self::normalize_key_token(k).eq_ignore_ascii_case(&low))
            .map(|(_, v)| v.clone())
    }

    pub fn leader_lookup(&self, key: &str) -> Option<String> {
        if let Some(ov) = self.lookup("leader", key) {
            return if ov == "nop" { None } else { Some(ov) };
        }
        Self::default_leader_map()
            .get(&Self::normalize_key_token(key))
            .cloned()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn normal_override(&self, key: &str) -> Option<String> {
        self.lookup("normal", key)
    }

    pub fn set_binding(&mut self, mode: &str, key: &str, target: &str) -> Result<()> {
        let m = mode.trim().to_ascii_lowercase();
        if !matches!(m.as_str(), "normal" | "insert" | "leader" | "visual") {
            bail!("invalid mode '{mode}' (use normal|insert|leader|visual)");
        }
        if key.trim().is_empty() || target.trim().is_empty() {
            bail!("key and target must be non-empty");
        }
        self.overrides
            .entry(m)
            .or_default()
            .insert(key.trim().to_string(), target.trim().to_string());
        let _ = self.save();
        Ok(())
    }

    pub fn reset(&mut self, mode: Option<&str>, key: Option<&str>) -> usize {
        match (mode, key) {
            (None, _) => {
                let n: usize = self.overrides.values().map(BTreeMap::len).sum();
                self.overrides.clear();
                let _ = self.save();
                n
            }
            (Some(m), None) => {
                let n = self.overrides.remove(m).map(|t| t.len()).unwrap_or(0);
                let _ = self.save();
                n
            }
            (Some(m), Some(k)) => {
                let removed = self
                    .overrides
                    .get_mut(m)
                    .and_then(|t| t.remove(k))
                    .is_some();
                let _ = self.save();
                usize::from(removed)
            }
        }
    }

    pub fn summary_lines(&self) -> Vec<String> {
        let mut lines = vec![
            "Vim Normal: : cmd · / ? find · n/N next/prev · [count]h/j/k/l/w/b/e/ge/W/B/E · f/F/t/T · % · H/M/L · gg/G · v/V visual · x/X/r/D/C/dd/cc/p/P/~/J · u/C-r · q quit · <Space>/, leader".into(),
            "Emacs Insert: C-a/e home/end · C-b/f left/right · C-k kill · C-y yank · C-u clear · C-w/M-BS word-del · M-b/f word · C-z/C-_ undo · C-p/n hist · C-r search · M-CR newline".into(),
            "Panes & Layout: Ctrl+W swap focus (Main<->Panel) · Tab/S-Tab tabs · Alt+L cycle (split/focus/wide/quad) · Alt+Z zoom · Alt+- / Alt+= resize · Alt+\\ toggle panel · F1-F4 tabs · F5-F7 macros".into(),
            "Global: Alt+P / Ctrl+G / <Space><Space> palette · Alt+1..4 / <Space>1..4 chips · Esc cancel/normal".into(),
            "Leader (<Space> or ,): m models · w workers · p plan · f files · g macros · e events · c cua · d diff · r resume · n new · b bottom · z zoom · s status · l var · x ctx · / help".into(),
        ];
        if !self.overrides.is_empty() {
            lines.push("Custom overrides:".into());
            for (mode, tbl) in &self.overrides {
                for (k, v) in tbl {
                    lines.push(format!("  [{mode}] {k} -> {v}"));
                }
            }
        }
        lines
    }
}

/// Translate Vim Ex `:` commands into Prometheus slash commands (matches `engine/keybinds.py`).
pub fn translate_ex_command(line: &str) -> String {
    let trimmed = line.trim();
    let body = trimmed.strip_prefix(':').unwrap_or(trimmed).trim();
    if body.is_empty() {
        return String::new();
    }
    if body.starts_with('/') {
        return body.to_string();
    }
    let (head_raw, rest) = match body.split_once(char::is_whitespace) {
        Some((h, r)) => (h, r.trim()),
        None => (body, ""),
    };
    let head = head_raw.to_ascii_lowercase();
    if (head == "set" || head == "settings")
        && let Some((k, v)) = rest.split_once('=')
    {
        if k.trim().eq_ignore_ascii_case("keymap") {
            return format!("/vim {}", if v.trim().eq_ignore_ascii_case("vim") { "on" } else { "off" });
        }
        return format!("/{} {}", k.trim(), v.trim());
    }
    let mapped = match head.as_str() {
        "q" | "q!" | "qa" | "quit" | "exit" => "/quit",
        "h" | "help" => "/help",
        "k" | "palette" => "/k",
        "a" | "actions" | "next" => "/actions",
        "s" | "status" => "/status",
        "x" | "ctx" | "context" => "/context",
        "l" | "var" | "vars" => "/var",
        "m" | "models" => "/models",
        "model" => "/model",
        "w" | "workers" => "/tab workers",
        "worker" => "/worker",
        "g" | "macro" | "macros" => "/macros",
        "tab" => "/tab",
        "focus" => "/zoom",
        "windows" | "win" => "/windows",
        "map" | "bind" | "keybind" | "keys" => "/keybind",
        "nmap" => "/keybind set normal",
        "imap" => "/keybind set insert",
        "lmap" => "/keybind set leader",
        "vmap" => "/keybind set visual",
        "unmap" | "nunmap" => "/keybind reset normal",
        "lunmap" => "/keybind reset leader",
        "iunmap" => "/keybind reset insert",
        "vim" => "/vim",
        "clear" => "/clear",
        "new" => "/new",
        "reset" => "/reset",
        "diff" | "d" => "/diff",
        "cwd" | "cd" => "/cwd",
        "plan" => "/plan",
        "do" | "go" => "/do",
        "exec" | "e" => "/exec",
        "doctor" => "/doctor",
        "compact" => "/compact",
        "save" => "/save",
        "resume" | "r" => "/resume",
        "layout" => "/layout",
        "zoom" | "z" => "/zoom",
        "thoughts" => "/thoughts",
        "verbose" => "/verbose",
        "cat" => "/cat",
        "pin" => "/pin",
        "unpin" => "/unpin",
        "bg" => "/bg",
        "online" => "/online",
        "mode" => "/mode",
        "fast" => "/fast",
        "caveman" => "/caveman",
        "best" => "/best",
        "auto" => "/auto",
        "settings" => "/settings",
        "power" | "watt" => "/power",
        "sandbox" | "bwrap" => "/sandbox",
        "autonomy" => "/autonomy",
        "auto-test" => "/auto-test",
        "reasoning" | "think" => "/reasoning",
        "toolbox" => "/toolbox",
        "3d" => "/3d",
        "img" => "/img",
        "see" => "/see",
        "preview" => "/preview",
        "voice" | "v" => "/voice",
        "commit" | "c" => "/commit",
        "undo" | "u" => "/undo",
        "worktree" => "/worktree",
        "codemap" => "/codemap",
        "prior-art" => "/prior-art",
        "teach" => "/teach",
        "tutor" | "tut" => "/tutor",
        "consolidate" => "/consolidate",
        "vault" => "/vault",
        "vpn" => "/vpn",
        "usage" => "/usage",
        "stats" => "/stats",
        "stone" | "altar" => "/stone",
        "server" => "/server",
        "prefer" => "/prefer",
        "diag" => "/diag",
        "speak" => "/speak",
        "swarm-wt" | "race" => "/swarm-wt",
        "remember" | "mem" => "/remember",
        "recall" => "/recall",
        "forget" => "/forget",
        "note" | "notes" => "/note",
        "inventory" | "inv" => "/inventory",
        "heartbeat" | "hb" => "/heartbeat",
        "attach" => "/heartbeat attach",
        "mcp" => "/mcp",
        "balance" => "/balance",
        "setup" => "/setup",
        "incog" | "incognito" => "/incognito",
        _ => return format!("/{body}"),
    };
    if rest.is_empty() {
        mapped.to_string()
    } else {
        format!("{mapped} {rest}")
    }
}

#[derive(Debug, Clone)]
pub struct OwnedActionChip {
    pub label: String,
    pub cmd: String,
}

/// Context-dynamic quick action chips bound to `/1..4`, `Alt+1..4`, and `<Space>1..4`.
pub fn contextual_action_chips(
    has_modified: bool,
    has_3d: bool,
    has_img: bool,
) -> [OwnedActionChip; 4] {
    if has_modified {
        return [
            OwnedActionChip { label: "Diff".into(), cmd: "/diff".into() },
            OwnedActionChip { label: "Diag".into(), cmd: "/diag".into() },
            OwnedActionChip { label: "Undo".into(), cmd: "/undo".into() },
            OwnedActionChip { label: "Commit".into(), cmd: "/commit".into() },
        ];
    }
    if has_3d {
        return [
            OwnedActionChip { label: "Inspect".into(), cmd: "/3d inspect $LAST_3D".into() },
            OwnedActionChip { label: "See 3D".into(), cmd: "/see $LAST_3D".into() },
            OwnedActionChip { label: "FaceZoom".into(), cmd: "/see zoom:face $LAST_3D".into() },
            OwnedActionChip { label: "View 3D".into(), cmd: "/view $LAST_3D".into() },
        ];
    }
    if has_img {
        return [
            OwnedActionChip { label: "Meta".into(), cmd: "/see meta $LAST_IMG".into() },
            OwnedActionChip { label: "See Img".into(), cmd: "/see $LAST_IMG".into() },
            OwnedActionChip { label: "Preview".into(), cmd: "/preview $LAST_IMG".into() },
            OwnedActionChip { label: "Vault".into(), cmd: "/vault status".into() },
        ];
    }
    [
        OwnedActionChip { label: "Sync TEE".into(), cmd: "/sync tee".into() },
        OwnedActionChip { label: "Models".into(), cmd: "/models".into() },
        OwnedActionChip { label: "Doctor".into(), cmd: "/doctor".into() },
        OwnedActionChip { label: "Vault".into(), cmd: "/vault status".into() },
    ]
}

#[derive(Debug, Clone)]
pub struct PaletteItem {
    pub title: String,
    pub command: String,
    pub category: &'static str,
    pub keywords: String,
    pub immediate: bool,
}

pub fn build_palette_items(
    models: &[RemoteModelEntry],
    macros: &[MacroSpec],
) -> Vec<PaletteItem> {
    let mut items = vec![
        PaletteItem { title: "Switch to Online NanoGPT TEE".into(), command: "/mode online".into(), category: "Route", keywords: "online remote tee nanogpt".into(), immediate: true },
        PaletteItem { title: "Switch to Hybrid Mode".into(), command: "/mode hybrid".into(), category: "Route", keywords: "hybrid auto mixed".into(), immediate: true },
        PaletteItem { title: "Switch to Offline Local Dory".into(), command: "/mode offline".into(), category: "Route", keywords: "offline local dory llama".into(), immediate: true },
        PaletteItem { title: "Sync Live NanoGPT /models (price-ranked)".into(), command: "/sync tee".into(), category: "Models", keywords: "sync fetch refresh nanogpt price".into(), immediate: true },
        PaletteItem { title: "Browse Price-Ranked Models".into(), command: "/models".into(), category: "Models", keywords: "models catalog price list".into(), immediate: true },
        PaletteItem { title: "Ask Side Worker (/ask)".into(), command: "/ask ".into(), category: "Swarm", keywords: "ask worker parallel second".into(), immediate: false },
        PaletteItem { title: "Fanout Main + 2 TEE Workers (/fanout)".into(), command: "/fanout ".into(), category: "Swarm", keywords: "fanout parallel swarm multi".into(), immediate: false },
        PaletteItem { title: "Layout: Split (Main + Tabbed Panel)".into(), command: "/layout split".into(), category: "Layout", keywords: "layout split default dual pane".into(), immediate: true },
        PaletteItem { title: "Layout: Focus (100% Main Zoom)".into(), command: "/layout focus".into(), category: "Layout", keywords: "layout focus zoom single full".into(), immediate: true },
        PaletteItem { title: "Layout: Wide (3-Column Multi-Window)".into(), command: "/layout wide".into(), category: "Layout", keywords: "layout wide 3 column multi window".into(), immediate: true },
        PaletteItem { title: "Layout: Quad (2x2 Cockpit)".into(), command: "/layout quad".into(), category: "Layout", keywords: "layout quad 2x2 grid cockpit".into(), immediate: true },
        PaletteItem { title: "Toggle Side Panel (/panel toggle)".into(), command: "/panel toggle".into(), category: "Layout", keywords: "panel toggle hide show side".into(), immediate: true },
        PaletteItem { title: "Toggle Bottom Strip (/bottom)".into(), command: "/bottom".into(), category: "Layout", keywords: "bottom strip plan vars thoughts".into(), immediate: true },
        PaletteItem { title: "Toggle Thinking/Reasoning Display".into(), command: "/thoughts".into(), category: "Layout", keywords: "thoughts thinking reasoning toggle".into(), immediate: true },
        PaletteItem { title: "Toggle Verbose Tool Cards".into(), command: "/verbose".into(), category: "Layout", keywords: "verbose tools trace toggle".into(), immediate: true },
        PaletteItem { title: "Tab: Workers".into(), command: "/tab workers".into(), category: "View", keywords: "tab workers pane".into(), immediate: true },
        PaletteItem { title: "Tab: Models".into(), command: "/tab models".into(), category: "View", keywords: "tab models pane".into(), immediate: true },
        PaletteItem { title: "Tab: Plan".into(), command: "/tab plan".into(), category: "View", keywords: "tab plan do steps".into(), immediate: true },
        PaletteItem { title: "Tab: Files & Pins".into(), command: "/tab files".into(), category: "View", keywords: "tab files pins cwd".into(), immediate: true },
        PaletteItem { title: "Tab: Macros".into(), command: "/tab macros".into(), category: "View", keywords: "tab macros pane".into(), immediate: true },
        PaletteItem { title: "Tab: Sessions".into(), command: "/tab sessions".into(), category: "View", keywords: "tab sessions history resume".into(), immediate: true },
        PaletteItem { title: "Tab: CUA / OSD".into(), command: "/tab cua".into(), category: "View", keywords: "tab cua osd desktop".into(), immediate: true },
        PaletteItem { title: "Tab: Events Telemetry".into(), command: "/tab events".into(), category: "View", keywords: "tab events log telemetry".into(), immediate: true },
        PaletteItem { title: "Generate 3D World GLB (/3d world)".into(), command: "/3d world island /tmp/prom_world.glb".into(), category: "3D", keywords: "3d world island biome glb".into(), immediate: true },
        PaletteItem { title: "Inspect 3D GLB 4-Panel Vulkan (/3d inspect)".into(), command: "/3d inspect ".into(), category: "3D", keywords: "3d inspect render 4panel vulkan".into(), immediate: false },
        PaletteItem { title: "Generate 2D Image (/img)".into(), command: "/img ".into(), category: "2D", keywords: "img image generate flux png".into(), immediate: false },
        PaletteItem { title: "Visual Inspection (/see)".into(), command: "/see ".into(), category: "Vision", keywords: "see vision inspect png glb".into(), immediate: false },
        PaletteItem { title: "Record Voice Prompt (/voice)".into(), command: "/voice".into(), category: "Media", keywords: "voice mic whisper stt".into(), immediate: true },
        PaletteItem { title: "List & Select Microphone (/voice mic)".into(), command: "/voice mic".into(), category: "Media", keywords: "voice mic list source pulseaudio pipewire".into(), immediate: true },
        PaletteItem { title: "Test Microphone SNR (/voice mic test)".into(), command: "/voice mic test".into(), category: "Media", keywords: "voice mic test vad snr probe".into(), immediate: true },
        PaletteItem { title: "Install High-Accuracy Whisper Turbo (/voice setup turbo)".into(), command: "/voice setup turbo".into(), category: "Media", keywords: "voice whisper turbo large model setup download".into(), immediate: true },
        PaletteItem { title: "Voice Status & Engine (/voice status)".into(), command: "/voice status".into(), category: "Media", keywords: "voice status lang engine model mic".into(), immediate: true },
        PaletteItem { title: "Argus Watcher Status (/argus status)".into(), command: "/argus status".into(), category: "CUA", keywords: "argus ui desktop watcher skydive".into(), immediate: true },
        PaletteItem { title: "Argus Overlay Cue (/argus cue)".into(), command: "/argus cue ".into(), category: "CUA", keywords: "argus overlay highlight cue bounds".into(), immediate: false },
        PaletteItem { title: "Power Status & Eco Sweet Spot (/power)".into(), command: "/power status".into(), category: "System", keywords: "power watt amdgpu cpu epp eco".into(), immediate: true },
        PaletteItem { title: "Check NanoGPT USD Balance (/balance)".into(), command: "/balance".into(), category: "Models", keywords: "balance usd nanogpt".into(), immediate: true },
        PaletteItem { title: "Toggle Bubblewrap Sandbox (/sandbox bwrap)".into(), command: "/sandbox bwrap".into(), category: "Safety", keywords: "sandbox bwrap isolate".into(), immediate: true },
        PaletteItem { title: "Toggle Auto-Test After Edits (/auto-test)".into(), command: "/auto-test".into(), category: "Safety", keywords: "auto test cargo pytest".into(), immediate: true },
        PaletteItem { title: "Toggle Incognito Amnesic Mode (/incognito)".into(), command: "/incognito".into(), category: "Safety", keywords: "incognito private amnesic".into(), immediate: true },
        PaletteItem { title: "Undo Last File Edit Checkpoint (/undo)".into(), command: "/undo".into(), category: "Git", keywords: "undo checkpoint restore".into(), immediate: true },
        PaletteItem { title: "Git Commit Workspace (/commit)".into(), command: "/commit ".into(), category: "Git", keywords: "commit git stage".into(), immediate: false },
        PaletteItem { title: "Git Worktree Isolation (/worktree status)".into(), command: "/worktree status".into(), category: "Git", keywords: "worktree branch isolate".into(), immediate: true },
        PaletteItem { title: "Regenerate Codemap (/codemap --regen)".into(), command: "/codemap --regen".into(), category: "Code", keywords: "codemap docs symbols".into(), immediate: true },
        PaletteItem { title: "Search Local Prior-Art (/prior-art)".into(), command: "/prior-art ".into(), category: "Code", keywords: "prior-art search grep".into(), immediate: false },
        PaletteItem { title: "Interactive Dojo Tracks (/tutor)".into(), command: "/tutor".into(), category: "Learn", keywords: "tutor dojo help".into(), immediate: true },
        PaletteItem { title: "Consolidate Session Lessons (/consolidate --dry-run)".into(), command: "/consolidate --dry-run".into(), category: "Memory", keywords: "consolidate lessons memory".into(), immediate: true },
        PaletteItem { title: "Encrypted Vault Status (/vault status)".into(), command: "/vault status".into(), category: "Memory", keywords: "vault e2ee status".into(), immediate: true },
        PaletteItem { title: "Inspect MCP Servers (/mcp)".into(), command: "/mcp".into(), category: "System", keywords: "mcp servers tools".into(), immediate: true },
        PaletteItem { title: "Reload Env & Models (/setup)".into(), command: "/setup".into(), category: "System", keywords: "setup reload env".into(), immediate: true },
        PaletteItem { title: "Plan & Execute Goal (/do)".into(), command: "/do ".into(), category: "Plan", keywords: "do go plan execute".into(), immediate: false },
        PaletteItem { title: "Run Next Pending Plan Step (/exec)".into(), command: "/exec".into(), category: "Plan", keywords: "exec next step plan".into(), immediate: true },
        PaletteItem { title: "Show Git Diff (/diff)".into(), command: "/diff".into(), category: "Git", keywords: "diff git status changes".into(), immediate: true },
        PaletteItem { title: "Pin File into Context (/pin)".into(), command: "/pin ".into(), category: "Files", keywords: "pin file context attach".into(), immediate: false },
        PaletteItem { title: "Inspect File Slice (/cat)".into(), command: "/cat ".into(), category: "Files", keywords: "cat view read file slice".into(), immediate: false },
        PaletteItem { title: "Run Diagnostics (/doctor)".into(), command: "/doctor".into(), category: "System", keywords: "doctor check vram server api cua".into(), immediate: true },
        PaletteItem { title: "Show Settings Summary (/settings)".into(), command: "/settings".into(), category: "System", keywords: "settings config json".into(), immediate: true },
        PaletteItem { title: "Run Background Command (/bg)".into(), command: "/bg ".into(), category: "System", keywords: "bg shell command run".into(), immediate: false },
        PaletteItem { title: "Save Session (/save)".into(), command: "/save ".into(), category: "Session", keywords: "save session persist".into(), immediate: false },
        PaletteItem { title: "Resume Latest Session (/resume latest)".into(), command: "/resume latest".into(), category: "Session", keywords: "resume load session latest".into(), immediate: true },
        PaletteItem { title: "Compact Conversation (/compact)".into(), command: "/compact".into(), category: "Session", keywords: "compact shrink context tokens".into(), immediate: true },
        PaletteItem { title: "Start New Conversation (/new)".into(), command: "/new".into(), category: "Session", keywords: "new fresh conversation".into(), immediate: true },
        PaletteItem { title: "Full Session Reset (/reset)".into(), command: "/reset".into(), category: "Session", keywords: "reset clear all".into(), immediate: true },
        PaletteItem { title: "Fast Tier (xs)".into(), command: "/fast".into(), category: "Route", keywords: "fast xs tier".into(), immediate: true },
        PaletteItem { title: "Balanced Tier (caveman)".into(), command: "/caveman".into(), category: "Route", keywords: "caveman mid balanced tier".into(), immediate: true },
        PaletteItem { title: "Best Tier (xl)".into(), command: "/best".into(), category: "Route", keywords: "best xl reasoner tier".into(), immediate: true },
        PaletteItem { title: "Refresh Hyprland Windows".into(), command: "/windows".into(), category: "CUA", keywords: "windows hyprland list desktop".into(), immediate: true },
        PaletteItem { title: "Toggle CUA Live Input".into(), command: "/cua on".into(), category: "CUA", keywords: "cua live allow input mouse keyboard".into(), immediate: true },
        PaletteItem { title: "Toggle CUA Dry-Run".into(), command: "/cua dry".into(), category: "CUA", keywords: "cua dry safe read".into(), immediate: true },
        PaletteItem { title: "Toggle Desktop OSD On".into(), command: "/osd on".into(), category: "CUA", keywords: "osd notify toast on".into(), immediate: true },
        PaletteItem { title: "Toggle Desktop OSD Off".into(), command: "/osd off".into(), category: "CUA", keywords: "osd notify toast off".into(), immediate: true },
        PaletteItem { title: "Open 3D Viewer (/view)".into(), command: "/view ".into(), category: "3D", keywords: "view 3d glb kitty viewer".into(), immediate: false },
        PaletteItem { title: "Local Tool Stats (/stats)".into(), command: "/stats".into(), category: "Memory", keywords: "stats analytics tool patterns fail warnings memory".into(), immediate: true },
        PaletteItem { title: "Philosopher's Stone & Altar (/stone)".into(), command: "/stone".into(), category: "Memory", keywords: "stone philosopher altar sacrifice sail token gain".into(), immediate: true },
        PaletteItem { title: "Session Status (/status)".into(), command: "/status".into(), category: "Session", keywords: "status info model mode".into(), immediate: true },
        PaletteItem { title: "Context & Vars (/context)".into(), command: "/context".into(), category: "Session", keywords: "context tokens messages vars".into(), immediate: true },
        PaletteItem { title: "Show Conv Vars (/var)".into(), command: "/var".into(), category: "Session", keywords: "var lego brick last_3d".into(), immediate: true },
        PaletteItem { title: "Show Keybindings (/keybind)".into(), command: "/keybind".into(), category: "Keys", keywords: "keybind keys vim emacs leader map".into(), immediate: true },
        PaletteItem { title: "Enable Vim Modal Mode".into(), command: "/vim on".into(), category: "Keys", keywords: "vim modal normal insert on".into(), immediate: true },
        PaletteItem { title: "Disable Vim Modal Mode (Standard)".into(), command: "/vim off".into(), category: "Keys", keywords: "vim standard off emacs".into(), immediate: true },
        PaletteItem { title: "Action Chips (/actions)".into(), command: "/actions".into(), category: "Session", keywords: "actions chips quick 1 2 3 4".into(), immediate: true },
        PaletteItem { title: "Clear Main Conversation".into(), command: "/clear".into(), category: "Session", keywords: "clear reset transcript".into(), immediate: true },
        PaletteItem { title: "Help & Commands".into(), command: "/help".into(), category: "Session", keywords: "help commands guide".into(), immediate: true },
        PaletteItem { title: "Quit Prometheus Live".into(), command: "/quit".into(), category: "Session", keywords: "quit exit close".into(), immediate: true },
    ];
    for m in macros {
        items.push(PaletteItem {
            title: format!("Macro: {} ({})", m.name, m.description),
            command: format!("/macro {}", m.name),
            category: "Macro",
            keywords: format!("macro {} {}", m.name, m.description),
            immediate: true,
        });
    }
    for (i, m) in models.iter().enumerate() {
        items.push(PaletteItem {
            title: format!("#{} {} ({})", i + 1, m.id, m.price_label()),
            command: format!("/model {}", m.id),
            category: "Model",
            keywords: format!("model {} {} {}", m.id, m.name, m.badges()),
            immediate: true,
        });
    }
    items
}

pub fn filter_palette<'a>(items: &'a [PaletteItem], query: &str) -> Vec<&'a PaletteItem> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return items.iter().collect();
    }
    let tokens: Vec<&str> = q.split_whitespace().collect();
    items
        .iter()
        .filter(|it| {
            let hay = format!(
                "{} {} {} {}",
                it.title, it.command, it.category, it.keywords
            )
            .to_ascii_lowercase();
            tokens.iter().all(|tok| {
                let clean = tok.strip_prefix('@').unwrap_or(tok);
                hay.contains(clean)
            })
        })
        .collect()
}

/// One autocomplete candidate `(full_completed_line, short_hint)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionCandidate {
    pub replacement: String,
    pub display: String,
    pub hint: String,
}

const CMD_HELP_LIST: &[(&str, &str)] = &[
    ("/1", "chip 1"),
    ("/2", "chip 2"),
    ("/3", "chip 3"),
    ("/4", "chip 4"),
    ("/3d", "world/compose/inspect/audit"),
    ("/actions", "list action chips"),
    ("/ask", "side worker prompt"),
    ("/auto", "auto tier routing"),
    ("/auto-test", "toggle auto test"),
    ("/autonomy", "prompt|cautious|unleashed"),
    ("/balance", "NanoGPT USD balance"),
    ("/bench-harness", "offline local harness benchmark"),
    ("/bench-models", "A/B compare models (raw vs Prom vs external baselines)"),
    ("/best", "xl tier"),
    ("/bg", "run shell cmd"),
    ("/bottom", "toggle bottom strip"),
    ("/cancel", "stop active turn"),
    ("/cat", "view @file#L1-L40"),
    ("/caveman", "balanced tier"),
    ("/clear", "clear scrollback"),
    ("/codemap", "repo map / calls:<sym> / --regen"),
    ("/commit", "git commit"),
    ("/compact", "compact context"),
    ("/consolidate", "distill lessons"),
    ("/context", "token & ctx stats"),
    ("/cua", "on|dry desktop input"),
    ("/cwd", "change working dir"),
    ("/diag", "compiler/LSP diagnostics"),
    ("/diff", "git status & diff"),
    ("/do", "plan & run goal"),
    ("/doctor", "diagnostics"),
    ("/exec", "run next plan step"),
    ("/fanout", "Main + 2 TEE workers"),
    ("/fast", "xs fast tier"),
    ("/focus", "toggle Main zoom"),
    ("/focus-pane", "swap Main/Inspector focus"),
    ("/forget", "delete stored memory"),
    ("/heartbeat", "start|status|attach|stop"),
    ("/help", "commands / --search"),
    ("/history", "sessions list"),
    ("/img", "gen/edit/rmbg/layerize/tile/skybox/sprite"),
    ("/incognito", "amnesic mode"),
    ("/inventory", "put|get|find|rm inventory.db"),
    ("/k", "command palette"),
    ("/keybind", "list|set|reset"),
    ("/layout", "split|focus|wide|quad"),
    ("/macro", "run macro"),
    ("/macros", "list macros"),
    ("/mcp", "MCP servers"),
    ("/mode", "offline|hybrid|online"),
    ("/model", "set MAIN model"),
    ("/models", "browse NanoGPT catalog"),
    ("/new", "fresh conversation"),
    ("/note", "ls|find|add|read|rm note"),
    ("/online", "models|model|vpn|lane|balance|setup"),
    ("/open", "xdg-open file/url"),
    ("/osd", "on|off|toggle"),
    ("/palette", "command palette"),
    ("/panel", "on|off|toggle|reset"),
    ("/pin", "pin file into context"),
    ("/plan", "add|done|rm|exec|clear"),
    ("/power", "status|eco|overnight|auto"),
    ("/prefer", "gpu|balanced|cpu MoE"),
    ("/preview", "preview image/GLB"),
    ("/prior-art", "so|gh|local search"),
    ("/quit", "save & exit"),
    ("/reasoning", "auto|low|high|max|off"),
    ("/recall", "search FTS5 memory"),
    ("/remember", "store durable memory"),
    ("/reset", "full session reset"),
    ("/resume", "resume session"),
    ("/sandbox", "bwrap|docker|docker-offline|podman|off|status"),
    ("/save", "save session [--md [path]]"),
    ("/see", "vision/meta/zoom/compare"),
    ("/server", "live :8080 /props"),
    ("/settings", "show|<key> [val]|save|reset"),
    ("/setup", "reload env & catalogs"),
    ("/speak", "TTS speech output"),
    ("/split", "Main width % (25..80)"),
    ("/stats", "local tool & memory analytics"),
    ("/status", "session dashboard"),
    ("/stone", "status|search|queue|add|sacrifice|gain"),
    ("/stop", "cancel active turn"),
    ("/swarm", "parallel fanout"),
    ("/swarm-wt", "git worktree swarm race"),
    ("/sync", "fetch live NanoGPT"),
    ("/tab", "switch right tab"),
    ("/teach", "off|brief|deep|topic"),
    ("/thoughts", "toggle reasoning"),
    ("/toolbox", "tree|auto|all|code|3d|cua|web|min"),
    ("/tutor", "start|check|hint|next|reset|1-8"),
    ("/undo", "restore file checkpoint"),
    ("/unpin", "remove pinned file"),
    ("/usage", "NanoGPT sub usage"),
    ("/var", "session $VARS"),
    ("/vault", "status|unlock|seal|sync|lock"),
    ("/verbose", "toggle tool details"),
    ("/view", "pop 3D Kitty viewer"),
    ("/vim", "on|off modal keys"),
    ("/voice", "record & transcribe"),
    ("/vpn", "status|off|mullvad|tor|rotate"),
    ("/windows", "Hyprland window list"),
    ("/worker", "set WORKER model"),
    ("/worktree", "start|status|preview|diff|apply|drop|prune"),
    ("/zoom", "toggle Focus layout"),
];

pub const VALID_BUILTIN_ACTIONS: &[&str] = &[
    "open_palette",
    "open_ex",
    "find_fwd",
    "find_bwd",
    "find_next",
    "find_prev",
    "scroll_up",
    "scroll_down",
    "scroll_half_up",
    "scroll_half_down",
    "scroll_top",
    "scroll_bot",
    "cursor_up",
    "cursor_down",
    "cursor_left",
    "cursor_right",
    "cursor_word_next",
    "cursor_word_back",
    "cursor_word_end",
    "visual_char",
    "visual_line",
    "yank",
    "yank_attach",
    "enter_insert",
    "enter_append",
    "enter_insert_bol",
    "enter_append_eol",
    "open_below",
    "undo",
    "redo",
    "delete_line",
    "change_line",
    "clear_buf",
    "next_tab",
    "prev_tab",
    "focus_pane",
    "quit",
    "cancel",
    "nop",
];

#[derive(Debug, Clone)]
pub struct CompletionContext {
    pub replace_len: usize,
    pub prefix: String,
    pub candidates: Vec<CompletionCandidate>,
}

fn complete_token_choices(
    prefix: &str,
    choices: &[(&str, &str)],
    add_space: bool,
) -> Vec<CompletionCandidate> {
    let needle = prefix.to_ascii_lowercase();
    choices
        .iter()
        .filter(|(c, _)| needle.is_empty() || c.to_ascii_lowercase().starts_with(&needle))
        .map(|(c, hint)| CompletionCandidate {
            replacement: if add_space {
                format!("{c} ")
            } else {
                (*c).to_string()
            },
            display: (*c).to_string(),
            hint: (*hint).to_string(),
        })
        .collect()
}

fn complete_local_path_tokens(
    cur_tok: &str,
    cwd: &std::path::Path,
    with_at_prefix: bool,
    ext_filter: Option<&[&str]>,
) -> Vec<CompletionCandidate> {
    let partial = if with_at_prefix {
        cur_tok.strip_prefix('@').unwrap_or(cur_tok)
    } else {
        cur_tok
    };
    let (dir_rel, file_prefix) = match partial.rfind('/') {
        Some(pos) => (&partial[..=pos], &partial[pos + 1..]),
        None => ("", partial),
    };
    let scan_dir = if dir_rel.is_empty() {
        cwd.to_path_buf()
    } else {
        cwd.join(dir_rel)
    };
    let needle = file_prefix.to_ascii_lowercase();
    let mut out = Vec::new();
    let at_s = if with_at_prefix { "@" } else { "" };

    if with_at_prefix && dir_rel.is_empty() {
        for (vtok, hint) in [
            ("@last", "last assistant message"),
            ("@chat", "recent conversation turns"),
            ("@clipboard", "Wayland/X11 clipboard"),
        ] {
            if vtok.starts_with(&format!("@{needle}")) {
                out.push(CompletionCandidate {
                    replacement: vtok.to_string(),
                    display: vtok.to_string(),
                    hint: hint.into(),
                });
            }
        }
    }

    let push_dir_entries = |out: &mut Vec<CompletionCandidate>, base_rel: &str, dir: &std::path::Path, allow_dirs: bool| {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for ent in rd.flatten() {
            let name = ent.file_name().to_string_lossy().to_string();
            if name.starts_with('.') || matches!(name.as_str(), "target" | "node_modules" | "__pycache__") {
                continue;
            }
            let is_dir = ent.path().is_dir();
            if !is_dir && let Some(exts) = ext_filter {
                let lower = name.to_ascii_lowercase();
                if !exts.iter().any(|e| lower.ends_with(e)) {
                    continue;
                }
            }
            if needle.is_empty() || name.to_ascii_lowercase().starts_with(&needle) {
                if !allow_dirs && is_dir {
                    continue;
                }
                let full = format!("{at_s}{base_rel}{name}{}", if is_dir { "/" } else { "" });
                out.push(CompletionCandidate {
                    replacement: full.clone(),
                    display: full,
                    hint: if is_dir { "dir".into() } else { "file".into() },
                });
            }
        }
    };

    push_dir_entries(&mut out, dir_rel, &scan_dir, true);

    // Depth-2 search fallback when user types a bare filename fragment at repo root
    if dir_rel.is_empty()
        && !needle.is_empty()
        && out.len() < 8
        && let Ok(rd) = std::fs::read_dir(cwd)
    {
        for ent in rd.flatten() {
                if !ent.path().is_dir() {
                    continue;
                }
                let dname = ent.file_name().to_string_lossy().to_string();
                if dname.starts_with('.') || matches!(dname.as_str(), "target" | "node_modules" | "__pycache__") {
                    continue;
                }
                push_dir_entries(&mut out, &format!("{dname}/"), &ent.path(), false);
                if let Ok(rd2) = std::fs::read_dir(ent.path()) {
                    for sub in rd2.flatten() {
                        if !sub.path().is_dir() {
                            continue;
                        }
                        let sname = sub.file_name().to_string_lossy().to_string();
                        if !sname.starts_with('.') {
                            push_dir_entries(&mut out, &format!("{dname}/{sname}/"), &sub.path(), false);
                        }
                    }
                }
        }
    }

    out.sort_by(|a, b| a.display.cmp(&b.display));
    out.dedup_by(|a, b| a.display == b.display);
    out.truncate(16);
    out
}

fn tokenize_before_cursor(before: &str) -> (Vec<String>, String, usize) {
    let trailing_ws = before.chars().last().map(char::is_whitespace).unwrap_or(false);
    let mut toks: Vec<String> = before.split_whitespace().map(str::to_string).collect();
    if trailing_ws || toks.is_empty() {
        return (toks, String::new(), 0);
    }
    let cur = toks.pop().unwrap_or_default();
    let cur_len = cur.chars().count();
    (toks, cur, cur_len)
}

/// Extract cursor-aware token completion context for `/` commands, `:` Ex commands, multi-arg subcommands, and `@files`.
pub fn extract_comp_context(
    before_cursor: &str,
    force_colon: bool,
    models: &[RemoteModelEntry],
    macros: &[MacroSpec],
    cwd: &std::path::Path,
) -> Option<CompletionContext> {
    // 1. Inline `@file`, `refs:<file>`, `img:<png>`, or virtual tokens right before cursor
    let ws_byte = before_cursor
        .rfind(char::is_whitespace)
        .map(|i| {
            let ch = before_cursor[i..].chars().next().map(char::len_utf8).unwrap_or(1);
            i + ch
        })
        .unwrap_or(0);
    let cur_raw = &before_cursor[ws_byte..];
    if cur_raw.starts_with('@') {
        let cands = complete_local_path_tokens(cur_raw, cwd, true, None);
        return (!cands.is_empty()).then(|| CompletionContext {
            replace_len: cur_raw.chars().count(),
            prefix: cur_raw.to_string(),
            candidates: cands,
        });
    }
    if let Some(sub_p) = cur_raw.strip_prefix("refs:") {
        let mut cands = complete_local_path_tokens(sub_p, cwd, false, None);
        for c in &mut cands {
            c.replacement = format!("refs:{}", c.replacement);
            c.display = format!("refs:{}", c.display);
        }
        return (!cands.is_empty()).then(|| CompletionContext {
            replace_len: cur_raw.chars().count(),
            prefix: cur_raw.to_string(),
            candidates: cands,
        });
    }
    if let Some(sub_p) = cur_raw.strip_prefix("img:") {
        let mut cands = complete_local_path_tokens(sub_p, cwd, false, Some(&[".png", ".jpg", ".jpeg", ".webp"]));
        for c in &mut cands {
            c.replacement = format!("img:{}", c.replacement);
            c.display = format!("img:{}", c.display);
        }
        return (!cands.is_empty()).then(|| CompletionContext {
            replace_len: cur_raw.chars().count(),
            prefix: cur_raw.to_string(),
            candidates: cands,
        });
    }

    let trimmed = before_cursor.trim_start();
    if !force_colon && !trimmed.starts_with('/') {
        return None;
    }

    let (prev_toks, cur_tok, replace_len) = tokenize_before_cursor(trimmed);
    if prev_toks.is_empty() {
        // Arg 0: complete `/command` or Ex `:command`
        let has_slash = cur_tok.starts_with('/');
        let low = if has_slash {
            cur_tok.to_ascii_lowercase()
        } else {
            format!("/{}", cur_tok.to_ascii_lowercase())
        };
        let mut cands: Vec<CompletionCandidate> = CMD_HELP_LIST
            .iter()
            .filter(|(c, _)| c.starts_with(&low))
            .map(|(c, hint)| {
                let tok = if force_colon && !has_slash {
                    c.trim_start_matches('/')
                } else {
                    *c
                };
                CompletionCandidate {
                    replacement: format!("{tok} "),
                    display: tok.to_string(),
                    hint: (*hint).to_string(),
                }
            })
            .collect();
        if force_colon && !has_slash {
            let ex_low = cur_tok.to_ascii_lowercase();
            for (alias, hint) in [
                ("q", "quit"),
                ("h", "help"),
                ("k", "command palette"),
                ("m", "models catalog"),
                ("w", "workers tab"),
                ("s", "session status"),
                ("x", "context stats"),
                ("l", "session $VARS"),
                ("nmap", "bind Normal key"),
                ("imap", "bind Insert key"),
                ("lmap", "bind Leader key"),
                ("vmap", "bind Visual key"),
                ("set keymap=vim", "enable vim mode"),
                ("set keymap=standard", "disable vim mode"),
            ] {
                if alias.starts_with(&ex_low) && !cands.iter().any(|c| c.display == alias) {
                    cands.push(CompletionCandidate {
                        replacement: if alias.contains(' ') { alias.into() } else { format!("{alias} ") },
                        display: alias.into(),
                        hint: hint.into(),
                    });
                }
            }
        }
        cands.truncate(16);
        return (!cands.is_empty()).then_some(CompletionContext {
            replace_len,
            prefix: cur_tok,
            candidates: cands,
        });
    }

    let raw_cmd = prev_toks[0].as_str();
    let canonical_cmd = if force_colon {
        translate_ex_command(raw_cmd)
    } else if raw_cmd.starts_with('/') {
        raw_cmd.to_ascii_lowercase()
    } else {
        format!("/{}", raw_cmd.to_ascii_lowercase())
    };
    let cmd = canonical_cmd
        .split_whitespace()
        .next()
        .unwrap_or(&canonical_cmd)
        .to_ascii_lowercase();
    let arg_idx = prev_toks.len(); // 1 = 1st arg, 2 = 2nd arg, 3 = 3rd arg...
    let a1 = prev_toks.get(1).map(|s| s.to_ascii_lowercase()).unwrap_or_default();
    let a2 = prev_toks.get(2).map(|s| s.to_ascii_lowercase()).unwrap_or_default();
    let needle = cur_tok.to_ascii_lowercase();

    let mut out: Vec<CompletionCandidate> = match (cmd.as_str(), arg_idx) {
        ("/macro" | "/macros", 1) => macros
            .iter()
            .filter(|m| needle.is_empty() || m.name.to_ascii_lowercase().starts_with(&needle))
            .map(|m| CompletionCandidate {
                replacement: format!("{} ", m.name),
                display: m.name.clone(),
                hint: m.description.clone(),
            })
            .collect(),
        ("/model" | "/worker", 1) => models
            .iter()
            .enumerate()
            .filter(|(_, m)| {
                needle.is_empty()
                    || m.id.to_ascii_lowercase().contains(&needle)
                    || m.name.to_ascii_lowercase().contains(&needle)
            })
            .take(14)
            .map(|(i, m)| CompletionCandidate {
                replacement: m.id.clone(),
                display: format!("#{} {}", i + 1, m.id),
                hint: m.price_label(),
            })
            .collect(),
        ("/online", 1) => complete_token_choices(&cur_tok, &[
            ("models", "rank/search NanoGPT models"),
            ("model", "set MAIN online model"),
            ("vpn", "VPN routing status|mullvad|tor|off"),
            ("rotate", "rotate Mullvad exit relay"),
            ("lane", "routing lane tee|uncensored|cheap|fast|best"),
            ("balance", "NanoGPT USD balance & usage"),
            ("setup", "sync & verify online setup"),
        ], true),
        ("/online", 2) if a1 == "model" => models
            .iter()
            .enumerate()
            .filter(|(_, m)| needle.is_empty() || m.id.to_ascii_lowercase().contains(&needle))
            .take(14)
            .map(|(i, m)| CompletionCandidate {
                replacement: m.id.clone(),
                display: format!("#{} {}", i + 1, m.id),
                hint: m.price_label(),
            })
            .collect(),
        ("/online", 2) if a1 == "lane" => complete_token_choices(&cur_tok, &[
            ("tee", "TEE hardware-private models"),
            ("uncensored", "uncensored ranked models"),
            ("cheap", "cheapest USD/Mtok"),
            ("fast", "xs fast tier"),
            ("best", "xl quality tier"),
        ], false),
        ("/online", 2) if a1 == "vpn" => complete_token_choices(&cur_tok, &[
            ("status", "show VPN IP & exit"),
            ("mullvad", "route via Mullvad"),
            ("tor", "route via Tor SOCKS5"),
            ("rotate", "rotate exit node"),
            ("off", "direct connection"),
        ], false),
        ("/mode", 1) => complete_token_choices(&cur_tok, &[
            ("online", "NanoGPT remote TEE"),
            ("hybrid", "local Dory + TEE swarm"),
            ("offline", "100% local llama-server"),
        ], false),
        ("/layout", 1) => complete_token_choices(&cur_tok, &[
            ("split", "Main + Inspector"),
            ("wide", "3-col Main|Workers|Inspector"),
            ("quad", "2x2 cockpit"),
            ("focus", "100% Main zoom"),
        ], false),
        ("/tab", 1) => complete_token_choices(&cur_tok, &[
            ("workers", "parallel streams"),
            ("models", "NanoGPT ranked"),
            ("plan", "step checklist"),
            ("files", "pins & $VARS"),
            ("macros", "saved macros"),
            ("sessions", "history & resume"),
            ("cua", "windows & OSD"),
            ("events", "telemetry log"),
        ], false),
        ("/power", 1) => complete_token_choices(&cur_tok, &[
            ("status", "live watts/temp/EPP"),
            ("eco", "212W sweet spot"),
            ("overnight", "low boost-off"),
            ("auto", "stock defaults"),
        ], false),
        ("/reasoning", 1) => complete_token_choices(&cur_tok, &[
            ("auto", "endpoint default"),
            ("low", "fast low effort"),
            ("high", "deep reasoning"),
            ("max", "maximum effort"),
            ("off", "disable reasoning"),
        ], false),
        ("/toolbox", 1) => complete_token_choices(&cur_tok, &[
            ("tree", "nested folders (core + toolbox_ls/call)"),
            ("auto", "infer kit from prompt"),
            ("all", "all builtin tools"),
            ("code", "files/grep/bg/diag"),
            ("3d", "world/compose/audit/see"),
            ("cua", "desktop + web"),
            ("web", "web_search/fetch/scrape/rerank"),
            ("min", "read_file + bg"),
        ], false),
        ("/autonomy", 1) => complete_token_choices(&cur_tok, &[
            ("unleashed", "auto-run tools"),
            ("cautious", "cautious mode"),
            ("prompt", "confirm risky tools"),
        ], false),
        ("/sandbox", 1) => complete_token_choices(&cur_tok, &[
            ("bwrap", "bubblewrap Linux namespace isolation"),
            ("docker", "ephemeral Docker workspace container"),
            ("docker-offline", "Docker container with --network none"),
            ("podman", "rootless Podman workspace container"),
            ("podman-offline", "Podman container with --network none"),
            ("off", "disable sandbox"),
            ("status", "show sandbox status"),
        ], false),
        ("/3d", 1) => complete_token_choices(&cur_tok, &[
            ("world", "biome terrain GLB"),
            ("compose", "ground actor on world"),
            ("inspect", "4-panel Vulkan QA PNG"),
            ("audit", "GLB QA audit"),
            ("building", "architectural prop GLB"),
            ("creature", "rigged creature GLB"),
            ("setup-human", "hero mannequin GLB"),
            ("graft", "attach part GLB onto base GLB"),
            ("char", "Python Studio character"),
            ("studio", "WebGL Studio v5"),
            ("world-studio", "WebGL World Studio"),
        ], true),
        ("/3d", 2) if a1 == "world" => complete_token_choices(&cur_tok, &[
            ("island", "coastal island terrain"),
            ("village", "settlement biome"),
            ("temple", "ancient temple ruins"),
            ("ruins", "overgrown stonework"),
            ("bridge", "river span bridge"),
            ("cave", "cavern formation"),
            ("forest", "woodland glade"),
            ("fortress", "citadel keep"),
            ("desert", "sand dunes & rocks"),
            ("tundra", "alpine permafrost"),
        ], true),
        ("/3d", 2) if matches!(a1.as_str(), "compose" | "inspect" | "audit") => {
            complete_local_path_tokens(&cur_tok, cwd, false, Some(&[".glb", ".gltf", ".png"]))
        }
        ("/3d", 2) if matches!(a1.as_str(), "studio" | "char" | "world-studio") => complete_token_choices(&cur_tok, &[
            ("--bg", "run WebGL server in background"),
            ("--port", "override port"),
            ("status", "check running server"),
            ("stop", "stop server"),
        ], true),
        ("/3d", idx) if idx >= 3 && a1 == "world" => complete_token_choices(&cur_tok, &[
            ("--size", "terrain size meters (e.g. 96)"),
            ("--seed", "RNG seed"),
            ("--trees", "tree count"),
            ("--rocks", "rock count"),
            ("--houses", "house count"),
            ("--out", "output GLB path"),
        ], true),
        ("/3d", idx) if idx >= 3 && matches!(a1.as_str(), "compose" | "inspect" | "audit") => {
            complete_local_path_tokens(&cur_tok, cwd, false, Some(&[".glb", ".gltf", ".png"]))
        }
        ("/cua", 1) => complete_token_choices(&cur_tok, &[
            ("status", "show CUA policy & log"),
            ("on", "enable real desktop actions"),
            ("dry", "dry-run only"),
            ("off", "disable CUA"),
            ("screenshot", "capture screen"),
            ("windows", "list Hyprland windows"),
        ], false),
        ("/vim", 1) => complete_token_choices(&cur_tok, &[
            ("on", "enable Vim modal editing"),
            ("off", "standard Insert editing"),
        ], false),
        ("/osd", 1) => complete_token_choices(&cur_tok, &[
            ("on", "enable floating OSD"),
            ("off", "disable floating OSD"),
            ("toggle", "flip state"),
        ], false),
        ("/worktree", 1) => complete_token_choices(&cur_tok, &[
            ("status", "list worktrees"),
            ("start", "create .prom-worktree"),
            ("preview", "preview dirty files & unmerged commits before drop"),
            ("diff", "worktree diff"),
            ("apply", "merge .prom-worktree into HEAD"),
            ("drop", "remove worktree (requires --force when dirty)"),
            ("prune", "clean missing worktrees & stale prom-* branches"),
        ], false),
        ("/panel", 1) => complete_token_choices(&cur_tok, &[
            ("toggle", "hide/show side panel"),
            ("on", "show side panel"),
            ("off", "focus Main"),
            ("reset", "reset split 56%"),
        ], false),
        ("/settings", 1) => complete_token_choices(&cur_tok, &[
            ("show", "print active settings"),
            ("save", "write ~/.gintools/data/settings.json"),
            ("reset", "restore defaults"),
            ("vim", "on|off"),
            ("mode", "online|hybrid|offline"),
            ("toolbox", "tree|auto|all|code|3d|cua|web|min"),
            ("reasoning", "auto|low|high|max|off"),
            ("layout", "split|wide|quad|focus"),
            ("split", "Main pane width % (25..80)"),
            ("autonomy", "unleashed|cautious|prompt"),
            ("sandbox", "bwrap|off"),
            ("osd", "on|off"),
            ("thoughts", "on|off"),
            ("verbose", "on|off"),
            ("cua", "on|dry|off"),
            ("vpn", "off|mullvad|tor"),
        ], true),
        ("/settings", 2) => match a1.as_str() {
            "vim" | "osd" | "thoughts" | "verbose" => complete_token_choices(&cur_tok, &[("on", "enable"), ("off", "disable")], false),
            "mode" => complete_token_choices(&cur_tok, &[("online", "remote TEE"), ("hybrid", "local + TEE"), ("offline", "local only")], false),
            "toolbox" => complete_token_choices(&cur_tok, &[("tree", "tree"), ("auto", "auto"), ("all", "all"), ("code", "code"), ("3d", "3d"), ("cua", "cua"), ("web", "web"), ("min", "min")], false),
            "reasoning" => complete_token_choices(&cur_tok, &[("auto", "auto"), ("low", "low"), ("high", "high"), ("max", "max"), ("off", "off")], false),
            "layout" => complete_token_choices(&cur_tok, &[("split", "split"), ("wide", "wide"), ("quad", "quad"), ("focus", "focus")], false),
            "autonomy" => complete_token_choices(&cur_tok, &[("unleashed", "unleashed"), ("cautious", "cautious"), ("prompt", "prompt")], false),
            "sandbox" => complete_token_choices(&cur_tok, &[
                ("bwrap", "bubblewrap"),
                ("docker", "Docker container"),
                ("docker-offline", "Docker (--network none)"),
                ("podman", "rootless Podman"),
                ("podman-offline", "Podman (--network none)"),
                ("off", "off"),
            ], false),
            "cua" => complete_token_choices(&cur_tok, &[("on", "on"), ("dry", "dry"), ("off", "off")], false),
            "vpn" => complete_token_choices(&cur_tok, &[("off", "off"), ("mullvad", "mullvad"), ("tor", "tor")], false),
            _ => Vec::new(),
        },
        ("/keybind", 1) => complete_token_choices(&cur_tok, &[
            ("list", "show keybindings & overrides"),
            ("set", "bind <mode> <key> <target>"),
            ("reset", "clear overrides"),
        ], true),
        ("/keybind", 2) if matches!(a1.as_str(), "set" | "reset") => complete_token_choices(&cur_tok, &[
            ("normal", "Vim Normal mode"),
            ("insert", "Insert mode"),
            ("leader", "Space/, Leader menu"),
            ("visual", "Visual selection mode"),
        ], true),
        ("/keybind", 3) if a1 == "set" => complete_token_choices(&cur_tok, &[
            ("K", "Shift+K"),
            ("J", "Shift+J"),
            ("<Space>", "Space key"),
            ("<C-g>", "Ctrl+G"),
            ("<C-d>", "Ctrl+D"),
            ("<M-m>", "Alt+M"),
            ("r", "r key"),
        ], true),
        ("/keybind", 4) if a1 == "set" => {
            let mut v: Vec<CompletionCandidate> = VALID_BUILTIN_ACTIONS
                .iter()
                .filter(|a| needle.is_empty() || a.starts_with(&needle))
                .map(|a| CompletionCandidate {
                    replacement: (*a).to_string(),
                    display: (*a).to_string(),
                    hint: "builtin action".into(),
                })
                .collect();
            for (c, hint) in CMD_HELP_LIST {
                if needle.is_empty() || c.starts_with(&needle) {
                    v.push(CompletionCandidate {
                        replacement: (*c).to_string(),
                        display: (*c).to_string(),
                        hint: (*hint).to_string(),
                    });
                }
            }
            v
        }
        ("/plan", 1) => complete_token_choices(&cur_tok, &[
            ("add", "add new plan step"),
            ("done", "mark step done"),
            ("rm", "remove step"),
            ("exec", "execute next pending step"),
            ("clear", "clear plan"),
        ], true),
        ("/plan", 2) if matches!(a1.as_str(), "done" | "rm") => complete_token_choices(&cur_tok, &[
            ("1", "step #1"),
            ("2", "step #2"),
            ("3", "step #3"),
            ("4", "step #4"),
        ], false),
        ("/vault", 1) => complete_token_choices(&cur_tok, &[
            ("status", "show vault status"),
            ("unlock", "unlock vault session"),
            ("seal", "encrypt & seal snapshot"),
            ("sync", "sync remote vault"),
            ("lock", "lock vault session"),
        ], false),
        ("/vpn", 1) => complete_token_choices(&cur_tok, &[
            ("status", "show current exit"),
            ("mullvad", "Mullvad SOCKS5"),
            ("tor", "Tor SOCKS5"),
            ("rotate", "new circuit/exit"),
            ("off", "direct network"),
        ], false),
        ("/note", 1) => complete_token_choices(&cur_tok, &[
            ("ls", "list notes"),
            ("find", "search notes"),
            ("add", "create note <title>"),
            ("read", "read note <title>"),
            ("rm", "delete note <title>"),
        ], true),
        ("/inventory", 1) => complete_token_choices(&cur_tok, &[
            ("ls", "list inventory"),
            ("put", "store item"),
            ("get", "fetch item"),
            ("find", "search inventory"),
            ("rm", "delete item"),
        ], true),
        ("/prior-art", 1) => complete_token_choices(&cur_tok, &[
            ("so", "search StackOverflow"),
            ("gh", "search GitHub repos"),
            ("local", "search local notes/memory/repo"),
            ("all", "search everywhere"),
        ], true),
        ("/mcp", 1) => complete_token_choices(&cur_tok, &[
            ("list", "list configured MCP servers"),
            ("connect", "spawn and connect stdio MCP servers"),
            ("refresh", "re-query tools/list on live MCP servers"),
        ], false),
        ("/stone", 1) => complete_token_choices(&cur_tok, &[
            ("status", "corpora + Altar + token/USD/KV gain + verdicts"),
            ("report", "milestone summary report across Stone & Altar"),
            ("evolve", "run self-evolving verdict & seesaw critic"),
            ("verdicts", "show trust-weighted verdict summary"),
            ("search", "search mined 26k+ GitHub commits"),
            ("mine", "discover unseen gems from 27k+ commits (--add)"),
            ("queue", "list pending & sacrificed gems"),
            ("gain", "token compression savings & remote spend"),
            ("fit", "GGUF VRAM quant advisor (llmfit)"),
            ("prune", "prune stale memories older than N days"),
            ("clean-verdicts", "sweep stale verdicts older than N days"),
            ("repair-db", "check SQLite & rebuild memory FTS5 index"),
            ("sacrifice", "mark Altar id/title executed"),
            ("add", "queue gem <title> | <repo> | <notes>"),
        ], true),
        ("/img", 1) => complete_token_choices(&cur_tok, &[
            ("gen", "generate image via NanoGPT"),
            ("edit:", "edit image prompt"),
            ("rmbg:", "remove background (rembg / pure-Rust)"),
            ("layerize:", "split PNG into fg alpha + bg layers"),
            ("tile:", "seamless repeating texture"),
            ("skybox:", "360 equirectangular skybox panorama"),
            ("sprite:", "centered isolated 2D game sprite"),
            ("local:", "local sd-cli pipeline"),
        ], false),
        ("/img", idx) if idx >= 2 && (a1.starts_with("layerize") || a1.starts_with("rmbg") || a1.starts_with("edit")) => {
            complete_local_path_tokens(&cur_tok, cwd, false, Some(&[".png", ".jpg", ".webp"]))
        }
        ("/see", 1) => complete_token_choices(&cur_tok, &[
            ("view", "vision LLM inspect"),
            ("meta", "PNG dimensions & header"),
            ("zoom:", "crop/zoom region"),
            ("compare:", "compare two images"),
        ], false),
        ("/tutor", 1) => complete_token_choices(&cur_tok, &[
            ("start", "start interactive drill track 1-8"),
            ("check", "verify active drill completion & env"),
            ("hint", "show hint for active drill"),
            ("next", "advance to next track"),
            ("reset", "reset dojo progress"),
            ("1", "Track 1: Routing & NanoGPT"),
            ("2", "Track 2: Multi-Window & Focus"),
            ("3", "Track 3: Swarm & Worktrees"),
            ("4", "Track 4: Vim, Ex & Keybinds"),
            ("5", "Track 5: Code, LSP & Safety"),
            ("6", "Track 6: 3D, Vision & Media"),
            ("7", "Track 7: Power, GGUF & CUA"),
            ("8", "Track 8: Memory, Notes & Vault"),
        ], true),
        ("/preview", 1) => {
            let mut v = complete_token_choices(&cur_tok, &[
                ("inline", "24-bit ANSI halfblock inline preview"),
                ("kitty", "Kitty pixel graphics inline overlay"),
                ("clear", "clear active inline Kitty preview"),
            ], true);
            v.extend(complete_local_path_tokens(&cur_tok, cwd, false, Some(&[".png", ".glb", ".jpg"])));
            v
        }
        ("/teach", 1) => complete_token_choices(&cur_tok, &[
            ("kg", "LearnHarness knowledge graph probe/stats"),
            ("due", "list due spaced-repetition concepts"),
            ("path", "prerequisite learning path to goal"),
            ("review", "record FSRS grade (again|hard|good|easy)"),
            ("learn", "record held proposition"),
            ("session", "start Measure->Plan->Teach coaching loop"),
            ("stop", "end active teach session"),
            ("off", "disable teach mode"),
            ("brief", "concise side notes"),
            ("deep", "deep interactive coaching"),
        ], true),
        ("/teach", 3) if a1 == "review" => complete_token_choices(&cur_tok, &[
            ("again", "reset & re-queue (10m)"),
            ("hard", "small mastery bump (12h)"),
            ("good", "standard advance (1+ days)"),
            ("easy", "strong mastery jump (3+ days)"),
        ], false),
        ("/prefer", 1) => complete_token_choices(&cur_tok, &[
            ("gpu", "maximum GPU layers"),
            ("balanced", "hybrid MoE split"),
            ("cpu", "CPU MoE offload"),
        ], false),
        ("/heartbeat", 1) => complete_token_choices(&cur_tok, &[
            ("start", "start background daemon"),
            ("status", "show status"),
            ("attach", "attach daemon output"),
            ("stop", "stop daemon"),
        ], false),
        ("/swarm" | "/ask" | "/fanout", 1) => complete_token_choices(&cur_tok, &[
            ("#1", "cheapest/top ranked model"),
            ("#2", "2nd ranked model"),
            ("#3", "3rd ranked model"),
            ("uncensored", "top uncensored model"),
            ("local", "local llama-server"),
        ], true),
        ("/resume", 1) => complete_token_choices(&cur_tok, &[("latest", "most recent saved session")], false),
        ("/cat" | "/pin" | "/unpin" | "/preview" | "/cwd" | "/open" | "/see" | "/img", _) => {
            complete_local_path_tokens(&cur_tok, cwd, false, None)
        }
        ("/keybind", idx) if a1 == "set" && idx >= 2 && a2.is_empty() => Vec::new(),
        (_, _) if !cur_tok.is_empty() && (cur_tok.contains('/') || cur_tok.starts_with('.')) => {
            complete_local_path_tokens(&cur_tok, cwd, false, None)
        }
        _ => Vec::new(),
    };
    out.truncate(16);
    (!out.is_empty()).then_some(CompletionContext {
        replace_len,
        prefix: cur_tok,
        candidates: out,
    })
}

/// Return ranked completion candidates for `/commands`, subcommand args, models, macros, and `@files`.
pub fn completion_candidates(
    input: &str,
    models: &[RemoteModelEntry],
    macros: &[MacroSpec],
    cwd: &std::path::Path,
) -> Vec<CompletionCandidate> {
    let Some(ctx) = extract_comp_context(input, false, models, macros, cwd) else {
        return Vec::new();
    };
    let char_len = input.chars().count();
    let keep_chars = char_len.saturating_sub(ctx.replace_len);
    let prefix_before: String = input.chars().take(keep_chars).collect();
    ctx.candidates
        .into_iter()
        .map(|mut c| {
            c.replacement = format!("{prefix_before}{}", c.replacement);
            c
        })
        .collect()
}

/// Compute longest common prefix across candidate replacements.
pub fn common_completion_prefix(candidates: &[CompletionCandidate]) -> Option<String> {
    let first = candidates.first()?.replacement.trim_end().to_string();
    let mut lcp = first;
    for c in &candidates[1..] {
        let r = c.replacement.trim_end();
        while !r.starts_with(&lcp) {
            lcp.pop()?;
        }
    }
    (!lcp.is_empty()).then_some(lcp)
}

/// Complete a `/command` or `/macro <name>` prefix cleanly on `Tab` in Insert mode.
#[allow(dead_code)]
pub fn complete_command_line(input: &str, macros: &[MacroSpec]) -> Option<String> {
    let cands = completion_candidates(input, &[], macros, std::path::Path::new("."));
    if cands.len() == 1 {
        return Some(cands[0].replacement.clone());
    }
    let trimmed = input.trim_start();
    if let Some(lcp) = common_completion_prefix(&cands)
        && lcp.len() > trimmed.len()
    {
        return Some(lcp);
    }
    cands.first().map(|c| c.replacement.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ex_command_translation_matches_legacy_vim() {
        assert_eq!(translate_ex_command(":q"), "/quit");
        assert_eq!(translate_ex_command(":h"), "/help");
        assert_eq!(translate_ex_command(":k qwen4"), "/k qwen4");
        assert_eq!(translate_ex_command(":set keymap=vim"), "/vim on");
        assert_eq!(translate_ex_command(":set keymap=standard"), "/vim off");
        assert_eq!(translate_ex_command(":nmap K /help"), "/keybind set normal K /help");
        assert_eq!(translate_ex_command(":m"), "/models");
        assert_eq!(translate_ex_command(":s"), "/status");
        assert_eq!(translate_ex_command(":l"), "/var");
    }

    #[test]
    fn palette_filters_commands_macros_and_models() {
        let items = build_palette_items(&[], &[]);
        let hits = filter_palette(&items, "online tee");
        assert!(hits.iter().any(|i| i.command == "/mode online"));
        let key_hits = filter_palette(&items, "@keys vim");
        assert!(key_hits.iter().any(|i| i.command == "/vim on"));
    }

    #[test]
    fn command_completion_handles_unique_and_prefix() {
        assert_eq!(complete_command_line("/fan", &[]), Some("/fanout ".into()));
        assert_eq!(complete_command_line("/sy", &[]), Some("/sync ".into()));
        assert_eq!(complete_command_line("/ke", &[]), Some("/keybind ".into()));
        assert_eq!(complete_command_line("plain text", &[]), None);

        let mod_cands = completion_candidates("/mod", &[], &[], std::path::Path::new("."));
        assert!(mod_cands.iter().any(|c| c.display == "/mode"));
        assert!(mod_cands.iter().any(|c| c.display == "/model"));
        assert!(mod_cands.iter().any(|c| c.display == "/models"));

        let pwr_cands = completion_candidates("/power e", &[], &[], std::path::Path::new("."));
        assert_eq!(pwr_cands.len(), 1);
        assert_eq!(pwr_cands[0].replacement, "/power eco");

        let lay_cands = completion_candidates("/layout q", &[], &[], std::path::Path::new("."));
        assert_eq!(lay_cands[0].replacement, "/layout quad");

        // Multi-argument completion (2nd & 3rd args!)
        let arg2 = extract_comp_context("/3d world i", false, &[], &[], std::path::Path::new(".")).unwrap();
        assert_eq!(arg2.replace_len, 1);
        assert!(arg2.candidates.iter().any(|c| c.display == "island"));

        // Pipe modifier completion (`refs:` & `/img` subcommands)
        let refs_ctx = extract_comp_context("check refs:Car", false, &[], &[], std::path::Path::new(".")).unwrap();
        assert_eq!(refs_ctx.replace_len, 8);
        assert!(refs_ctx.candidates[0].replacement.starts_with("refs:"));

        let img_ctx = extract_comp_context("/img sk", false, &[], &[], std::path::Path::new(".")).unwrap();
        assert!(img_ctx.candidates.iter().any(|c| c.display == "skybox:"));

        let arg3 = extract_comp_context("/3d world island --s", false, &[], &[], std::path::Path::new(".")).unwrap();
        assert_eq!(arg3.replace_len, 3);
        assert!(arg3.candidates.iter().any(|c| c.display == "--size"));

        // Colon Ex-mode token completion preserves command & arg position
        let ex_cmd = extract_comp_context("onl", true, &[], &[], std::path::Path::new(".")).unwrap();
        assert_eq!(ex_cmd.candidates[0].replacement, "online ");
        let ex_arg2 = extract_comp_context("online l", true, &[], &[], std::path::Path::new(".")).unwrap();
        assert_eq!(ex_arg2.candidates[0].replacement, "lane ");
        let ex_arg3 = extract_comp_context("online lane u", true, &[], &[], std::path::Path::new(".")).unwrap();
        assert_eq!(ex_arg3.candidates[0].replacement, "uncensored");

        // Inline @last / @file mid-line splice len only covers token
        let at_mid = extract_comp_context("explain @la", false, &[], &[], std::path::Path::new(".")).unwrap();
        assert_eq!(at_mid.replace_len, 3);
        assert_eq!(at_mid.candidates[0].replacement, "@last");

        // Normalized keybind registry lookup
        let mut reg = KeybindRegistry::default();
        reg.overrides.entry("normal".into()).or_default().insert("<C-g>".into(), "open_palette".into());
        assert_eq!(reg.lookup("normal", "<c-g>").as_deref(), Some("open_palette"));
        assert_eq!(reg.normal_override("<C-G>").as_deref(), Some("open_palette"));
    }
}
