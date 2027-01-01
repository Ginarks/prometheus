//! Clickable OSC 8 terminal hyperlinks (`file://...`) with plain-text fallback.

use std::io::IsTerminal;
use std::path::Path;
use std::sync::OnceLock;

use regex::Regex;

const SUPPORTED_TERMS: &[&str] = &[
    "kitty", "wezterm", "ghostty", "iterm", "vscode", "foot", "alacritty", "xterm",
];

pub fn supports_osc8(force: Option<bool>) -> bool {
    if let Some(f) = force {
        return f;
    }
    if std::env::var_os("NO_COLOR").is_some()
        || std::env::var("GIN_NO_HYPERLINKS").ok().as_deref() == Some("1")
    {
        return false;
    }
    if std::env::var("GIN_HYPERLINKS").ok().as_deref() == Some("1") {
        return true;
    }
    if !std::io::stdout().is_terminal() {
        return false;
    }
    let hint = [
        std::env::var("TERM").unwrap_or_default(),
        std::env::var("TERM_PROGRAM").unwrap_or_default(),
        std::env::var("KITTY_WINDOW_ID").unwrap_or_default(),
        std::env::var("WEZTERM_EXECUTABLE").unwrap_or_default(),
        std::env::var("WT_SESSION").unwrap_or_default(),
    ]
    .join(" ")
    .to_lowercase();
    if hint.trim() == "dumb" {
        return false;
    }
    SUPPORTED_TERMS.iter().any(|t| hint.contains(t)) || std::env::var_os("WT_SESSION").is_some()
}

fn strip_term_controls(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).collect()
}

pub fn path_to_file_url(target: &str) -> String {
    let raw = strip_term_controls(target.trim());
    if raw.starts_with("http://") || raw.starts_with("https://") || raw.starts_with("file://") {
        return raw;
    }
    let abs = std::fs::canonicalize(Path::new(&raw))
        .map(|p| strip_term_controls(&p.to_string_lossy()))
        .unwrap_or(raw);
    let mut out = String::with_capacity(abs.len() + 12);
    out.push_str("file://");
    for b in abs.as_bytes() {
        let ch = *b as char;
        if ch.is_ascii_alphanumeric() || "/:@-._~".contains(ch) {
            out.push(ch);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

pub fn term_link(label: &str, target: &str, force: Option<bool>) -> String {
    let safe_label = strip_term_controls(label);
    if target.trim().is_empty() || !supports_osc8(force) {
        return safe_label;
    }
    let url = path_to_file_url(target);
    format!("\x1b]8;;{url}\x1b\\{safe_label}\x1b]8;;\x1b\\")
}

pub fn linkify_paths(text: &str, force: Option<bool>, basename_only: bool) -> String {
    if text.is_empty() || !supports_osc8(force) {
        return text.to_string();
    }
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r#"(?P<p>/(?:tmp|home|var|opt|etc)/[^\s"'`,;)>\]\}]+)"#).expect("valid regex")
    });
    re.replace_all(text, |caps: &regex::Captures| {
        let raw = &caps["p"];
        let lbl = if basename_only {
            Path::new(raw)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(raw)
        } else {
            raw
        };
        term_link(lbl, raw, Some(true))
    })
    .into_owned()
}
