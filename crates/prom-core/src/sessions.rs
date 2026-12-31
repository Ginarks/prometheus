//! Persistent sessions, plan steps, file pins, and `@file#L10-L40` inline prompt expansion.
//!
//! Stores Rust-native sessions in `~/.config/prometheus/sessions/<id>.json` and reads legacy
//! `~/.gintools/data/sessions` metadata read-only without mutating legacy data.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PlanStatus {
    Pending,
    Running,
    Done,
    Failed,
}

impl PlanStatus {
    pub fn symbol(self) -> &'static str {
        match self {
            PlanStatus::Pending => "[ ]",
            PlanStatus::Running => "[~]",
            PlanStatus::Done => "[✓]",
            PlanStatus::Failed => "[✗]",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanStep {
    pub id: usize,
    pub title: String,
    pub status: PlanStatus,
    #[serde(default)]
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRecord {
    pub id: String,
    pub title: String,
    pub created_ts: u64,
    pub updated_ts: u64,
    pub mode: String,
    pub model: String,
    pub cwd: String,
    #[serde(default)]
    pub vars: BTreeMap<String, String>,
    #[serde(default)]
    pub pins: Vec<String>,
    #[serde(default)]
    pub plan: Vec<PlanStep>,
    #[serde(default)]
    pub messages: Vec<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    pub id: String,
    pub title: String,
    pub updated_ts: u64,
    pub msg_count: usize,
    pub model: String,
    pub path: PathBuf,
    pub legacy: bool,
}

pub fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn default_sessions_dir() -> PathBuf {
    crate::system::prometheus_config_dir()
        .map(|d| d.join("sessions"))
        .unwrap_or_else(|| PathBuf::from("sessions"))
}

pub fn legacy_sessions_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join(".gintools/data/sessions");
    }
    PathBuf::from("legacy_sessions")
}

pub fn new_session_id() -> String {
    let secs = unix_now_secs();
    format!("s-{secs}")
}

/// Atomically persist a session JSON file into `dir`.
pub fn save_session(dir: &Path, rec: &SessionRecord) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let safe_raw: String = rec
        .id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed_safe = safe_raw.trim_matches('_');
    let safe = if trimmed_safe.is_empty() { "session" } else { trimmed_safe };
    let path = dir.join(format!("{safe}.json"));
    let body = format!("{}\n", serde_json::to_string_pretty(rec)?);
    crate::system::atomic_write_bytes_with_mode(&path, body.as_bytes(), Some(0o600))?;
    Ok(path)
}

fn parse_any_session_json(raw: &str, path: &Path) -> Result<SessionRecord> {
    if let Ok(rec) = serde_json::from_str::<SessionRecord>(raw) {
        return Ok(rec);
    }
    let val: Value = serde_json::from_str(raw)?;
    let id = val
        .get("id")
        .or_else(|| val.get("session_id"))
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| path.file_stem().and_then(|s| s.to_str()).map(str::to_string))
        .unwrap_or_else(|| "legacy".into());
    let title = val
        .get("title")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&id)
        .to_string();
    let messages = val
        .get("messages")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let mut vars = BTreeMap::new();
    if let Some(obj) = val.get("vars").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                vars.insert(k.clone(), s.to_string());
            }
        }
    }
    Ok(SessionRecord {
        id,
        title,
        created_ts: val.get("created_ts").and_then(|v| v.as_u64()).unwrap_or(0),
        updated_ts: val
            .get("updated_ts")
            .or_else(|| val.get("updated_at"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        mode: val
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("online")
            .to_string(),
        model: val
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        cwd: val
            .get("cwd")
            .and_then(|v| v.as_str())
            .unwrap_or(".")
            .to_string(),
        vars,
        pins: Vec::new(),
        plan: Vec::new(),
        messages,
    })
}

fn read_bounded_session_file(path: &Path) -> Result<String> {
    const MAX_SESSION_BYTES: u64 = 32 * 1024 * 1024;
    let meta = std::fs::metadata(path)?;
    if !meta.is_file() || meta.len() > MAX_SESSION_BYTES {
        anyhow::bail!("session file `{}` is missing or exceeds 32 MiB limit", path.display());
    }
    Ok(std::fs::read_to_string(path)?)
}

pub fn load_session(dir: &Path, id_or_latest: &str) -> Result<SessionRecord> {
    let trimmed = id_or_latest.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("latest") {
        let local_list = list_sessions(dir, false);
        let first = local_list
            .into_iter()
            .next()
            .or_else(|| list_sessions(dir, true).into_iter().next())
            .ok_or_else(|| anyhow::anyhow!("no saved sessions in {}", dir.display()))?;
        let raw = read_bounded_session_file(&first.path)?;
        return parse_any_session_json(&raw, &first.path);
    }
    let clean_name = trimmed
        .strip_suffix(".json")
        .unwrap_or(trimmed);
    if clean_name.is_empty()
        || clean_name.contains(['/', '\\'])
        || clean_name.contains("..")
        || Path::new(clean_name).components().any(|c| !matches!(c, std::path::Component::Normal(_)))
    {
        anyhow::bail!("invalid session identifier '{trimmed}'");
    }
    let candidate = dir.join(format!("{clean_name}.json"));
    let path = if candidate.is_file() {
        candidate
    } else {
        let find_match = |inc_leg: bool| {
            list_sessions(dir, inc_leg)
                .into_iter()
                .find(|s| {
                    s.id.contains(trimmed)
                        || s.title
                            .to_ascii_lowercase()
                            .contains(&trimmed.to_ascii_lowercase())
                })
                .map(|s| s.path)
        };
        find_match(false)
            .or_else(|| find_match(true))
            .ok_or_else(|| anyhow::anyhow!("session '{trimmed}' not found"))?
    };
    let raw = read_bounded_session_file(&path)?;
    parse_any_session_json(&raw, &path)
}

/// List saved sessions newest-first (optionally including read-only legacy `~/.gintools/data/sessions`).
pub fn list_sessions(dir: &Path, include_legacy: bool) -> Vec<SessionSummary> {
    let mut out = Vec::new();
    let mut scan_dir = |d: &Path, is_legacy: bool| {
        let Ok(rd) = std::fs::read_dir(d) else {
            return;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let Ok(raw) = std::fs::read_to_string(&p) else {
                continue;
            };
            let Ok(val) = serde_json::from_str::<Value>(&raw) else {
                continue;
            };
            let id = val
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .or_else(|| p.file_stem().and_then(|s| s.to_str()).map(str::to_string))
                .unwrap_or_default();
            let title = val
                .get("title")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .unwrap_or(&id)
                .to_string();
            let updated_ts = val
                .get("updated_ts")
                .or_else(|| val.get("updated_at"))
                .and_then(|v| v.as_u64())
                .unwrap_or_else(|| {
                    ent.metadata()
                        .ok()
                        .and_then(|m| m.modified().ok())
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(0)
                });
            let msg_count = val
                .get("messages")
                .or_else(|| val.get("msgs"))
                .and_then(|v| v.as_array())
                .map(Vec::len)
                .unwrap_or(0);
            let model = val
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            out.push(SessionSummary {
                id,
                title,
                updated_ts,
                msg_count,
                model,
                path: p,
                legacy: is_legacy,
            });
        }
    };
    scan_dir(dir, false);
    if include_legacy {
        scan_dir(&legacy_sessions_dir(), true);
    }
    out.sort_by_key(|s| std::cmp::Reverse(s.updated_ts));
    out
}

/// Read a file or `@path#L10-L40` slice cleanly, bounded to `max_chars`.
pub fn read_file_slice(spec: &str, cwd: &Path, max_chars: usize) -> Result<(String, String)> {
    let cleaned = spec.trim().trim_start_matches('@');
    let (raw_path, range) = match cleaned.split_once('#') {
        Some((p, r)) => (p, Some(r)),
        None => (cleaned, None),
    };
    let path = if raw_path.starts_with('/') {
        PathBuf::from(raw_path)
    } else if let Some(rest) = raw_path.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
    {
        PathBuf::from(home).join(rest)
    } else {
        cwd.join(raw_path)
    };
    if !path.is_file() {
        anyhow::bail!("file not found: {}", path.display());
    }
    if crate::system::is_sensitive_credential_path(&path) {
        anyhow::bail!("refusing to expose credential/secret file: {}", path.display());
    }
    let is_doc = matches!(
        path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref(),
        Some("pdf" | "epub")
    );
    let content = if is_doc {
        crate::docs::extract_document_text(&path, max_chars.max(4000))?
    } else {
        let meta = std::fs::metadata(&path)?;
        if meta.len() > 4 * 1024 * 1024 {
            anyhow::bail!("file too large ({} bytes > 4 MiB) for inline slice: {}", meta.len(), path.display());
        }
        let raw = std::fs::read(&path)
            .with_context(|| format!("reading text file {}", path.display()))?;
        if raw.iter().take(4096).any(|&b| b == 0) {
            anyhow::bail!("refusing binary file (NUL bytes detected): {}", path.display());
        }
        String::from_utf8(raw)
            .with_context(|| format!("decoding UTF-8 text file {}", path.display()))?
    };
    let lines: Vec<&str> = content.lines().collect();
    let (start_1, end_1) = if let Some(r) = range {
        let r_clean = r.trim_start_matches(['L', 'l']);
        if let Some((a, b)) = r_clean.split_once('-') {
            let s = a.trim().parse::<usize>().unwrap_or(1).max(1);
            let e = b
                .trim_start_matches(['L', 'l'])
                .trim()
                .parse::<usize>()
                .unwrap_or(lines.len())
                .min(lines.len());
            (s, e.max(s))
        } else {
            let s = r_clean.trim().parse::<usize>().unwrap_or(1).max(1);
            (s, (s + 40).min(lines.len()))
        }
    } else {
        (1, lines.len().min(200))
    };

    let mut slice = String::new();
    for (idx, line) in lines
        .iter()
        .enumerate()
        .skip(start_1.saturating_sub(1))
        .take(end_1.saturating_sub(start_1.saturating_sub(1)))
    {
        if slice.len() >= max_chars {
            slice.push_str("\n...[truncated]...");
            break;
        }
        slice.push_str(&format!("{:>4}: {line}\n", idx + 1));
    }
    let label = if range.is_some() {
        format!("{}#L{start_1}-L{end_1}", raw_path)
    } else {
        raw_path.to_string()
    };
    Ok((label, slice))
}

/// Expand inline `@path`, `@path#L10-L40`, and `refs:path#L10-L40` references into fenced context blocks.
pub fn expand_at_files(prompt: &str, cwd: &Path, max_chars_per_file: usize) -> (String, Vec<String>) {
    let re = Regex::new(r"(?:^|\s)((?:@|refs:)[^\s,;()\[\]]+)").unwrap();
    let mut attached = Vec::new();
    let mut seen = Vec::new();
    for cap in re.captures_iter(prompt) {
        let token = cap[1].to_string();
        if seen.contains(&token) {
            continue;
        }
        seen.push(token.clone());
        let cleaned = token.strip_prefix("refs:").unwrap_or(&token);
        if let Ok((label, snippet)) = read_file_slice(cleaned, cwd, max_chars_per_file) {
            attached.push(format!("### File `{label}`\n```\n{snippet}```"));
        }
    }
    if attached.is_empty() {
        return (prompt.to_string(), Vec::new());
    }
    let expanded = format!(
        "{prompt}\n\n---\nAttached inline context:\n{}",
        attached.join("\n\n")
    );
    (expanded, seen)
}

/// Extract `img:<path>` image attachments from a prompt cleanly.
pub fn extract_img_refs(prompt: &str, cwd: &Path) -> Vec<PathBuf> {
    let re = Regex::new(r"(?:^|\s)img:([^\s,;()\[\]]+)").unwrap();
    let mut out = Vec::new();
    for cap in re.captures_iter(prompt) {
        let raw = cap[1].trim();
        let p = if raw.starts_with('/') {
            PathBuf::from(raw)
        } else {
            cwd.join(raw)
        };
        if p.is_file() && !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// Persist `.prometheus/state.md` summary for overnight/multi-step loops.
pub fn write_state_md(
    cwd: &Path,
    goal: &str,
    status: &str,
    steps: &[PlanStep],
    modified: &[String],
) -> Result<PathBuf> {
    let dst = cwd.join(".prometheus/state.md");
    if let Some(par) = dst.parent() {
        std::fs::create_dir_all(par)?;
    }
    let mut txt = format!(
        "# Prometheus Execution State\n- Updated: {}\n- Status: {}\n- Goal: {}\n\n## Plan Steps\n",
        unix_now_secs(),
        status,
        goal.trim()
    );
    for st in steps {
        txt.push_str(&format!("- {} #{}: {}\n", st.status.symbol(), st.id, st.title));
    }
    if !modified.is_empty() {
        txt.push_str("\n## Modified Files\n");
        for m in modified {
            txt.push_str(&format!("- `{m}`\n"));
        }
    }
    std::fs::write(&dst, txt)?;
    Ok(dst)
}
