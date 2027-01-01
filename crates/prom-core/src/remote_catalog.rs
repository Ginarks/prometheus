//! Price-ranked NanoGPT remote model catalog, silent `.env` key resolution & settings reader.
//!
//! Reads the shared `~/.gintools/data/remote_models_cache.json` snapshot (exact same JSON schema
//! and price-ranking sort key as `engine/remote.py`) without ever printing secrets.

use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::router::{Lane, Tier};

pub const DEFAULT_NANOGPT_URL: &str = "https://api.nano-gpt.com/api/v1";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RemoteCapabilities {
    #[serde(default)]
    pub vision: bool,
    #[serde(default)]
    pub reasoning: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteModelEntry {
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub context_length: u64,
    #[serde(default)]
    pub max_output_tokens: u64,
    #[serde(default)]
    pub prompt_price: Option<f64>,
    #[serde(default)]
    pub completion_price: Option<f64>,
    #[serde(default)]
    pub is_tee: bool,
    #[serde(default)]
    pub is_uncensored: bool,
    #[serde(default = "default_true")]
    pub supports_tools: bool,
    #[serde(default)]
    pub capabilities: RemoteCapabilities,
}

fn default_true() -> bool {
    true
}

impl RemoteModelEntry {
    pub fn combined_price(&self) -> Option<f64> {
        let p = self.prompt_price.filter(|v| v.is_finite() && *v >= 0.0);
        let c = self.completion_price.filter(|v| v.is_finite() && *v >= 0.0);
        match (p, c) {
            (None, None) => None,
            (p, c) => Some(p.unwrap_or(0.0) + c.unwrap_or(0.0)),
        }
    }

    pub fn price_label(&self) -> String {
        match (self.prompt_price, self.completion_price) {
            (Some(p), Some(c)) => format!("${p:.2}/${c:.2}"),
            (Some(p), None) => format!("${p:.2}/-"),
            (None, Some(c)) => format!("-/${c:.2}"),
            (None, None) => "n/a".to_string(),
        }
    }

    pub fn short_id(&self) -> &str {
        self.id.strip_prefix("TEE/").unwrap_or(&self.id)
    }

    pub fn badges(&self) -> String {
        let mut b = Vec::new();
        if self.is_tee {
            b.push("TEE");
        }
        if self.is_uncensored {
            b.push("UNC");
        }
        if self.capabilities.vision {
            b.push("VIS");
        }
        if self.capabilities.reasoning {
            b.push("RSN");
        }
        if self.supports_tools {
            b.push("TL");
        }
        b.join(" ")
    }
}

/// Default cache path shared with Python `engine/remote.py` (respects `PROM_DATA_DIR` & XDG).
pub fn default_remote_cache_path() -> PathBuf {
    crate::memory::default_data_dir().join("remote_models_cache.json")
}

/// Default shared settings file (`settings.json` inside `default_data_dir()`).
pub fn default_settings_path() -> PathBuf {
    crate::memory::default_data_dir().join("settings.json")
}

/// Candidate `.env` files checked in order if env vars are not exported in the shell.
pub fn default_dotenv_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        let h = PathBuf::from(home);
        out.push(h.join(".gintools/.env"));
        out.push(h.join(".config/prometheus/.env"));
    }
    out
}

fn parse_dotenv_value(content: &str, keys: &[&str]) -> Option<String> {
    for want in keys {
        for raw_line in content.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let line = line
                .strip_prefix("export")
                .filter(|r| r.starts_with(char::is_whitespace))
                .map(str::trim_start)
                .unwrap_or(line);
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            if k.trim() != *want {
                continue;
            }
            let val = v.trim();
            let unquoted = if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
                || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
            {
                &val[1..val.len() - 1]
            } else {
                let cut = val
                    .char_indices()
                    .find(|&(idx, ch)| (ch == ' ' || ch == '\t') && val[idx + 1..].starts_with('#'))
                    .map(|(idx, _)| idx)
                    .unwrap_or(val.len());
                val[..cut].trim()
            };
            if !unquoted.is_empty() {
                return Some(unquoted.to_string());
            }
        }
    }
    None
}

/// Resolve the first non-empty key from process env, then silent `.env` fallback.
pub fn resolve_env_or_dotenv(keys: &[&str]) -> Option<String> {
    for k in keys {
        if let Ok(v) = std::env::var(k) {
            let t = v.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    for path in default_dotenv_paths() {
        if let Ok(content) = std::fs::read_to_string(path)
            && let Some(found) = parse_dotenv_value(&content, keys)
        {
            return Some(found);
        }
    }
    None
}

/// Silently resolve remote API key (`GIN_REMOTE_API_KEY`, `NANOGPT_API_KEY`, `OPENAI_API_KEY`).
pub fn resolve_remote_api_key() -> Option<String> {
    resolve_env_or_dotenv(&["GIN_REMOTE_API_KEY", "NANOGPT_API_KEY", "OPENAI_API_KEY"])
}

/// Resolve remote OpenAI-compatible base URL (defaults to NanoGPT).
pub fn resolve_remote_base_url() -> String {
    resolve_env_or_dotenv(&["GIN_REMOTE_URL", "NANOGPT_BASE_URL", "OPENAI_BASE_URL"])
        .unwrap_or_else(|| DEFAULT_NANOGPT_URL.to_string())
        .trim_end_matches('/')
        .to_string()
}

/// Read preferred `remote_model` from `~/.gintools/data/settings.json` when present.
pub fn load_preferred_remote_model() -> Option<String> {
    let raw = std::fs::read_to_string(default_settings_path()).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    val.get("remote_model")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Sort entries by `(has_price, prompt+completion, prompt, id)` matching `engine/remote.py`.
pub fn sort_models_by_price(models: &mut [RemoteModelEntry]) {
    models.sort_by(|a, b| {
        let sanitize = |v: Option<f64>| v.filter(|x| x.is_finite() && *x >= 0.0).unwrap_or(0.0);
        let ka = match a.combined_price() {
            Some(tot) => (0u8, tot, sanitize(a.prompt_price)),
            None => (1u8, f64::INFINITY, f64::INFINITY),
        };
        let kb = match b.combined_price() {
            Some(tot) => (0u8, tot, sanitize(b.prompt_price)),
            None => (1u8, f64::INFINITY, f64::INFINITY),
        };
        ka.0.cmp(&kb.0)
            .then_with(|| ka.1.total_cmp(&kb.1))
            .then_with(|| ka.2.total_cmp(&kb.2))
            .then_with(|| a.id.to_ascii_lowercase().cmp(&b.id.to_ascii_lowercase()))
    });
}

fn as_opt_f64(v: Option<&Value>) -> Option<f64> {
    let val = v?;
    let raw = if let Some(f) = val.as_f64() {
        Some(f)
    } else if let Some(s) = val.as_str() {
        s.trim().parse::<f64>().ok()
    } else {
        None
    };
    raw.filter(|f| f.is_finite() && *f >= 0.0)
}

fn has_capability(item: &Value, key: &str) -> bool {
    if item.get(key).and_then(|v| v.as_bool()) == Some(true) {
        return true;
    }
    if let Some(caps) = item.get("capabilities") {
        if let Some(arr) = caps.as_array() {
            return arr
                .iter()
                .any(|x| x.as_str().map(|s| s.eq_ignore_ascii_case(key)) == Some(true));
        }
        if let Some(obj) = caps.as_object() {
            return obj.get(key).and_then(|v| v.as_bool()) == Some(true);
        }
    }
    false
}

/// Parse an OpenAI/NanoGPT `/models` (or cached `{"models":[...]}`) JSON payload and rank by price.
pub fn parse_nanogpt_models_payload(
    val: &Value,
    lane_filter: &str,
    tools_only: bool,
    limit: usize,
) -> Vec<RemoteModelEntry> {
    let items = val
        .get("data")
        .or_else(|| val.get("models"))
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let eff_lane = lane_filter.trim().to_ascii_lowercase();
    let mut out = Vec::new();

    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        if obj.get("available").and_then(|v| v.as_bool()) == Some(false) {
            continue;
        }
        if obj.get("status").and_then(|v| v.as_str()) == Some("paused") {
            continue;
        }
        let mid = obj
            .get("id")
            .or_else(|| obj.get("model"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("");
        if mid.is_empty() {
            continue;
        }
        let low = mid.to_ascii_lowercase();
        let is_tee = obj
            .get("is_tee")
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| low.starts_with("tee/"));
        let is_uncensored = obj
            .get("is_uncensored")
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| {
                ["uncensored", "abliterat", "heretic", "dolphin", "lumimaid"]
                    .iter()
                    .any(|t| low.contains(t))
            });
        let supports_tools = obj
            .get("supports_tools")
            .or_else(|| obj.get("tool_calling"))
            .or_else(|| obj.get("tools"))
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        if tools_only && !supports_tools {
            continue;
        }
        match eff_lane.as_str() {
            "" | "all" => {}
            "tee" => {
                if !is_tee {
                    continue;
                }
            }
            "uncensored" => {
                if !is_uncensored {
                    continue;
                }
            }
            "coding" => {
                if !["deepseek", "qwen", "coder", "glm", "kimi", "claude", "codex"]
                    .iter()
                    .any(|t| low.contains(t))
                {
                    continue;
                }
            }
            other => {
                if !low.contains(other)
                    && !obj
                        .get("name")
                        .and_then(|v| v.as_str())
                        .map(|n| n.to_ascii_lowercase().contains(other))
                        .unwrap_or(false)
                {
                    continue;
                }
            }
        }

        let pricing = obj.get("pricing").and_then(|v| v.as_object());
        let prompt_price = as_opt_f64(obj.get("prompt_price")).or_else(|| {
            pricing.and_then(|p| {
                as_opt_f64(p.get("prompt").or_else(|| p.get("promptPerMillionTokens")))
            })
        });
        let completion_price = as_opt_f64(obj.get("completion_price")).or_else(|| {
            pricing.and_then(|p| {
                as_opt_f64(
                    p.get("completion")
                        .or_else(|| p.get("completionPerMillionTokens")),
                )
            })
        });

        out.push(RemoteModelEntry {
            id: mid.to_string(),
            name: obj
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or(mid)
                .to_string(),
            context_length: obj
                .get("context_length")
                .or_else(|| obj.get("max_context"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            max_output_tokens: obj
                .get("max_output_tokens")
                .or_else(|| obj.get("max_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            prompt_price,
            completion_price,
            is_tee,
            is_uncensored,
            supports_tools,
            capabilities: RemoteCapabilities {
                vision: has_capability(&item, "vision"),
                reasoning: has_capability(&item, "reasoning"),
            },
        });
    }

    sort_models_by_price(&mut out);
    if limit > 0 {
        out.truncate(limit);
    }
    out
}

/// Load cached NanoGPT models sorted by combined prompt+completion price.
pub fn load_ranked_remote_models(cache_path: &Path) -> Vec<RemoteModelEntry> {
    let Ok(raw) = std::fs::read_to_string(cache_path) else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return Vec::new();
    };
    parse_nanogpt_models_payload(&val, "all", false, 0)
}

/// Atomically persist ranked remote model entries in the shared cache JSON schema.
pub fn save_ranked_remote_models(cache_path: &Path, items: &[RemoteModelEntry]) -> Result<()> {
    if items.is_empty() {
        return Ok(());
    }
    let payload = serde_json::json!({ "models": items });
    let body = format!("{}\n", serde_json::to_string_pretty(&payload)?);
    crate::system::atomic_write_bytes_with_mode(cache_path, body.as_bytes(), Some(0o600))
}

/// Lookup metadata (price, TEE, vision) for a model ID in a loaded ranked list.
pub fn find_remote_model<'a>(
    models: &'a [RemoteModelEntry],
    model_id: &str,
) -> Option<&'a RemoteModelEntry> {
    let needle = model_id.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return None;
    }
    models
        .iter()
        .find(|m| m.id.to_ascii_lowercase() == needle)
        .or_else(|| {
            let tail = needle.rsplit('/').next().unwrap_or(&needle);
            models
                .iter()
                .find(|m| m.id.to_ascii_lowercase().rsplit('/').next() == Some(tail))
        })
}

/// Lookup actual cached USD/1M-tokens price for `model_id` (`completion` or blended price), defaulting to `$0.40`.
pub fn lookup_remote_model_price_per_m(cache_path: &Path, model_id: &str) -> f64 {
    let models = load_ranked_remote_models(cache_path);
    if let Some(m) = find_remote_model(&models, model_id) {
        let p = m.prompt_price.unwrap_or(0.15).max(0.0);
        let c = m.completion_price.unwrap_or(p.max(0.40)).max(0.0);
        return (p * 0.25 + c * 0.75).max(0.0001);
    }
    0.40
}

/// Lookup separate `(prompt_price_per_m, completion_price_per_m)` from cached NanoGPT catalog.
pub fn lookup_remote_model_split_price(cache_path: &Path, model_id: &str) -> (f64, f64) {
    let models = load_ranked_remote_models(cache_path);
    if let Some(m) = find_remote_model(&models, model_id) {
        let p = m.prompt_price.unwrap_or(0.15).max(0.0);
        let c = m.completion_price.unwrap_or(p.max(0.40)).max(0.0);
        return (p, c);
    }
    (0.15, 0.40)
}

/// Pick the best price-ranked cached remote model for a `(lane, tier)` pair.
pub fn pick_best_remote_model(
    models: &[RemoteModelEntry],
    lane: Lane,
    tier: Tier,
) -> Option<RemoteModelEntry> {
    if models.is_empty() {
        return None;
    }
    let tee_tools: Vec<&RemoteModelEntry> = models
        .iter()
        .filter(|m| m.is_tee && m.supports_tools)
        .collect();
    let pool: Vec<&RemoteModelEntry> = if !tee_tools.is_empty() {
        tee_tools
    } else {
        models.iter().collect()
    };

    let want_unc = matches!(lane, Lane::Uncensored | Lane::DoryUncensored);
    let chosen = match (lane, tier) {
        (_, Tier::Xl) => {
            if want_unc {
                pool.iter()
                    .copied()
                    .find(|m| m.is_uncensored && m.capabilities.reasoning)
                    .or_else(|| pool.iter().copied().find(|m| m.is_uncensored))
            } else {
                pool.iter()
                    .copied()
                    .find(|m| m.capabilities.reasoning && m.id.to_ascii_lowercase().contains("qwen4"))
                    .or_else(|| pool.iter().copied().find(|m| m.capabilities.reasoning))
            }
        }
        (Lane::Coding, Tier::Caveman) => pool
            .iter()
            .copied()
            .find(|m| m.id.to_ascii_lowercase().contains("qwen4") && m.is_tee)
            .or_else(|| pool.iter().copied().find(|m| m.id.to_ascii_lowercase().contains("coder")))
            .or_else(|| pool.first().copied()),
        _ if want_unc => pool
            .iter()
            .copied()
            .find(|m| m.is_uncensored)
            .or_else(|| pool.first().copied()),
        _ => pool.first().copied(),
    };
    chosen.or_else(|| pool.first().copied()).cloned()
}
