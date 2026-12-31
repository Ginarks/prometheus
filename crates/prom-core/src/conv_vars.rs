//! Conversation-scoped Lego-brick variables (`conv_vars`) with strict security denylist.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

pub const MAX_CONV_VARS: usize = 24;
pub const MAX_CONV_VAR_VALUE_CHARS: usize = 320;

const BLOCKED_EXACT: &[&str] = &[
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "PWD", "OLDPWD", "TMPDIR", "IFS", "ENV",
    "BASH_ENV", "PROMPT_COMMAND", "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "NODE_OPTIONS",
    "GIT_SSH", "GIT_SSH_COMMAND", "EDITOR", "VISUAL", "NO_PROXY",
];

const BLOCKED_PREFIXES: &[&str] = &[
    "GIN_", "LD_", "DYLD_", "HF_", "TRANSFORMERS_", "HTTP_", "HTTPS_", "ALL_", "SUDO_",
    "SSH_", "SSL_", "CURL_", "REQUESTS_", "AWS_", "GCP_", "OPENAI_", "ANTHROPIC_",
    "NANOGPT_", "MIOPEN_", "ROCM_", "CUDA_", "HIP_", "PYTORCH_",
];

const BLOCKED_SUFFIXES: &[&str] = &[
    "_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_PASSWD", "_CREDENTIAL", "_CREDENTIALS", "_PROXY",
];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ConvVars {
    vars: BTreeMap<String, String>,
}

impl ConvVars {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn validate_name(raw: &str) -> Result<String, String> {
        static NAME_RE: OnceLock<Regex> = OnceLock::new();
        let re = NAME_RE.get_or_init(|| Regex::new(r"^[A-Z][A-Z0-9_]{0,31}$").unwrap());
        let name = raw.trim().trim_start_matches('$').to_uppercase();
        if !re.is_match(&name) {
            return Err(format!("invalid variable name '{raw}' (use A-Z, 0-9, _)"));
        }
        if BLOCKED_EXACT.contains(&name.as_str())
            || BLOCKED_PREFIXES.iter().any(|p| name.starts_with(p))
            || BLOCKED_SUFFIXES.iter().any(|s| name.ends_with(s))
        {
            return Err(format!("refusing protected environment variable name: {name}"));
        }
        Ok(name)
    }

    pub fn normalize_value(raw: &str) -> Result<String, String> {
        if raw.contains('\0') {
            return Err("variable value cannot contain NUL bytes".to_string());
        }
        let cleaned: String = raw
            .chars()
            .filter(|&c| {
                !c.is_control()
                    && !matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
                    || c.is_whitespace()
            })
            .collect();
        let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
        let trimmed = if (collapsed.starts_with('"') && collapsed.ends_with('"') && collapsed.len() >= 2)
            || (collapsed.starts_with('\'') && collapsed.ends_with('\'') && collapsed.len() >= 2)
        {
            &collapsed[1..collapsed.len() - 1]
        } else {
            &collapsed
        };
        if trimmed.is_empty() {
            return Err("variable value cannot be empty".to_string());
        }
        Ok(trimmed.chars().take(MAX_CONV_VAR_VALUE_CHARS).collect())
    }

    pub fn set(&mut self, name: &str, value: &str) -> Result<(String, String), String> {
        let k = Self::validate_name(name)?;
        if !self.vars.contains_key(&k) && self.vars.len() >= MAX_CONV_VARS {
            return Err(format!("conv_vars limit reached ({MAX_CONV_VARS})"));
        }
        let expanded = self.expand(value);
        let v = Self::normalize_value(&expanded)?;
        self.vars.insert(k.clone(), v.clone());
        Ok((k, v))
    }

    pub fn get(&self, name: &str) -> Option<&str> {
        let k = name.trim().trim_start_matches('$').to_uppercase();
        self.vars.get(&k).map(String::as_str)
    }

    pub fn unset(&mut self, name: &str) -> bool {
        let k = name.trim().trim_start_matches('$').to_uppercase();
        self.vars.remove(&k).is_some()
    }

    pub fn clear(&mut self) -> usize {
        let n = self.vars.len();
        self.vars.clear();
        n
    }

    pub fn len(&self) -> usize {
        self.vars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vars.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.vars.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    pub fn expand(&self, input: &str) -> String {
        static REF_RE: OnceLock<Regex> = OnceLock::new();
        let re = REF_RE.get_or_init(|| {
            Regex::new(r"(?:\$\{([A-Z][A-Z0-9_]{0,31})\}|\$([A-Z][A-Z0-9_]{0,31})\b)").unwrap()
        });
        re.replace_all(input, |caps: &regex::Captures| {
            let key = caps.get(1).or_else(|| caps.get(2)).map(|m| m.as_str()).unwrap_or("");
            if let Some(val) = self.vars.get(key) {
                val.clone()
            } else {
                caps.get(0).map(|m| m.as_str().to_string()).unwrap_or_default()
            }
        })
        .into_owned()
    }

    /// Extract `$LAST_IMG`, `$LAST_3D`, `$LAST_SNAP`, and `$LAST_PREVIEW` from asset tool output line 1.
    pub fn auto_record_asset(&mut self, verb: &str, output: &str) {
        let trimmed = output.trim();
        if trimmed.is_empty() || trimmed.to_ascii_lowercase().starts_with("error:") {
            return;
        }
        static OUT_RE: OnceLock<Regex> = OnceLock::new();
        static PREV_RE: OnceLock<Regex> = OnceLock::new();
        let out_re = OUT_RE.get_or_init(|| {
            Regex::new(r"^\[(?:img|3d|snap|decimate_glb|sculpt_glb|studio_char|gen_world|scene_compose)\]\s+(?:generated|assembled|grafted|captured|decimated|smoothed|wrote)\s+(\S+)").unwrap()
        });
        let prev_re = PREV_RE.get_or_init(|| Regex::new(r"\|\s*preview=([^\s(|]+)").unwrap());

        let first_line = trimmed.lines().next().unwrap_or("");
        if let Some(caps) = out_re.captures(first_line) {
            let path = caps[1].trim_end_matches(&['.', ',', ';', ')'][..]).to_string();
            let low = verb.trim().to_ascii_lowercase();
            let target = match low.as_str() {
                "gen_img" => Some("LAST_IMG"),
                "gen_3d" | "gen_world" | "scene_compose" | "graft_glb" | "assemble_glb"
                | "anim_glb" | "decimate_glb" | "sculpt_glb" | "studio_char" => Some("LAST_3D"),
                "snap" => Some("LAST_SNAP"),
                _ => None,
            };
            if let Some(k) = target {
                let _ = self.set(k, &path);
            }
        }
        if let Some(caps) = prev_re.captures(first_line) {
            let path = caps[1].trim_end_matches(&['.', ',', ';', ')'][..]).to_string();
            let _ = self.set("LAST_PREVIEW", &path);
        }
    }
}
