//! Output compression, secret redaction & schema compaction helpers for non-TEE/remote privacy.

use std::sync::OnceLock;

use prom_core::{prom_temp_path, resolve_remote_api_key, unix_now_secs};
use regex::Regex;
use serde_json::Value;

/// Scrub sensitive local paths, `.env`/env API keys, PEM keys, URL credentials, and common token
/// formats before logging or sending messages to non-TEE remote endpoints (mask BEFORE truncating).
pub fn scrub_sensitive_text(input: &str) -> String {
    static RE_PEM: OnceLock<Regex> = OnceLock::new();
    static RE_BEARER: OnceLock<Regex> = OnceLock::new();
    static RE_TOKENS: OnceLock<Regex> = OnceLock::new();
    static RE_URL_CRED: OnceLock<Regex> = OnceLock::new();
    static RE_KV: OnceLock<Regex> = OnceLock::new();

    let mut out = RE_PEM
        .get_or_init(|| {
            Regex::new(r#"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|"|\z)"#)
                .expect("PEM regex")
        })
        .replace_all(input, |caps: &regex::Captures<'_>| {
            if caps[0].ends_with('"') {
                "[REDACTED_KEY]\"".to_string()
            } else {
                "[REDACTED_KEY]".to_string()
            }
        })
        .into_owned();
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        out = out.replace(&home, "~");
    }
    if let Some(dotenv_key) = resolve_remote_api_key()
        && dotenv_key.len() >= 8
    {
        out = out.replace(&dotenv_key, "[REDACTED_KEY]");
    }
    for env_key in ["GIN_REMOTE_API_KEY", "NANOGPT_API_KEY", "OPENAI_API_KEY"] {
        if let Ok(secret) = std::env::var(env_key)
            && secret.len() >= 8
        {
            out = out.replace(&secret, "[REDACTED_KEY]");
        }
    }
    out = RE_BEARER
        .get_or_init(|| Regex::new(r#"(?i)Bearer\s+[^\s"']+"#).expect("bearer regex"))
        .replace_all(&out, "Bearer [REDACTED_KEY]")
        .into_owned();
    out = RE_URL_CRED
        .get_or_init(|| Regex::new(r#"(?i)([a-z][a-z0-9+.-]*://[^\s:/@"']+:)[^\s/@"']+@"#).expect("url cred regex"))
        .replace_all(&out, "${1}[REDACTED_KEY]@")
        .into_owned();
    out = RE_TOKENS
        .get_or_init(|| {
            Regex::new(
                r"\b(?:sk-[a-zA-Z0-9\-_]{8,}|gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|xox[abposr]-[A-Za-z0-9-]{10,}|(?:AKIA|ASIA)[0-9A-Z]{16}|eyJ[A-Za-z0-9_-]{5,}\.eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]*)",
            )
            .expect("tokens regex")
        })
        .replace_all(&out, "[REDACTED_KEY]")
        .into_owned();
    RE_KV
        .get_or_init(|| {
            Regex::new(r#"(?i)\b(password|passwd|api[_-]?key|secret|private[_-]?key)\s*[:=]\s*[^\s"',;]+"#)
                .expect("kv regex")
        })
        .replace_all(&out, "$1=[REDACTED_KEY]")
        .into_owned()
}

/// Strip ANSI CSI and OSC terminal escape sequences before token compression or analysis (`rtk`).
pub fn strip_ansi_codes(raw: &str) -> String {
    static RE_ANSI: OnceLock<Regex> = OnceLock::new();
    RE_ANSI
        .get_or_init(|| Regex::new(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))").expect("ansi regex"))
        .replace_all(raw, "")
        .into_owned()
}

/// Mask secrets before clipping long strings so a secret across a boundary cannot slip through.
pub fn mask_before_truncate(raw: &str, max_chars: usize) -> String {
    let scrubbed = scrub_sensitive_text(raw);
    let mut clipped: String = scrubbed.chars().take(max_chars).collect();
    if scrubbed.chars().count() > max_chars {
        clipped.push_str("...[truncated]");
    }
    clipped
}

/// Recursively redact secret keys and nested JSON strings (`epic-harness` `mask_json_secrets`).
pub fn scrub_json_secrets(val: &Value) -> Value {
    static SECRET_KEY: OnceLock<Regex> = OnceLock::new();
    let key_re = SECRET_KEY.get_or_init(|| {
        Regex::new(r"(?i)(?:password|passwd|token|api[_-]?key|secret|private[_-]?key|authorization|cookie|set-cookie|access_token|refresh_token)").expect("secret key regex")
    });
    match val {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                if key_re.is_match(k) {
                    out.insert(k.clone(), Value::String("[REDACTED_KEY]".into()));
                } else {
                    out.insert(k.clone(), scrub_json_secrets(v));
                }
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(scrub_json_secrets).collect()),
        Value::String(s) => {
            let trimmed = s.trim();
            if (trimmed.starts_with('{') || trimmed.starts_with('['))
                && let Ok(parsed) = serde_json::from_str::<Value>(trimmed)
                && let Ok(reserialized) = serde_json::to_string(&scrub_json_secrets(&parsed))
            {
                return Value::String(reserialized);
            }
            Value::String(scrub_sensitive_text(s))
        }
        other => other.clone(),
    }
}

/// Compress noisy CLI / JSON / diff output (`rtk` + `headroom` patterns: ANSI strip, cargo/pytest fold, git context fold, JSON array crunch, Tee-on-failure log).
pub fn compress_cli_output(raw: &str, max_chars: usize) -> String {
    let clean = strip_ansi_codes(raw);
    let scrubbed = scrub_sensitive_text(&clean);
    let trimmed = scrubbed.trim();
    if (trimmed.starts_with('[') && scrubbed.chars().count() > max_chars)
        && let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(trimmed)
        && arr.len() > 12
    {
        let head = arr[..4].iter().map(Value::to_string).collect::<Vec<_>>().join(", ");
        let tail = arr[arr.len() - 2..].iter().map(Value::to_string).collect::<Vec<_>>().join(", ");
        let omitted = arr.len() - 6;
        let crushed = format!("[{head}, \"...({omitted} omitted JSON items)...\", {tail}]");
        if crushed.chars().count() <= max_chars.max(256) {
            return crushed;
        }
    }

    // Collapse `\r` spinner/progress overwrites and fold redundant consecutive blank lines first (`rtk` / `NOCA`).
    let mut normalized: Vec<&str> = Vec::new();
    let mut blank_run = 0usize;
    for raw_line in scrubbed.lines() {
        let line = raw_line.rsplit('\r').next().unwrap_or(raw_line).trim_end();
        if line.is_empty() {
            blank_run += 1;
            if blank_run > 1 {
                continue;
            }
        } else {
            blank_run = 0;
        }
        normalized.push(line);
    }
    let norm_joined = normalized.join("\n");
    let lines: Vec<&str> = norm_joined.lines().collect();
    if lines.len() <= 24
        && norm_joined.len() <= max_chars
        && !lines.iter().any(|l| {
            let t = l.trim_start();
            t.starts_with("Compiling ") || t.starts_with("Checking ") || t.starts_with("Fresh ")
        })
    {
        return norm_joined;
    }
    let is_git_diff = norm_joined.contains("diff --git ");
    let mut kept = Vec::new();
    let mut skipped_compiling = 0usize;
    let mut skipped_ok_tests = 0usize;
    let mut skipped_diff_ctx = 0usize;
    for l in &lines {
        let t = l.trim_start();
        if t.starts_with("Compiling ")
            || t.starts_with("Checking ")
            || t.starts_with("Downloading ")
            || t.starts_with("Fresh ")
        {
            skipped_compiling += 1;
            continue;
        }
        if (t.starts_with("test ") && t.ends_with(" ... ok")) || t.ends_with(" PASSED") {
            skipped_ok_tests += 1;
            continue;
        }
        if is_git_diff && l.starts_with(' ') && scrubbed.len() > max_chars {
            skipped_diff_ctx += 1;
            continue;
        }
        kept.push(*l);
    }
    let mut notes = Vec::new();
    if skipped_compiling > 2 {
        notes.push(format!("compressed {skipped_compiling} Compiling/Checking lines"));
    }
    if skipped_ok_tests > 3 {
        notes.push(format!("folded {skipped_ok_tests} passing test lines"));
    }
    if skipped_diff_ctx > 6 {
        notes.push(format!("omitted {skipped_diff_ctx} unchanged diff context lines"));
    }
    let mut out = if !notes.is_empty() {
        format!("[{}]\n{}", notes.join(", "), kept.join("\n"))
    } else {
        kept.join("\n")
    };
    let is_failure = scrubbed.contains("FAILED") || scrubbed.contains("error[") || scrubbed.contains("panicked at");
    if out.chars().count() > max_chars {
        let head: String = out.chars().take(max_chars / 2).collect();
        let tail_start = out.char_indices().rev().nth(max_chars / 2 - 1).map(|(i, _)| i).unwrap_or(0);
        out = format!("{head}\n...[omitted middle]...\n{}", &out[tail_start..]);
    }
    if (is_failure && scrubbed.len() >= 1536) || out.len() + 512 < scrubbed.len() {
        let tee_p = prom_temp_path(&format!("prom_tee_{}.log", unix_now_secs()));
        if std::fs::write(&tee_p, &scrubbed).is_ok() {
            out.push_str(&format!("\n[raw log: {}]", tee_p.display()));
        }
    }
    out
}

fn compact_schema_descriptions(node: &mut Value) {
    let Some(obj) = node.as_object_mut() else {
        return;
    };
    if let Some(props) = obj.get_mut("properties").and_then(|v| v.as_object_mut()) {
        for (_, prop_schema) in props.iter_mut() {
            if let Some(pobj) = prop_schema.as_object_mut()
                && let Some(Value::String(pdesc)) = pobj.get_mut("description")
                && pdesc.chars().count() > 72
            {
                let short: String = pdesc.chars().take(69).collect();
                *pdesc = format!("{short}...");
            }
            compact_schema_descriptions(prop_schema);
        }
    }
    if let Some(items) = obj.get_mut("items") {
        compact_schema_descriptions(items);
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = obj.get_mut(key).and_then(|v| v.as_array_mut()) {
            for sub in arr.iter_mut() {
                compact_schema_descriptions(sub);
            }
        }
    }
}

/// Compact verbose MCP/OpenAI tool schema descriptions while preserving names, types, enums, `$defs`, strict schemas & required fields (`caveman` + `headroom`).
pub fn compress_tool_schemas(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            let mut cloned = tool.clone();
            if let Some(func) = cloned.get_mut("function").and_then(|f| f.as_object_mut()) {
                if func.get("strict").and_then(|v| v.as_bool()) == Some(true) {
                    return cloned;
                }
                if let Some(Value::String(desc)) = func.get_mut("description")
                    && desc.chars().count() > 110
                {
                    let short: String = desc.chars().take(107).collect();
                    *desc = format!("{short}...");
                }
                if let Some(params) = func.get_mut("parameters") {
                    compact_schema_descriptions(params);
                }
            }
            cloned
        })
        .collect()
}
