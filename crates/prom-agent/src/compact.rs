//! Context compaction, fuzzy 3-tier patch matching, stale observation masking & doom-loop detection.

use anyhow::{Result, bail};
use serde_json::Value;

use crate::{ChatMessage, ToolCall};


/// 3-tier `edit_file` matcher for local MoE reliability:
/// (1) exact substring, (2) trailing-whitespace line normalized, (3) indent-agnostic unique line match.
pub fn fuzzy_edit_replace(orig: &str, target: &str, replacement: &str) -> Result<(String, &'static str)> {
    fuzzy_edit_replace_opts(orig, target, replacement, false)
}

fn strip_line_no_prefix(mut line: &str) -> &str {
    // Models occasionally emit stacked `7:  6:  6:` prefixes from copied read_file output; peel up to 4.
    for _ in 0..4 {
        let trimmed = line.trim_start();
        let digits = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
        if (1..=6).contains(&digits) {
            let after = &trimmed[digits..];
            if let Some(rest) = after.strip_prefix(": ").or_else(|| after.strip_prefix(':')) {
                line = rest;
                continue;
            }
        }
        break;
    }
    line
}

fn has_stacked_line_no_prefix(line: &str) -> bool {
    let first = strip_line_no_prefix_once(line);
    first != line && strip_line_no_prefix_once(first) != first
}

fn strip_line_no_prefix_once(line: &str) -> &str {
    let trimmed = line.trim_start();
    let digits = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if (1..=6).contains(&digits) {
        let after = &trimmed[digits..];
        if let Some(rest) = after.strip_prefix(": ").or_else(|| after.strip_prefix(':')) {
            return rest;
        }
    }
    line
}

/// Strip echoed `read_file` line-number prefixes (`  1: ...`, `  2: ...`) if >=2 non-empty lines increment cleanly,
/// or if a single non-empty line carries stacked prefixes (`  7:  6:  ...`).
pub fn strip_sequential_line_numbers(text: &str) -> String {
    let mut prev: Option<usize> = None;
    let mut count = 0usize;
    let mut non_empty = 0usize;
    let mut all_stacked = true;
    for raw in text.lines() {
        let t = raw.trim_start();
        if t.is_empty() {
            continue;
        }
        non_empty += 1;
        if !has_stacked_line_no_prefix(raw) {
            all_stacked = false;
        }
        let d = t.bytes().take_while(|b| b.is_ascii_digit()).count();
        if (1..=6).contains(&d)
            && (t[d..].starts_with(": ") || t[d..].starts_with(':'))
            && let Ok(num) = t[..d].parse::<usize>()
            && prev.is_none_or(|p| num > p && num <= p + 8)
        {
            prev = Some(num);
            count += 1;
        } else if !all_stacked {
            return text.to_string();
        }
    }
    if count < 2 && !(non_empty >= 1 && all_stacked) {
        return text.to_string();
    }
    let mut out: String = text
        .lines()
        .map(strip_line_no_prefix)
        .collect::<Vec<_>>()
        .join("\n");
    if text.ends_with('\n') {
        out.push('\n');
    }
    out
}

/// Variant of `fuzzy_edit_replace` supporting opt-in `exact_only` mode & duplicate-hunk ambiguity checks.
pub fn fuzzy_edit_replace_opts(
    orig: &str,
    target: &str,
    replacement: &str,
    exact_only: bool,
) -> Result<(String, &'static str)> {
    fuzzy_edit_replace_with_opts(orig, target, replacement, exact_only, false)
}

/// Extended variant of `fuzzy_edit_replace_opts` supporting `replace_all: true` for multi-occurrence edits.
pub fn fuzzy_edit_replace_with_opts(
    orig: &str,
    target: &str,
    replacement: &str,
    exact_only: bool,
    replace_all: bool,
) -> Result<(String, &'static str)> {
    if target.is_empty() {
        bail!("empty edit target");
    }
    if target == replacement {
        bail!("noop edit: replacement is identical to target; make an actual change or proceed to run tests");
    }
    let exact_count = orig.match_indices(target).count();
    if exact_count == 1 {
        let sb = orig.find(target).unwrap_or(0);
        guard_edit_span(orig, sb, sb + target.len(), target, replacement)?;
        return Ok((orig.replacen(target, replacement, 1), "exact"));
    }
    if exact_count > 1 {
        if replace_all {
            return Ok((orig.replace(target, replacement), "replace_all"));
        }
        bail!("ambiguous edit target matched {exact_count} times; provide more surrounding context or pass replace_all:true");
    }
    if exact_only {
        bail!("exact edit target not found (exact=true)");
    }
    let norm_line = |s: &str, mode: &str| -> String {
        match mode {
            "trim_end" => s.trim_end().to_string(),
            "indent_agnostic" => s.trim().to_string(),
            "unicode_norm" => s
                .trim()
                .chars()
                .map(|c| match c {
                    '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2014}'
                    | '\u{2015}' | '\u{2212}' => '-',
                    '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{2032}' => '\'',
                    '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{2033}' => '"',
                    '\u{00A0}' | '\u{2007}' | '\u{2009}' | '\u{202F}' => ' ',
                    other => other,
                })
                .collect(),
            _ => s.to_string(),
        }
    };
    let t_lines: Vec<&str> = target.lines().collect();
    if t_lines.is_empty() {
        bail!("empty edit target lines");
    }
    // Line byte spans `(start_byte, end_byte_including_newline_if_present)`
    let mut spans = Vec::new();
    let mut pos = 0usize;
    for chunk in orig.split_inclusive('\n') {
        spans.push((pos, pos + chunk.len(), chunk.trim_end_matches(['\r', '\n'])));
        pos += chunk.len();
    }
    if pos < orig.len() {
        spans.push((pos, orig.len(), &orig[pos..]));
    }
    let apply_span_replace = |sb: usize, eb: usize, mode: &'static str| -> Result<(String, &'static str)> {
        guard_edit_span(orig, sb, eb, target, replacement)?;
        let mut out = String::with_capacity(orig.len() + replacement.len());
        out.push_str(&orig[..sb]);
        out.push_str(replacement);
        if orig[sb..eb].ends_with('\n') && !replacement.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&orig[eb..]);
        Ok((out, mode))
    };
    let find_unique_span = |sp: &[(usize, usize, &str)], tl: &[&str], mode: &str| -> Result<Option<(usize, usize)>> {
        if tl.is_empty() || sp.len() < tl.len() {
            return Ok(None);
        }
        let mut hit: Option<(usize, usize)> = None;
        let mut hit_count = 0usize;
        for i in 0..=sp.len() - tl.len() {
            if tl.iter().enumerate().all(|(j, line)| norm_line(sp[i + j].2, mode) == norm_line(line, mode)) {
                hit = Some((sp[i].0, sp[i + tl.len() - 1].1));
                hit_count += 1;
            }
        }
        if hit_count > 1 {
            bail!("ambiguous `{mode}` edit target matched {hit_count} times");
        }
        Ok(hit)
    };
    for mode in ["trim_end", "indent_agnostic", "unicode_norm"] {
        if let Some((sb, eb)) = find_unique_span(&spans, &t_lines, mode)? {
            return apply_span_replace(sb, eb, mode);
        }
    }
    let ne_spans: Vec<(usize, usize, &str)> = spans.iter().copied().filter(|s| !s.2.trim().is_empty()).collect();
    let ne_t: Vec<&str> = t_lines.iter().copied().filter(|l| !l.trim().is_empty()).collect();
    if let Some((sb, eb)) = find_unique_span(&ne_spans, &ne_t, "unicode_norm")? {
        return apply_span_replace(sb, eb, "blank_agnostic");
    }
    let stripped_t: Vec<&str> = t_lines.iter().map(|l| strip_line_no_prefix(l)).collect();
    if stripped_t != t_lines
        && let Some((sb, eb)) = find_unique_span(&spans, &stripped_t, "unicode_norm")?
    {
        return apply_span_replace(sb, eb, "line_num_strip");
    }
    bail!("target not found (tried exact, trim_end, indent_agnostic, unicode_norm, blank_agnostic, and line_num_strip)")
}

fn extract_block_preview(orig: &str, line_start: usize, delim: char) -> (usize, usize, String) {
    let head_line_no = orig[..line_start].matches('\n').count() + 1;
    let indent_of = |line: &str| line.bytes().take_while(|b| *b == b' ' || *b == b'\t').count();
    let all_lines: Vec<&str> = orig[line_start..].lines().collect();
    if all_lines.is_empty() {
        return (head_line_no, head_line_no, String::new());
    }
    let head_indent = indent_of(all_lines[0]);
    let mut last_idx = 0usize;
    if delim == '{' {
        let mut depth = 0i32;
        for (idx, line) in all_lines.iter().enumerate() {
            for b in line.bytes() {
                if b == b'{' {
                    depth += 1;
                } else if b == b'}' {
                    depth -= 1;
                }
            }
            last_idx = idx;
            if idx > 0 && depth <= 0 {
                break;
            }
        }
    } else {
        for (idx, line) in all_lines.iter().enumerate().skip(1) {
            if line.trim().is_empty() {
                continue;
            }
            if indent_of(line) <= head_indent {
                break;
            }
            last_idx = idx;
        }
    }
    let capped = last_idx.min(39);
    let block = all_lines[..=capped].join("\n");
    let clipped = if block.chars().count() > 1600 {
        let head: String = block.chars().take(1600).collect();
        format!("{head}...")
    } else {
        block
    };
    (head_line_no, head_line_no + last_idx, clipped)
}

fn parse_toplevel_def(line: &str) -> Option<(String, char)> {
    if line.starts_with(' ') || line.starts_with('\t') {
        return None;
    }
    let t = line.trim_end();
    for (kw, delim) in [
        ("def ", ':'),
        ("async def ", ':'),
        ("class ", ':'),
        ("pub async fn ", '{'),
        ("pub fn ", '{'),
        ("async fn ", '{'),
        ("fn ", '{'),
    ] {
        if let Some(rest) = t.strip_prefix(kw) {
            let ident: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !ident.is_empty() && t.ends_with(delim) {
                return Some((format!("{kw}{ident}"), delim));
            }
        }
    }
    None
}

fn guard_duplicate_toplevel_symbol(
    orig: &str,
    sb: usize,
    eb: usize,
    target: &str,
    replacement: &str,
) -> Result<()> {
    let target_defs: std::collections::HashSet<String> = target
        .lines()
        .filter_map(|l| parse_toplevel_def(l).map(|(s, _)| s))
        .collect();
    let repl_defs: Vec<String> = replacement
        .lines()
        .filter_map(|l| parse_toplevel_def(l).map(|(s, _)| s))
        .filter(|s| !target_defs.contains(s))
        .collect();
    if repl_defs.is_empty() {
        return Ok(());
    }
    let mut pos = 0usize;
    let mut prev_trimmed = "";
    for chunk in orig.split_inclusive('\n') {
        let end = pos + chunk.len();
        let line = chunk.trim_end_matches(['\r', '\n']);
        if (end <= sb || pos >= eb)
            && !prev_trimmed.starts_with('@')
            && let Some((sym, delim)) = parse_toplevel_def(line)
            && repl_defs.iter().any(|r| r == &sym)
        {
            let (head_ln, end_ln, preview) = extract_block_preview(orig, pos, delim);
            bail!(
                "refusing edit that leaves duplicate top-level `{sym}` outside your target span (existing definition at L{head_ln}..L{end_ln}). Include the existing block in `target` or use `write_file`:\n{preview}"
            );
        }
        if !line.trim().is_empty() {
            prev_trimmed = line.trim();
        }
        pos = end;
    }
    Ok(())
}

fn guard_edit_span(
    orig: &str,
    sb: usize,
    eb: usize,
    target: &str,
    replacement: &str,
) -> Result<()> {
    guard_dangling_header_replacement(orig, sb, eb, target, replacement)?;
    guard_duplicate_toplevel_symbol(orig, sb, eb, target, replacement)
}

/// Prevent replacing only a single `def ...:` / `fn ... {` signature line with a full multi-line
/// body when the existing body underneath would be left dangling (`eval` diagnostic trace fix).
fn guard_dangling_header_replacement(
    orig: &str,
    sb: usize,
    eb: usize,
    target: &str,
    replacement: &str,
) -> Result<()> {
    if target.contains('\n') || target.contains('\r') {
        return Ok(());
    }
    let Some(delim) = target.trim().chars().last().filter(|c| *c == ':' || *c == '{') else {
        return Ok(());
    };
    if !orig[eb..].split(['\n', '\r']).next().unwrap_or("").trim().is_empty() {
        return Ok(());
    }
    let Some(after_rel) = orig[eb..].find('\n') else {
        return Ok(());
    };
    let line_start = orig[..sb].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let indent_of = |line: &str| line.bytes().take_while(|b| *b == b' ' || *b == b'\t').count();
    let header_indent = indent_of(&orig[line_start..]);
    let Some(next_nonempty) = orig[eb + after_rel + 1..].lines().find(|l| !l.trim().is_empty()) else {
        return Ok(());
    };
    if indent_of(next_nonempty) <= header_indent {
        return Ok(());
    }
    let repl_nonempty: Vec<&str> = replacement.lines().filter(|l| !l.trim().is_empty()).collect();
    if repl_nonempty.len() < 2 {
        return Ok(());
    }
    let repl_head_indent = indent_of(repl_nonempty[0]);
    let has_deeper_body = repl_nonempty[1..].iter().any(|l| indent_of(l) > repl_head_indent);
    let last_ends_header = repl_nonempty.last().is_some_and(|l| l.trim_end().ends_with(delim));
    if has_deeper_body && !last_ends_header {
        let (head_ln, end_ln, block_preview) = extract_block_preview(orig, line_start, delim);
        bail!(
            "refusing partial header-only edit_file: `target` only matched `{}` (L{head_ln}) while the existing body runs through L{end_ln}. Pass this complete block as `target` (or use `write_file`):\n{block_preview}",
            target.trim()
        );
    }
    Ok(())
}

/// Compact older `role == "tool"` observations outside the last `keep_recent_tools` entries on request copies.
pub fn mask_stale_tool_observations(msgs: &[ChatMessage], keep_recent_tools: usize) -> Vec<ChatMessage> {
    let tool_indices: Vec<usize> = msgs
        .iter()
        .enumerate()
        .filter(|(_, m)| m.role == "tool")
        .map(|(i, _)| i)
        .collect();
    if tool_indices.len() <= keep_recent_tools {
        return msgs.to_vec();
    }
    let cutoff = tool_indices[tool_indices.len() - keep_recent_tools];
    msgs.iter()
        .enumerate()
        .map(|(i, m)| {
            if i < cutoff
                && m.role == "tool"
                && let Some(Value::String(s)) = &m.content
                && s.len() > 1200
            {
                let head: String = s.chars().take(180).collect();
                let masked = format!("{head}...[masked {} older chars for KV/context budget]", s.len() - 180);
                let mut cloned = m.clone();
                cloned.content = Some(Value::String(masked));
                return cloned;
            }
            m.clone()
        })
        .collect()
}

/// Detect exact-repeat or A-B-A-B cyclical tool loops and emit a deterministic harness nudge.
pub fn detect_doom_loop(history: &[(String, bool)]) -> Option<&'static str> {
    let n = history.len();
    if n >= 2 && !history[n - 1].1 && !history[n - 2].1 {
        if history[n - 1].0 == history[n - 2].0 {
            return Some(
                "HARNESS NUDGE (Doom-Loop Breaker): Your last 2 identical tool calls failed. Stop retrying unchanged arguments; inspect the source/error with `read_file` or `diag` before editing again.",
            );
        }
        if history[n - 1].0.starts_with("edit_file:") && history[n - 2].0.starts_with("edit_file:") {
            return Some(
                "HARNESS NUDGE: Two consecutive `edit_file` calls failed. Stop retrying partial patches—use `write_file` to rewrite the file cleanly in one step or read the exact lines first.",
            );
        }
    }
    let recent_edit_fails = history
        .iter()
        .rev()
        .take(4)
        .filter(|(sig, ok)| !*ok && sig.starts_with("edit_file:"))
        .count();
    if n >= 2 && !history[n - 1].1 && history[n - 1].0.starts_with("edit_file:") && recent_edit_fails >= 2 {
        return Some(
            "HARNESS NUDGE: Multiple recent `edit_file` calls failed. Stop retrying `edit_file`—pass the complete block shown in the error or call `write_file` directly.",
        );
    }
    if n >= 4
        && history[n - 1].0 == history[n - 3].0
        && history[n - 2].0 == history[n - 4].0
        && history[n - 1].0 != history[n - 2].0
        && (!history[n - 1].1 || !history[n - 2].1)
    {
        return Some(
            "HARNESS NUDGE (Oscillation Detected): You are alternating between two repeating steps (A-B-A-B). Step back, summarize what failed, and try a different approach.",
        );
    }
    if n >= 3
        && !history[n - 1].1
        && !history[n - 2].1
        && history[n - 3].1
        && (history[n - 3].0.starts_with("edit_file:") || history[n - 3].0.starts_with("write_file:"))
        && (history[n - 1].0.starts_with("diag:")
            || history[n - 1].0.starts_with("bg_cmd:")
            || history[n - 1].0.starts_with("session_shell:"))
    {
        return Some(
            "HARNESS NUDGE (Fix-Then-Break Detected): Edits succeeded, followed by repeated check failures. Re-read the modified lines and failure traceback before further edits.",
        );
    }
    None
}

/// Reject truncated streamed tool calls (`finish_reason == "length"` / `max_tokens` or incomplete JSON arguments) before execution (`deer-flow` guard).
pub fn has_truncated_tool_call(calls: &[ToolCall], finish_reason: Option<&str>) -> bool {
    if calls.is_empty() {
        return false;
    }
    if finish_reason.is_some_and(|fr| {
        fr.eq_ignore_ascii_case("length") || fr.eq_ignore_ascii_case("max_tokens")
    }) {
        return true;
    }
    calls.iter().any(|tc| {
        let trimmed = tc.function.arguments.trim();
        !trimmed.is_empty() && serde_json::from_str::<Value>(trimmed).is_err()
    })
}

fn msg_approx_chars(m: &ChatMessage) -> usize {
    match &m.content {
        Some(Value::String(s)) => s.len() + 64,
        Some(Value::Array(arr)) => {
            let mut sum = 64usize;
            for part in arr {
                if let Some(txt) = part.get("text").and_then(|v| v.as_str()) {
                    sum += txt.len();
                } else if part.get("image_url").is_some() {
                    sum += 2048;
                }
            }
            sum
        }
        _ => 64,
    }
}

/// Approximate total character budget used across all chat messages.
pub fn total_msg_chars(msgs: &[ChatMessage]) -> usize {
    msgs.iter().map(msg_approx_chars).sum()
}

/// Strip older multimodal base64 image payloads down to text placeholders (`AstrBot` fallback).
pub fn strip_historical_images_in_place(msgs: &mut [ChatMessage], keep_tail: usize) -> usize {
    let limit = msgs.len().saturating_sub(keep_tail);
    let mut stripped = 0usize;
    for m in msgs.iter_mut().take(limit).skip(1) {
        if let Some(Value::Array(parts)) = &mut m.content
            && parts.iter().any(|p| p.get("image_url").is_some())
        {
            let text_only: String = parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|v| v.as_str()))
                .collect::<Vec<_>>()
                .join("\n");
            let label = if text_only.trim().is_empty() {
                "[compacted historical image]".to_string()
            } else {
                format!("{text_only}\n[compacted historical image]")
            };
            m.content = Some(Value::String(label));
            stripped += 1;
        }
    }
    stripped
}

/// Detect genuine context-window overflow errors while excluding HTTP 429 / TPM rate limits (`deepchat #2898`).
pub fn is_context_overflow_error(msg: &str) -> bool {
    let low = msg.to_ascii_lowercase();
    if low.contains("rate limit")
        || low.contains("rate_limit")
        || low.contains("per minute")
        || low.contains("per second")
        || low.contains("tpm")
        || low.contains("rpm")
        || low.contains("status 429")
        || low.contains("http 429")
    {
        return false;
    }
    low.contains("context length")
        || low.contains("context size")
        || low.contains("context_length_exceeded")
        || low.contains("exceed_context_size")
        || low.contains("n_ctx")
        || low.contains("maximum context")
        || low.contains("too many tokens")
}

/// Group `slice` into atomic turn ranges so an `assistant(tool_calls)` message and all its
/// immediately following `role == "tool"` replies stay together (`deer-flow #9569`).
fn split_atomic_turn_groups(slice: &[ChatMessage]) -> Vec<(usize, usize)> {
    let mut groups = Vec::new();
    let mut i = 0usize;
    while i < slice.len() {
        if slice[i].role == "tool" {
            i += 1;
            continue;
        }
        let mut end = i + 1;
        if slice[i].role == "assistant"
            && slice[i].tool_calls.as_ref().is_some_and(|v| !v.is_empty())
        {
            while end < slice.len() && slice[end].role == "tool" {
                end += 1;
            }
        }
        groups.push((i, end));
        i = end;
    }
    groups
}

fn select_tail_group_start(groups: &[(usize, usize)]) -> usize {
    let mut tail_groups = 0usize;
    let mut tail_msgs = 0usize;
    for &(s, e) in groups.iter().rev() {
        if tail_groups >= 1 && tail_msgs + (e - s) > 4 {
            break;
        }
        tail_groups += 1;
        tail_msgs += e - s;
        if tail_groups >= groups.len().saturating_sub(1) {
            break;
        }
    }
    groups.len().saturating_sub(tail_groups.max(1))
}

/// Remove any orphaned `role == "tool"` messages or unpaired `assistant(tool_calls)` groups.
pub fn sanitize_tool_call_pair_boundaries(msgs: &mut Vec<ChatMessage>) {
    if msgs.is_empty() {
        return;
    }
    let mut out = Vec::with_capacity(msgs.len());
    out.push(msgs[0].clone());
    let mut active_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut i = 1usize;
    while i < msgs.len() {
        let m = &msgs[i];
        if m.role == "tool" {
            if let Some(tid) = &m.tool_call_id
                && active_ids.contains(tid)
            {
                out.push(m.clone());
            }
            i += 1;
            continue;
        }
        active_ids.clear();
        if m.role == "assistant"
            && let Some(tcs) = &m.tool_calls
            && !tcs.is_empty()
        {
            let expected: std::collections::HashSet<String> = tcs.iter().map(|t| t.id.clone()).collect();
            let mut j = i + 1;
            let mut seen = std::collections::HashSet::new();
            while j < msgs.len() && msgs[j].role == "tool" {
                if let Some(tid) = &msgs[j].tool_call_id {
                    seen.insert(tid.clone());
                }
                j += 1;
            }
            if !expected.is_subset(&seen) {
                i = j;
                continue;
            }
            active_ids = expected;
        }
        out.push(m.clone());
        i += 1;
    }
    *msgs = out;
}

/// Determine anchor index (`2` when `msgs[1]` is the pinned initial `user` goal, else `1`).
fn compaction_anchor_end(msgs: &[ChatMessage]) -> usize {
    if msgs.len() > 7
        && let Some(m1) = msgs.get(1)
        && m1.role == "user"
        && m1.tool_calls.is_none()
        && msg_approx_chars(m1) <= 4096
        && !m1
            .content
            .as_ref()
            .and_then(|v| v.as_str())
            .is_some_and(|s| s.starts_with("[HARNESS NOTICE]"))
    {
        2
    } else {
        1
    }
}

/// Drop middle turns cleanly while keeping `msgs[0]`, pinned user prompt, and recent tail turns (preserving atomic `tool_calls`/`tool` pairs),
/// and shrink oversized tool payloads when single-turn bursts still exceed the window.
pub fn compact_messages_on_overflow(msgs: &mut Vec<ChatMessage>) -> bool {
    let mut changed = strip_historical_images_in_place(msgs, 2) > 0;
    let anchor_end = compaction_anchor_end(msgs);
    let groups = split_atomic_turn_groups(&msgs[anchor_end..]);
    if msgs.len() > 6 && groups.len() > 2 {
        let split_group_idx = select_tail_group_start(&groups);
        if split_group_idx > 0 {
            let drop_end = anchor_end + groups[split_group_idx].0;
            let dropped = drop_end - anchor_end;
            let prefix = msgs[..anchor_end].to_vec();
            let tail = msgs[drop_end..].to_vec();
            msgs.clear();
            msgs.extend(prefix);
            msgs.push(ChatMessage::text(
                "user",
                format!("[HARNESS NOTICE] Auto-compacted {dropped} older turns on context-window overflow"),
            ));
            msgs.extend(tail);
            sanitize_tool_call_pair_boundaries(msgs);
            changed = true;
        }
    }
    for m in msgs.iter_mut() {
        if m.role == "tool"
            && let Some(serde_json::Value::String(s)) = m.content.as_mut()
            && s.chars().count() > 700
        {
            let clipped: String = s.chars().take(700).collect();
            *s = format!("{clipped}\n[...truncated on context overflow...]");
            changed = true;
        }
    }
    changed
}

/// Pre-flight hysteresis compaction (`browser-use` / `learn-claude-code`): triggers at 82% of
/// `max_ctx_chars` and shrinks middle turns cleanly down toward <= 58% without splitting `tool_calls` pairs.
pub fn pre_flight_compact_if_needed(msgs: &mut Vec<ChatMessage>, max_ctx_chars: usize) -> bool {
    let _ = strip_historical_images_in_place(msgs, 3);
    let char_count = |list: &[ChatMessage]| -> usize { list.iter().map(msg_approx_chars).sum() };
    let high_watermark = (max_ctx_chars * 82) / 100;
    let low_watermark = (max_ctx_chars * 58) / 100;
    if msgs.len() <= 7 || char_count(msgs) <= high_watermark {
        return false;
    }
    let anchor_end = compaction_anchor_end(msgs);
    let groups = split_atomic_turn_groups(&msgs[anchor_end..]);
    if groups.len() <= 2 {
        return false;
    }
    let tail_group_start = select_tail_group_start(&groups);
    if tail_group_start == 0 {
        return false;
    }
    let prefix = msgs[..anchor_end].to_vec();
    let tail_start = anchor_end + groups[tail_group_start].0;
    let mut kept_groups = Vec::new();
    let mut dropped = 0usize;
    let mut tail_budget: usize = char_count(&msgs[tail_start..]) + char_count(&prefix);
    for &(s, e) in groups[..tail_group_start].iter().rev() {
        let g_slice = &msgs[anchor_end + s..anchor_end + e];
        let sz = char_count(g_slice);
        if tail_budget + sz <= low_watermark {
            tail_budget += sz;
            kept_groups.push(g_slice.to_vec());
        } else {
            dropped += e - s;
        }
    }
    if dropped == 0 {
        return false;
    }
    kept_groups.reverse();
    let tail = msgs[tail_start..].to_vec();
    msgs.clear();
    msgs.extend(prefix);
    msgs.push(ChatMessage::text(
        "user",
        format!("[HARNESS NOTICE] Pre-flight hysteresis compacted {dropped} older turns to preserve context budget"),
    ));
    for g in kept_groups {
        msgs.extend(g);
    }
    msgs.extend(tail);
    sanitize_tool_call_pair_boundaries(msgs);
    true
}
