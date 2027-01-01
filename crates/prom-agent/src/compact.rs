//! Context compaction, fuzzy 3-tier patch matching, stale observation masking & doom-loop detection.

use anyhow::{Result, bail};
use serde_json::Value;

use crate::{ChatMessage, ToolCall};


/// 3-tier `edit_file` matcher for local MoE reliability:
/// (1) exact substring, (2) trailing-whitespace line normalized, (3) indent-agnostic unique line match.
pub fn fuzzy_edit_replace(orig: &str, target: &str, replacement: &str) -> Result<(String, &'static str)> {
    fuzzy_edit_replace_opts(orig, target, replacement, false)
}

/// Variant of `fuzzy_edit_replace` supporting opt-in `exact_only` mode & duplicate-hunk ambiguity checks.
pub fn fuzzy_edit_replace_opts(
    orig: &str,
    target: &str,
    replacement: &str,
    exact_only: bool,
) -> Result<(String, &'static str)> {
    if target.is_empty() {
        bail!("empty edit target");
    }
    let exact_count = orig.match_indices(target).count();
    if exact_count == 1 {
        let sb = orig.find(target).unwrap_or(0);
        guard_dangling_header_replacement(orig, sb, sb + target.len(), target, replacement)?;
        return Ok((orig.replacen(target, replacement, 1), "exact"));
    }
    if exact_count > 1 {
        bail!("ambiguous edit target matched {exact_count} times; provide more surrounding context");
    }
    if exact_only {
        bail!("exact edit target not found (exact=true)");
    }
    let norm_line = |s: &str, strip_indent: bool| -> String {
        if strip_indent {
            s.trim().to_string()
        } else {
            s.trim_end().to_string()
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
    for (mode, strip_indent) in [("trim_end", false), ("indent_agnostic", true)] {
        if spans.len() < t_lines.len() {
            continue;
        }
        let mut hit: Option<(usize, usize)> = None;
        let mut hit_count = 0usize;
        for i in 0..=spans.len() - t_lines.len() {
            let matches_all = t_lines.iter().enumerate().all(|(j, tl)| {
                norm_line(spans[i + j].2, strip_indent) == norm_line(tl, strip_indent)
            });
            if matches_all {
                let sb = spans[i].0;
                let eb = spans[i + t_lines.len() - 1].1;
                hit = Some((sb, eb));
                hit_count += 1;
            }
        }
        if hit_count > 1 {
            bail!("ambiguous `{mode}` edit target matched {hit_count} times");
        }
        if hit_count == 1
            && let Some((sb, eb)) = hit
        {
            guard_dangling_header_replacement(orig, sb, eb, target, replacement)?;
            let mut out = String::with_capacity(orig.len() + replacement.len());
            out.push_str(&orig[..sb]);
            out.push_str(replacement);
            if orig[sb..eb].ends_with('\n') && !replacement.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&orig[eb..]);
            return Ok((out, mode));
        }
    }
    bail!("target not found (tried exact, trim_end, and indent_agnostic)")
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
        bail!(
            "refusing partial header-only edit_file: `target` only matched `{}` while `replacement` contains a multi-line body, which leaves the existing body dangling below. Include the complete old block in `target` or use `write_file` on short files.",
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
                && s.len() > 260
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
    if n >= 2 && !history[n - 1].1 && !history[n - 2].1 && history[n - 1].0 == history[n - 2].0 {
        return Some(
            "HARNESS NUDGE (Doom-Loop Breaker): Your last 2 identical tool calls failed. Stop retrying unchanged arguments; inspect the source/error with `read_file` or `diag` before editing again.",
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
        && (history[n - 1].0.starts_with("diag:") || history[n - 1].0.starts_with("bg_cmd:"))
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

/// Drop middle turns cleanly while keeping `msgs[0]`, pinned user prompt, and recent tail turns (preserving atomic `tool_calls`/`tool` pairs).
pub fn compact_messages_on_overflow(msgs: &mut Vec<ChatMessage>) -> bool {
    let _ = strip_historical_images_in_place(msgs, 2);
    if msgs.len() <= 6 {
        return false;
    }
    let anchor_end = compaction_anchor_end(msgs);
    let groups = split_atomic_turn_groups(&msgs[anchor_end..]);
    if groups.len() <= 2 {
        return false;
    }
    let split_group_idx = select_tail_group_start(&groups);
    if split_group_idx == 0 {
        return false;
    }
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
    true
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
