//! Native OpenAI-compatible `/v1/chat/completions` + SSE HTTP server powered by `prom-infer`.
//!
//! Renders Qwen3 ChatML prompts (with `<tools>` JSON schemas & `<tool_call>` XML tags),
//! streams tokens live from the AMD Vulkan GPU with automatic prefix KV cache reuse, and parses
//! `<tool_call>` blocks back into standard OpenAI `delta.tool_calls` events.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Result;
use serde_json::{Value, json};

use crate::LoadedModel;
use crate::qwen3::SamplingConfig;

/// Format OpenAI `messages` + `tools` into Qwen3 ChatML prompt text matching Qwen3-4B-Instruct GGUF template.
pub fn render_qwen3_chatml(messages: &[Value], tools: &[Value]) -> String {
    render_chatml_for_arch(messages, tools, false)
}

/// Format OpenAI `messages` + `tools` into ChatML for either Qwen3 (`is_qwen4=false`) or Qwen4 (`is_qwen4=true`, XML `<function=...>` tools).
pub fn render_chatml_for_arch(messages: &[Value], tools: &[Value], is_qwen4: bool) -> String {
    render_chatml_with_opts(messages, tools, is_qwen4, false)
}

fn raw_turn_cache() -> &'static Mutex<VecDeque<(String, String)>> {
    static CACHE: OnceLock<Mutex<VecDeque<(String, String)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(128)))
}

fn assistant_turn_sig(content: &str, tcs: &[Value]) -> String {
    let mut sig = String::with_capacity(content.len() + tcs.len() * 64 + 16);
    sig.push_str(content);
    sig.push('\0');
    for tc in tcs {
        let f = tc.get("function").unwrap_or(tc);
        let name = f.get("name").and_then(|n| n.as_str()).unwrap_or("");
        sig.push_str(name);
        sig.push('\0');
        match f.get("arguments") {
            Some(Value::String(s)) => sig.push_str(s),
            Some(v) => sig.push_str(&serde_json::to_string(v).unwrap_or_default()),
            None => {}
        }
        sig.push('\0');
    }
    sig
}

fn cache_raw_turn(content: &str, tcs: &[Value], raw: &str) {
    if raw.is_empty() {
        return;
    }
    let sig = assistant_turn_sig(content, tcs);
    let mut q = raw_turn_cache().lock().unwrap();
    if q.len() >= 128 {
        q.pop_front();
    }
    q.push_back((sig, raw.to_string()));
}

fn lookup_raw_turn(content: &str, tcs: &[Value]) -> Option<String> {
    let sig = assistant_turn_sig(content, tcs);
    let q = raw_turn_cache().lock().unwrap();
    q.iter().rev().find(|(k, _)| k == &sig).map(|(_, v)| v.clone())
}

pub fn render_chatml_with_opts(
    messages: &[Value],
    tools: &[Value],
    is_qwen4: bool,
    no_think_history: bool,
) -> String {
    render_chatml_multimodal(messages, tools, is_qwen4, no_think_history).0
}

pub fn render_chatml_multimodal(
    messages: &[Value],
    tools: &[Value],
    is_qwen4: bool,
    no_think_history: bool,
) -> (String, Vec<String>) {
    let mut out = String::new();
    let mut images = Vec::new();
    let mut start_idx = 0usize;
    let first_sys = messages
        .first()
        .filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"))
        .and_then(|m| m.get("content").and_then(|c| c.as_str()))
        .unwrap_or("");
    if !first_sys.is_empty() || !tools.is_empty() {
        out.push_str("<|im_start|>system\n");
        if !first_sys.is_empty() {
            out.push_str(first_sys);
            start_idx = 1;
        }
        if !tools.is_empty() {
            if !first_sys.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
            for t in tools {
                if let Ok(js) = serde_json::to_string(t) {
                    out.push('\n');
                    out.push_str(&js);
                }
            }
            if is_qwen4 {
                out.push_str("\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
            } else {
                out.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
            }
        }
        out.push_str("<|im_end|>\n");
    }

    let mut idx = start_idx;
    while idx < messages.len() {
        let msg = &messages[idx];
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let content = msg.get("content").and_then(|c| c.as_str()).unwrap_or("");
        match role {
            "tool" => {
                out.push_str("<|im_start|>user");
                while idx < messages.len()
                    && messages[idx].get("role").and_then(|r| r.as_str()) == Some("tool")
                {
                    let tc_txt = messages[idx].get("content").and_then(|c| c.as_str()).unwrap_or("");
                    out.push_str("\n<tool_response>\n");
                    out.push_str(tc_txt);
                    out.push_str("\n</tool_response>");
                    idx += 1;
                }
                out.push_str("<|im_end|>\n");
                continue;
            }
            "assistant" => {
                out.push_str("<|im_start|>assistant\n");
                let tc_slice = msg
                    .get("tool_calls")
                    .and_then(|v| v.as_array())
                    .map(|v| v.as_slice())
                    .unwrap_or(&[]);
                if is_qwen4 && let Some(raw) = lookup_raw_turn(content, tc_slice) {
                    if no_think_history && !raw.contains("<think>") {
                        out.push_str("<think></think>\n");
                    }
                    out.push_str(&raw);
                    out.push_str("<|im_end|>\n");
                    idx += 1;
                    continue;
                }
                if no_think_history && !content.contains("<think>") {
                    out.push_str("<think></think>\n");
                }
                out.push_str(content);
                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    for (ti, tc) in tcs.iter().enumerate() {
                        if ti > 0 || !content.is_empty() {
                            out.push('\n');
                        }
                        let f = tc.get("function").unwrap_or(tc);
                        let name = f.get("name").and_then(|n| n.as_str()).unwrap_or("");
                        if is_qwen4 {
                            out.push_str("<tool_call>\n<function=");
                            out.push_str(name);
                            out.push_str(">\n");
                            let args_obj = match f.get("arguments") {
                                Some(Value::Object(m)) => Some(m.clone()),
                                Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                                    .ok()
                                    .and_then(|v| v.as_object().cloned()),
                                _ => None,
                            };
                            if let Some(map) = args_obj {
                                for (k, v) in map {
                                    out.push_str("<parameter=");
                                    out.push_str(&k);
                                    out.push_str(">\n");
                                    match v {
                                        Value::String(sv) => out.push_str(&sv),
                                        other => out.push_str(&other.to_string()),
                                    }
                                    out.push_str("\n</parameter>\n");
                                }
                            }
                            out.push_str("</function>\n</tool_call>");
                        } else {
                            let args_str = match f.get("arguments") {
                                Some(Value::String(s)) => s.clone(),
                                Some(v) => serde_json::to_string(v).unwrap_or_else(|_| "{}".into()),
                                None => "{}".into(),
                            };
                            out.push_str("<tool_call>\n{\"name\": ");
                            out.push_str(&serde_json::to_string(name).unwrap_or_else(|_| "\"\"".into()));
                            out.push_str(", \"arguments\": ");
                            out.push_str(&args_str);
                            out.push_str("}\n</tool_call>");
                        }
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            _ => {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                match msg.get("content") {
                    Some(Value::String(s)) => out.push_str(s),
                    Some(Value::Array(parts)) => {
                        for p in parts {
                            match p.get("type").and_then(|t| t.as_str()) {
                                Some("image_url") => {
                                    if let Some(u) = p
                                        .get("image_url")
                                        .and_then(|v| v.get("url").or(Some(v)))
                                        .and_then(|v| v.as_str())
                                    {
                                        out.push_str("<prom_image>");
                                        images.push(u.to_string());
                                    }
                                }
                                _ => {
                                    if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                                        out.push_str(t);
                                    }
                                }
                            }
                        }
                    }
                    _ => out.push_str(content),
                }
                out.push_str("<|im_end|>\n");
            }
        }
        idx += 1;
    }
    out.push_str("<|im_start|>assistant\n");
    if no_think_history {
        out.push_str("<think></think>\n");
    }
    (out, images)
}

/// Format OpenAI `messages` + `tools` into Mistral-Tekken (`nemochonk`) prompt text.
pub fn render_mistral_tekken(messages: &[Value], tools: &[Value], no_think: bool) -> String {
    let mut out = String::from("<s>");
    let mut first_user = true;
    for msg in messages {
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let content = msg.get("content").and_then(|c| c.as_str()).unwrap_or("");
        match role {
            "system" => {
                out.push_str("[SYSTEM_PROMPT]");
                out.push_str(content);
                out.push_str("[/SYSTEM_PROMPT]");
            }
            "user" => {
                if first_user {
                    first_user = false;
                    if !tools.is_empty() {
                        out.push_str("[AVAILABLE_TOOLS][");
                        for (ti, t) in tools.iter().enumerate() {
                            if ti > 0 {
                                out.push_str(", ");
                            }
                            if let Ok(js) = serde_json::to_string(t) {
                                out.push_str(&js);
                            }
                        }
                        out.push_str("][/AVAILABLE_TOOLS]");
                    }
                    let effort = if no_think { "low" } else { "high" };
                    out.push_str(&format!("[MODEL_SETTINGS]{{\"reasoning_effort\":\"{effort}\"}}[/MODEL_SETTINGS]"));
                }
                out.push_str("[INST]");
                out.push_str(content);
                out.push_str("[/INST]");
            }
            "tool" => {
                out.push_str("[TOOL_RESULTS]");
                out.push_str(content);
                out.push_str("[/TOOL_RESULTS]");
            }
            "assistant" => {
                let tc_slice = msg
                    .get("tool_calls")
                    .and_then(|v| v.as_array())
                    .map(|v| v.as_slice())
                    .unwrap_or(&[]);
                if let Some(raw) = lookup_raw_turn(content, tc_slice) {
                    if no_think && !raw.contains("[THINK]") {
                        out.push_str("[THINK][/THINK]");
                    }
                    out.push_str(&raw);
                    if !raw.ends_with("</s>") {
                        out.push_str("</s>");
                    }
                    continue;
                }
                if no_think && !content.contains("[THINK]") {
                    out.push_str("[THINK][/THINK]");
                }
                out.push_str(content);
                for tc in tc_slice {
                    let f = tc.get("function").unwrap_or(tc);
                    let name = f.get("name").and_then(|n| n.as_str()).unwrap_or("");
                    let args = match f.get("arguments") {
                        Some(Value::String(s)) => s.clone(),
                        Some(v) => serde_json::to_string(v).unwrap_or_else(|_| "{}".into()),
                        None => "{}".into(),
                    };
                    out.push_str("[TOOL_CALLS]");
                    out.push_str(name);
                    out.push_str("[ARGS]");
                    out.push_str(&args);
                }
                out.push_str("</s>");
            }
            _ => {
                out.push_str("[INST]");
                out.push_str(content);
                out.push_str("[/INST]");
            }
        }
    }
    if no_think {
        out.push_str("[THINK][/THINK]");
    }
    out
}

fn parse_qwen4_xml_param_val(raw: &str) -> Value {
    let s0 = raw.strip_prefix('\n').unwrap_or(raw);
    let trimmed = s0.strip_suffix('\n').unwrap_or(s0);
    if trimmed == "true" {
        return Value::Bool(true);
    }
    if trimmed == "false" {
        return Value::Bool(false);
    }
    if ((trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']')))
        && let Ok(parsed) = serde_json::from_str::<Value>(trimmed)
    {
        return parsed;
    }
    if !trimmed.is_empty()
        && trimmed.len() <= 12
        && (trimmed == "0" || !trimmed.starts_with('0'))
        && let Ok(n) = trimmed.parse::<i64>()
    {
        return json!(n);
    }
    Value::String(trimmed.to_string())
}

fn parse_qwen4_xml_tool_call(payload: &str) -> Option<(String, String)> {
    let fn_start = payload.find("<function=")?;
    let after_eq = &payload[fn_start + "<function=".len()..];
    let gt_pos = after_eq.find('>')?;
    let name = after_eq[..gt_pos].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let body_raw = &after_eq[gt_pos + 1..];
    let body = body_raw.split("</function>").next().unwrap_or(body_raw);
    let mut map = serde_json::Map::new();
    let mut cur = body;
    while let Some(ps) = cur.find("<parameter=") {
        let after_p = &cur[ps + "<parameter=".len()..];
        let Some(pgt) = after_p.find('>') else {
            break;
        };
        let key = after_p[..pgt].trim().to_string();
        let val_start = &after_p[pgt + 1..];
        let Some(pe) = val_start.find("</parameter>") else {
            break;
        };
        let raw_val = &val_start[..pe];
        map.insert(key, parse_qwen4_xml_param_val(raw_val));
        cur = &val_start[pe + "</parameter>".len()..];
    }
    let args_str = serde_json::to_string(&Value::Object(map)).unwrap_or_else(|_| "{}".into());
    Some((name, args_str))
}

/// Extract clean assistant text + OpenAI `tool_calls` from generated Qwen3 JSON or Qwen4 XML `<tool_call>` blocks.
pub fn parse_qwen3_tool_calls(raw: &str) -> (String, Vec<Value>) {
    let mut text_parts = Vec::new();
    let mut calls = Vec::new();
    let mut rest = raw;
    let mut seq = 0usize;
    while let Some(s_pos) = rest.find("<tool_call>") {
        let before = rest[..s_pos].trim();
        if !before.is_empty() {
            text_parts.push(before.to_string());
        }
        let after_tag = &rest[s_pos + "<tool_call>".len()..];
        let Some(e_pos) = after_tag.find("</tool_call>") else {
            break;
        };
        let payload = after_tag[..e_pos].trim();
        if let Ok(v) = serde_json::from_str::<Value>(payload)
            && let Some(name) = v.get("name").and_then(|n| n.as_str())
        {
            seq += 1;
            let args_str = match v.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(obj) => serde_json::to_string(obj).unwrap_or_else(|_| "{}".into()),
                None => "{}".into(),
            };
            calls.push(json!({
                "id": format!("call_prom_{seq}"),
                "type": "function",
                "function": { "name": name, "arguments": args_str }
            }));
        } else if let Some((name, args_str)) = parse_qwen4_xml_tool_call(payload) {
            seq += 1;
            calls.push(json!({
                "id": format!("call_prom_{seq}"),
                "type": "function",
                "function": { "name": name, "arguments": args_str }
            }));
        }
        rest = &after_tag[e_pos + "</tool_call>".len()..];
    }
    if raw.contains("[TOOL_CALLS]") {
        let mut t_parts = Vec::new();
        let mut m_calls = Vec::new();
        let mut cur = raw;
        let mut seq = 0usize;
        while let Some(pos) = cur.find("[TOOL_CALLS]") {
            let before = cur[..pos].trim();
            if !before.is_empty() {
                t_parts.push(before.to_string());
            }
            let after = &cur[pos + "[TOOL_CALLS]".len()..];
            if let Some(args_pos) = after.find("[ARGS]") {
                let raw_name = after[..args_pos].rsplit("[TOOL_CALLS]").next().unwrap_or("");
                let name = raw_name.trim();
                let args_tail = after[args_pos + "[ARGS]".len()..].trim_start();
                let end = args_tail.find("[TOOL_CALLS]").unwrap_or(args_tail.len());
                let args_str = args_tail[..end].trim();
                seq += 1;
                m_calls.push(json!({
                    "id": format!("call_prom_{seq}"),
                    "type": "function",
                    "function": { "name": name, "arguments": args_str }
                }));
                cur = &args_tail[end..];
            } else {
                break;
            }
        }
        let rem = cur.trim();
        if !rem.is_empty() {
            t_parts.push(rem.to_string());
        }
        return (t_parts.join("\n"), m_calls);
    }
    let tail = rest.trim();
    if !tail.is_empty() {
        text_parts.push(tail.to_string());
    }
    (text_parts.join("\n"), calls)
}

fn read_http_request(stream: &mut TcpStream) -> Result<(String, Vec<u8>)> {
    let mut buf = Vec::with_capacity(8192);
    let mut tmp = [0u8; 4096];
    let hdr_end = loop {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            anyhow::bail!("eof before headers");
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        if buf.len() > 512 * 1024 {
            anyhow::bail!("http header too large");
        }
    };
    let hdr_str = String::from_utf8_lossy(&buf[..hdr_end]).to_string();
    let content_len: usize = hdr_str
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.eq_ignore_ascii_case("content-length").then(|| v.trim().parse().ok())?
        })
        .unwrap_or(0);
    while buf.len() < hdr_end + content_len {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body = buf[hdr_end..hdr_end.saturating_add(content_len).min(buf.len())].to_vec();
    Ok((hdr_str, body))
}

fn write_json_resp(stream: &mut TcpStream, status: &str, val: &Value) -> Result<()> {
    let body = serde_json::to_string(val)?;
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    Ok(())
}

fn suffix_prefix_len(hay: &str, needle: &str) -> usize {
    let hb = hay.as_bytes();
    let nb = needle.as_bytes();
    let max_k = hb.len().min(nb.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if hb.ends_with(&nb[..k]) {
            return k;
        }
    }
    0
}

fn write_sse_delta(stream: &mut TcpStream, m_name: &str, delta: &Value) -> bool {
    let chunk = json!({
        "id": "chatcmpl-prom-infer",
        "object": "chat.completion.chunk",
        "model": m_name,
        "choices": [{ "index": 0, "delta": delta, "finish_reason": Value::Null }]
    });
    let line = format!("data: {chunk}\n\n");
    stream.write_all(line.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn to_tool_deltas(calls: Vec<Value>, tc_seq: &mut usize) -> Vec<Value> {
    calls
        .into_iter()
        .map(|mut tc| {
            tc["index"] = json!(*tc_seq);
            *tc_seq += 1;
            tc
        })
        .collect()
}

fn build_usage_json(st: &crate::qwen3::Qwen3GenStats) -> Value {
    json!({
        "prompt_tokens": st.prompt_tokens,
        "completion_tokens": st.generated_tokens,
        "total_tokens": st.prompt_tokens + st.generated_tokens,
        "prompt_tokens_details": { "cached_tokens": st.cached_tokens },
        "prom_infer_metrics": {
            "decode_tok_per_s": st.decode_tok_per_s,
            "decode_ms": st.decode_ms,
            "prefill_ms": st.prefill_ms,
            "think_tokens": st.think_tokens,
            "spec_drafted": st.spec_drafted,
            "spec_accepted": st.spec_accepted,
            "slab_hits": st.slab_hits,
            "slab_misses": st.slab_misses
        }
    })
}

fn resolve_server_think_budget(req_json: &Value, msgs: &[Value]) -> Option<usize> {
    if let Some(n) = req_json
        .pointer("/chat_template_kwargs/thinking_budget")
        .or_else(|| req_json.get("thinking_budget"))
        .and_then(|v| v.as_u64())
    {
        return (n > 0).then_some(n as usize);
    }
    if let Ok(raw) = std::env::var("PROM_THINK_BUDGET") {
        return raw.trim().parse::<usize>().ok().filter(|&n| n > 0);
    }
    // Adaptive multi-turn decay: keep deep Turn-0 reasoning, tighten follow-up tool turns.
    let n_asst = msgs
        .iter()
        .filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("assistant"))
        .count();
    Some(match n_asst {
        0 => 320,
        1 => 224,
        2 => 160,
        _ => 96,
    })
}

#[allow(clippy::too_many_arguments)]
fn serve_streaming_chat(
    stream: &mut TcpStream,
    mdl: &LoadedModel,
    pref: &Arc<Mutex<Vec<u32>>>,
    prompt: &str,
    images: &[String],
    max_tokens: usize,
    samp: &SamplingConfig,
    m_name: &str,
) {
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if stream.write_all(hdr.as_bytes()).is_err() {
        return;
    }
    let _ = stream.flush();

    let mut pending = String::new();
    #[derive(PartialEq, Eq)]
    enum StreamTcMode {
        None,
        Xml,
        Mistral,
    }
    let mut in_tc = StreamTcMode::None;
    let mut role_sent = false;
    let mut tc_seq = 0usize;
    let mut un_flushed = 0usize;
    let mut streamed_txt = String::new();
    let mut streamed_calls: Vec<Value> = Vec::new();

    let res = {
        let mut guard = pref.lock().unwrap();
        mdl.generate_stream_multimodal(prompt, images, max_tokens, samp, &mut guard, |piece| {
            if piece.is_empty() {
                return stream.write_all(b": keepalive\n\n").is_ok() && stream.flush().is_ok();
            }
            pending.push_str(piece);
            un_flushed += 1;
            if un_flushed >= 16 {
                un_flushed = 0;
                if stream.write_all(b": keepalive\n\n").is_err() || stream.flush().is_err() {
                    return false;
                }
            }
            loop {
                match in_tc {
                    StreamTcMode::None => {
                        let xml_pos = pending.find("<tool_call>");
                        let mis_pos = pending.find("[TOOL_CALLS]");
                        let next_tag = match (xml_pos, mis_pos) {
                            (Some(x), Some(m)) => {
                                if x <= m { Some((x, StreamTcMode::Xml)) } else { Some((m, StreamTcMode::Mistral)) }
                            }
                            (Some(x), None) => Some((x, StreamTcMode::Xml)),
                            (None, Some(m)) => Some((m, StreamTcMode::Mistral)),
                            (None, None) => None,
                        };
                        if let Some((pos, mode)) = next_tag {
                            let before = &pending[..pos];
                            if !before.is_empty() {
                                streamed_txt.push_str(before);
                                let mut d = json!({ "content": before });
                                if !role_sent {
                                    d["role"] = json!("assistant");
                                    role_sent = true;
                                }
                                if !write_sse_delta(stream, m_name, &d) {
                                    return false;
                                }
                            }
                            pending.drain(..pos);
                            in_tc = mode;
                            continue;
                        }
                        let keep = suffix_prefix_len(&pending, "<tool_call>")
                            .max(suffix_prefix_len(&pending, "[TOOL_CALLS]"));
                        let flush_len = pending.len().saturating_sub(keep);
                        if flush_len > 0 {
                            streamed_txt.push_str(&pending[..flush_len]);
                            let mut d = json!({ "content": &pending[..flush_len] });
                            if !role_sent {
                                d["role"] = json!("assistant");
                                role_sent = true;
                            }
                            if !write_sse_delta(stream, m_name, &d) {
                                return false;
                            }
                            pending.drain(..flush_len);
                        }
                        break;
                    }
                    StreamTcMode::Xml => {
                        if let Some(end_idx) = pending.find("</tool_call>") {
                            let end = end_idx + "</tool_call>".len();
                            let block = pending[..end].to_string();
                            pending.drain(..end);
                            in_tc = StreamTcMode::None;
                            let (_txt, calls) = parse_qwen3_tool_calls(&block);
                            if !calls.is_empty() {
                                streamed_calls.extend(calls.iter().cloned());
                                let mut d = json!({ "tool_calls": to_tool_deltas(calls, &mut tc_seq) });
                                if !role_sent {
                                    d["role"] = json!("assistant");
                                    role_sent = true;
                                }
                                if !write_sse_delta(stream, m_name, &d) {
                                    return false;
                                }
                            }
                        } else {
                            break;
                        }
                    }
                    StreamTcMode::Mistral => break,
                }
            }
            true
        })
    };

    match res {
        Ok(st) => {
            if !pending.is_empty() {
                let (tail_txt, tail_calls) = parse_qwen3_tool_calls(&pending);
                if !tail_txt.is_empty() {
                    streamed_txt.push_str(&tail_txt);
                    let mut d = json!({ "content": tail_txt });
                    if !role_sent {
                        d["role"] = json!("assistant");
                        role_sent = true;
                    }
                    let _ = write_sse_delta(stream, m_name, &d);
                }
                if !tail_calls.is_empty() {
                    streamed_calls.extend(tail_calls.iter().cloned());
                    let mut d = json!({ "tool_calls": to_tool_deltas(tail_calls, &mut tc_seq) });
                    if !role_sent {
                        d["role"] = json!("assistant");
                    }
                    let _ = write_sse_delta(stream, m_name, &d);
                }
            }
            cache_raw_turn(&streamed_txt, &streamed_calls, &st.text);
            let finish_reason = if tc_seq == 0 {
                if st.generated_tokens >= max_tokens { "length" } else { "stop" }
            } else {
                "tool_calls"
            };
            let usage = build_usage_json(&st);
            let end_chunk = json!({
                "id": "chatcmpl-prom-infer",
                "object": "chat.completion.chunk",
                "model": m_name,
                "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }],
                "usage": usage
            });
            let _ = stream.write_all(format!("data: {end_chunk}\n\ndata: [DONE]\n\n").as_bytes());
        }
        Err(e) => {
            let err_chunk = json!({ "error": { "message": e.to_string() } });
            let _ = stream.write_all(format!("data: {err_chunk}\n\ndata: [DONE]\n\n").as_bytes());
        }
    }
}

/// Bind `bind_addr` (e.g. `127.0.0.1:8091`) and serve OpenAI `/health`, `/v1/models`, and `/v1/chat/completions`.
pub fn serve_openai_http(
    model: Arc<LoadedModel>,
    cached_prefix: Arc<Mutex<Vec<u32>>>,
    bind_addr: &str,
    model_name: &str,
) -> Result<()> {
    serve_openai_http_with_opts(model, cached_prefix, bind_addr, model_name, false)
}

/// Same as `serve_openai_http` with configurable default `--no-think` (`<think></think>` assistant seed).
pub fn serve_openai_http_with_opts(
    model: Arc<LoadedModel>,
    cached_prefix: Arc<Mutex<Vec<u32>>>,
    bind_addr: &str,
    model_name: &str,
    default_no_think: bool,
) -> Result<()> {
    let listener = TcpListener::bind(bind_addr)?;
    let (arch, n_layers, emb_dim) = model.summary();
    let is_qwen4 = arch == "qwen4exp";
    let is_nemochonk = arch == "nemochonk";
    eprintln!(
        "[prom-infer] listening on http://{bind_addr} | model={model_name} | arch={arch} | layers={n_layers} | emb={emb_dim} | no_think={default_no_think}"
    );
    for conn in listener.incoming() {
        let Ok(mut stream) = conn else { continue };
        let mdl = model.clone();
        let pref = cached_prefix.clone();
        let m_name = model_name.to_string();
        std::thread::spawn(move || {
            let Ok((hdr, body)) = read_http_request(&mut stream) else {
                return;
            };
            let req_line = hdr.lines().next().unwrap_or("");
            if req_line.contains(" /health") {
                let _ = write_json_resp(&mut stream, "200 OK", &json!({ "status": "ok", "engine": "prom-infer" }));
                return;
            }
            if req_line.contains(" /v1/models") {
                let _ = write_json_resp(
                    &mut stream,
                    "200 OK",
                    &json!({ "object": "list", "data": [{ "id": m_name, "object": "model" }] }),
                );
                return;
            }
            if !req_line.contains("/v1/chat/completions") {
                let _ = write_json_resp(&mut stream, "404 Not Found", &json!({ "error": "not found" }));
                return;
            }
            let Ok(req_json) = serde_json::from_slice::<Value>(&body) else {
                let _ = write_json_resp(&mut stream, "400 Bad Request", &json!({ "error": "invalid json" }));
                return;
            };
            let msgs = req_json
                .get("messages")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let tools = req_json
                .get("tools")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let max_tokens = req_json
                .get("max_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(1024)
                .clamp(1, 4096) as usize;
            let stop = match req_json.get("stop") {
                Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
                Some(Value::Array(arr)) => arr
                    .iter()
                    .filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(str::to_string))
                    .collect(),
                _ => Vec::new(),
            };
            let samp = SamplingConfig {
                temperature: req_json.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                top_p: req_json.get("top_p").and_then(|v| v.as_f64()).unwrap_or(0.95) as f32,
                min_p: req_json.get("min_p").and_then(|v| v.as_f64()).unwrap_or(0.05) as f32,
                repeat_penalty: req_json.get("repeat_penalty").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                seed: req_json.get("seed").and_then(|v| v.as_u64()).unwrap_or(0x9E37_79B9_7F4A_7C15),
                stop,
                think_budget: resolve_server_think_budget(&req_json, &msgs),
            };
            let want_stream = req_json.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let req_no_think = req_json
                .get("chat_template_kwargs")
                .and_then(|k| k.get("enable_thinking"))
                .and_then(|v| v.as_bool())
                .map(|b| !b)
                .or_else(|| {
                    req_json
                        .get("reasoning_effort")
                        .and_then(|v| v.as_str())
                        .map(|s| matches!(s, "none" | "off"))
                })
                .unwrap_or(default_no_think);
            let (prompt, images) = if is_nemochonk {
                (render_mistral_tekken(&msgs, &tools, req_no_think), Vec::new())
            } else {
                render_chatml_multimodal(&msgs, &tools, is_qwen4, req_no_think)
            };
            if std::env::var("PROM_INFER_TRACE").is_ok() {
                let first_u = msgs
                    .iter()
                    .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
                    .and_then(|m| m.get("content").and_then(|c| c.as_str()))
                    .unwrap_or("");
                eprintln!(
                    "[srv-req] msgs={} tools={} stream={} think={:?} first_u={:?}",
                    msgs.len(),
                    tools.len(),
                    want_stream,
                    samp.think_budget,
                    first_u.chars().take(60).collect::<String>()
                );
            }

            if want_stream {
                serve_streaming_chat(&mut stream, &mdl, &pref, &prompt, &images, max_tokens, &samp, &m_name);
                return;
            }

            let res = {
                let mut guard = pref.lock().unwrap();
                mdl.generate_stream_multimodal(&prompt, &images, max_tokens, &samp, &mut guard, |_| true)
            };

            match res {
                Ok(st) => {
                    let (clean_txt, tool_calls) = parse_qwen3_tool_calls(&st.text);
                    cache_raw_turn(&clean_txt, &tool_calls, &st.text);
                    let finish_reason = if tool_calls.is_empty() {
                        if st.generated_tokens >= max_tokens { "length" } else { "stop" }
                    } else {
                        "tool_calls"
                    };
                    let usage = build_usage_json(&st);
                    let mut message = json!({ "role": "assistant", "content": clean_txt });
                    if !tool_calls.is_empty() {
                        message["tool_calls"] = json!(tool_calls);
                    }
                    let payload = json!({
                        "id": "chatcmpl-prom-infer",
                        "object": "chat.completion",
                        "model": m_name,
                        "choices": [{ "index": 0, "message": message, "finish_reason": finish_reason }],
                        "usage": usage
                    });
                    let _ = write_json_resp(&mut stream, "200 OK", &payload);
                }
                Err(e) => {
                    let _ = write_json_resp(&mut stream, "500 Internal Server Error", &json!({ "error": e.to_string() }));
                }
            }
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::resolve_server_think_budget;
    use serde_json::json;

    #[test]
    fn adaptive_think_budget_decays_by_turn_and_honors_override() {
        let empty = json!({});
        assert_eq!(resolve_server_think_budget(&empty, &[json!({"role":"user"})]), Some(320));
        assert_eq!(
            resolve_server_think_budget(&empty, &[json!({"role":"user"}), json!({"role":"assistant"})]),
            Some(224)
        );
        assert_eq!(
            resolve_server_think_budget(
                &empty,
                &[json!({"role":"assistant"}), json!({"role":"assistant"})]
            ),
            Some(160)
        );
        assert_eq!(
            resolve_server_think_budget(
                &empty,
                &[
                    json!({"role":"assistant"}),
                    json!({"role":"assistant"}),
                    json!({"role":"assistant"})
                ]
            ),
            Some(96)
        );
        assert_eq!(resolve_server_think_budget(&json!({"thinking_budget": 0}), &[]), None);
        assert_eq!(resolve_server_think_budget(&json!({"thinking_budget": 200}), &[]), Some(200));
    }
}
