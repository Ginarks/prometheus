//! Native OpenAI-compatible `/v1/chat/completions` + SSE HTTP server powered by `prom-infer`.
//!
//! Renders Qwen3 ChatML prompts (with `<tools>` JSON schemas & `<tool_call>` XML tags),
//! streams tokens live from the AMD Vulkan GPU with automatic prefix KV cache reuse, and parses
//! `<tool_call>` blocks back into standard OpenAI `delta.tool_calls` events.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use serde_json::{Value, json};

use crate::qwen3::Qwen3Model;

/// Format OpenAI `messages` + `tools` into Qwen3 ChatML prompt text matching Qwen3-4B-Instruct GGUF template.
pub fn render_qwen3_chatml(messages: &[Value], tools: &[Value]) -> String {
    let mut out = String::new();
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
            out.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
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
                out.push_str(content);
                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    for (ti, tc) in tcs.iter().enumerate() {
                        if ti > 0 || !content.is_empty() {
                            out.push('\n');
                        }
                        let f = tc.get("function").unwrap_or(tc);
                        let name = f.get("name").and_then(|n| n.as_str()).unwrap_or("");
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
                out.push_str("<|im_end|>\n");
            }
            _ => {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
        }
        idx += 1;
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// Extract clean assistant text + OpenAI `tool_calls` from generated Qwen3 ChatML `<tool_call>` blocks.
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
        }
        rest = &after_tag[e_pos + "</tool_call>".len()..];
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

/// Bind `bind_addr` (e.g. `127.0.0.1:8091`) and serve OpenAI `/health`, `/v1/models`, and `/v1/chat/completions`.
pub fn serve_openai_http(
    model: Arc<Qwen3Model>,
    cached_prefix: Arc<Mutex<Vec<u32>>>,
    bind_addr: &str,
    model_name: &str,
) -> Result<()> {
    let listener = TcpListener::bind(bind_addr)?;
    eprintln!(
        "[prom-infer] listening on http://{bind_addr} | model={model_name} | arch={} | gpu={}",
        model.cfg.n_layers,
        model.cfg.emb_dim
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
                .unwrap_or(512)
                .clamp(1, 2048) as usize;
            let want_stream = req_json.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let prompt = render_qwen3_chatml(&msgs, &tools);

            let res = {
                let mut guard = pref.lock().unwrap();
                mdl.generate_stream_cached(&prompt, max_tokens, &mut guard, |_| true)
            };

            match res {
                Ok(st) => {
                    let (clean_txt, tool_calls) = parse_qwen3_tool_calls(&st.text);
                    let finish_reason = if tool_calls.is_empty() { "stop" } else { "tool_calls" };
                    let usage = json!({
                        "prompt_tokens": st.prompt_tokens,
                        "completion_tokens": st.generated_tokens,
                        "total_tokens": st.prompt_tokens + st.generated_tokens,
                        "prompt_tokens_details": { "cached_tokens": st.cached_tokens }
                    });
                    if want_stream {
                        let mut sse = String::from(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
                        );
                        let mut delta = json!({ "role": "assistant" });
                        if !clean_txt.is_empty() {
                            delta["content"] = json!(clean_txt);
                        }
                        if !tool_calls.is_empty() {
                            let tc_deltas: Vec<Value> = tool_calls
                                .iter()
                                .enumerate()
                                .map(|(i, tc)| {
                                    let mut obj = tc.clone();
                                    obj["index"] = json!(i);
                                    obj
                                })
                                .collect();
                            delta["tool_calls"] = json!(tc_deltas);
                        }
                        let chunk1 = json!({
                            "id": "chatcmpl-prom-infer",
                            "object": "chat.completion.chunk",
                            "model": m_name,
                            "choices": [{ "index": 0, "delta": delta, "finish_reason": Value::Null }]
                        });
                        let chunk2 = json!({
                            "id": "chatcmpl-prom-infer",
                            "object": "chat.completion.chunk",
                            "model": m_name,
                            "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }],
                            "usage": usage
                        });
                        sse.push_str(&format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n"));
                        let _ = stream.write_all(sse.as_bytes());
                    } else {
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
                }
                Err(e) => {
                    let _ = write_json_resp(&mut stream, "500 Internal Server Error", &json!({ "error": e.to_string() }));
                }
            }
        });
    }
    Ok(())
}
