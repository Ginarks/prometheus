//! Async OpenAI/NanoGPT streaming HTTP client, SSRF guard, web search/scrape & consolidation LLM calls.

use std::sync::OnceLock;

use crate::*;

static RUSTLS_INIT: OnceLock<()> = OnceLock::new();

#[allow(deprecated)]
pub(crate) fn ensure_rustls_ring_provider() {
    RUSTLS_INIT.get_or_init(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
}

fn strip_html_text(raw: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_chars + 64));
    let mut in_tag = false;
    let mut skip_block = false;
    let lower = raw.to_ascii_lowercase();
    let bytes = raw.as_bytes();
    let lbytes = lower.as_bytes();
    let mut i = 0;
    while i < bytes.len() && out.chars().count() < max_chars {
        if !in_tag && (lbytes[i..].starts_with(b"<script") || lbytes[i..].starts_with(b"<style")) {
            skip_block = true;
            in_tag = true;
        } else if skip_block
            && (lbytes[i..].starts_with(b"</script") || lbytes[i..].starts_with(b"</style"))
        {
            skip_block = false;
            in_tag = true;
        }
        let ch = raw[i..].chars().next().unwrap_or(' ');
        if ch == '<' {
            in_tag = true;
        } else if ch == '>' {
            in_tag = false;
            if !out.ends_with(' ') && !out.ends_with('\n') {
                out.push(' ');
            }
        } else if !in_tag && !skip_block {
            if ch.is_whitespace() {
                if !out.ends_with(' ') {
                    out.push(' ');
                }
            } else {
                out.push(ch);
            }
        }
        i += ch.len_utf8();
    }
    out.trim().to_string()
}

fn is_blocked_ssrf_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let [a, b, ..] = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_multicast()
                || v4.is_broadcast()
                || a == 0
                || (a == 100 && (64..=127).contains(&b))
                || (a == 192 && b == 0)
                || (a == 198 && (b == 18 || b == 19))
        }
        std::net::IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_blocked_ssrf_ip(std::net::IpAddr::V4(mapped));
            }
            let segs = v6.segments();
            if segs[0] == 0x0064 && segs[1] == 0xff9b {
                let embedded = std::net::Ipv4Addr::new(
                    (segs[6] >> 8) as u8,
                    segs[6] as u8,
                    (segs[7] >> 8) as u8,
                    segs[7] as u8,
                );
                return is_blocked_ssrf_ip(std::net::IpAddr::V4(embedded));
            }
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (segs[0] & 0xfe00) == 0xfc00
                || (segs[0] & 0xffc0) == 0xfe80
        }
    }
}

/// Validate that a web tool target uses `http(s)://` and is not localhost, metadata, private IP, or NAT64 SSRF (`deer-flow`/`deepagents`).
pub fn validate_public_http_url(raw_url: &str) -> Result<()> {
    let tr = raw_url.trim();
    let rest = tr
        .strip_prefix("https://")
        .or_else(|| tr.strip_prefix("http://"))
        .ok_or_else(|| anyhow::anyhow!("SSRF guard: URL must start with http:// or https://"))?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit_once('@').map(|(_, h)| h).unwrap_or(authority);
    let host = if let Some(h) = host_port.strip_prefix('[') {
        h.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    }
    .trim_end_matches('.')
    .to_ascii_lowercase();
    if host.is_empty()
        || host == "localhost"
        || host.ends_with(".localhost")
        || host.ends_with(".local")
        || host.ends_with(".internal")
    {
        bail!("SSRF guard: blocked local/internal host `{host}`");
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>()
        && is_blocked_ssrf_ip(ip)
    {
        bail!("SSRF guard: blocked non-public IP `{ip}`");
    }
    if let Some(hex_digits) = host.strip_prefix("0x")
        && let Ok(n) = u32::from_str_radix(hex_digits, 16)
    {
        let ip = std::net::Ipv4Addr::from(n);
        if is_blocked_ssrf_ip(std::net::IpAddr::V4(ip)) {
            bail!("SSRF guard: blocked hex IP `{ip}`");
        }
    } else if host.bytes().all(|b| b.is_ascii_digit())
        && let Ok(n) = host.parse::<u32>()
    {
        let ip = std::net::Ipv4Addr::from(n);
        if is_blocked_ssrf_ip(std::net::IpAddr::V4(ip)) {
            bail!("SSRF guard: blocked decimal IP `{ip}`");
        }
    }
    Ok(())
}

#[derive(Clone)]
pub struct LlmClient {
    http: reqwest::Client,
}

fn default_agent_temperature() -> f64 {
    std::env::var("PROM_TEMPERATURE")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0)
}

fn build_completion_body(ep: &LlmEndpoint, safe_msgs: &[ChatMessage], tools: &[Value], stream: bool) -> Value {
    let mut body = json!({
        "model": ep.model,
        "messages": safe_msgs,
        "temperature": default_agent_temperature(),
    });
    if stream {
        body["stream"] = Value::Bool(true);
        body["stream_options"] = json!({ "include_usage": true });
    }
    if !tools.is_empty() {
        body["tools"] = Value::Array(tools.to_vec());
    }
    if !ep.is_remote {
        let cap = std::env::var("PROM_LOCAL_MAX_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&n| n >= 128)
            .unwrap_or(2048);
        body["max_tokens"] = Value::Number(cap.into());
    }
    if let Some(re) = &ep.reasoning_effort {
        body["reasoning_effort"] = Value::String(re.clone());
        if !ep.is_remote && matches!(re.trim().to_ascii_lowercase().as_str(), "none" | "off") {
            body["chat_template_kwargs"] = json!({ "enable_thinking": false });
        }
    }
    body
}

impl LlmClient {
    pub fn new() -> Result<Self> {
        ensure_rustls_ring_provider();
        let timeout_secs = std::env::var("PROM_HTTP_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|n| n.clamp(30, 1800))
            .unwrap_or(300);
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(timeout_secs))
            .build()?;
        Ok(Self { http })
    }

    pub async fn probe_health(&self, base_url: &str) -> bool {
        let trimmed = base_url.trim_end_matches('/');
        let root = trimmed.strip_suffix("/v1").unwrap_or(trimmed);
        let url = format!("{root}/health");
        if let Ok(resp) = self
            .http
            .get(&url)
            .timeout(Duration::from_millis(500))
            .send()
            .await
            && resp.status().is_success()
        {
            return true;
        }
        false
    }

    pub async fn probe_server_model(&self, base_url: &str) -> Option<String> {
        let trimmed = base_url.trim_end_matches('/');
        let v1 = if trimmed.ends_with("/v1") {
            trimmed.to_string()
        } else {
            format!("{trimmed}/v1")
        };
        let resp = self
            .http
            .get(format!("{v1}/models"))
            .timeout(Duration::from_millis(700))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let val: Value = resp.json().await.ok()?;
        val.get("data")
            .and_then(|d| d.as_array())
            .and_then(|a| a.first())
            .and_then(|m| m.get("id"))
            .and_then(|s| s.as_str())
            .map(str::to_string)
    }

    fn check_remote_vpn_for_url(&self, base_url: &str) -> Result<VpnMode> {
        let vpn = resolve_vpn_mode();
        let low = base_url.to_ascii_lowercase();
        let is_local = low.contains("127.0.0.1") || low.contains("localhost") || low.contains("[::1]");
        if !is_local && vpn != VpnMode::Off {
            let (ok, msg) = verify_vpn_guard(vpn);
            if !ok {
                bail!("VPN privacy guard blocked remote call: {msg}");
            }
        }
        Ok(vpn)
    }

    pub async fn fetch_nanogpt_models(
        &self,
        base_url: &str,
        api_key: Option<&str>,
        lane_filter: &str,
        tools_only: bool,
        limit: usize,
        persist_cache: bool,
    ) -> Result<Vec<RemoteModelEntry>> {
        let vpn = self.check_remote_vpn_for_url(base_url)?;
        let low = base_url.to_ascii_lowercase();
        let effective_base = if vpn == VpnMode::Tor && !low.contains("127.0.0.1") && !low.contains("localhost") {
            resolve_vpn_aware_base_url(vpn)
        } else {
            base_url.trim_end_matches('/').to_string()
        };
        let clean = effective_base.trim_end_matches('/');
        let v1 = if clean.ends_with("/v1") {
            clean.to_string()
        } else {
            format!("{clean}/v1")
        };
        let mut last_err: Option<anyhow::Error> = None;
        for suffix in ["/models?detailed=true", "/models"] {
            let url = format!("{v1}{suffix}");
            let mut req = self
                .http
                .get(&url)
                .header("Accept", "application/json")
                .header("User-Agent", "prometheus-rs/0.1")
                .timeout(Duration::from_secs(15));
            if let Some(k) = api_key
                && !k.trim().is_empty()
            {
                req = req.bearer_auth(k.trim());
            }
            match req.send().await {
                Ok(resp) if resp.status().is_success() => {
                    let val: Value = resp.json().await.context("decoding NanoGPT /models JSON")?;
                    let ranked = parse_nanogpt_models_payload(&val, lane_filter, tools_only, limit);
                    if persist_cache && !ranked.is_empty() {
                        let _ = save_ranked_remote_models(&default_remote_cache_path(), &ranked);
                    }
                    return Ok(ranked);
                }
                Ok(resp) => last_err = Some(anyhow::anyhow!("GET {url} returned HTTP {}", resp.status())),
                Err(e) => last_err = Some(anyhow::anyhow!("GET {url} failed: {e}")),
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("failed to fetch remote models")))
    }

    /// Query NanoGPT prepaid USD balance (`POST /api/check-balance`) with VPN guard check.
    pub async fn fetch_nanogpt_balance(&self, api_key: &str) -> Result<Value> {
        let vpn = self.check_remote_vpn_for_url("https://nano-gpt.com")?;
        let base = resolve_vpn_aware_base_url(vpn);
        let root = base.strip_suffix("/v1").unwrap_or(&base);
        let resp = self
            .http
            .post(format!("{root}/check-balance"))
            .bearer_auth(api_key.trim())
            .header("x-api-key", api_key.trim())
            .json(&json!({}))
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .context("POST check-balance")?;
        let st = resp.status();
        let val: Value = resp.json().await.context("decoding check-balance JSON")?;
        if !st.is_success() {
            bail!("NanoGPT check-balance HTTP {st}: {val}");
        }
        Ok(val)
    }

    /// Search the web via NanoGPT `/api/web` when key is available, or DuckDuckGo HTML fallback.
    pub async fn web_search(&self, query: &str, api_key: Option<&str>) -> Result<Value> {
        let vpn = self.check_remote_vpn_for_url("https://nano-gpt.com")?;
        if let Some(key) = api_key
            && !key.trim().is_empty()
        {
            let base = resolve_vpn_aware_base_url(vpn);
            let root = base.strip_suffix("/v1").unwrap_or(&base);
            let url = format!("{root}/web");
            if let Ok(resp) = self
                .http
                .post(&url)
                .bearer_auth(key.trim())
                .header("x-api-key", key.trim())
                .json(&json!({ "query": query, "depth": "standard" }))
                .timeout(Duration::from_secs(20))
                .send()
                .await
                && resp.status().is_success()
                && let Ok(val) = resp.json::<Value>().await
            {
                return Ok(json!({ "provider": "nanogpt-web", "result": val }));
            }
        }
        let encoded: String = query
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c.to_string() } else if c == ' ' { "+".into() } else { format!("%{:02X}", c as u8) })
            .collect();
        let url = format!("https://html.duckduckgo.com/html/?q={encoded}");
        let (st, txt) = self.fetch_url_text(&url, 5000).await?;
        Ok(json!({ "provider": "duckduckgo-html", "status": st, "text": txt }))
    }

    /// Generate a 2D image via NanoGPT/OpenAI `/images/generations` with VPN guard check.
    pub async fn generate_remote_image(
        &self,
        prompt: &str,
        out_path: &Path,
        model: Option<&str>,
        api_key: &str,
    ) -> Result<String> {
        let vpn = self.check_remote_vpn_for_url("https://nano-gpt.com")?;
        let base = resolve_vpn_aware_base_url(vpn);
        let v1 = if base.ends_with("/v1") { base } else { format!("{base}/v1") };
        let eff_model = model.unwrap_or("blackforestlabs/flux-schnell");
        let resp = self
            .http
            .post(format!("{v1}/images/generations"))
            .bearer_auth(api_key.trim())
            .json(&json!({
                "model": eff_model,
                "prompt": prompt,
                "size": "1024x1024",
                "response_format": "b64_json",
                "n": 1
            }))
            .timeout(Duration::from_secs(90))
            .send()
            .await
            .context("POST /images/generations")?;
        let st = resp.status();
        let val: Value = resp.json().await.context("decoding image response")?;
        if !st.is_success() {
            bail!("image generation HTTP {st}: {val}");
        }
        let first = val
            .get("data")
            .and_then(|d| d.as_array())
            .and_then(|a| a.first())
            .ok_or_else(|| anyhow::anyhow!("empty image data in {val}"))?;
        let bytes = if let Some(b64) = first.get("b64_json").and_then(|v| v.as_str()) {
            STANDARD.decode(b64)?
        } else if let Some(url) = first.get("url").and_then(|v| v.as_str()) {
            validate_public_http_url(url)?;
            let img_resp = self.http.get(url).send().await?;
            validate_public_http_url(img_resp.url().as_str())?;
            img_resp.bytes().await?.to_vec()
        } else {
            bail!("image response missing b64_json/url");
        };
        atomic_write_bytes(out_path, &bytes)?;
        Ok(eff_model.to_string())
    }

    pub async fn fetch_url_text(&self, url: &str, max_chars: usize) -> Result<(u16, String)> {
        validate_public_http_url(url)?;
        let resp = self
            .http
            .get(url)
            .header("User-Agent", "Mozilla/5.0 Prometheus-RS/0.1")
            .timeout(Duration::from_secs(12))
            .send()
            .await
            .with_context(|| format!("GET {url}"))?;
        validate_public_http_url(resp.url().as_str())?;
        let status = resp.status().as_u16();
        let mut raw_buf = Vec::new();
        let mut stream = resp.bytes_stream();
        const MAX_FETCH_BYTES: usize = 4 * 1024 * 1024;
        while let Some(chunk) = stream.next().await {
            let bytes = chunk?;
            let rem = MAX_FETCH_BYTES.saturating_sub(raw_buf.len());
            if rem == 0 {
                break;
            }
            raw_buf.extend_from_slice(&bytes[..bytes.len().min(rem)]);
        }
        let raw = String::from_utf8_lossy(&raw_buf);
        Ok((status, strip_html_text(&raw, max_chars)))
    }

    async fn send_post_with_retry(
        &self,
        url: &str,
        api_key: Option<&str>,
        accept: Option<&str>,
        body: &Value,
        mut cancel: Option<&mut watch::Receiver<bool>>,
    ) -> Result<reqwest::Response> {
        let mut attempt = 0u32;
        loop {
            let mut req = self.http.post(url).json(body);
            if let Some(acc) = accept {
                req = req.header("Accept", acc);
            }
            if let Some(key) = api_key {
                req = req.bearer_auth(key);
            }
            let candidate = req.send().await.with_context(|| format!("POST {url}"))?;
            let code = candidate.status().as_u16();
            if matches!(code, 429 | 502 | 503 | 504) && attempt < 2 {
                let wait_ms = candidate
                    .headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .map(|secs| (secs * 1000).clamp(150, 2000))
                    .unwrap_or_else(|| 250u64 << attempt);
                attempt += 1;
                if let Some(rx) = cancel.as_deref_mut() {
                    tokio::select! {
                        biased;
                        _ = rx.changed() => {
                            if *rx.borrow() {
                                bail!("cancelled during HTTP {code} backoff");
                            }
                        }
                        _ = tokio::time::sleep(Duration::from_millis(wait_ms)) => {}
                    }
                } else {
                    tokio::time::sleep(Duration::from_millis(wait_ms)).await;
                }
                continue;
            }
            return Ok(candidate);
        }
    }

    pub async fn chat_completion(
        &self,
        ep: &LlmEndpoint,
        messages: &[ChatMessage],
        tools: &[Value],
    ) -> Result<ChatMessage> {
        if ep.is_remote && ep.vpn_mode != VpnMode::Off {
            let (ok, msg) = verify_vpn_guard(ep.vpn_mode);
            if !ok {
                bail!("VPN privacy guard blocked remote call: {msg}");
            }
        }
        let safe_msgs = sanitize_messages_for_endpoint(ep, messages);
        let url = format!("{}/chat/completions", ep.base_url);
        let body = build_completion_body(ep, &safe_msgs, tools, false);
        let resp = self
            .send_post_with_retry(&url, ep.api_key.as_deref(), None, &body, None)
            .await?;
        let status = resp.status();
        let val: Value = resp.json().await.context("decoding OpenAI JSON response")?;
        if !status.is_success() {
            bail!("LLM endpoint HTTP {status}: {val}");
        }
        let msg_val = val
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .and_then(|c| c.get("message"))
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("missing choices[0].message in {val}"))?;
        let msg: ChatMessage = serde_json::from_value(msg_val)?;
        Ok(msg)
    }

    pub async fn chat_completion_stream(
        &self,
        ep: &LlmEndpoint,
        messages: &[ChatMessage],
        tools: &[Value],
        events: Option<&mpsc::UnboundedSender<AgentEvent>>,
        mut cancel: Option<&mut watch::Receiver<bool>>,
    ) -> Result<(ChatMessage, StreamStats)> {
        if ep.is_remote && ep.vpn_mode != VpnMode::Off {
            let (ok, msg) = verify_vpn_guard(ep.vpn_mode);
            if !ok {
                bail!("VPN privacy guard blocked remote call: {msg}");
            }
        }
        let safe_msgs = sanitize_messages_for_endpoint(ep, messages);
        let url = format!("{}/chat/completions", ep.base_url);
        let mut body = build_completion_body(ep, &safe_msgs, tools, true);

        if ep.is_remote && (ep.vpn_mode == VpnMode::Tor || ep.base_url.contains(".onion")) {
            return self
                .chat_completion_tor_stream(&url, ep.api_key.as_deref(), &body, events, cancel)
                .await;
        }

        let t0 = Instant::now();
        let mut resp = self
            .send_post_with_retry(
                &url,
                ep.api_key.as_deref(),
                Some("text/event-stream"),
                &body,
                cancel.as_deref_mut(),
            )
            .await?;
        // Graceful 400/422 fallback when endpoint rejects `reasoning_effort`, `chat_template_kwargs`, or `stream_options`
        if matches!(resp.status().as_u16(), 400 | 422) {
            if let Some(obj) = body.as_object_mut() {
                obj.remove("reasoning_effort");
                obj.remove("chat_template_kwargs");
                obj.remove("stream_options");
            }
            let mut retry = self.http.post(&url).header("Accept", "text/event-stream").json(&body);
            if let Some(key) = &ep.api_key {
                retry = retry.bearer_auth(key);
            }
            resp = retry.send().await.with_context(|| format!("POST {url} (retry)"))?;
        }

        let status = resp.status();
        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            bail!("LLM endpoint HTTP {status}: {}", text.chars().take(600).collect::<String>());
        }

        if !content_type.contains("event-stream") {
            let val: Value = resp.json().await.context("decoding OpenAI JSON fallback")?;
            let first_choice = val
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("missing choices[0] in {val}"))?;
            let finish_reason = first_choice
                .get("finish_reason")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let msg_val = first_choice
                .get("message")
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("missing choices[0].message in {val}"))?;
            let msg: ChatMessage = serde_json::from_value(msg_val)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let text = msg.content.as_ref().and_then(|v| v.as_str()).unwrap_or("").to_string();
            let est_tokens = (text.chars().count() / 4).max(usize::from(!text.is_empty()));
            let tok_per_s = if elapsed_ms > 1.0 { est_tokens as f64 / (elapsed_ms / 1000.0) } else { 0.0 };
            if let Some(tx) = events && !text.is_empty() {
                let _ = tx.send(AgentEvent::Token(text.clone()));
                let _ = tx.send(AgentEvent::Stats { ttft_ms: elapsed_ms, tok_per_s, chars: text.len() });
            }
            let (prompt_tokens, completion_tokens, cached_tokens) = extract_usage_tokens(&val);
            let infer_m = extract_infer_metrics(&val).unwrap_or_default();
            let cache_hit_pct = if prompt_tokens > 0 {
                (cached_tokens as f64 * 100.0) / (prompt_tokens as f64)
            } else {
                0.0
            };
            let est_cost_usd = compute_stream_cost(ep, est_tokens, prompt_tokens, completion_tokens);
            return Ok((msg, StreamStats {
                ttft_ms: elapsed_ms,
                elapsed_ms,
                est_tokens,
                tok_per_s,
                cancelled: false,
                finish_reason,
                est_cost_usd,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                cache_hit_pct,
                infer_tok_per_s: infer_m.decode_tok_per_s,
                infer_decode_ms: infer_m.decode_ms,
                infer_prefill_ms: infer_m.prefill_ms,
                think_tokens: infer_m.think_tokens,
                spec_drafted: infer_m.spec_drafted,
                spec_accepted: infer_m.spec_accepted,
                slab_hits: infer_m.slab_hits,
                slab_misses: infer_m.slab_misses,
            }));
        }

        let idle_secs = std::env::var("PROM_STREAM_IDLE_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|n| n.clamp(5, 300))
            .unwrap_or(45);
        let mut stream = resp.bytes_stream();
        static STREAM_CALL_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let stream_seq = STREAM_CALL_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut raw_buf: Vec<u8> = Vec::new();
        let mut content_acc = String::new();
        let mut tool_acc: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut ttft_ms: Option<f64> = None;
        let mut stream_chars = 0usize;
        let mut cancelled = false;
        let mut finish_reason: Option<String> = None;
        let mut usage_prompt = 0usize;
        let mut usage_comp = 0usize;
        let mut usage_cached = 0usize;
        let mut infer_m = InferUsageMetrics::default();
        let mut last_stats_emit = Instant::now();

        let mut handle_sse_line = |raw_line: &str| -> bool {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with(':') {
                return false;
            }
            let Some(payload) = trimmed.strip_prefix("data:") else {
                return false;
            };
            let data = payload.trim();
            if data.is_empty() {
                return false;
            }
            if data == "[DONE]" {
                return true;
            }
            let Ok(ev) = serde_json::from_str::<Value>(data) else {
                return false;
            };
            let (up, uc, uca) = extract_usage_tokens(&ev);
            if up > 0 || uc > 0 || uca > 0 {
                usage_prompt = usage_prompt.max(up);
                usage_comp = usage_comp.max(uc);
                usage_cached = usage_cached.max(uca);
            }
            if let Some(m) = extract_infer_metrics(&ev) {
                infer_m = m;
            }
            let Some(choice) = ev.get("choices").and_then(|c| c.as_array()).and_then(|a| a.first()) else {
                return false;
            };
            if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str())
                && !fr.is_empty()
            {
                finish_reason = Some(fr.to_string());
            }
            let Some(delta) = choice.get("delta") else {
                return false;
            };
            if let Some(rc) = delta.get("reasoning_content").or_else(|| delta.get("reasoning")).and_then(|v| v.as_str())
                && !rc.is_empty()
            {
                if ttft_ms.is_none() { ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0); }
                stream_chars += rc.len();
                if let Some(tx) = events { let _ = tx.send(AgentEvent::Thinking(rc.to_string())); }
            }
            if let Some(tok) = delta.get("content").and_then(|v| v.as_str())
                && !tok.is_empty()
            {
                if ttft_ms.is_none() { ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0); }
                content_acc.push_str(tok);
                stream_chars += tok.len();
                if let Some(tx) = events { let _ = tx.send(AgentEvent::Token(tok.to_string())); }
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let entry = tool_acc.entry(idx).or_insert_with(|| (format!("call_{stream_seq}_{idx}"), String::new(), String::new()));
                    if let Some(id) = tc.get("id").and_then(|v| v.as_str())
                        && !id.trim().is_empty()
                    {
                        entry.0 = id.to_string();
                    }
                    if let Some(fn_obj) = tc.get("function") {
                        if let Some(name) = fn_obj.get("name").and_then(|v| v.as_str())
                            && !name.is_empty()
                        {
                            if ttft_ms.is_none() { ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0); }
                            stream_chars += name.len();
                            entry.1.push_str(name);
                        }
                        if let Some(args) = fn_obj.get("arguments").and_then(|v| v.as_str())
                            && !args.is_empty()
                        {
                            if ttft_ms.is_none() { ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0); }
                            stream_chars += args.len();
                            entry.2.push_str(args);
                        }
                    }
                }
            }
            if let Some(tx) = events && last_stats_emit.elapsed() >= Duration::from_millis(120) {
                last_stats_emit = Instant::now();
                let elapsed_s = t0.elapsed().as_secs_f64().max(0.001);
                let _ = tx.send(AgentEvent::Stats {
                    ttft_ms: ttft_ms.unwrap_or(elapsed_s * 1000.0),
                    tok_per_s: (stream_chars / 4) as f64 / elapsed_s,
                    chars: stream_chars,
                });
            }
            false
        };

        'stream_loop: loop {
            let idle_dur = Duration::from_secs(idle_secs);
            let next_chunk = if let Some(rx) = cancel.as_deref_mut() {
                tokio::select! {
                    biased;
                    _ = rx.changed() => {
                        if *rx.borrow() {
                            cancelled = true;
                            if let Some(tx) = events { let _ = tx.send(AgentEvent::Cancelled); }
                            break;
                        }
                        continue;
                    }
                    timed = tokio::time::timeout(idle_dur, stream.next()) => {
                        timed.context("SSE stream chunk idle timeout")?
                    }
                }
            } else {
                tokio::time::timeout(idle_dur, stream.next())
                    .await
                    .context("SSE stream chunk idle timeout")?
            };

            let Some(chunk_res) = next_chunk else { break; };
            let bytes = chunk_res.context("reading SSE stream chunk")?;
            raw_buf.extend_from_slice(&bytes);

            while let Some(nl) = raw_buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = raw_buf.drain(..=nl).collect();
                let raw_line = String::from_utf8_lossy(&line_bytes);
                if handle_sse_line(raw_line.trim_end_matches(['\r', '\n'])) {
                    raw_buf.clear();
                    break 'stream_loop;
                }
            }
        }
        if !cancelled && !raw_buf.is_empty() {
            let tail_line = String::from_utf8_lossy(&raw_buf);
            let _ = handle_sse_line(tail_line.trim_end_matches(['\r', '\n']));
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let est_tokens = (stream_chars / 4).max(usize::from(stream_chars > 0));
        let tok_per_s = est_tokens as f64 / (elapsed_ms / 1000.0).max(0.001);
        let eff_ttft = ttft_ms.unwrap_or(elapsed_ms);
        if let Some(tx) = events {
            let _ = tx.send(AgentEvent::Stats { ttft_ms: eff_ttft, tok_per_s, chars: stream_chars });
        }

        let tool_calls: Vec<ToolCall> = tool_acc
            .into_values()
            .filter(|(_, name, _)| !name.is_empty())
            .map(|(id, name, arguments)| ToolCall { id, call_type: "function".to_string(), function: ToolCallFn { name, arguments } })
            .collect();

        let msg = ChatMessage {
            role: "assistant".to_string(),
            content: if content_acc.is_empty() && !tool_calls.is_empty() { None } else { Some(Value::String(content_acc)) },
            tool_call_id: None,
            tool_calls: if tool_calls.is_empty() { None } else { Some(tool_calls) },
        };
        let est_cost_usd = compute_stream_cost(ep, est_tokens, usage_prompt, usage_comp);
        let cache_hit_pct = if usage_prompt > 0 {
            (usage_cached as f64 * 100.0) / (usage_prompt as f64)
        } else {
            0.0
        };
        Ok((msg, StreamStats {
            ttft_ms: eff_ttft,
            elapsed_ms,
            est_tokens,
            tok_per_s,
            cancelled,
            finish_reason,
            est_cost_usd,
            prompt_tokens: usage_prompt,
            completion_tokens: usage_comp,
            cached_tokens: usage_cached,
            cache_hit_pct,
            infer_tok_per_s: infer_m.decode_tok_per_s,
            infer_decode_ms: infer_m.decode_ms,
            infer_prefill_ms: infer_m.prefill_ms,
            think_tokens: infer_m.think_tokens,
            spec_drafted: infer_m.spec_drafted,
            spec_accepted: infer_m.spec_accepted,
            slab_hits: infer_m.slab_hits,
            slab_misses: infer_m.slab_misses,
        }))
    }

    async fn chat_completion_tor_stream(
        &self,
        url: &str,
        api_key: Option<&str>,
        body: &Value,
        events: Option<&mpsc::UnboundedSender<AgentEvent>>,
        _cancel: Option<&mut watch::Receiver<bool>>,
    ) -> Result<(ChatMessage, StreamStats)> {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        let t0 = Instant::now();
        let (socks_host, socks_port) = parse_tor_proxy_host_port();
        let socks_arg = format!("{socks_host}:{socks_port}");
        let mut cmd = tokio::process::Command::new("curl");
        cmd.args([
            "-sS",
            "--no-buffer",
            "--socks5-hostname",
            &socks_arg,
            "-X",
            "POST",
            url,
            "-H",
            "Content-Type: application/json",
            "-H",
            "Accept: text/event-stream",
            "-d",
            "@-",
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
        if let Some(key) = api_key
            && !key.trim().is_empty()
        {
            cmd.args(["-H", &format!("Authorization: Bearer {}", key.trim())]);
        }
        let mut child = cmd.spawn().context("spawning curl --socks5-hostname for Tor .onion")?;
        let body_bytes = serde_json::to_vec(body)?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&body_bytes).await?;
            stdin.shutdown().await?;
        }
        let stdout = child.stdout.take().context("curl stdout missing")?;
        let mut lines = BufReader::new(stdout).lines();
        let mut content_acc = String::new();
        let mut tool_acc: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut ttft_ms: Option<f64> = None;
        let mut stream_chars = 0usize;
        let mut finish_reason: Option<String> = None;
        let mut usage_prompt = 0usize;
        let mut usage_comp = 0usize;
        let mut usage_cached = 0usize;

        while let Some(line) = lines.next_line().await? {
            let tr = line.trim();
            if !tr.starts_with("data:") {
                continue;
            }
            let payload = tr[5..].trim();
            if payload == "[DONE]" {
                break;
            }
            let Ok(chunk) = serde_json::from_str::<Value>(payload) else { continue };
            let (up, uc, uca) = extract_usage_tokens(&chunk);
            if up > 0 || uc > 0 || uca > 0 {
                usage_prompt = usage_prompt.max(up);
                usage_comp = usage_comp.max(uc);
                usage_cached = usage_cached.max(uca);
            }
            let Some(choice) = chunk.get("choices").and_then(|c| c.as_array()).and_then(|a| a.first()) else {
                continue;
            };
            if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str())
                && !fr.is_empty()
            {
                finish_reason = Some(fr.to_string());
            }
            let Some(delta) = choice.get("delta") else { continue };
            if let Some(tok) = delta.get("content").and_then(|v| v.as_str()) && !tok.is_empty() {
                if ttft_ms.is_none() { ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0); }
                content_acc.push_str(tok);
                stream_chars += tok.len();
                if let Some(tx) = events { let _ = tx.send(AgentEvent::Token(tok.to_string())); }
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let entry = tool_acc.entry(idx).or_insert_with(|| (format!("call_{idx}"), String::new(), String::new()));
                    if let Some(id) = tc.get("id").and_then(|v| v.as_str()) && !id.is_empty() { entry.0 = id.to_string(); }
                    if let Some(fn_obj) = tc.get("function") {
                        if let Some(n) = fn_obj.get("name").and_then(|v| v.as_str()) { entry.1.push_str(n); }
                        if let Some(a) = fn_obj.get("arguments").and_then(|v| v.as_str()) { entry.2.push_str(a); }
                    }
                }
            }
        }
        let status = child.wait().await?;
        if !status.success() && content_acc.is_empty() && tool_acc.is_empty() {
            bail!("Tor curl request exited with {status}");
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let est_tokens = (stream_chars / 4).max(usize::from(stream_chars > 0));
        let tok_per_s = est_tokens as f64 / (elapsed_ms / 1000.0).max(0.001);
        let tcs: Vec<ToolCall> = tool_acc.into_values().filter(|(_, n, _)| !n.is_empty())
            .map(|(id, name, arguments)| ToolCall { id, call_type: "function".into(), function: ToolCallFn { name, arguments } })
            .collect();
        let msg = ChatMessage {
            role: "assistant".into(),
            content: if content_acc.is_empty() && !tcs.is_empty() { None } else { Some(Value::String(content_acc)) },
            tool_call_id: None,
            tool_calls: if tcs.is_empty() { None } else { Some(tcs) },
        };
        let unit = lookup_remote_model_price_per_m(&default_remote_cache_path(), "");
        let est_cost_usd = if usage_prompt > 0 || usage_comp > 0 {
            ((usage_prompt + usage_comp) as f64 / 1_000_000.0) * unit
        } else {
            (est_tokens as f64 / 1_000_000.0) * unit
        };
        let cache_hit_pct = if usage_prompt > 0 {
            (usage_cached as f64 * 100.0) / (usage_prompt as f64)
        } else {
            0.0
        };
        Ok((msg, StreamStats {
            ttft_ms: ttft_ms.unwrap_or(elapsed_ms),
            elapsed_ms,
            est_tokens,
            tok_per_s,
            cancelled: false,
            finish_reason,
            est_cost_usd,
            prompt_tokens: usage_prompt,
            completion_tokens: usage_comp,
            cached_tokens: usage_cached,
            cache_hit_pct,
            ..Default::default()
        }))
    }

    /// Generate TTS audio via NanoGPT `/audio/speech` and save to `out_path`.
    pub async fn cloud_tts(
        &self,
        text: &str,
        out_path: &Path,
        api_key: &str,
        vpn: VpnMode,
    ) -> Result<()> {
        let (ok, msg) = verify_vpn_guard(vpn);
        if !ok {
            bail!("VPN privacy guard blocked cloud_tts: {msg}");
        }
        let base = resolve_vpn_aware_base_url(vpn);
        let v1 = if base.ends_with("/v1") { base } else { format!("{base}/v1") };
        let resp = self
            .http
            .post(format!("{v1}/audio/speech"))
            .bearer_auth(api_key.trim())
            .json(&json!({ "model": "tts-1", "input": text, "voice": "alloy" }))
            .timeout(Duration::from_secs(30))
            .send()
            .await?;
        if !resp.status().is_success() {
            bail!("cloud_tts HTTP {}", resp.status());
        }
        let bytes = resp.bytes().await?;
        if let Some(p) = out_path.parent() { std::fs::create_dir_all(p)?; }
        std::fs::write(out_path, bytes)?;
        Ok(())
    }

    /// Probe llama-server (`:8080`), Ollama (`:11434`), and LM Studio (`:1234`) backends asynchronously.
    pub async fn probe_local_backends(&self, llama_url: &str) -> Vec<LocalBackendInfo> {
        let mut out = Vec::new();
        match self.probe_server_props(llama_url).await {
            Ok(p) => out.push(LocalBackendInfo {
                kind: "llama-server".into(),
                url: llama_url.to_string(),
                online: true,
                detail: format!("model={} slots={} ctx={}", p.model_alias, p.total_slots, p.n_ctx),
            }),
            Err(_) => out.push(LocalBackendInfo {
                kind: "llama-server".into(),
                url: llama_url.to_string(),
                online: false,
                detail: "offline".into(),
            }),
        }
        let ol = self.http.get("http://127.0.0.1:11434/api/tags").timeout(Duration::from_millis(450)).send().await;
        let (ol_ok, ol_det) = match ol {
            Ok(r) if r.status().is_success() => {
                let n = r.json::<Value>().await.ok().and_then(|v| v.get("models").and_then(|m| m.as_array()).map(|a| a.len())).unwrap_or(0);
                (true, format!("{n} model(s)"))
            }
            _ => (false, "offline".into()),
        };
        out.push(LocalBackendInfo { kind: "ollama".into(), url: "http://127.0.0.1:11434".into(), online: ol_ok, detail: ol_det });

        let lm = self.http.get("http://127.0.0.1:1234/v1/models").timeout(Duration::from_millis(450)).send().await;
        let (lm_ok, lm_det) = match lm {
            Ok(r) if r.status().is_success() => {
                let n = r.json::<Value>().await.ok().and_then(|v| v.get("data").and_then(|m| m.as_array()).map(|a| a.len())).unwrap_or(0);
                (true, format!("{n} model(s)"))
            }
            _ => (false, "offline".into()),
        };
        out.push(LocalBackendInfo { kind: "lm-studio".into(), url: "http://127.0.0.1:1234/v1".into(), online: lm_ok, detail: lm_det });
        out
    }

    /// Extended `/img` supporting `local:<prompt>` (`sd-cli`), `rmbg:<png>`, `layerize:<png>`,
    /// `skybox:<prompt>`, `sprite:<prompt>`, `tile:<prompt>`, `edit:<png> | <prompt>`, or NanoGPT.
    pub async fn generate_or_transform_image(
        &self,
        spec: &str,
        out_path: &Path,
        api_key: Option<&str>,
    ) -> Result<String> {
        let tr = spec.trim();
        if let Some(local_p) = tr.strip_prefix("local:").map(str::trim) {
            let out = tokio::process::Command::new("sd-cli")
                .args(["-p", local_p, "-o", &out_path.to_string_lossy()])
                .output()
                .await
                .context("spawning local `sd-cli`")?;
            if !out.status.success() {
                bail!("sd-cli failed: {}", String::from_utf8_lossy(&out.stderr).trim());
            }
            return Ok("local:sd-cli".into());
        }
        if let Some(src) = tr.strip_prefix("rmbg:").map(str::trim) {
            let out = tokio::process::Command::new("rembg")
                .args(["i", src, &out_path.to_string_lossy()])
                .output()
                .await;
            if let Ok(o) = out && o.status.success() {
                return Ok("rembg".into());
            }
            return layerize_png_rust(Path::new(src), out_path, true);
        }
        if let Some(src) = tr
            .strip_prefix("layerize:")
            .or_else(|| tr.strip_prefix("layerize "))
            .map(str::trim)
        {
            return layerize_png_rust(Path::new(src), out_path, false);
        }
        let key = api_key.filter(|k| !k.trim().is_empty()).context("NanoGPT API key required")?;
        let prompt = if let Some(tile_p) = tr.strip_prefix("tile:").map(str::trim) {
            format!("seamless repeating tileable game texture, orthogonal top-down, no borders: {tile_p}")
        } else if let Some(sky_p) = tr
            .strip_prefix("skybox:")
            .or_else(|| tr.strip_prefix("skybox "))
            .map(str::trim)
        {
            format!("360 degree equirectangular seamless HDRI skybox panorama, horizontal wrap continuous: {sky_p}")
        } else if let Some(spr_p) = tr
            .strip_prefix("sprite:")
            .or_else(|| tr.strip_prefix("sprite "))
            .map(str::trim)
        {
            format!("isolated clean 2D game sprite sheet character asset centered on flat neutral backdrop, crisp silhouette: {spr_p}")
        } else if let Some(edit_rest) = tr
            .strip_prefix("edit:")
            .or_else(|| tr.strip_prefix("edit "))
            .map(str::trim)
        {
            format!("edited image variation keeping structure: {edit_rest}")
        } else if let Some(gen_rest) = tr.strip_prefix("gen ").map(str::trim) {
            gen_rest.to_string()
        } else {
            tr.to_string()
        };
        self.generate_remote_image(&prompt, out_path, None, key).await
    }

    /// Probe live local `llama-server` `/props` (`total_slots`, `n_ctx`, `model_alias`).
    pub async fn probe_server_props(&self, base_url: &str) -> Result<LlamaServerProps> {
        let trimmed = base_url.trim_end_matches('/');
        let root = trimmed.strip_suffix("/v1").unwrap_or(trimmed);
        let resp = self
            .http
            .get(format!("{root}/props"))
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .context("GET /props")?;
        if !resp.status().is_success() {
            bail!("GET /props returned HTTP {}", resp.status());
        }
        let val: Value = resp.json().await?;
        Ok(parse_llama_server_props(&val))
    }

    /// Query NanoGPT subscription usage (`/api/subscription/v1/usage`) with VPN guard check.
    pub async fn fetch_subscription_usage(&self, api_key: &str, vpn: VpnMode) -> Result<Value> {
        let (ok, msg) = verify_vpn_guard(vpn);
        if !ok {
            bail!("VPN privacy guard blocked subscription query: {msg}");
        }
        let resp = self
            .http
            .get(NANOGPT_SUBSCRIPTION_USAGE_URL)
            .bearer_auth(api_key.trim())
            .header("x-api-key", api_key.trim())
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .context("GET /api/subscription/v1/usage")?;
        let st = resp.status();
        let val: Value = resp.json().await?;
        if !st.is_success() {
            bail!("subscription usage HTTP {st}: {val}");
        }
        Ok(val)
    }

    /// Scrape clean readable markdown/text from URLs via NanoGPT `/api/scrape-urls`.
    pub async fn scrape_urls(&self, urls: &[String], api_key: &str, vpn: VpnMode) -> Result<Value> {
        let (ok, msg) = verify_vpn_guard(vpn);
        if !ok {
            bail!("VPN privacy guard blocked scrape_urls: {msg}");
        }
        let base = resolve_vpn_aware_base_url(vpn);
        let root = base.strip_suffix("/v1").unwrap_or(&base);
        let resp = self
            .http
            .post(format!("{root}/scrape-urls"))
            .bearer_auth(api_key.trim())
            .header("x-api-key", api_key.trim())
            .json(&json!({ "urls": urls }))
            .timeout(Duration::from_secs(25))
            .send()
            .await?;
        let st = resp.status();
        let val: Value = resp.json().await?;
        if !st.is_success() {
            bail!("scrape-urls HTTP {st}: {val}");
        }
        Ok(val)
    }

    /// Rerank candidate documents via NanoGPT `/api/v1/rerank`.
    pub async fn rerank_docs(
        &self,
        query: &str,
        docs: &[String],
        model: Option<&str>,
        api_key: &str,
        vpn: VpnMode,
    ) -> Result<Value> {
        let (ok, msg) = verify_vpn_guard(vpn);
        if !ok {
            bail!("VPN privacy guard blocked rerank: {msg}");
        }
        let base = resolve_vpn_aware_base_url(vpn);
        let v1 = if base.ends_with("/v1") { base } else { format!("{base}/v1") };
        let resp = self
            .http
            .post(format!("{v1}/rerank"))
            .bearer_auth(api_key.trim())
            .json(&json!({
                "model": model.unwrap_or("BAAI/bge-reranker-v2-m3"),
                "query": query,
                "documents": docs,
                "top_n": docs.len().min(10)
            }))
            .timeout(Duration::from_secs(20))
            .send()
            .await?;
        let st = resp.status();
        let val: Value = resp.json().await?;
        if !st.is_success() {
            bail!("rerank HTTP {st}: {val}");
        }
        Ok(val)
    }

    /// Run strictly local-only memory & verified trajectory consolidation against `:8080`.
    pub async fn consolidate_local(
        &self,
        local_base_url: &str,
        model: &str,
        cwd: &Path,
        memory_db: &Path,
        traces_db: &Path,
        dry_run: bool,
    ) -> Result<ConsolidationReport> {
        validate_local_consolidation_url(local_base_url)?;
        let (trajectories, memories) = collect_consolidation_inputs(
            traces_db,
            memory_db,
            prom_core::DEFAULT_CONSOLIDATION_LIMIT,
        )?;
        let mut plan = ConsolidationPlan::default();
        let mut llm_called = false;
        let mut extra_notes = Vec::new();

        if !trajectories.is_empty() || memories.len() >= 2 {
            let prompt = build_consolidation_prompt(&trajectories, &memories);
            let ep = LlmEndpoint::local(local_base_url, model);
            let msgs = vec![
                ChatMessage::text(
                    "system",
                    "Respond ONLY with valid JSON matching lesson_candidates and memory_merges.",
                ),
                ChatMessage::text("user", prompt),
            ];
            match self.chat_completion(&ep, &msgs, &[]).await {
                Ok(reply) => {
                    llm_called = true;
                    let raw = reply
                        .content
                        .as_ref()
                        .and_then(|v| v.as_str())
                        .unwrap_or("{}");
                    match parse_consolidation_plan(raw) {
                        Ok(parsed) => plan = parsed,
                        Err(e) => extra_notes.push(format!("LLM JSON parse warning: {e}")),
                    }
                }
                Err(e) => {
                    if !dry_run && !trajectories.is_empty() {
                        bail!("local consolidation LLM unreachable at {local_base_url}: {e}");
                    }
                    extra_notes.push(format!(
                        "local LLM unavailable ({e}); ran deterministic duplicate analysis only"
                    ));
                }
            }
        } else {
            extra_notes.push("nothing new to consolidate".to_string());
        }

        let mut report = apply_consolidation_plan(
            memory_db,
            cwd,
            &trajectories,
            &memories,
            &plan,
            dry_run,
            llm_called,
        )?;
        report.notes.extend(extra_notes);
        Ok(report)
    }
}
