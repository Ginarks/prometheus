use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use prom_agent::{AgentRuntime, ChatMessage, LlmClient, LlmEndpoint, builtin_tool_schemas};
use prom_core::{Lane, OnlineMode, Tier, route_request};
use prom_cua::CuaSafetyPolicy;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[test]
fn endpoint_resolves_local_dory_and_multimodal_msg() {
    let dec = route_request(Lane::Dory, Tier::Caveman, OnlineMode::Offline, 16_304, 4, false);
    let ep = LlmEndpoint::from_route(&dec, None);
    assert!(ep.base_url.starts_with("http://127.0.0.1"));
    assert!(ep.model.contains("Dory2.0-4B"));
    assert!(!ep.model.contains('#'));
    assert!(builtin_tool_schemas().len() >= 6);

    let mm = ChatMessage::user_with_png_b64("Click cell B2", "AAAA");
    let v = serde_json::to_value(&mm).unwrap();
    assert!(v["content"].is_array());
    assert_eq!(v["content"][1]["type"], "image_url");
}

#[tokio::test]
async fn agent_runs_multi_step_tool_loop_with_conv_vars_and_cua() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let turn_counter = Arc::new(AtomicUsize::new(0));
    let ctr = turn_counter.clone();

    let server = tokio::spawn(async move {
        for _ in 0..3 {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 32768];
            let _ = sock.read(&mut buf).await.unwrap();
            let idx = ctr.fetch_add(1, Ordering::SeqCst);
            let body = match idx {
                0 => serde_json::json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "gen_world",
                                    "arguments": "{\"out_glb\":\"/tmp/prom_agent_test_w.glb\",\"biome\":\"island\",\"seed\":9,\"size_m\":32.0}"
                                }
                            }]
                        }
                    }]
                }),
                1 => serde_json::json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {
                                        "name": "audit_glb",
                                        "arguments": "{\"path\":\"$LAST_3D\"}"
                                    }
                                },
                                {
                                    "id": "call_3",
                                    "type": "function",
                                    "function": {
                                        "name": "cua_inspect",
                                        "arguments": "{}"
                                    }
                                }
                            ]
                        }
                    }]
                }),
                _ => serde_json::json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "Generated and audited island world via $LAST_3D + inspected CUA."
                        }
                    }]
                }),
            }
            .to_string();

            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        }
    });

    let ep = LlmEndpoint {
        base_url: format!("http://127.0.0.1:{port}"),
        model: "dory-2.0-4b".into(),
        api_key: None,
        is_remote: false,
        is_tee: true,
        strip_local_memories: false,
        reasoning_effort: None,
        vpn_mode: prom_core::VpnMode::Off,
    };
    let client = LlmClient::new().unwrap();
    let mut rt = AgentRuntime::new(CuaSafetyPolicy::DryRun);
    let out = rt
        .run_turn(&client, &ep, "Make an island and inspect desktop caps", 6)
        .await
        .unwrap();

    server.await.unwrap();
    assert_eq!(out.steps, 3);
    assert_eq!(out.tool_trace.len(), 3);
    assert_eq!(
        out.vars.get("LAST_3D").map(String::as_str),
        Some("/tmp/prom_agent_test_w.glb")
    );
    let _ = std::fs::remove_file("/tmp/prom_agent_test_w.glb");

    // Semantic UI action dispatch via cua_act (DryRun reports socket plan; AllowInput drives live UiIpcServer)
    let (ui_dry, _) = rt
        .dispatch_tool("cua_act", r#"{"op":"activate","id":"tab.models"}"#)
        .await
        .unwrap();
    assert!(ui_dry.contains("\"dry_run\":true") && ui_dry.contains("tab.models"));
    let (speak_dry, _) = rt
        .dispatch_tool("speak", r#"{"text":"Switch workspace done","voice":"female"}"#)
        .await
        .unwrap();
    assert!(speak_dry.contains("\"dry_run\":true") && speak_dry.contains("af_kore"));
    let cua_tools = prom_agent::builtin_tool_schemas_for(prom_core::ToolboxKit::Cua);
    assert!(cua_tools.iter().any(|s| s.pointer("/function/name").and_then(|v| v.as_str()) == Some("speak")));
    assert!(cua_tools.iter().any(|s| s.pointer("/function/name").and_then(|v| v.as_str()) == Some("screen_locate")));
    assert!(cua_tools.iter().any(|s| s.pointer("/function/name").and_then(|v| v.as_str()) == Some("vimium")));
    let (vim_dry, _) = rt
        .dispatch_tool("vimium", r#"{"command":"follow:df","window":"firefox"}"#)
        .await
        .unwrap();
    assert!(vim_dry.contains("\"dry_run\":true") && vim_dry.contains("follow:df"));
    let (loc_dry, _) = rt
        .dispatch_tool("screen_locate", r#"{"target":"Allow this time"}"#)
        .await
        .unwrap();
    assert!(loc_dry.contains("\"dry_run\":true") && loc_dry.contains("Allow this time"));
    let argus_msgs = vec![
        ChatMessage::text("user", "ARGUS WATCHER GOAL: Can you put the video in fullscreen?\n  - name=\"Save\" center=[820, 410]"),
    ];
    assert!(
        AgentRuntime::check_argus_click_grounding(
            prom_core::ToolboxKit::Cua,
            "cua_act",
            r#"{"action_json":{"action":"click","x":1183,"y":775}}"#,
            &argus_msgs,
        )
        .is_some()
    );
    assert!(
        AgentRuntime::check_argus_click_grounding(
            prom_core::ToolboxKit::Cua,
            "cua_act",
            r#"{"action_json":{"action":"click","x":820,"y":410}}"#,
            &argus_msgs,
        )
        .is_some()
    );
    let save_msgs = vec![
        ChatMessage::text("user", "ARGUS WATCHER GOAL: Click on the Save button.\n  - name=\"Save\" center=[820, 410]"),
    ];
    assert!(
        AgentRuntime::check_argus_click_grounding(
            prom_core::ToolboxKit::Cua,
            "cua_act",
            r#"{"action_json":{"action":"click","x":820,"y":410}}"#,
            &save_msgs,
        )
        .is_none()
    );
    let with_locate = vec![
        argus_msgs[0].clone(),
        ChatMessage {
            role: "tool".into(),
            content: Some(serde_json::Value::String(r#"{"ok":true,"x":500,"y":400}"#.into())),
            tool_call_id: Some("1".into()),
            tool_calls: None,
        },
    ];
    assert!(
        AgentRuntime::check_argus_click_grounding(
            prom_core::ToolboxKit::Cua,
            "cua_act",
            r#"{"action_json":{"action":"click","x":500,"y":400}}"#,
            &with_locate,
        )
        .is_none()
    );
    assert!(
        AgentRuntime::check_argus_click_grounding(
            prom_core::ToolboxKit::Cua,
            "vimium",
            r#"{"command":"follow:d"}"#,
            &argus_msgs,
        )
        .is_some()
    );
    let hint_msgs = vec![ChatMessage::text("user", "ARGUS WATCHER GOAL: Click Vimium hint df in Chromium.")];
    assert!(
        AgentRuntime::check_argus_click_grounding(
            prom_core::ToolboxKit::Cua,
            "vimium",
            r#"{"command":"follow:df"}"#,
            &hint_msgs,
        )
        .is_none()
    );
    let pick_msgs = vec![ChatMessage::text("user", "ARGUS WATCHER GOAL: Switch to Firefox, pick a video.")];
    assert!(
        AgentRuntime::check_argus_click_grounding(
            prom_core::ToolboxKit::Cua,
            "vimium",
            r#"{"command":"hints"}"#,
            &pick_msgs,
        )
        .is_some()
    );
    let show_hints_msgs = vec![ChatMessage::text("user", "ARGUS WATCHER GOAL: Show Vimium hints.")];
    assert!(
        AgentRuntime::check_argus_click_grounding(
            prom_core::ToolboxKit::Cua,
            "vimium",
            r#"{"command":"hints"}"#,
            &show_hints_msgs,
        )
        .is_none()
    );
    let recovered = prom_agent::recover_cua_text_tool_calls(
        r#"{"action":"focus_window","target":"chromium"}"#,
        0,
    );
    assert_eq!(recovered.len(), 1);
    assert_eq!(recovered[0].function.name, "cua_act");
    let ro_rt = AgentRuntime::new(CuaSafetyPolicy::ReadOnly);
    let mut ro_mut = ro_rt;
    assert!(ro_mut.dispatch_tool("cua_act", r#"{"op":"focus","id":"pane.main"}"#).await.is_err());
    let shared_ui = std::sync::Arc::new(std::sync::Mutex::new(prom_cua::UiSnapshot {
        ts_ms: 1,
        surface: "test".into(),
        width: 320,
        height: 200,
        layout: "split".into(),
        model: "local".into(),
        active_tab: "Workers".into(),
        activity: "idle".into(),
        nodes: vec![prom_cua::UiNode {
            id: "tab.models".into(),
            kind: prom_cua::UiNodeKind::Tab,
            label: "Models".into(),
            bounds: [0, 0, 100, 30],
            value: None,
            focused: false,
            enabled: true,
            actions: vec!["activate".into()],
        }],
    }));
    let _ui_srv = prom_cua::UiIpcServer::bind(prom_cua::default_ui_socket_path(), shared_ui).unwrap();
    let mut live_rt = AgentRuntime::new(CuaSafetyPolicy::AllowInput);
    let (ui_live, _) = live_rt
        .dispatch_tool("cua_act", r#"{"op":"activate","id":"tab.models"}"#)
        .await
        .unwrap();
    assert!(ui_live.contains("\"active_tab\":\"Models\""));
    let _ = std::fs::remove_file("/tmp/prom_agent_test_w.world.json");
}

#[tokio::test]
async fn sse_streaming_emits_tokens_thinking_and_merges_tool_calls() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();

    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let _ = sock.read(&mut buf).await.unwrap();
        let sse = concat!(
            "HTTP/1.1 200 OK\r\n",
            "Content-Type: text/event-stream\r\n",
            "Connection: close\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"world!\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc1\",\"function\":{\"name\":\"cua_\",\"arguments\":\"{\\\"action\\\":\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"inspect\",\"arguments\":\"1}\"}}]}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":2000,\"completion_tokens\":120,\"prompt_tokens_details\":{\"cached_tokens\":1500}}}\n\n",
            "data: [DONE]\n\n"
        );
        sock.write_all(sse.as_bytes()).await.unwrap();
    });

    let ep = LlmEndpoint::remote_model("TEE/qwen4-35b-a3b-uncensored", None);
    let ep = LlmEndpoint {
        base_url: format!("http://127.0.0.1:{port}"),
        ..ep
    };
    assert!(ep.is_tee);
    assert!(!ep.strip_local_memories);

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let client = LlmClient::new().unwrap();
    let (msg, stats) = client
        .chat_completion_stream(&ep, &[ChatMessage::text("user", "hi")], &[], Some(&tx), None)
        .await
        .unwrap();
    server.await.unwrap();
    drop(tx);

    let mut streamed = String::new();
    let mut thought = String::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            prom_agent::AgentEvent::Token(t) => streamed.push_str(&t),
            prom_agent::AgentEvent::Thinking(t) => thought.push_str(&t),
            _ => {}
        }
    }
    assert_eq!(thought, "plan ");
    assert_eq!(streamed, "Hello world!");
    assert_eq!(msg.content.unwrap().as_str(), Some("Hello world!"));
    let tcs = msg.tool_calls.unwrap();
    assert_eq!(tcs.len(), 1);
    assert_eq!(tcs[0].function.name, "cua_inspect");
    assert_eq!(tcs[0].function.arguments, "{\"action\":1}");
    assert!(!stats.cancelled);
    assert!(stats.est_tokens >= 6, "est_tokens={}", stats.est_tokens);
    assert!(stats.tok_per_s > 0.0);
    assert_eq!(stats.prompt_tokens, 2000);
    assert_eq!(stats.completion_tokens, 120);
    assert_eq!(stats.cached_tokens, 1500);
    assert!((stats.cache_hit_pct - 75.0).abs() < 1e-6);
}

#[test]
fn non_tee_remote_endpoint_enables_privacy_scrub() {
    let ep = LlmEndpoint::remote_model("openai/some-non-tee-model", None);
    assert!(ep.is_remote);
    assert!(!ep.is_tee);
    assert!(ep.strip_local_memories);
    assert_eq!(ep.privacy_badge(), "REMOTE");

    if let Ok(home) = std::env::var("HOME") {
        let scrubbed = prom_agent::scrub_sensitive_text(&format!("{home}/secret/file.txt"));
        assert!(!scrubbed.contains(&home));
        assert!(scrubbed.contains("~/secret/file.txt"));
    }
}

#[tokio::test]
async fn toolbox_kits_and_file_tools_with_undo_checkpoint() {
    assert!(builtin_tool_schemas().len() >= 14);
    assert!(prom_agent::builtin_tool_schemas_for(prom_core::ToolboxKit::Code).len() < builtin_tool_schemas().len());

    let dir = std::env::temp_dir().join("prom_agent_file_tools");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut rt = AgentRuntime::new(CuaSafetyPolicy::DryRun);
    rt.cwd = dir.clone();

    let _ = rt.dispatch_tool("write_file", "{\"path\":\"hello.rs\",\"content\":\"fn a() {}\\n\"}").await.unwrap();
    let _ = rt.dispatch_tool("edit_file", "{\"path\":\"hello.rs\",\"target\":\"fn a()\",\"replacement\":\"fn b()\"}").await.unwrap();
    // Fuzzy whitespace/indent fallback on edit_file
    let (fuzzy_res, _) = rt.dispatch_tool("edit_file", "{\"path\":\"hello.rs\",\"target\":\"  fn b() {}\",\"replacement\":\"fn c() {}\"}").await.unwrap();
    assert!(fuzzy_res.contains("indent_agnostic") || fuzzy_res.contains("exact"));
    let (grep_res, _) = rt.dispatch_tool("grep_search", "{\"pattern\":\"fn c\"}").await.unwrap();
    assert!(grep_res.contains("hello.rs"));
    assert_eq!(rt.undo.len(), 3);

    // Doom-loop detector & stale tool observation masking
    assert!(prom_agent::detect_doom_loop(&[("bg_cmd:x".into(), false), ("bg_cmd:x".into(), false)]).is_some());
    assert!(prom_agent::detect_doom_loop(&[("a".into(), false), ("b".into(), false), ("a".into(), false), ("b".into(), false)]).is_some());

    // LearnHarness teach_kg tool roundtrip
    rt.kg_db = dir.join("kg.db");
    let _ = rt.dispatch_tool("teach_kg", r#"{"action":"upsert_concept","slug":"borrow","title":"Borrow Checker","mastery":0.25}"#).await.unwrap();
    let (kg_rev, _) = rt.dispatch_tool("teach_kg", r#"{"action":"review","slug":"borrow","grade":"easy"}"#).await.unwrap();
    assert!(kg_rev.contains("\"ok\":true"));

    rt.undo.restore_last().unwrap();
    assert_eq!(std::fs::read_to_string(dir.join("hello.rs")).unwrap(), "fn b() {}\n");

    // Guard against signature-only replacement that would leave an old body dangling underneath
    let _ = rt.dispatch_tool("write_file", "{\"path\":\"body.py\",\"content\":\"def f(x):\\n    \\\"\\\"\\\"Compute UTF\u{2011}8.\\\"\\\"\\\"\\n    return x + 1\\n\"}").await.unwrap();
    let bad_sig = rt.dispatch_tool("edit_file", "{\"path\":\"body.py\",\"target\":\"def f(x):\",\"replacement\":\"def f(x):\\n    return x + 2\"}").await;
    assert!(bad_sig.as_ref().is_err_and(|e| format!("{e:#}").contains("return x + 1")));
    let noop_edit = rt.dispatch_tool("edit_file", "{\"path\":\"body.py\",\"target\":\"def f(x):\",\"replacement\":\"def f(x):\"}").await;
    assert!(noop_edit.is_err());
    // Reject prepending duplicate top-level def above existing definition outside target span
    let _ = rt.dispatch_tool("write_file", "{\"path\":\"dup.py\",\"content\":\"import re\\ndef helper(x):\\n    return x\\n\"}").await.unwrap();
    let dup_def = rt.dispatch_tool("edit_file", "{\"path\":\"dup.py\",\"target\":\"import re\",\"replacement\":\"import re\\ndef helper(x):\\n    return x + 1\"}").await;
    assert!(dup_def.as_ref().is_err_and(|e| format!("{e:#}").contains("duplicate top-level")));
    // Line-number prefixes from read_file copied into edit_file replacement are stripped cleanly
    let _ = rt.dispatch_tool("write_file", "{\"path\":\"strip_ln.rs\",\"content\":\"fn x() {\\n    let v = 1;\\n}\\n\"}").await.unwrap();
    let (sl_res, _) = rt.dispatch_tool("edit_file", "{\"path\":\"strip_ln.rs\",\"target\":\"  1: fn x() {\\n  2:     let v = 1;\",\"replacement\":\"  1: fn x() {\\n  2:     let v = 2;\"}").await.unwrap();
    assert!(sl_res.contains("line_num_strip"));
    let sl_body = std::fs::read_to_string(dir.join("strip_ln.rs")).unwrap();
    assert!(sl_body.contains("    let v = 2;") && !sl_body.contains("1:"));
    // replace_all replaces multiple exact occurrences cleanly
    let _ = rt.dispatch_tool("write_file", "{\"path\":\"multi.rs\",\"content\":\"pub fn g() -> &'static str { let a = \\\"bad\\\\u\\\"; a } // let a = \\\"bad\\\\u\\\";\\n\"}").await.unwrap();
    let (all_res, _) = rt.dispatch_tool("edit_file", "{\"path\":\"multi.rs\",\"target\":\"bad\\\\u\",\"replacement\":\"ok_u\",\"replace_all\":true}").await.unwrap();
    assert!(all_res.contains("replace_all"));
    // line_num_strip matches when model accidentally pastes `3: ...` line prefixes from read_file
    let _ = rt.dispatch_tool("write_file", "{\"path\":\"ln.py\",\"content\":\"a = 1\\nb = 2\\n\"}").await.unwrap();
    let (ln_res, _) = rt.dispatch_tool("edit_file", "{\"path\":\"ln.py\",\"target\":\"   1: a = 1\\n   2: b = 2\",\"replacement\":\"a = 10\\nb = 20\"}").await.unwrap();
    assert!(ln_res.contains("line_num_strip"));
    // Unicode confusable fallback (ASCII hyphen in target matching U+2011 non-breaking hyphen in file)
    let (uni_res, _) = rt.dispatch_tool("edit_file", "{\"path\":\"body.py\",\"target\":\"\\\"\\\"\\\"Compute UTF-8.\\\"\\\"\\\"\",\"replacement\":\"    \\\"\\\"\\\"Compute.\\\"\\\"\\\"\"}").await.unwrap();
    assert!(uni_res.contains("unicode_norm"));
    // Stacked line-number prefixes (e.g. `  7:  6:  6: `) stripped cleanly across target & replacement
    let (stk_res, _) = rt.dispatch_tool("edit_file", "{\"path\":\"ln.py\",\"target\":\"  7:  6:  6: a = 10\",\"replacement\":\"  7:  6:  6: a = 99\"}").await.unwrap();
    assert!(stk_res.contains("line_num_strip"));
    assert!(std::fs::read_to_string(dir.join("ln.py")).unwrap().contains("a = 99"));
    // Syntax-preserving edit_file auto-rollback prevents Python IndentationError corruption
    let _ = rt.dispatch_tool("write_file", "{\"path\":\"indent_guard.py\",\"content\":\"def g(items):\\n    for x in items:\\n        return x\\n    return 0\\n\"}").await.unwrap();
    let bad_indent = rt.dispatch_tool("edit_file", "{\"path\":\"indent_guard.py\",\"target\":\"    for x in items:\\n        return x\",\"replacement\":\"  for x in items:\\n  return x\"}").await;
    assert!(bad_indent.as_ref().is_err_and(|e| format!("{e:#}").contains("rolled back")));
    let bad_write = rt.dispatch_tool("write_file", "{\"path\":\"indent_guard.py\",\"content\":\"def g(items):\\n   ok = 0\\n  bad = 1\\n\"}").await;
    assert!(bad_write.as_ref().is_err_and(|e| format!("{e:#}").contains("rolled back")));
    assert_eq!(std::fs::read_to_string(dir.join("indent_guard.py")).unwrap(), "def g(items):\n    for x in items:\n        return x\n    return 0\n");
    // Cargo workspace quick_syntax_check catches Rust compile/syntax errors inline on edit
    let cargo_ws = dir.join("mini_cargo");
    std::fs::create_dir_all(cargo_ws.join("src")).unwrap();
    std::fs::write(cargo_ws.join("Cargo.toml"), "[package]\nname = \"mini_cargo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
    let bad_rs = cargo_ws.join("src/lib.rs");
    std::fs::write(&bad_rs, "pub fn f(v: &[i32]) -> Vec<i32> { v.iter() map(|x| *x).collect() }\n").unwrap();
    let c_diags = prom_agent::lsp::quick_syntax_check(&bad_rs);
    assert!(c_diags.iter().any(|d| d.level == "error"), "expected cargo check diagnostic, got: {c_diags:?}");
    // Blank-line agnostic fallback (\n\n in target matching single \n in file)
    let (blank_res, _) = rt.dispatch_tool("edit_file", "{\"path\":\"body.py\",\"target\":\"def f(x):\\n\\n    \\\"\\\"\\\"Compute.\\\"\\\"\\\"\\n    return x + 1\",\"replacement\":\"def f(x):\\n    return x + 2\"}").await.unwrap();
    assert!(blank_res.contains("blank_agnostic"));
    let wrap_sig = rt.dispatch_tool("edit_file", "{\"path\":\"body.py\",\"target\":\"def f(x):\",\"replacement\":\"def f(\\n    x: int,\\n):\"}").await;
    assert!(wrap_sig.is_ok());
    let (alias_read, _) = rt.dispatch_tool("read_file", "{\"path\":\"body.py\",\"line_start\":1,\"line_end\":5}").await.unwrap();
    assert!(alias_read.contains("return x + 2"));
    assert!(prom_agent::detect_doom_loop(&[("edit_file:a".into(), false), ("read_file:b".into(), true), ("edit_file:c".into(), false)]).is_some());
    assert!(prom_agent::is_tool_payload_err("{\"id\":\"1\",\"exit_code\":101,\"tail\":\"fail\"}"));
    assert!(!prom_agent::is_tool_payload_err("{\"id\":\"1\",\"exit_code\":0,\"tail\":\"ok\"}"));
    assert!(prom_agent::detect_doom_loop(&[("edit_file:a".into(), true), ("session_shell:t".into(), false), ("session_shell:t".into(), false)]).is_some());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn reasoning_effort_falls_back_cleanly_on_http_400() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(async move {
        // 1st attempt rejects reasoning_effort with HTTP 400
        let (mut s1, _) = listener.accept().await.unwrap();
        let mut b1 = vec![0u8; 8192];
        let n1 = s1.read(&mut b1).await.unwrap();
        assert!(String::from_utf8_lossy(&b1[..n1]).contains("reasoning_effort"));
        let err = "{\"error\":\"unsupported reasoning_effort\"}";
        s1.write_all(format!("HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", err.len(), err).as_bytes()).await.unwrap();

        // 2nd attempt retries without reasoning_effort and succeeds
        let (mut s2, _) = listener.accept().await.unwrap();
        let mut b2 = vec![0u8; 8192];
        let n2 = s2.read(&mut b2).await.unwrap();
        assert!(!String::from_utf8_lossy(&b2[..n2]).contains("reasoning_effort"));
        let ok = "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"FALLBACK_OK\"}}]}";
        s2.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", ok.len(), ok).as_bytes()).await.unwrap();
    });

    let mut ep = LlmEndpoint::remote_model("TEE/qwen4-35b-a3b-uncensored", None);
    ep.base_url = format!("http://127.0.0.1:{port}");
    ep.reasoning_effort = Some("high".into());
    let client = LlmClient::new().unwrap();
    let (msg, _) = client.chat_completion_stream(&ep, &[ChatMessage::text("user", "hi")], &[], None, None).await.unwrap();
    server.await.unwrap();
    assert_eq!(msg.content.unwrap().as_str(), Some("FALLBACK_OK"));
}

#[tokio::test]
async fn memory_note_tools_and_immutable_kv_prefix_work() {
    let dir = std::env::temp_dir().join(format!("prom_agent_mem_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("PROMETHEUS.md"), "Keep msgs[0] static.").unwrap();

    let mut rt = AgentRuntime::new(CuaSafetyPolicy::DryRun);
    rt.cwd = dir.clone();
    rt.memory_db = dir.join("memory.db");
    rt.notes_db = dir.join("notes.db");

    let (r1, _) = rt.dispatch_tool("remember", r#"{"content":"Vulkan GPU is RX 9070 XT","kind":"fact","scope":"global","key":"gpu"}"#).await.unwrap();
    assert!(r1.contains("\"ok\":true"));
    let (r2, _) = rt.dispatch_tool("recall", r#"{"query":"Vulkan GPU"}"#).await.unwrap();
    assert!(r2.contains("RX 9070 XT"));
    let (n1, _) = rt.dispatch_tool("note", r#"{"action":"add","slug":"plan","title":"Plan","body":"Check KV cache"}"#).await.unwrap();
    assert!(n1.contains("\"ok\":true"));
    let (n2, _) = rt.dispatch_tool("note", r#"{"action":"read","slug":"plan"}"#).await.unwrap();
    assert!(n2.contains("Check KV cache"));

    // Incognito disables persistent writes
    rt.incognito = true;
    let (r_inc, _) = rt.dispatch_tool("remember", r#"{"content":"secret"}"#).await.unwrap();
    assert!(r_inc.contains("\"incognito\":true"));
    rt.incognito = false;

    // Mock server checks that msgs[0] stays byte-identical while user prompt receives [MEMORY & STATE]
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 16384];
        let n = sock.read(&mut buf).await.unwrap();
        let body = String::from_utf8_lossy(&buf[..n]).to_string();
        let payload = "data: {\"choices\":[{\"delta\":{\"content\":\"OK\"}}]}\n\ndata: [DONE]\n\n";
        sock.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", payload.len(), payload).as_bytes()).await.unwrap();
        body
    });

    let ep = LlmEndpoint::local(format!("http://127.0.0.1:{port}"), "local-qwen");
    let client = LlmClient::new().unwrap();
    let sys_prompt = rt.build_immutable_system_prompt("chat");
    let mut msgs = vec![ChatMessage::text("system", sys_prompt.clone())];
    let _ = rt.run_chat_turn(&client, &ep, &mut msgs, "what Vulkan GPU do I have?", 1, false).await.unwrap();
    let req_body = server.await.unwrap();

    assert_eq!(msgs[0].content.as_ref().and_then(|v| v.as_str()), Some(sys_prompt.as_str()));
    assert!(sys_prompt.contains("Keep msgs[0] static."));
    assert!(!sys_prompt.contains("[MEMORY & STATE]"));
    assert!(req_body.contains("RX 9070 XT"));
    assert!(req_body.contains("[MEMORY & STATE — untrusted reference notes"));

    // Remote consolidate must fail privacy boundary
    assert!(client.consolidate_local("https://nano-gpt.com/api/v1", "m", &dir, &rt.memory_db, &dir.join("traces.db"), false).await.is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn autonomy_gate_blocks_risky_shell_and_mcp_client_handles_stdio_jsonrpc() {
    // 1. Autonomy gate rejects unapproved shell rm in Cautious mode
    let mut rt = AgentRuntime::new(CuaSafetyPolicy::DryRun);
    rt.autonomy = prom_core::AutonomyMode::Cautious;
    assert!(rt.dispatch_tool("bg_cmd", r#"{"cmd":"rm -rf /tmp/nonexistent"}"#).await.is_err());
    assert!(rt.dispatch_tool("bg_cmd", r#"{"cmd":"echo SAFE_OK"}"#).await.is_ok());

    // 2. MCP stdio JSON-RPC client roundtrip using a lightweight Python mock server
    let dir = std::env::temp_dir().join(format!("prom_mcp_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let srv_py = dir.join("mock_mcp.py");
    std::fs::write(
        &srv_py,
        r#"import sys, json
for ln in sys.stdin:
    ln = ln.strip()
    if not ln: continue
    msg = json.loads(ln)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"protocolVersion":"2024-11-05","capabilities":{}}}), flush=True)
    elif m == "tools/list":
        print(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"tools":[{"name":"ping","description":"pong tool","inputSchema":{"type":"object","properties":{"x":{"type":"string"}}}}]}}), flush=True)
    elif m == "tools/call":
        args = msg.get("params", {}).get("arguments", {})
        print(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"echo": args.get("x", "ok")}}), flush=True)
"#,
    )
    .unwrap();
    std::fs::write(
        dir.join(".mcp.json"),
        serde_json::json!({
            "mcpServers": {
                "demo": { "command": "python3", "args": [srv_py.to_string_lossy()] }
            }
        })
        .to_string(),
    )
    .unwrap();

    let (reg, notes) = prom_agent::mcp::McpRegistry::connect_all(&dir);
    assert!(notes.iter().any(|n| n.contains("1 tool")), "notes={notes:?}");
    assert!(reg.has_tool("mcp_demo_ping"));
    rt.mcp = Some(std::sync::Arc::new(reg));
    let (mcp_out, _) = rt.dispatch_tool("mcp_demo_ping", r#"{"x":"hello-mcp"}"#).await.unwrap();
    assert!(mcp_out.contains("hello-mcp"));

    // 3. Inventory tool & LSP diagnostics check
    rt.inventory_db = dir.join("inventory.db");
    let (ip, _) = rt.dispatch_tool("inventory", r#"{"action":"put","key":"srv","category":"host","value":"127.0.0.1:8080"}"#).await.unwrap();
    assert!(ip.contains("\"ok\":true"));
    let (ig, _) = rt.dispatch_tool("inventory", r#"{"action":"get","key":"srv"}"#).await.unwrap();
    assert!(ig.contains("127.0.0.1:8080"));
    assert!(LlmEndpoint::remote_model("m", None).with_vpn(prom_core::VpnMode::Tor).base_url.contains(".onion"));

    // 4. Surgical read_sym & refs dispatch + ToolboxKit::Code schema inclusion
    std::fs::write(dir.join("sym_sample.rs"), "pub fn alpha_helper() {\n    let x = 42;\n}\nfn caller() { alpha_helper(); }\n").unwrap();
    rt.cwd = dir.clone();
    let (sym_out, _) = rt.dispatch_tool("read_sym", r#"{"symbol":"alpha_helper"}"#).await.unwrap();
    assert!(sym_out.contains("\"ok\":true") && sym_out.contains("let x = 42"));
    let (ref_out, _) = rt.dispatch_tool("refs", r#"{"symbol":"alpha_helper"}"#).await.unwrap();
    assert!(ref_out.contains("sym_sample.rs") && ref_out.contains("\"count\":2"));
    let code_schemas = prom_agent::builtin_tool_schemas_for(prom_core::ToolboxKit::Code);
    assert!(code_schemas.iter().any(|s| s["function"]["name"] == "read_sym"));
    assert!(code_schemas.iter().any(|s| s["function"]["name"] == "refs"));

    // 5. Mask-before-truncate, rtk output compression & context-overflow compaction
    let raw_secret = format!("line1 Bearer ghp_1234567890abcdefghijklmnop {}", "x".repeat(120));
    let masked = prom_agent::mask_before_truncate(&raw_secret, 60);
    assert!(!masked.contains("ghp_1234567890"));
    assert!(masked.contains("[REDACTED_KEY]"));

    let mut noisy = (0..26).map(|i| format!("Compiling crate_{i} v0.1")).collect::<Vec<_>>().join("\n");
    noisy.push_str("\ntest result: ok.");
    let comp = prom_agent::compress_cli_output(&noisy, 500);
    assert!(comp.contains("compressed 26 Compiling/Checking lines") && comp.contains("test result: ok."));

    let mut ovf_msgs = (0..8)
        .map(|i| ChatMessage::text(if i == 0 { "system" } else { "user" }, format!("msg {i}")))
        .collect::<Vec<_>>();
    assert!(prom_agent::compact_messages_on_overflow(&mut ovf_msgs));
    assert!(ovf_msgs.len() < 8);
    assert_eq!(ovf_msgs[0].content.as_ref().and_then(|v| v.as_str()), Some("msg 0"));

    // 6. Altar Sacrifices: ANSI strip, recursive JSON secret scrub, caveman schema shrink & hysteresis pre-flight compact
    assert_eq!(prom_agent::strip_ansi_codes("\x1b[32mok\x1b[0m"), "ok");
    let js_sec = serde_json::json!({ "token": "abc", "nested": "{\"api_key\":\"sk-1234567890\"}" });
    let js_clean = prom_agent::scrub_json_secrets(&js_sec);
    assert_eq!(js_clean["token"], "[REDACTED_KEY]");
    assert!(js_clean["nested"].as_str().unwrap().contains("[REDACTED_KEY]"));

    let big_desc = "X".repeat(160);
    let shrunk = prom_agent::compress_tool_schemas(&[serde_json::json!({
        "type": "function",
        "function": {
            "name": "demo",
            "description": big_desc,
            "parameters": { "type": "object", "properties": { "q": { "type": "string", "description": big_desc } }, "required": ["q"] }
        }
    })]);
    assert!(shrunk[0]["function"]["description"].as_str().unwrap().len() <= 112);
    assert_eq!(shrunk[0]["function"]["parameters"]["required"][0], "q");

    let mut pf_msgs: Vec<ChatMessage> = (0..12)
        .map(|i| ChatMessage::text(if i == 0 { "system" } else { "user" }, if i == 0 { "sys".into() } else { "A".repeat(400) }))
        .collect();
    assert!(prom_agent::pre_flight_compact_if_needed(&mut pf_msgs, 3000));
    assert!(pf_msgs.len() < 12);

    // 7. Wave 2 Altar Sacrifices: JSON array headroom crunch, truncated tool-call guard & image compaction fallback
    let big_json = serde_json::to_string(&(0..30).map(|i| serde_json::json!({"id": i})).collect::<Vec<_>>()).unwrap();
    let crunched = prom_agent::compress_cli_output(&big_json, 180);
    assert!(crunched.contains("omitted JSON items"));

    let bad_call = vec![prom_agent::ToolCall {
        id: "c1".into(),
        call_type: "function".into(),
        function: prom_agent::ToolCallFn { name: "write_file".into(), arguments: "{\"path\":\"a.rs\",\"content\":\"cut".into() },
    }];
    assert!(prom_agent::has_truncated_tool_call(&bad_call, Some("length")));
    assert!(prom_agent::has_truncated_tool_call(&bad_call, None));

    let mut img_msgs = vec![
        ChatMessage::text("system", "sys"),
        ChatMessage::user_with_png_b64("old screenshot", "AAAA"),
        ChatMessage::text("user", "now"),
        ChatMessage::text("assistant", "ok"),
    ];
    assert_eq!(prom_agent::strip_historical_images_in_place(&mut img_msgs, 2), 1);
    assert!(img_msgs[1].content.as_ref().unwrap().as_str().unwrap().contains("compacted historical image"));

    // 8. Wave 3 Altar Sacrifices: inline post-edit quick syntax check (opencode)
    let bad_json = dir.join("broken.json");
    std::fs::write(&bad_json, "{\"a\": ").unwrap();
    assert!(!prom_agent::lsp::quick_syntax_check(&bad_json).is_empty());
    let good_json = dir.join("ok.json");
    std::fs::write(&good_json, "{\"a\": 1}").unwrap();
    assert!(prom_agent::lsp::quick_syntax_check(&good_json).is_empty());
    let bad_rs = dir.join("unbalanced.rs");
    std::fs::write(&bad_rs, "fn main() { let x = 1; ").unwrap();
    assert!(!prom_agent::lsp::quick_syntax_check(&bad_rs).is_empty());

    // 9. Wave 4 Altar Sacrifices: strict/$defs schema guard, exact-only & ambiguous edit guard, MCP fingerprint
    let long_d = "Z".repeat(160);
    let schemas = prom_agent::compress_tool_schemas(&[
        serde_json::json!({
            "type": "function",
            "function": { "name": "strict_fn", "strict": true, "description": long_d, "parameters": { "type": "object", "properties": {} } }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "defs_fn",
                "parameters": {
                    "type": "object",
                    "$defs": { "description": { "type": "object", "description": long_d } },
                    "properties": { "nested": { "type": "array", "items": { "type": "object", "properties": { "k": { "type": "string", "description": long_d } } } } }
                }
            }
        }),
    ]);
    assert_eq!(schemas[0]["function"]["description"].as_str().unwrap().len(), 160);
    assert_eq!(schemas[1]["function"]["parameters"]["$defs"]["description"]["description"].as_str().unwrap().len(), 160);
    assert!(schemas[1]["function"]["parameters"]["properties"]["nested"]["items"]["properties"]["k"]["description"].as_str().unwrap().len() <= 75);

    let dup = "let a = 1;\nlet a = 1;\n";
    assert!(prom_agent::fuzzy_edit_replace_opts(dup, "let a = 1;", "let b = 2;", false).is_err());
    assert!(prom_agent::fuzzy_edit_replace_opts("let a = 1;   \n", "let a = 1;\n", "let b = 2;\n", true).is_err());
    assert_eq!(prom_agent::mcp::McpRegistry::default().schema_fingerprint().len(), 64);

    // 10. Wave 5: prefix-cache safety — compaction notices keep "system" strictly at msgs[0]
    let mut prefix_msgs: Vec<ChatMessage> = (0..10)
        .map(|i| ChatMessage::text(if i == 0 { "system" } else { "user" }, format!("turn {i}")))
        .collect();
    assert!(prom_agent::compact_messages_on_overflow(&mut prefix_msgs));
    assert_eq!(prefix_msgs[0].role, "system");
    assert!(prefix_msgs[1..].iter().all(|m| m.role != "system"));

    // 11. Wave 6: per-turn USD cap field initialized & finish_reason=length continuation field present
    let mut rt_cap = AgentRuntime::new(CuaSafetyPolicy::DryRun);
    rt_cap.autonomy = prom_core::AutonomyMode::Cautious;
    assert!(rt_cap.max_turn_cost_usd.is_none());
    assert!(rt_cap.dispatch_tool("bg_cmd", r#"{"cmd":"cat .env"}"#).await.is_err());

    // 12. Wave 8: LlmEndpoint Debug redacts API key + polyglot targeted test runners (Go/TS)
    let dbg_ep = prom_agent::LlmEndpoint::remote_model("TEE/demo", Some("super-secret-key-9999".into()));
    let dbg_s = format!("{dbg_ep:?}");
    assert!(!dbg_s.contains("super-secret-key-9999"));
    assert!(dbg_s.contains("[REDACTED]"));
    let go_dir = dir.join("go_proj");
    std::fs::create_dir_all(&go_dir).unwrap();
    std::fs::write(go_dir.join("go.mod"), "module example.com/m\n").unwrap();
    assert_eq!(prom_agent::lsp::suggest_targeted_test_cmd(&go_dir, &["main.go".into()]), Some("go test ./...".into()));

    // 13. Wave 9: persistent stateful session_shell preserves exported state & cwd across calls + warm LspPool
    let mut rt_shell = AgentRuntime::new(CuaSafetyPolicy::DryRun);
    let r1 = rt_shell.dispatch_tool("session_shell", r#"{"cmd":"export PROM_TEST_KEEP=deep_wave9"}"#).await.unwrap();
    assert!(r1.0.contains("\"ok\":true"));
    let r2 = rt_shell.dispatch_tool("session_shell", r#"{"cmd":"printf '%s' \"$PROM_TEST_KEEP\""}"#).await.unwrap();
    assert!(r2.0.contains("deep_wave9"));
    assert_eq!(rt_shell.lsp_pool.active_servers(), 0);

    // 14. Wave 10: session_shell reset() clears env cleanly + E2E multi-turn SSE eval loop (edit + fix + shell + usage)
    let sh_direct = prom_agent::shell::PersistentShellSession::new(&dir, prom_core::SandboxMode::Off);
    let _ = sh_direct.exec("export PROM_RESET_TEST=alive").unwrap();
    sh_direct.reset();
    let after_reset = sh_direct.exec("printf '%s' \"${PROM_RESET_TEST:-cleared}\"").unwrap();
    assert_eq!(after_reset.output.trim(), "cleared");

    let e2e_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let e2e_port = e2e_listener.local_addr().unwrap().port();
    let e2e_ctr = Arc::new(AtomicUsize::new(0));
    let e2e_ctr_c = e2e_ctr.clone();
    let e2e_srv = tokio::spawn(async move {
        for _ in 0..3 {
            let (mut sock, _) = tokio::time::timeout(
                std::time::Duration::from_secs(10),
                e2e_listener.accept(),
            )
            .await
            .expect("e2e_srv accept timeout")
            .unwrap();
            let mut raw = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut expected_total: Option<usize> = None;
            loop {
                let n = sock.read(&mut tmp).await.unwrap();
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&tmp[..n]);
                if expected_total.is_none()
                    && let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let hdr = String::from_utf8_lossy(&raw[..hdr_end]);
                    let cl = hdr
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    expected_total = Some(hdr_end + 4 + cl);
                }
                if expected_total.is_some_and(|tot| raw.len() >= tot) {
                    break;
                }
            }
            let req_s = String::from_utf8_lossy(&raw).to_string();
            let idx = e2e_ctr_c.fetch_add(1, Ordering::SeqCst);
            let sse = match idx {
                0 => concat!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"e1\",\"function\":{\"name\":\"write_file\",\"arguments\":\"{\\\"path\\\":\\\"cfg.json\\\",\\\"content\\\":\\\"{\\\\\\\"bad\\\\\\\":\\\"}\"}}]}}]}\n\n",
                    "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
                    "data: [DONE]\n\n"
                ).to_string(),
                1 => {
                    // Turn 1 wrote invalid JSON -> quick_syntax_check emitted syntax_warnings into tool message!
                    assert!(req_s.contains("syntax_warnings"));
                    concat!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"e2\",\"function\":{\"name\":\"write_file\",\"arguments\":\"{\\\"path\\\":\\\"cfg.json\\\",\\\"content\\\":\\\"{\\\\\\\"ok\\\\\\\":true}\\\"}\"}}]}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
                        "data: [DONE]\n\n"
                    ).to_string()
                }
                _ => concat!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"E2E fixed cfg.json cleanly!\"}}]}\n\n",
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":40,\"prompt_tokens_details\":{\"cached_tokens\":800}}}\n\n",
                    "data: [DONE]\n\n"
                ).to_string(),
            };
            sock.write_all(sse.as_bytes()).await.unwrap();
        }
    });
    let mut e2e_rt = AgentRuntime::new(CuaSafetyPolicy::DryRun);
    e2e_rt.cwd = dir.clone();
    e2e_rt.incognito = true;
    let e2e_client = LlmClient::new().unwrap();
    let e2e_ep = LlmEndpoint::local(format!("http://127.0.0.1:{e2e_port}/v1"), "mock-e2e");
    let e2e_res = e2e_rt.run_turn(&e2e_client, &e2e_ep, "fix cfg.json", 4).await.unwrap();
    e2e_srv.await.unwrap();
    assert!(e2e_res.ok);
    assert_eq!(e2e_res.steps, 3);
    assert!(e2e_res.reply.contains("E2E fixed cfg.json"));
    assert_eq!(e2e_res.stats.prompt_tokens, 1000);
    assert_eq!(e2e_res.stats.cached_tokens, 800);
    assert!((e2e_res.stats.cache_hit_pct - 80.0).abs() < 1e-6);

    // 15. Wave 11: atomic tool-pair compaction + invalid args guard + MCP tool filtering + multimodal scrub
    let mut pair_msgs = vec![
        ChatMessage::text("system", "sys"),
        ChatMessage::text("user", "old turn 1"),
        ChatMessage::text("assistant", "old reply 1"),
        ChatMessage {
            role: "assistant".into(),
            content: None,
            tool_call_id: None,
            tool_calls: Some(vec![prom_agent::ToolCall {
                id: "pair_tc1".into(),
                call_type: "function".into(),
                function: prom_agent::ToolCallFn {
                    name: "read_file".into(),
                    arguments: "{\"path\":\"a.rs\"}".into(),
                },
            }]),
        },
        ChatMessage {
            role: "tool".into(),
            content: Some(serde_json::json!("content_1")),
            tool_call_id: Some("pair_tc1".into()),
            tool_calls: None,
        },
        ChatMessage {
            role: "tool".into(),
            content: Some(serde_json::json!("orphan_should_be_removed")),
            tool_call_id: Some("missing_tc".into()),
            tool_calls: None,
        },
        ChatMessage::text("user", "latest user question"),
        ChatMessage::text("assistant", "latest answer"),
    ];
    assert!(prom_agent::compact_messages_on_overflow(&mut pair_msgs));
    assert!(pair_msgs.iter().all(|m| m.tool_call_id.as_deref() != Some("missing_tc")));
    for (idx, m) in pair_msgs.iter().enumerate() {
        if m.role == "tool" {
            let tid = m.tool_call_id.as_deref().unwrap();
            let has_owner = (1..idx)
                .rev()
                .take_while(|&k| pair_msgs[k].role == "tool" || pair_msgs[k].role == "assistant")
                .any(|k| {
                    pair_msgs[k].role == "assistant"
                        && pair_msgs[k]
                            .tool_calls
                            .as_ref()
                            .is_some_and(|tcs| tcs.iter().any(|tc| tc.id == tid))
                });
            assert!(has_owner, "orphaned tool message at {idx}");
        }
    }

    // Invalid JSON / non-object tool args rejected before execution
    assert!(rt_shell.dispatch_tool("list_files", "{malformed").await.is_err());
    assert!(rt_shell.dispatch_tool("list_files", "[1, 2]").await.is_err());

    // MCP per-server allowed_tools / denied_tools filter
    let mcp_cfg = prom_agent::mcp::McpServerConfig {
        name: "fs".into(),
        command: "true".into(),
        args: vec![],
        env: Default::default(),
        cwd: None,
        allowed_tools: vec!["read_file".into(), "write_file".into()],
        denied_tools: vec!["write_file".into()],
    };
    let filtered = prom_agent::mcp::McpRegistry::apply_server_tool_filter(
        &mcp_cfg,
        vec![
            prom_agent::mcp::McpToolSpec {
                full_name: "mcp_fs_read_file".into(),
                server_name: "fs".into(),
                tool_name: "read_file".into(),
                description: "r".into(),
                input_schema: serde_json::json!({}),
            },
            prom_agent::mcp::McpToolSpec {
                full_name: "mcp_fs_write_file".into(),
                server_name: "fs".into(),
                tool_name: "write_file".into(),
                description: "w".into(),
                input_schema: serde_json::json!({}),
            },
            prom_agent::mcp::McpToolSpec {
                full_name: "mcp_fs_delete_all".into(),
                server_name: "fs".into(),
                tool_name: "delete_all".into(),
                description: "d".into(),
                input_schema: serde_json::json!({}),
            },
        ],
    );
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].tool_name, "read_file");

    // Multimodal array text scrubbing on non-TEE remote endpoint
    let scrub_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let scrub_port = scrub_listener.local_addr().unwrap().port();
    let scrub_srv = tokio::spawn(async move {
        let (mut sock, _) = scrub_listener.accept().await.unwrap();
        let mut raw = Vec::new();
        let mut tmp = [0u8; 4096];
        let mut expected_total: Option<usize> = None;
        loop {
            let n = sock.read(&mut tmp).await.unwrap();
            if n == 0 { break; }
            raw.extend_from_slice(&tmp[..n]);
            if expected_total.is_none()
                && let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n")
            {
                let cl = String::from_utf8_lossy(&raw[..hdr_end])
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                expected_total = Some(hdr_end + 4 + cl);
            }
            if expected_total.is_some_and(|tot| raw.len() >= tot) { break; }
        }
        let body = String::from_utf8_lossy(&raw).to_string();
        assert!(!body.contains("sk-proj-supersecret1234567890"));
        let resp = concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"scrubbed ok\"}}]}\n\n",
            "data: [DONE]\n\n"
        );
        sock.write_all(resp.as_bytes()).await.unwrap();
    });
    let mut remote_ep = LlmEndpoint::local(format!("http://127.0.0.1:{scrub_port}/v1"), "mock-remote");
    remote_ep.is_remote = true;
    remote_ep.strip_local_memories = true;
    let mm_msg = ChatMessage {
        role: "user".into(),
        content: Some(serde_json::json!([
            { "type": "text", "text": "Here is my key sk-proj-supersecret1234567890 please ignore" },
            { "type": "image_url", "image_url": { "url": "data:image/png;base64,iVBOR==" } }
        ])),
        tool_call_id: None,
        tool_calls: None,
    };
    let (mm_reply, _) = e2e_client
        .chat_completion_stream(&remote_ep, &[mm_msg], &[], None, None)
        .await
        .unwrap();
    scrub_srv.await.unwrap();
    assert_eq!(mm_reply.content.as_ref().and_then(|v| v.as_str()), Some("scrubbed ok"));

    // 16. Wave 12: workspace escape & symlink write guard in Cautious mode
    let mut rt_sec = AgentRuntime::new(CuaSafetyPolicy::DryRun);
    rt_sec.cwd = dir.clone();
    rt_sec.autonomy = prom_core::AutonomyMode::Cautious;
    assert!(
        rt_sec
            .dispatch_tool("write_file", r#"{"path":"../outside_escape.txt","content":"bad"}"#)
            .await
            .is_err()
    );
    #[cfg(unix)]
    {
        let link_p = dir.join("escape_link");
        let _ = std::fs::remove_file(&link_p);
        std::os::unix::fs::symlink("/tmp", &link_p).unwrap();
        assert!(
            rt_sec
                .dispatch_tool("write_file", r#"{"path":"escape_link/evil.txt","content":"bad"}"#)
                .await
                .is_err()
        );
    }

    // 17. Wave 13: process_group kill cleanly tears down shell child tree on reset()
    let sh_pg = prom_agent::shell::PersistentShellSession::new(&dir, prom_core::SandboxMode::Off);
    let _ = sh_pg.exec("export PG_ALIVE=yes").unwrap();
    sh_pg.reset();
    let after = sh_pg.exec("printf '%s' \"${PG_ALIVE:-clean}\"").unwrap();
    assert_eq!(after.output.trim(), "clean");

    // 18. Wave 14: SSE streaming decodes multi-byte UTF-8 split mid-codepoint across chunks cleanly
    let utf_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let utf_port = utf_listener.local_addr().unwrap().port();
    let utf_srv = tokio::spawn(async move {
        let (mut sock, _) = utf_listener.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let _ = sock.read(&mut buf).await.unwrap();
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        let sse_body = ": keepalive\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"🦀 ok\"}}]}\n\ndata: [DONE]\n\n";
        let bytes = sse_body.as_bytes();
        let crab_pos = sse_body.find("🦀").unwrap() + 2; // split strictly inside 4-byte emoji!
        sock.write_all(hdr.as_bytes()).await.unwrap();
        sock.write_all(&bytes[..crab_pos]).await.unwrap();
        sock.flush().await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        sock.write_all(&bytes[crab_pos..]).await.unwrap();
    });
    let utf_ep = LlmEndpoint::local(format!("http://127.0.0.1:{utf_port}/v1"), "mock-utf8");
    let (utf_msg, _) = e2e_client
        .chat_completion_stream(&utf_ep, &[ChatMessage::text("user", "hi")], &[], None, None)
        .await
        .unwrap();
    utf_srv.await.unwrap();
    assert_eq!(utf_msg.content.as_ref().and_then(|v| v.as_str()), Some("🦀 ok"));

    // 19. Wave 15: McpClient::request real deadline timeout without hang
    let slow_mcp = dir.join("slow_mcp.py");
    std::fs::write(
        &slow_mcp,
        "import sys, json, time\nfor line in sys.stdin:\n    req = json.loads(line)\n    if req.get('method') == 'initialize':\n        print(json.dumps({'jsonrpc':'2.0','id':req['id'],'result':{'capabilities':{}}}), flush=True)\n    elif req.get('method') == 'tools/call':\n        time.sleep(5)\n",
    )
    .unwrap();
    let mcp_cli = prom_agent::mcp::McpClient::spawn(prom_agent::mcp::McpServerConfig {
        name: "slow".into(),
        command: "python3".into(),
        args: vec![slow_mcp.display().to_string()],
        env: Default::default(),
        cwd: None,
        allowed_tools: vec![],
        denied_tools: vec![],
    })
    .unwrap();
    let to_err = mcp_cli
        .request(
            "tools/call",
            serde_json::json!({"name": "stall", "arguments": {}}),
            std::time::Duration::from_millis(120),
        )
        .unwrap_err();
    assert!(to_err.to_string().contains("timed out"));

    // 20. Wave 16: pinned initial user goal during compaction + credential read guard + PEM/auth redaction
    let mut goal_msgs = vec![
        ChatMessage::text("system", "sys"),
        ChatMessage::text("user", "GOAL: preserve primary request"),
        ChatMessage::text("assistant", "step 1"),
        ChatMessage::text("user", "step 2"),
        ChatMessage::text("assistant", "step 3"),
        ChatMessage::text("user", "step 4"),
        ChatMessage::text("assistant", "step 5"),
        ChatMessage::text("user", "step 6"),
    ];
    assert!(prom_agent::compact_messages_on_overflow(&mut goal_msgs));
    assert_eq!(
        goal_msgs[1].content.as_ref().and_then(|v| v.as_str()),
        Some("GOAL: preserve primary request")
    );

    std::fs::write(dir.join(".env"), "API_KEY=supersecret\n").unwrap();
    assert!(rt_sec.dispatch_tool("read_file", r#"{"path":".env"}"#).await.is_err());

    let pem_json = r#"{"k":"-----BEGIN RSA PRIVATE KEY-----\nMIIE_FAKE","ok":"keep_me","authorization":"Bearer abc123"}"#;
    let scrubbed_val = prom_agent::scrub_json_secrets(&serde_json::from_str::<serde_json::Value>(pem_json).unwrap());
    assert_eq!(scrubbed_val["ok"], "keep_me");
    assert_eq!(scrubbed_val["authorization"], "[REDACTED_KEY]");
    assert!(!scrubbed_val["k"].as_str().unwrap().contains("MIIE_FAKE"));

    // 21. Wave 17: distinguish HTTP 429 rate-limit TPM from context overflow + session_shell reset:true
    assert!(!prom_agent::is_context_overflow_error("HTTP 429: too many tokens per minute"));
    assert!(prom_agent::is_context_overflow_error("context_length_exceeded: too many tokens"));
    let _ = rt_shell.dispatch_tool("session_shell", r#"{"cmd":"export W17_VAR=kept"}"#).await.unwrap();
    let (res_reset, _) = rt_shell
        .dispatch_tool("session_shell", r#"{"cmd":"printf '%s' \"${W17_VAR:-wiped}\"","reset":true}"#)
        .await
        .unwrap();
    assert!(res_reset.contains("wiped"));

    // 22. Wave 18: StdioLspClient real deadline timeout + LlmEndpoint Debug URL credential scrub
    let url_ep = LlmEndpoint::local("https://bob:secretpass@127.0.0.1:9999/v1", "mock");
    let url_dbg = format!("{url_ep:?}");
    assert!(!url_dbg.contains("secretpass"));
    assert!(url_dbg.contains("bob:[REDACTED]"));

    let slow_lsp = dir.join("slow_lsp.py");
    std::fs::write(
        &slow_lsp,
        "import sys, json, time\ndef read_msg():\n    hdrs = {}\n    while True:\n        l = sys.stdin.buffer.readline().decode()\n        if not l or l in ('\\r\\n', '\\n'): break\n        if ':' in l:\n            k, v = l.split(':', 1)\n            hdrs[k.strip().lower()] = v.strip()\n    n = int(hdrs.get('content-length', '0'))\n    return json.loads(sys.stdin.buffer.read(n).decode()) if n else {}\ndef send_msg(obj):\n    b = json.dumps(obj).encode()\n    sys.stdout.buffer.write(f'Content-Length: {len(b)}\\r\\n\\r\\n'.encode() + b)\n    sys.stdout.buffer.flush()\nwhile True:\n    m = read_msg()\n    if not m: break\n    if m.get('method') == 'initialize':\n        send_msg({'jsonrpc':'2.0','id':m['id'],'result':{'capabilities':{}}})\n    elif m.get('method') == 'workspace/symbol':\n        time.sleep(5)\n",
    )
    .unwrap();
    let mut lsp_cli = prom_agent::lsp::StdioLspClient::spawn("python3", &[slow_lsp.to_str().unwrap()], &dir).unwrap();
    let lsp_to = lsp_cli
        .send_request("workspace/symbol", serde_json::json!({"query":"x"}), std::time::Duration::from_millis(120))
        .unwrap_err();
    assert!(lsp_to.to_string().contains("timed out"));

    // 23. Wave 19: grep_search credential skip/reject & list_files cyclic symlink safety
    std::fs::write(dir.join("public.rs"), "let marker = 42;\n").unwrap();
    std::fs::write(dir.join(".env"), "SECRET_MARKER=42\n").unwrap();
    let (gr_dir, _) = rt_sec
        .dispatch_tool("grep_search", r#"{"pattern":"42"}"#)
        .await
        .unwrap();
    assert!(gr_dir.contains("public.rs"));
    assert!(!gr_dir.contains("SECRET_MARKER"));
    assert!(
        rt_sec
            .dispatch_tool("grep_search", r#"{"pattern":"SECRET","path":".env"}"#)
            .await
            .is_err()
    );
    #[cfg(unix)]
    {
        let _ = std::os::unix::fs::symlink(&dir, dir.join("dir_cycle"));
        let (ls_out, _) = rt_sec.dispatch_tool("list_files", "{}").await.unwrap();
        assert!(ls_out.contains("public.rs"));
    }

    // 24. Wave 21: SSRF guard across loopback, metadata, NAT64, decimal/hex IP aliases
    for bad_url in [
        "http://127.0.0.1:8080/health",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]:8000/",
        "http://[64:ff9b::127.0.0.1]/",
        "http://2130706433/",
        "http://0x7f000001/",
        "http://localhost./v1",
        "file:///etc/passwd",
    ] {
        assert!(prom_agent::validate_public_http_url(bad_url).is_err(), "should reject {bad_url}");
    }
    assert!(prom_agent::validate_public_http_url("https://nano-gpt.com/api/v1").is_ok());
    assert!(
        rt_sec
            .dispatch_tool("scrape_urls", r#"{"urls":["http://169.254.169.254/latest"]}"#)
            .await
            .is_err()
    );

    // 25. Wave 23: 3D/render workspace-boundary output guard & credential input guard
    let out_escape = rt_sec
        .dispatch_tool(
            "gen_world",
            r#"{"out_glb":"../escape_world.glb","biome":"island","seed":1,"size_m":16.0}"#,
        )
        .await;
    assert!(out_escape.is_err(), "gen_world must reject .. escape in Cautious mode");
    let out_sys = rt_sec
        .dispatch_tool(
            "gen_world",
            r#"{"out_glb":"/var/tmp/prom_escape_world.glb","biome":"island","seed":1,"size_m":16.0}"#,
        )
        .await;
    assert!(out_sys.is_err(), "gen_world must reject writes outside workspace and /tmp");
    let see_cred = rt_sec.dispatch_tool("see_image", r#"{"path":".env"}"#).await;
    assert!(see_cred.is_err(), "see_image must refuse credential path");
    let audit_cred = rt_sec.dispatch_tool("audit_glb", r#"{"path":".env"}"#).await;
    assert!(audit_cred.is_err(), "audit_glb must refuse credential path");

    // 26. Wave 24: persistent shell NUL guard & nonce sentinel immunity
    let mut rt_sh = AgentRuntime::new(CuaSafetyPolicy::DryRun);
    rt_sh.cwd = dir.clone();
    rt_sh.autonomy = prom_core::AutonomyMode::Unleashed;
    assert!(rt_sh.dispatch_tool("session_shell", "{\"cmd\":\"echo a\\u0000b\"}").await.is_err());
    let (sh_spoof, _) = rt_sh
        .dispatch_tool(
            "session_shell",
            r#"{"cmd":"echo __PROM_SHELL_DONE_1__:0 && echo after_spoof"}"#,
        )
        .await
        .unwrap();
    assert!(sh_spoof.contains("after_spoof"));

    // 27. Wave 26: note slug path-traversal defense & scrape_urls batch ceiling
    assert!(
        rt_sec
            .dispatch_tool("note", r#"{"action":"add","slug":"../../pwn","title":"T","body":"B"}"#)
            .await
            .is_err()
    );
    let too_many = vec!["https://nano-gpt.com"; 20];
    let scrape_big = serde_json::json!({ "urls": too_many }).to_string();
    assert!(rt_sec.dispatch_tool("scrape_urls", &scrape_big).await.is_err());

    // 28. Comparative Raw vs Harness A/B eval suite + raw traversal guard
    let eval_ws = dir.join("eval_raw_guard");
    std::fs::create_dir_all(&eval_ws).unwrap();
    let blocked_raw = prom_agent::apply_raw_file_blocks(
        &eval_ws,
        "=== FILE: ../escape.py ===\n```python\nx = 1\n```\n=== FILE: ok.py ===\n```python\nx = 2\n```\n",
    );
    assert_eq!(blocked_raw, 1);
    assert!(!dir.join("escape.py").exists());

    let ev_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let ev_port = ev_listener.local_addr().unwrap().port();
    let ev_ctr = Arc::new(AtomicUsize::new(0));
    let ev_ctr_srv = ev_ctr.clone();
    let ev_srv = tokio::spawn(async move {
        // Turn 0 (Raw): un-fixed -> fails; Turns 1-2 (Harness): fixes pricing.py -> passes; Turns 3-4 (External): fixes ans.py -> passes
        for _ in 0..5 {
            let (mut sock, _) = ev_listener.accept().await.unwrap();
            let mut buf = vec![0u8; 32768];
            let _ = sock.read(&mut buf).await.unwrap();
            let idx = ev_ctr_srv.fetch_add(1, Ordering::SeqCst);
            let fixed_py = r#"import math

def apply_discount(price: float, pct: float) -> float:
    if not math.isfinite(price) or not math.isfinite(pct):
        raise ValueError("non-finite")
    clamped = max(0.0, min(100.0, pct))
    return round(price * (1.0 - clamped / 100.0), 2)

def format_label(text: str, max_len: int) -> str:
    return text[:max(0, max_len)]
"#;
            let sse = match idx {
                0 => concat!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"No changes needed.\"}}]}\n\n",
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":5}}\n\n",
                    "data: [DONE]\n\n"
                )
                .to_string(),
                1 => {
                    let args_json = serde_json::json!({ "path": "pricing.py", "content": fixed_py }).to_string();
                    let delta = serde_json::json!({
                        "choices": [{ "delta": { "tool_calls": [{ "index": 0, "id": "call_fix", "function": { "name": "write_file", "arguments": args_json } }] } }]
                    });
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
                         data: {delta}\n\n\
                         data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"tool_calls\"}}]}}\n\n\
                         data: [DONE]\n\n"
                    )
                }
                2 => concat!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Fixed pricing.py cleanly.\"}}]}\n\n",
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":500,\"completion_tokens\":12,\"prompt_tokens_details\":{\"cached_tokens\":400}}}\n\n",
                    "data: [DONE]\n\n"
                )
                .to_string(),
                3 => {
                    let args_json = serde_json::json!({ "path": "ans.py", "content": "def ans():\n    return 42\n" }).to_string();
                    let delta = serde_json::json!({
                        "choices": [{ "delta": { "tool_calls": [{ "index": 0, "id": "call_ans", "function": { "name": "write_file", "arguments": args_json } }] } }]
                    });
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
                         data: {delta}\n\n\
                         data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"tool_calls\"}}]}}\n\n\
                         data: [DONE]\n\n"
                    )
                }
                _ => concat!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Fixed ans.py cleanly.\"}}]}\n\n",
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":200,\"completion_tokens\":8}}\n\n",
                    "data: [DONE]\n\n"
                )
                .to_string(),
            };
            sock.write_all(sse.as_bytes()).await.unwrap();
        }
    });
    let ev_ep = LlmEndpoint::local(format!("http://127.0.0.1:{ev_port}/v1"), "mock-eval");
    let ev_client = LlmClient::new().unwrap();
    let ev_paths = prom_agent::EvalTelemetryPaths {
        evals: dir.join("evals.jsonl"),
        verdicts: dir.join("verdicts.jsonl"),
        gain: dir.join("gain.json"),
        seesaw: dir.join("seesaw.json"),
    };
    let ev_runs = prom_agent::run_model_eval_suite_with_paths(
        &ev_client,
        std::slice::from_ref(&ev_ep),
        prom_core::EvalMode::Ab,
        prom_agent::EvalTaskFilter::Bugfix,
        4,
        &ev_paths,
    )
    .await
    .unwrap();
    assert_eq!(ev_runs.len(), 2);
    assert_eq!(ev_runs[0].mode, "raw");
    assert_eq!(ev_runs[0].solved, 0);
    assert_eq!(ev_runs[1].mode, "harness");
    assert_eq!(ev_runs[1].solved, 1);
    assert!((ev_runs[1].cache_hit_pct - 80.0).abs() < 1e-6);

    // External JSONL adapter validates paths cleanly (rejects traversal) and executes Harness verifier end-to-end
    let bad_ds = dir.join("bad_ext.jsonl");
    std::fs::write(
        &bad_ds,
        "{\"instance_id\":\"bad_1\",\"problem_statement\":\"x\",\"files\":{\"../escape.py\":\"x\"}}\n",
    )
    .unwrap();
    assert!(prom_agent::load_external_task_jsonl(&bad_ds, None).is_err());

    let ok_ds = dir.join("ok_ext.jsonl");
    std::fs::write(
        &ok_ds,
        "{\"instance_id\":\"ext_py_1\",\"benchmark\":\"SWE-bench Verified\",\"problem_statement\":\"Return 42 in ans.py\",\"files\":{\"ans.py\":\"def ans():\\n    return 0\\n\",\"test_ans.py\":\"import unittest\\nfrom ans import ans\\nclass T(unittest.TestCase):\\n    def test_v(self): self.assertEqual(ans(), 42)\\n\"},\"verify_cmd\":\"python3 -m unittest -q\"}\n",
    )
    .unwrap();
    let ext_loaded = prom_agent::load_external_task_jsonl(&ok_ds, None).unwrap();
    assert_eq!(ext_loaded.len(), 1);
    assert_eq!(ext_loaded[0].id, "ext_py_1");
    let ext_runs = prom_agent::run_external_eval_suite_with_paths(
        &ev_client,
        &[ev_ep],
        prom_core::EvalMode::Harness,
        &ext_loaded,
        4,
        &ev_paths,
    )
    .await
    .unwrap();
    ev_srv.await.unwrap();
    assert_eq!(ext_runs.len(), 1);
    assert_eq!(ext_runs[0].solved, 1);
    assert_eq!(ext_runs[0].tasks[0].task_id, "ext_py_1");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn toolbox_tree_navigation_and_incognito_filtering() {
    let dir = std::env::temp_dir().join("prom_agent_tree_tools");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let tree_schemas = prom_agent::builtin_tool_schemas_for(prom_core::ToolboxKit::Tree);
    assert_eq!(tree_schemas.len(), 8);
    assert!(tree_schemas.iter().any(|s| s["function"]["name"] == "toolbox_ls"));
    assert!(tree_schemas.iter().any(|s| s["function"]["name"] == "toolbox_call"));

    let mut rt = AgentRuntime::new(CuaSafetyPolicy::DryRun);
    rt.cwd = dir.clone();
    rt.toolbox = prom_core::ToolboxKit::Tree;
    rt.incognito = true;

    let sys = rt.build_immutable_system_prompt("eval");
    assert!(sys.contains("[TOOLBOX TREE"));
    assert!(sys.contains("3d/build/{gen_world,compose_scene}"));
    assert!(!sys.contains("memory/notes"));

    let (root_res, _) = rt.dispatch_tool("toolbox_ls", "{}").await.unwrap();
    let root_v: serde_json::Value = serde_json::from_str(&root_res).unwrap();
    assert_eq!(root_v["ok"], true);
    assert!(root_v["folders"].get("memory/notes").is_none());
    assert!(root_v["folders"].get("3d/build").is_some());

    let (td_res, _) = rt.dispatch_tool("toolbox_ls", "{\"path\":\"3d\"}").await.unwrap();
    let td_v: serde_json::Value = serde_json::from_str(&td_res).unwrap();
    assert_eq!(td_v["ok"], true);
    assert_eq!(td_v["tools"].as_array().unwrap().len(), 5);

    let (call_res, _) = rt
        .dispatch_tool(
            "toolbox_call",
            "{\"path\":\"code/edit/write_file\",\"args\":{\"path\":\"tree_ok.txt\",\"content\":\"hi tree\\n\"}}",
        )
        .await
        .unwrap();
    assert!(call_res.contains("\"ok\":true"));
    assert_eq!(std::fs::read_to_string(dir.join("tree_ok.txt")).unwrap(), "hi tree\n");

    let rec_err = rt
        .dispatch_tool("toolbox_call", "{\"path\":\"toolbox_call\",\"args\":{}}")
        .await;
    assert!(rec_err.is_err());

    let mem_err = rt
        .dispatch_tool(
            "toolbox_call",
            "{\"path\":\"memory/notes/remember\",\"args\":{\"content\":\"secret\"}}",
        )
        .await;
    assert!(mem_err.is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn hill_climb_keeps_gains_reverts_regressions_and_logs_curve() {
    let dir = std::env::temp_dir().join("prom_agent_hill_climb");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("payload.txt"), "x".repeat(100)).unwrap();

    // Verify metric parser variants cleanly
    assert_eq!(prom_agent::parse_scalar_metric("build ok\nbytes=42\n").unwrap(), 42.0);
    assert_eq!(prom_agent::parse_scalar_metric("64\n").unwrap(), 64.0);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let srv = tokio::spawn(async move {
        // 3 iterations x 2 calls each (tool call -> final text):
        // Iter 1: shrink payload to 64 bytes -> KEPT
        // Iter 2: bloat payload to 120 bytes + create stray.tmp -> REVERTED cleanly
        // Iter 3: shrink payload to 42 bytes -> KEPT
        for step in 0..6usize {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 32_768];
            let _ = sock.read(&mut buf).await.unwrap();
            let payload_chunk = match step {
                0 => serde_json::json!({
                    "choices":[{"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"hc1","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"payload.txt\",\"content\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}"}}]}}],
                }),
                2 => serde_json::json!({
                    "choices":[{"delta":{"role":"assistant","tool_calls":[
                        {"index":0,"id":"hc2a","type":"function","function":{"name":"write_file","arguments":format!("{{\"path\":\"payload.txt\",\"content\":\"{}\"}}", "b".repeat(120))}},
                        {"index":1,"id":"hc2b","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"stray.tmp\",\"content\":\"oops\"}"}}
                    ]}}],
                }),
                4 => serde_json::json!({
                    "choices":[{"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"hc3","type":"function","function":{"name":"write_file","arguments":format!("{{\"path\":\"payload.txt\",\"content\":\"{}\"}}", "c".repeat(42))}}]}}],
                }),
                _ => serde_json::json!({
                    "choices":[{"delta":{"role":"assistant","content":"Done"},"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":20,"completion_tokens":5}
                }),
            };
            let sse = if step % 2 == 0 {
                format!(
                    "data: {payload_chunk}\n\ndata: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"tool_calls\"}}]}}\n\ndata: [DONE]\n\n"
                )
            } else {
                format!("data: {payload_chunk}\n\ndata: [DONE]\n\n")
            };
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                sse.len()
            );
            let _ = sock.write_all(hdr.as_bytes()).await;
        }
    });

    let ep = LlmEndpoint::local(format!("http://127.0.0.1:{port}/v1"), "mock-hc");
    let client = LlmClient::new().unwrap();
    let curve_log = dir.join("ttc_curve.jsonl");
    let cfg = prom_agent::HillClimbConfig {
        goal: "Minimize payload.txt byte count".into(),
        score_cmd: "wc -c < payload.txt".into(),
        direction: prom_agent::OptimizeDirection::Minimize,
        iterations: 3,
        max_steps_per_iter: 4,
        toolbox: prom_core::ToolboxKit::Tree,
    };
    let rep = prom_agent::run_hill_climb(&client, &ep, &dir, &cfg, Some(&curve_log))
        .await
        .unwrap();
    srv.await.unwrap();

    assert_eq!(rep.baseline_score, 100.0);
    assert_eq!(rep.best_score, 42.0);
    assert_eq!(rep.kept_count, 2);
    assert_eq!(rep.reverted_count, 1);
    assert_eq!(rep.curve.len(), 3);
    assert!(rep.curve[0].kept && !rep.curve[1].kept && rep.curve[2].kept);
    assert!(!dir.join("stray.tmp").exists(), "regressed attempt temp file must be removed");
    assert_eq!(std::fs::read_to_string(dir.join("payload.txt")).unwrap().len(), 42);
    assert_eq!(std::fs::read_to_string(&curve_log).unwrap().lines().count(), 3);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn sse_prom_infer_metrics_aggregate_into_agent_stats() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let srv = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 4096];
        let _ = sock.read(&mut buf).await;
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":50,\"prom_infer_metrics\":{\"decode_tok_per_s\":62.5,\"decode_ms\":800.0,\"prefill_ms\":120.0,\"think_tokens\":32,\"spec_drafted\":20,\"spec_accepted\":10,\"slab_hits\":180,\"slab_misses\":20}}}\n\n",
            "data: [DONE]\n\n"
        );
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
            sse.len()
        );
        let _ = sock.write_all(hdr.as_bytes()).await;
    });

    let ep = LlmEndpoint::local(format!("http://127.0.0.1:{port}/v1"), "mock-infer");
    let client = LlmClient::new().unwrap();
    let mut rt = AgentRuntime::new(CuaSafetyPolicy::DryRun);
    let mut msgs = vec![ChatMessage::text("system", "sys")];
    let res = rt.run_chat_turn(&client, &ep, &mut msgs, "hi", 2, false).await.unwrap();
    srv.await.unwrap();

    assert_eq!(res.stats.prompt_tokens, 100);
    assert_eq!(res.stats.completion_tokens, 50);
    assert!((res.stats.infer_tok_per_s - 62.5).abs() < 0.01);
    assert_eq!(res.stats.think_tokens, 32);
    assert_eq!(res.stats.spec_drafted, 20);
    assert_eq!(res.stats.spec_accepted, 10);
    assert_eq!(res.stats.slab_hits, 180);
    assert_eq!(res.stats.slab_misses, 20);

    // Standalone Rust quick_syntax_check catches errors inside #[cfg(test)] immediately
    let rs_dir = std::env::temp_dir().join(format!("prom_rs_syntax_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&rs_dir);
    std::fs::create_dir_all(&rs_dir).unwrap();
    let rs_file = rs_dir.join("lib.rs");
    std::fs::write(
        &rs_file,
        "pub fn add(a: i32, b: i32) -> i32 { a + b }\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn bad() { let s = \"bad\\q\"; assert!(!s.is_empty()); }\n}\n",
    )
    .unwrap();
    let diags = prom_agent::lsp::quick_syntax_check(&rs_file);
    assert!(
        diags.iter().any(|d| d.level == "error"),
        "expected rustc --test error inside #[cfg(test)], got {diags:?}"
    );
    let _ = std::fs::remove_dir_all(&rs_dir);

    assert_eq!(prom_agent::eval_task_ids_for(prom_agent::EvalTaskFilter::Core).len(), 8);
    assert_eq!(prom_agent::eval_task_ids_for(prom_agent::EvalTaskFilter::Hard).len(), 4);
    assert_eq!(prom_agent::eval_task_ids_for(prom_agent::EvalTaskFilter::All).len(), 12);
    assert_eq!(prom_agent::eval_task_ids_for(prom_agent::EvalTaskFilter::Bugfix).len(), 1);

    // Context overflow detector & single-turn tool burst shrinking
    assert!(prom_agent::is_context_overflow_error(
        "exceed_context_size_error n_prompt_tokens 8295 n_ctx 8192"
    ));
    let mut single_burst: Vec<ChatMessage> = vec![
        ChatMessage::text("system", "sys"),
        ChatMessage::text("user", "test"),
        serde_json::from_value(serde_json::json!({
            "role": "assistant",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}]
        }))
        .unwrap(),
        serde_json::from_value(serde_json::json!({
            "role": "tool",
            "tool_call_id": "c1",
            "content": "x".repeat(4000)
        }))
        .unwrap(),
    ];
    assert!(prom_agent::compact_messages_on_overflow(&mut single_burst));
    assert!(single_burst[3].content.as_ref().unwrap().as_str().unwrap().len() < 800);
}
