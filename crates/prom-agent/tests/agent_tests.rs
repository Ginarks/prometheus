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
    let _ = std::fs::remove_file("/tmp/prom_agent_test_w.world.json");
}
