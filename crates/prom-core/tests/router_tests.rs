use prom_core::{
    Lane, OnlineMode, Tier, compute_llama_parallel_slots, detect_vram_mb, plan_swarm_mix,
    route_request,
};

#[test]
fn dory_fits_eight_parallel_slots_on_16gb_gpu() {
    let slots = compute_llama_parallel_slots(16_304, 2_650, 384, 8);
    assert_eq!(slots, 8, "16 GB GPU should fit 8 shared Dory KV slots cleanly");

    let dec = route_request(Lane::Dory, Tier::Xl, OnlineMode::Hybrid, 16_304, 8, true);
    assert!(!dec.is_remote, "Dory stays local even in hybrid swarm");
    assert_eq!(dec.parallel_slots, 8);
    assert_eq!(dec.model.dory_loops, Some(4));
    assert!(dec.llama_server_args.contains(&"-np".to_string()));
    assert!(dec.llama_server_args.contains(&"8".to_string()));
    assert!(dec.llama_server_args.contains(&"--kv-unified".to_string()));
    assert!(dec.llama_server_args.contains(&"--flash-attn".to_string()));
    assert!(dec.llama_server_args.contains(&"q8_0".to_string()));
    assert!(dec.llama_server_args.contains(&"ngram-cache".to_string()));
    assert!(!dec.llama_server_args.contains(&"--reasoning-budget".to_string()));
    assert!(dec.llama_server_args.iter().any(|a| {
        a.contains("dory2.num_loops=int:4")
            && a.contains("dory2.recurrent_kv_cache_mode=str:last_loop")
    }));
}

#[test]
fn llama_server_launch_uses_local_gguf_and_rocm_ld_path() {
    let dec = route_request(
        Lane::DoryUncensored,
        Tier::Caveman,
        OnlineMode::Offline,
        16_304,
        8,
        false,
    );
    let local_p = std::path::Path::new("/tmp/dory-ablit.gguf");
    let cache_p = std::path::Path::new("/tmp/kv_cache");
    let (bin, args, envs) = prom_core::build_llama_server_launch(
        &dec,
        "127.0.0.1",
        8081,
        Some(local_p),
        Some(cache_p),
        Some(std::path::Path::new("/custom/llama-server")),
    );
    assert_eq!(bin, std::path::Path::new("/custom/llama-server"));
    assert_eq!(args[0], "-m");
    assert_eq!(args[1], "/tmp/dory-ablit.gguf");
    assert!(args.contains(&"--cache-disk".to_string()));
    assert!(args.contains(&"8081".to_string()));
    assert!(envs.iter().any(|(k, v)| k == "LD_LIBRARY_PATH" && v.contains("/opt/rocm/lib")));
}

#[test]
fn hybrid_swarm_mixes_coding_cyber_finance_and_dory() {
    let plan = plan_swarm_mix(
        "Audit & optimize engine",
        &[Lane::Dory, Lane::Coding, Lane::Cyber, Lane::Finance],
        OnlineMode::Hybrid,
        16_304,
        8,
    );
    assert_eq!(plan.total_workers, 8);
    // Dory stays local (2 slots for 8 workers), coding/cyber/finance burst to TEE remote (6 slots)
    assert_eq!(plan.local_shared_slots, 2);
    assert_eq!(plan.remote_workers, 6);
    for w in &plan.workers {
        if w.route.is_remote {
            assert!(
                w.route.model.tee_protected || w.route.strip_local_memories,
                "non-TEE remote must strip memories"
            );
        }
    }
}

#[test]
fn offline_xl_falls_back_to_local_moe() {
    let dec = route_request(Lane::Coding, Tier::Xl, OnlineMode::Offline, 16_304, 1, false);
    assert!(!dec.is_remote);
    assert_eq!(dec.parallel_slots, 1);
    assert!(dec.model.id.contains("Swift-Qwen4-35B"));

    let cyber = route_request(Lane::Cyber, Tier::Xl, OnlineMode::Offline, 16_304, 1, false);
    assert!(!cyber.is_remote);
    assert!(cyber.model.id.contains("Mistral-5-Nano-95B"));

    let tee_xl = route_request(Lane::Tee, Tier::Xl, OnlineMode::Online, 16_304, 1, false);
    assert!(tee_xl.is_remote);
    assert_eq!(tee_xl.model.id, "TEE/deepseek-v4.1-flash-1214");
}

#[test]
fn detect_vram_returns_sensible_mb() {
    assert!(detect_vram_mb() >= 4096);
}

#[test]
fn dory_uncensored_routes_locally_with_abliterated_gguf() {
    let lane = Lane::parse("dory-uncensored");
    assert_eq!(lane, Lane::DoryUncensored);
    let dec = route_request(lane, Tier::Caveman, OnlineMode::Hybrid, 16_304, 8, true);
    assert!(!dec.is_remote);
    assert_eq!(dec.parallel_slots, 8);
    assert!(dec.model.id.contains("EEU-Dory2.0-4B-Abliterated-GGUF"));
    assert_eq!(dec.model.dory_loops, Some(2));
}

#[test]
fn online_mode_routes_dory_uncensored_to_tee_qwen4_35b() {
    let dec = route_request(
        Lane::DoryUncensored,
        Tier::Caveman,
        OnlineMode::Online,
        16_304,
        8,
        false,
    );
    assert!(dec.is_remote, "OnlineMode::Online must route remotely even for DoryUncensored");
    assert!(dec.model.tee_protected);
    assert!(!dec.strip_local_memories);
    assert_eq!(dec.model.id, "TEE/qwen4-35b-a3b-uncensored");
}

#[test]
fn nanogpt_models_payload_ranks_by_price_and_filters_paused() {
    let payload = serde_json::json!({
        "data": [
            {
                "id": "TEE/expensive-model",
                "context_length": 128000,
                "pricing": { "prompt": 1.0, "completion": 3.0 },
                "capabilities": ["reasoning"]
            },
            {
                "id": "TEE/paused-model",
                "status": "paused",
                "pricing": { "prompt": 0.01, "completion": 0.01 }
            },
            {
                "id": "TEE/qwen4-35b-a3b-uncensored",
                "context_length": 1048576,
                "pricing": { "promptPerMillionTokens": 0.06, "completionPerMillionTokens": 0.36 },
                "capabilities": { "vision": true, "reasoning": true }
            },
            {
                "id": "TEE/no-price-model",
                "context_length": 64000
            }
        ]
    });
    let ranked = prom_core::parse_nanogpt_models_payload(&payload, "tee", false, 10);
    assert_eq!(ranked.len(), 3);
    assert_eq!(ranked[0].id, "TEE/qwen4-35b-a3b-uncensored");
    assert!(ranked[0].is_tee);
    assert!(ranked[0].is_uncensored);
    assert!(ranked[0].capabilities.vision);
    assert!(ranked[0].capabilities.reasoning);
    assert_eq!(ranked[0].price_label(), "$0.06/$0.36");
    assert_eq!(ranked[1].id, "TEE/expensive-model");
    assert_eq!(ranked[2].id, "TEE/no-price-model");

    let best = prom_core::pick_best_remote_model(&ranked, Lane::Coding, Tier::Caveman).unwrap();
    assert_eq!(best.id, "TEE/qwen4-35b-a3b-uncensored");

    let price_dir = std::env::temp_dir().join("prom_rs_price_lookup_test");
    let _ = std::fs::remove_dir_all(&price_dir);
    let cache_p = price_dir.join("remote_models_cache.json");
    prom_core::save_ranked_remote_models(&cache_p, &ranked).unwrap();
    let unit_p = prom_core::lookup_remote_model_price_per_m(&cache_p, "TEE/qwen4-35b-a3b-uncensored");
    assert!((unit_p - (0.06 * 0.25 + 0.36 * 0.75)).abs() < 1e-6);
    assert!((prom_core::lookup_remote_model_price_per_m(&cache_p, "unknown/model") - 0.40).abs() < 1e-6);
    let _ = std::fs::remove_dir_all(&price_dir);
}

#[test]
fn macro_load_and_save_roundtrip() {
    let dir = std::env::temp_dir().join("prom_rs_macro_test");
    let _ = std::fs::remove_dir_all(&dir);
    let initial = prom_core::load_macros(&dir);
    assert!(initial.iter().any(|m| m.name == "screen-check"));

    let custom = prom_core::MacroSpec {
        name: "quick-check".into(),
        description: "Test custom macro".into(),
        hotkey: Some("F8".into()),
        steps: vec![
            prom_core::MacroStep::Osd { text: "hi".into() },
            prom_core::MacroStep::Prompt {
                text: "status?".into(),
                target: "worker".into(),
                model: Some("TEE/qwen4-35b-a3b-uncensored".into()),
            },
        ],
    };
    let saved = prom_core::save_macro(&dir, &custom).unwrap();
    assert!(saved.exists());
    let reloaded = prom_core::load_macros(&dir);
    assert!(reloaded.iter().any(|m| m.name == "quick-check"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn container_sandbox_and_gpu_detection_work_cleanly() {
    let mode = prom_core::SandboxMode::parse("docker-offline");
    assert_eq!(mode.as_str(), "docker-offline");
    assert_eq!(mode.container_runtime(), Some(("docker", true)));
    let argv = prom_core::build_container_args("docker", "cargo test", std::path::Path::new("."), true);
    assert!(argv.contains(&"--network".to_string()));
    assert!(argv.contains(&"none".to_string()));
    assert!(argv.contains(&"--cap-drop".to_string()));
    assert!(argv.contains(&"ALL".to_string()));

    let tmp_ws = std::env::temp_dir().join("prom_rs_hook_ro_test");
    let _ = std::fs::remove_dir_all(&tmp_ws);
    std::fs::create_dir_all(tmp_ws.join(".git/hooks")).unwrap();
    std::fs::write(tmp_ws.join(".env"), "SECRET=1").unwrap();
    let argv_ro = prom_core::build_container_args("docker", "ls", &tmp_ws, true);
    assert!(argv_ro.iter().any(|s| s.ends_with(":/workspace/.git/hooks:ro")));
    assert!(argv_ro.iter().any(|s| s == "/dev/null:/workspace/.env:ro"));
    let _ = std::fs::remove_dir_all(&tmp_ws);

    let _gpu = prom_core::detect_gpu_backend();
    assert!(prom_core::prom_fg_lock_path().ends_with("prom_fg_slot.lock"));

    // Hardware-aware llmfit GGUF quant advisor
    let small = prom_core::recommend_gguf_fit(4.0, 16384, 32768, 8192);
    assert!(small.fits_vram);
    assert_eq!(small.mode, prom_core::QuantFitMode::GpuOnly);

    let moe = prom_core::recommend_gguf_fit(35.0, 16384, 65536, 8192);
    assert!(!moe.fits_vram);
    assert_eq!(moe.mode, prom_core::QuantFitMode::MoeOffload);

    let route = prom_core::route_request(prom_core::Lane::Dory, prom_core::Tier::Xs, prom_core::OnlineMode::Offline, 16384, 4, false);
    let (_pb, pargs, _penv) = prom_core::build_prom_infer_launch(&route, "127.0.0.1", 8091, std::path::Path::new("/tmp/m.gguf"));
    assert_eq!(pargs[0], "infer-serve");
    assert!(pargs.contains(&"127.0.0.1:8091".to_string()));
}
