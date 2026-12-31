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
    assert!(dec.model.id.contains("Qwen3-30B-A3B"));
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
