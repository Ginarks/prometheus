//! Orthogonal multi-tier (`xs` / `caveman` / `xl`) × multi-lane (`coding` / `cyber` /
//! `finance` / `uncensored` / `tee` / `dory`) router + VRAM-aware `llama-server` slot &
//! NanoGPT hybrid swarm planner.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Tier {
    Xs,
    Caveman,
    Xl,
}

impl Tier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Tier::Xs => "xs",
            Tier::Caveman => "caveman",
            Tier::Xl => "xl",
        }
    }

    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "xs" | "fast" | "q3" | "nano" | "lite" => Tier::Xs,
            "caveman" | "q8" | "mid" | "balanced" | "med" => Tier::Caveman,
            "xl" | "best" | "q4" | "reasoner" | "deep" | "max" => Tier::Xl,
            _ => Tier::Caveman,
        }
    }

    /// Recommended elastic recurrence loops for NVIDIA Nemotron-Labs Dory (1..=4).
    pub fn dory_loops(&self) -> u8 {
        match self {
            Tier::Xs => 1,
            Tier::Caveman => 2,
            Tier::Xl => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Lane {
    Coding,
    Cyber,
    Finance,
    Uncensored,
    Tee,
    Dory,
    #[serde(rename = "dory-uncensored")]
    DoryUncensored,
}

impl Lane {
    pub fn as_str(&self) -> &'static str {
        match self {
            Lane::Coding => "coding",
            Lane::Cyber => "cyber",
            Lane::Finance => "finance",
            Lane::Uncensored => "uncensored",
            Lane::Tee => "tee",
            Lane::Dory => "dory",
            Lane::DoryUncensored => "dory-uncensored",
        }
    }

    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cyber" | "sec" | "security" | "redteam" | "appsec" => Lane::Cyber,
            "finance" | "fin" | "quant" | "accounting" | "risk" => Lane::Finance,
            "uncensored" | "abliterated" | "raw" => Lane::Uncensored,
            "tee" | "enclave" | "private" => Lane::Tee,
            "dory-uncensored" | "dory_uncensored" | "dory-abliterated" => Lane::DoryUncensored,
            "dory" | "loop" | "recurrent" | "ngpt" => Lane::Dory,
            _ => Lane::Coding,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OnlineMode {
    Offline,
    Hybrid,
    Online,
}

impl OnlineMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            OnlineMode::Offline => "offline",
            OnlineMode::Hybrid => "hybrid",
            OnlineMode::Online => "online",
        }
    }

    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "online" | "remote" => OnlineMode::Online,
            "hybrid" | "auto" | "hyb" => OnlineMode::Hybrid,
            _ => OnlineMode::Offline,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    pub id: String,
    pub lane: Lane,
    pub tier: Tier,
    pub is_local: bool,
    pub weights_vram_mb: u64,
    pub kv_mb_per_slot_8k: u64,
    pub dory_loops: Option<u8>,
    pub tee_protected: bool,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteDecision {
    pub lane: Lane,
    pub tier: Tier,
    pub online_mode: OnlineMode,
    pub is_remote: bool,
    pub model: ModelSpec,
    pub gpu_vram_mb: u64,
    pub parallel_slots: usize,
    pub llama_server_args: Vec<String>,
    pub strip_local_memories: bool,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmWorkerSpec {
    pub worker_id: String,
    pub role: String,
    pub route: RouteDecision,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmPlan {
    pub objective: String,
    pub online_mode: OnlineMode,
    pub gpu_vram_mb: u64,
    pub total_workers: usize,
    pub local_shared_slots: usize,
    pub remote_workers: usize,
    pub estimated_local_vram_mb: u64,
    pub workers: Vec<SwarmWorkerSpec>,
}

/// Detect total dedicated AMD/DRM GPU VRAM in MiB via `/sys/class/drm/card*/device/mem_info_vram_total`.
pub fn detect_vram_mb() -> u64 {
    let mut best_mb = 0u64;
    if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
        for ent in entries.flatten() {
            let p = ent.path().join("device/mem_info_vram_total");
            if let Ok(txt) = std::fs::read_to_string(&p)
                && let Ok(bytes) = txt.trim().parse::<u64>()
            {
                best_mb = best_mb.max(bytes / (1024 * 1024));
            }
        }
    }
    if best_mb > 0 { best_mb } else { 8192 }
}

/// Compute how many concurrent KV-cache slots (`-np N`) fit inside one shared local `llama-server`.
pub fn compute_llama_parallel_slots(
    gpu_vram_mb: u64,
    weights_vram_mb: u64,
    kv_mb_per_slot: u64,
    requested_slots: usize,
) -> usize {
    let reserve_mb = 1280u64; // OS + display + Vulkan/ROCm overhead buffer
    let avail = gpu_vram_mb.saturating_sub(reserve_mb + weights_vram_mb);
    if avail == 0 {
        return 1;
    }
    let max_fit = (avail / kv_mb_per_slot.max(128)) as usize;
    requested_slots.clamp(1, max_fit.clamp(1, 16))
}

/// Return the canonical local + remote model catalog for a `(lane, tier)` pair.
pub fn catalog_for(lane: Lane, tier: Tier) -> (ModelSpec, ModelSpec) {
    let local = match (lane, tier) {
        (Lane::Dory, t) => ModelSpec {
            id: format!("nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF:Q4_K_M#loops={}", t.dory_loops()),
            lane,
            tier: t,
            is_local: true,
            weights_vram_mb: 2650,
            kv_mb_per_slot_8k: 384,
            dory_loops: Some(t.dory_loops()),
            tee_protected: true,
            notes: "Looped Gated-DeltaProduct 4B: requires nemotron-academia llama.cpp fork; single checkpoint shares -np N slots".into(),
        },
        (Lane::DoryUncensored, t) => ModelSpec {
            id: format!("EEU/EEU-Dory2.0-4B-Abliterated-GGUF:Q4_K_M#loops={}", t.dory_loops()),
            lane,
            tier: t,
            is_local: true,
            weights_vram_mb: 2700,
            kv_mb_per_slot_8k: 384,
            dory_loops: Some(t.dory_loops()),
            tee_protected: true,
            notes: "Norm-preserving imatrix abliterated Dory 2.0 (also javiermtinez/NVIDIA-Nemotron-Labs-Dory2.0-4B-abliterated-GGUF); requires nemotron-academia llama.cpp fork".into(),
        },
        (Lane::Cyber, Tier::Xs) => ModelSpec {
            id: "nvidia/Nemotron-Labs-Dory2.0-4B-GGUF:Q4_K_M#loops=2".into(),
            lane,
            tier,
            is_local: true,
            weights_vram_mb: 2650,
            kv_mb_per_slot_8k: 384,
            dory_loops: Some(2),
            tee_protected: true,
            notes: "Fast local security triage".into(),
        },
        (Lane::Cyber, Tier::Caveman) => ModelSpec {
            id: "Segolily/Lily-Cybersecurity-7B-v0.2-GGUF:Q4_K_M".into(),
            lane,
            tier,
            is_local: true,
            weights_vram_mb: 4600,
            kv_mb_per_slot_8k: 512,
            dory_loops: None,
            tee_protected: true,
            notes: "Cybersecurity domain 7B weights for local AppSec/audit".into(),
        },
        (Lane::Cyber, Tier::Xl) => ModelSpec {
            id: "unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M".into(),
            lane,
            tier,
            is_local: true,
            weights_vram_mb: 14_200,
            kv_mb_per_slot_8k: 640,
            dory_loops: None,
            tee_protected: true,
            notes: "MoE 30B-A3B local deep security reasoning".into(),
        },
        (Lane::Finance, Tier::Xs) => ModelSpec {
            id: "nvidia/Nemotron-Labs-Dory2.0-4B-GGUF:Q4_K_M#loops=2".into(),
            lane,
            tier,
            is_local: true,
            weights_vram_mb: 2650,
            kv_mb_per_slot_8k: 384,
            dory_loops: Some(2),
            tee_protected: true,
            notes: "Fast local quant/cost sanity check".into(),
        },
        (Lane::Finance, Tier::Caveman) => ModelSpec {
            id: "SUFE-AIFLM-Lab/Fin-R1-GGUF:Q4_K_M".into(),
            lane,
            tier,
            is_local: true,
            weights_vram_mb: 4800,
            kv_mb_per_slot_8k: 512,
            dory_loops: None,
            tee_protected: true,
            notes: "Finance reasoning 7B GGUF for cost/quant analysis".into(),
        },
        (Lane::Finance, Tier::Xl) => ModelSpec {
            id: "unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M".into(),
            lane,
            tier,
            is_local: true,
            weights_vram_mb: 14_200,
            kv_mb_per_slot_8k: 640,
            dory_loops: None,
            tee_protected: true,
            notes: "MoE 30B-A3B local quantitative synthesis".into(),
        },
        (Lane::Uncensored, Tier::Xs) => ModelSpec {
            id: "qwen3-4b-abliterated-q4_km.gguf".into(),
            lane,
            tier,
            is_local: true,
            weights_vram_mb: 2500,
            kv_mb_per_slot_8k: 384,
            dory_loops: None,
            tee_protected: true,
            notes: "Installed fast local uncensored 4B model".into(),
        },
        (Lane::Uncensored, Tier::Caveman | Tier::Xl) => ModelSpec {
            id: "Dolphin3.0-Llama3.1-8B-GGUF:Q4_0".into(),
            lane,
            tier,
            is_local: true,
            weights_vram_mb: 5000,
            kv_mb_per_slot_8k: 512,
            dory_loops: None,
            tee_protected: true,
            notes: "Local Dolphin Llama3.1 8B".into(),
        },
        (Lane::Coding | Lane::Tee, Tier::Xs) => ModelSpec {
            id: "nvidia/Nemotron-Labs-Dory2.0-4B-GGUF:Q4_K_M#loops=1".into(),
            lane,
            tier,
            is_local: true,
            weights_vram_mb: 2650,
            kv_mb_per_slot_8k: 384,
            dory_loops: Some(1),
            tee_protected: true,
            notes: "Single-loop Dory 4B scout".into(),
        },
        (Lane::Coding | Lane::Tee, Tier::Caveman) => ModelSpec {
            id: "qwen3-4b-abliterated-q4_km.gguf".into(),
            lane,
            tier,
            is_local: true,
            weights_vram_mb: 2500,
            kv_mb_per_slot_8k: 512,
            dory_loops: None,
            tee_protected: true,
            notes: "Balanced local execution tier".into(),
        },
        (Lane::Coding | Lane::Tee, Tier::Xl) => ModelSpec {
            id: "unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M".into(),
            lane,
            tier,
            is_local: true,
            weights_vram_mb: 14_200,
            kv_mb_per_slot_8k: 640,
            dory_loops: None,
            tee_protected: true,
            notes: "Heavy MoE local architectural tier".into(),
        },
    };

    let remote = match (lane, tier) {
        (Lane::Uncensored, Tier::Xs | Tier::Caveman) => ModelSpec {
            id: "deepseek-v4.1-flash-uncensored".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: false,
            notes: "NanoGPT uncensored flash".into(),
        },
        (Lane::Uncensored, Tier::Xl) => ModelSpec {
            id: "glm-5.3-uncensored".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: false,
            notes: "NanoGPT uncensored frontier".into(),
        },
        (Lane::Cyber, Tier::Xs) => ModelSpec {
            id: "TEE/deepseek-v4.1-flash".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "TEE encrypted fast security check".into(),
        },
        (Lane::Cyber, Tier::Caveman) => ModelSpec {
            id: "TEE/qwen3-30b-a3b-instruct-2507".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "TEE 30B-A3B AppSec analyst".into(),
        },
        (Lane::Finance, Tier::Xs) => ModelSpec {
            id: "TEE/deepseek-v4.1-flash".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "TEE fast quant/budget scorer".into(),
        },
        (Lane::Finance, Tier::Caveman) => ModelSpec {
            id: "TEE/qwen3.6-35b-a3b".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "TEE 35B-A3B financial reasoning".into(),
        },
        (Lane::Tee, Tier::Caveman) => ModelSpec {
            id: "TEE/qwen3.8-27b".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "TEE confidential 27B".into(),
        },
        (Lane::Tee, Tier::Xl) => ModelSpec {
            id: "TEE/llama3-3-70b".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "TEE frontier 70B".into(),
        },
        (_, Tier::Xs) => ModelSpec {
            id: "TEE/deepseek-v4.1-flash".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "Low-cost TEE flash remote worker".into(),
        },
        (_, Tier::Caveman) => ModelSpec {
            id: "TEE/qwen3-coder-next".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "TEE coder-next specialist".into(),
        },
        (_, Tier::Xl) => ModelSpec {
            id: "deepseek/deepseek-reasoner".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: false,
            notes: "DeepSeek reasoner architectural escalation".into(),
        },
    };

    (local, remote)
}

/// Inspect cached remote NanoGPT model catalog (if present) and return model IDs matching a lane filter.
pub fn scan_remote_cache(cache_path: &Path, filter: &str) -> Vec<String> {
    let Ok(raw) = std::fs::read_to_string(cache_path) else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return Vec::new();
    };
    let items = val
        .get("models")
        .or_else(|| val.get("data"))
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let needle = filter.trim().to_ascii_lowercase();
    items
        .into_iter()
        .filter_map(|v| {
            v.get("id")
                .and_then(|s| s.as_str())
                .map(|s| s.to_string())
                .or_else(|| v.as_str().map(|s| s.to_string()))
        })
        .filter(|id| needle.is_empty() || id.to_ascii_lowercase().contains(&needle))
        .collect()
}

/// Return default ROCm-capable `llama-server` binary path (`PROM_LLAMA_SERVER` -> `~/dev/llama.cpp-dory/build/bin/llama-server` -> `llama-server`).
pub fn default_llama_server_binary() -> PathBuf {
    if let Ok(p) = std::env::var("PROM_LLAMA_SERVER")
        && !p.trim().is_empty()
    {
        return PathBuf::from(p.trim());
    }
    if let Ok(home) = std::env::var("HOME") {
        let dory = PathBuf::from(home).join("dev/llama.cpp-dory/build/bin/llama-server");
        if dory.exists() {
            return dory;
        }
    }
    PathBuf::from("llama-server")
}

/// Default persistent disk prompt cache directory (`~/.cache/prometheus/kv_cache`).
pub fn default_kv_cache_dir() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        return Some(PathBuf::from(xdg.trim()).join("prometheus/kv_cache"));
    }
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.trim().is_empty())
        .map(|h| PathBuf::from(h).join(".cache/prometheus/kv_cache"))
}

fn build_llama_server_args(
    use_hf: bool,
    model_target: &str,
    slots: usize,
    dory_loops: Option<u8>,
    host: &str,
    port: u16,
    cache_disk_dir: Option<&Path>,
) -> Vec<String> {
    let mut args = vec![
        if use_hf { "-hf" } else { "-m" }.into(),
        model_target.to_string(),
        "--device".into(),
        "ROCm0".into(),
        "-np".into(),
        slots.to_string(),
        "-c".into(),
        (slots * 8192).min(65536).to_string(),
        "--kv-unified".into(),
        "--kv-unified-preempt".into(),
        "--flash-attn".into(),
        "on".into(),
        "--cache-type-k".into(),
        "q8_0".into(),
        "--cache-type-v".into(),
        "q8_0".into(),
        "--cache-ram".into(),
        "2048".into(),
        "--slot-prompt-similarity".into(),
        "0.5".into(),
        "--spec-type".into(),
        "ngram-cache".into(),
        "--fit".into(),
        "on".into(),
        "--sleep-idle-seconds".into(),
        "180".into(),
    ];
    if let Some(dir) = cache_disk_dir {
        args.push("--cache-disk".into());
        args.push(dir.display().to_string());
    }
    if let Some(loops) = dory_loops {
        args.push("--override-kv".into());
        args.push(format!(
            "dory2.num_loops=int:{loops},dory2.recurrent_kv_cache_mode=str:last_loop"
        ));
    }
    args.extend([
        "--jinja".into(),
        "--host".into(),
        host.to_string(),
        "--port".into(),
        port.to_string(),
    ]);
    args
}

/// Build the full launch plan `(binary, args, env_vars)` for `prom serve` from a `RouteDecision`.
pub fn build_llama_server_launch(
    route: &RouteDecision,
    host: &str,
    port: u16,
    local_gguf: Option<&Path>,
    cache_disk_dir: Option<&Path>,
    bin_override: Option<&Path>,
) -> (PathBuf, Vec<String>, Vec<(String, String)>) {
    let bin = bin_override
        .map(PathBuf::from)
        .unwrap_or_else(default_llama_server_binary);
    let (use_hf, target) = if let Some(p) = local_gguf {
        (false, p.display().to_string())
    } else {
        (
            true,
            route
                .model
                .id
                .split('#')
                .next()
                .unwrap_or(&route.model.id)
                .to_string(),
        )
    };
    let args = build_llama_server_args(
        use_hf,
        &target,
        route.parallel_slots,
        route.model.dory_loops,
        host,
        port,
        cache_disk_dir,
    );
    let mut ld_parts = vec!["/opt/rocm/lib".to_string()];
    if let Some(parent) = bin.parent()
        && !parent.as_os_str().is_empty()
    {
        ld_parts.push(parent.display().to_string());
    }
    if let Ok(existing) = std::env::var("LD_LIBRARY_PATH")
        && !existing.trim().is_empty()
    {
        ld_parts.push(existing);
    }
    let envs = vec![("LD_LIBRARY_PATH".to_string(), ld_parts.join(":"))];
    (bin, args, envs)
}

pub fn route_request(
    lane: Lane,
    tier: Tier,
    online_mode: OnlineMode,
    gpu_vram_mb: u64,
    requested_slots: usize,
    is_swarm: bool,
) -> RouteDecision {
    let (local, remote) = catalog_for(lane, tier);
    let use_remote = match online_mode {
        OnlineMode::Offline => false,
        OnlineMode::Online => !matches!(lane, Lane::Dory | Lane::DoryUncensored),
        OnlineMode::Hybrid => {
            if matches!(lane, Lane::Dory | Lane::DoryUncensored) {
                false
            } else {
                tier == Tier::Xl || is_swarm
            }
        }
    };

    let (chosen, parallel_slots, llama_server_args, reason) = if use_remote {
        let slots = requested_slots.clamp(1, 16);
        (
            remote.clone(),
            slots,
            Vec::new(),
            format!(
                "{} mode routed ({}, {}) to remote HTTP slots={slots}",
                online_mode.as_str(),
                lane.as_str(),
                tier.as_str()
            ),
        )
    } else {
        let slots = compute_llama_parallel_slots(
            gpu_vram_mb,
            local.weights_vram_mb,
            local.kv_mb_per_slot_8k,
            requested_slots,
        );
        let hf_id = local.id.split('#').next().unwrap_or(&local.id);
        let args = build_llama_server_args(
            true,
            hf_id,
            slots,
            local.dory_loops,
            "127.0.0.1",
            8080,
            None,
        );
        (
            local.clone(),
            slots,
            args,
            format!(
                "local shared llama-server fits {slots} parallel KV slots on {gpu_vram_mb} MB VRAM"
            ),
        )
    };

    let strip_local_memories = use_remote && !chosen.tee_protected;
    RouteDecision {
        lane,
        tier,
        online_mode,
        is_remote: use_remote,
        model: chosen,
        gpu_vram_mb,
        parallel_slots,
        llama_server_args,
        strip_local_memories,
        reason,
    }
}

/// Build a heterogeneous multi-lane parallel swarm plan (mixing `coding`, `cyber`, `finance`, `dory`).
pub fn plan_swarm_mix(
    objective: &str,
    lanes: &[Lane],
    online_mode: OnlineMode,
    gpu_vram_mb: u64,
    total_workers: usize,
) -> SwarmPlan {
    let eff_lanes = if lanes.is_empty() {
        vec![Lane::Dory, Lane::Coding, Lane::Cyber, Lane::Finance]
    } else {
        lanes.to_vec()
    };
    let n = total_workers.clamp(1, 16);
    let mut workers = Vec::with_capacity(n);
    let mut local_shared_slots = 0usize;
    let mut remote_workers = 0usize;
    let mut est_vram = 0u64;

    for i in 0..n {
        let lane = eff_lanes[i % eff_lanes.len()];
        let tier = if i == 0 || lane == Lane::Cyber || lane == Lane::Finance {
            Tier::Caveman
        } else {
            Tier::Xs
        };
        let dec = route_request(lane, tier, online_mode, gpu_vram_mb, n, true);
        if dec.is_remote {
            remote_workers += 1;
        } else {
            local_shared_slots += 1;
            est_vram = est_vram.max(dec.model.weights_vram_mb) + dec.model.kv_mb_per_slot_8k;
        }
        let role = match lane {
            Lane::Coding => "Rust/System Implementer",
            Lane::Cyber => "AppSec & Sandbox Auditor",
            Lane::Finance => "Cost, Budget & Quant Analyst",
            Lane::Dory => "Dory Looped Fast Scout",
            Lane::DoryUncensored => "Dory Abliterated Looped Worker",
            Lane::Uncensored => "Unrestricted Research Worker",
            Lane::Tee => "Confidential Enclave Worker",
        }
        .to_string();
        workers.push(SwarmWorkerSpec {
            worker_id: format!("worker-{}-{}", i + 1, lane.as_str()),
            role,
            route: dec,
        });
    }

    SwarmPlan {
        objective: objective.to_string(),
        online_mode,
        gpu_vram_mb,
        total_workers: n,
        local_shared_slots,
        remote_workers,
        estimated_local_vram_mb: est_vram.min(gpu_vram_mb),
        workers,
    }
}
