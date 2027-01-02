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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuBackend {
    Rocm,
    Cuda,
    Vulkan,
    Metal,
    Cpu,
}

impl GpuBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            GpuBackend::Rocm => "rocm",
            GpuBackend::Cuda => "cuda",
            GpuBackend::Vulkan => "vulkan",
            GpuBackend::Metal => "metal",
            GpuBackend::Cpu => "cpu",
        }
    }

    pub fn llama_device_arg(self) -> Option<&'static str> {
        match self {
            GpuBackend::Rocm => Some("ROCm0"),
            GpuBackend::Cuda => Some("CUDA0"),
            GpuBackend::Vulkan => Some("Vulkan0"),
            GpuBackend::Metal | GpuBackend::Cpu => None,
        }
    }
}

/// Detect active GPU compute backend across Linux (AMD ROCm, NVIDIA CUDA, Vulkan), macOS Metal, and CPU.
pub fn detect_gpu_backend() -> GpuBackend {
    if let Ok(ov) = std::env::var("PROM_LLAMA_DEVICE") {
        let low = ov.trim().to_ascii_lowercase();
        if low.contains("cuda") { return GpuBackend::Cuda; }
        if low.contains("rocm") { return GpuBackend::Rocm; }
        if low.contains("vulkan") { return GpuBackend::Vulkan; }
        if low.contains("metal") { return GpuBackend::Metal; }
        if low == "cpu" || low == "none" { return GpuBackend::Cpu; }
    }
    if cfg!(target_os = "macos") {
        return GpuBackend::Metal;
    }
    if let Ok(entries) = std::fs::read_dir("/sys/class/drm")
        && entries.flatten().any(|e| e.path().join("device/mem_info_vram_total").is_file())
    {
        return GpuBackend::Rocm;
    }
    if crate::system::find_bin("nvidia-smi")
        && let Ok(out) = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=name", "--format=csv,noheader"])
            .output()
        && out.status.success()
        && !String::from_utf8_lossy(&out.stdout).trim().is_empty()
    {
        return GpuBackend::Cuda;
    }
    if crate::system::find_bin("vulkaninfo") {
        return GpuBackend::Vulkan;
    }
    GpuBackend::Cpu
}

/// Detect total GPU VRAM in MiB across AMD DRM sysfs, `nvidia-smi`, macOS unified memory, or `PROM_VRAM_MB`.
pub fn detect_vram_mb() -> u64 {
    if let Ok(v) = std::env::var("PROM_VRAM_MB")
        && let Ok(mb) = v.trim().parse::<u64>()
        && mb >= 512
    {
        return mb;
    }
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
    if best_mb == 0
        && crate::system::find_bin("nvidia-smi")
        && let Ok(out) = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
            .output()
        && out.status.success()
    {
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            if let Ok(mb) = line.trim().parse::<u64>() {
                best_mb = best_mb.max(mb);
            }
        }
    }
    if best_mb == 0
        && cfg!(target_os = "macos")
        && let Ok(out) = std::process::Command::new("sysctl").args(["-n", "hw.memsize"]).output()
        && out.status.success()
        && let Ok(bytes) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>()
    {
        best_mb = (bytes / (1024 * 1024)) * 3 / 4;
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
            id: "nokeepai/Mistral-5-Nano-95B-A7B-Unbound-GGUF:MXFP4_MOE".into(),
            lane,
            tier,
            is_local: true,
            weights_vram_mb: 14_800,
            kv_mb_per_slot_8k: 640,
            dory_loops: None,
            tee_protected: true,
            notes: "95B-A7B Latent MoE (nemochonk 23-30 t/s, 81-82% slab hit, 4.96s TTFT, >2048 sparse ctx, up to 7/8 (88%) harness vs 0/8 raw)".into(),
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
            id: "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF:UD-IQ4_XS".into(),
            lane,
            tier,
            is_local: true,
            weights_vram_mb: 14_800,
            kv_mb_per_slot_8k: 640,
            dory_loops: None,
            tee_protected: true,
            notes: "Swift-Qwen4 35B-A3B IQ4_XS: fits 16GB GPU cleanly via prom-infer (20.9-29.9 t/s, 72% spec, 1.16s TTFT, 7/8 harness vs 0/8 raw)".into(),
        },
        (Lane::Uncensored, Tier::Xs | Tier::Caveman) => ModelSpec {
            id: "qwen3-4b-abliterated-q4_km.gguf".into(),
            lane,
            tier,
            is_local: true,
            weights_vram_mb: 2500,
            kv_mb_per_slot_8k: 512,
            dory_loops: None,
            tee_protected: true,
            notes: "Fast local uncensored 4B model (112.5 t/s, 141.9 t/s prefill, 3/8 harness vs 2/8 raw)".into(),
        },
        (Lane::Uncensored, Tier::Xl) => ModelSpec {
            id: "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF:UD-IQ4_XS".into(),
            lane,
            tier,
            is_local: true,
            weights_vram_mb: 14_800,
            kv_mb_per_slot_8k: 640,
            dory_loops: None,
            tee_protected: true,
            notes: "Primary 16GB uncensored 35B-A3B MoE (prom-infer 20.9-29.9 t/s, 72% spec, 1.16s TTFT, 7/8 (88%) harness; Mistral-5-Nano-95B for deep sparse 1M ctx)".into(),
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
            id: "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF:UD-IQ4_XS".into(),
            lane,
            tier,
            is_local: true,
            weights_vram_mb: 14_800,
            kv_mb_per_slot_8k: 640,
            dory_loops: None,
            tee_protected: true,
            notes: "Primary 16GB local MoE (prom-infer 20.9-29.9 t/s, 72% spec, 1.16s TTFT, 7/8 harness; Mistral-5-Nano-95B for deep sparse 1M ctx)".into(),
        },
    };

    let remote = match (lane, tier) {
        (Lane::DoryUncensored | Lane::Uncensored, Tier::Xs | Tier::Caveman) => ModelSpec {
            id: "TEE/qwen4-35b-a3b-uncensored".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "Cheapest ranked TEE uncensored MoE ($0.06/$0.36/M, 1M ctx, vision+reasoning+tools)".into(),
        },
        (Lane::DoryUncensored | Lane::Uncensored, Tier::Xl) => ModelSpec {
            id: "TEE/glm-5.3-uncensored".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "NanoGPT TEE uncensored frontier ($1.40/$4.40/M, 1M ctx)".into(),
        },
        (Lane::Cyber, Tier::Xs) => ModelSpec {
            id: "TEE/qwen4-35b-a3b-uncensored".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "Cheapest TEE encrypted fast security check ($0.06/$0.36/M)".into(),
        },
        (Lane::Cyber, Tier::Caveman) => ModelSpec {
            id: "TEE/qwen4-35b-a3b-uncensored".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "TEE uncensored 35B-A3B AppSec analyst ($0.06/$0.36/M, 1M ctx, 8/8 harness @ 4.5 steps)".into(),
        },
        (Lane::Finance, Tier::Xs) => ModelSpec {
            id: "TEE/qwen4-35b-a3b-uncensored".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "TEE ultra-cheap 1M-ctx quant/budget scorer ($0.06/$0.36/M, 8/8 harness)".into(),
        },
        (Lane::Finance, Tier::Caveman) => ModelSpec {
            id: "TEE/glm-5.3-flash".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "TEE 1M-ctx fast quant reasoning ($0.15/$0.50/M, 8/8 @ 4.5 steps, 59.1 t/s)".into(),
        },
        (Lane::Tee, Tier::Caveman) => ModelSpec {
            id: "TEE/qwen4-35b-a3b-uncensored".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "TEE confidential 35B-A3B ($0.06/$0.36/M, 1M ctx, 8/8 harness)".into(),
        },
        (Lane::Tee, Tier::Xl) => ModelSpec {
            id: "TEE/deepseek-v4.1-flash-1214".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "TEE 1M-ctx deep reasoner ($0.35/$1.40/M, 8/8 harness, 87.3% KV cache hit; alt: TEE/glm-5.4 $1.40/$4.40/M)".into(),
        },
        (_, Tier::Xs) => ModelSpec {
            id: "TEE/qwen4-35b-a3b-uncensored".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "Ultra-cheap TEE flash MoE ($0.06/$0.36/M, 1M ctx)".into(),
        },
        (_, Tier::Caveman) => ModelSpec {
            id: "TEE/qwen4-35b-a3b-uncensored".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "Cheapest ranked TEE MoE coding/agent ($0.06/$0.36/M, vision+tools)".into(),
        },
        (_, Tier::Xl) => ModelSpec {
            id: "TEE/glm-5.3-flash".into(),
            lane,
            tier,
            is_local: false,
            weights_vram_mb: 0,
            kv_mb_per_slot_8k: 0,
            dory_loops: None,
            tee_protected: true,
            notes: "Fast TEE 1M-ctx reasoning model ($0.15/$0.50/M, 8/8 @ 4.5 steps, 59.1 t/s; speed alt TEE/gpt-oss-120b 74.2 t/s)".into(),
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
    let eff_slots = slots.clamp(1, 16);
    let clean_host = {
        let trimmed = host.trim();
        let allow_lan = std::env::var("PROM_ALLOW_LAN_BIND")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"));
        if trimmed.is_empty()
            || trimmed.contains(['\0', '\n', '\r'])
            || (!allow_lan && matches!(trimmed, "0.0.0.0" | "::"))
        {
            "127.0.0.1"
        } else {
            trimmed
        }
    };
    let clean_target = model_target.trim().replace(['\0', '\n', '\r'], "");
    let eff_port = port.max(1024);
    let mut args = vec![
        if use_hf { "-hf" } else { "-m" }.into(),
        clean_target,
        "--device".into(),
        "ROCm0".into(),
        "-ngl".into(),
        "99".into(),
        "-np".into(),
        eff_slots.to_string(),
        "-c".into(),
        (eff_slots * 8192).min(65536).to_string(),
        "--kv-unified".into(),
        "--kv-unified-preempt".into(),
        "--flash-attn".into(),
        "on".into(),
        "-b".into(),
        "1024".into(),
        "-ub".into(),
        "512".into(),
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
        clean_host.to_string(),
        "--port".into(),
        eff_port.to_string(),
    ]);
    args
}

fn probe_llama_help(bin: &Path, extra_ld: Option<&str>) -> Option<String> {
    if !bin.is_file() && !crate::system::find_bin(&bin.to_string_lossy()) {
        return None;
    }
    let mut cmd = std::process::Command::new(bin);
    cmd.arg("--help");
    if let Some(ld) = extra_ld {
        cmd.env("LD_LIBRARY_PATH", ld);
    }
    let out = cmd.output().ok()?;
    let mut s = String::from_utf8_lossy(&out.stdout).to_string();
    s.push_str(&String::from_utf8_lossy(&out.stderr));
    Some(s)
}

fn filter_flag_with_val(args: &mut Vec<String>, flag: &str, has_value: bool) {
    while let Some(pos) = args.iter().position(|a| a == flag) {
        args.remove(pos);
        if has_value && pos < args.len() {
            args.remove(pos);
        }
    }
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
    let mut args = build_llama_server_args(
        use_hf,
        &target,
        route.parallel_slots,
        route.model.dory_loops,
        host,
        port,
        cache_disk_dir,
    );

    let backend = detect_gpu_backend();
    if let Some(dev_idx) = args.iter().position(|a| a == "--device") {
        match backend.llama_device_arg() {
            Some(dev_val) => {
                if dev_idx + 1 < args.len() {
                    args[dev_idx + 1] = dev_val.to_string();
                }
            }
            None => {
                args.remove(dev_idx);
                if dev_idx < args.len() {
                    args.remove(dev_idx);
                }
            }
        }
    }

    let mut ld_parts = Vec::new();
    if backend == GpuBackend::Rocm || !bin.is_file() {
        ld_parts.push("/opt/rocm/lib".to_string());
    }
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
    let ld_joined = ld_parts.join(":");

    let help_txt = probe_llama_help(&bin, Some(&ld_joined));
    let supports = |flag: &str| help_txt.as_ref().map(|h| h.contains(flag)).unwrap_or(true);

    if let Some(gguf_p) = local_gguf {
        let vram_mb = detect_vram_mb();
        let kv_est = (route.parallel_slots as u64) * 512 * 1024 * 1024;
        let (n_cpu_opt, _) = crate::gguf::compute_n_cpu_moe(
            gguf_p,
            vram_mb,
            kv_est,
            crate::gguf::MoEOffloadPrefer::Balanced,
        );
        if let Some(n_cpu) = n_cpu_opt
            && n_cpu > 0
        {
            if supports("--moe-cache-fit") {
                args.push("--moe-cache-fit".into());
            } else if supports("--n-cpu-moe") {
                args.push("--n-cpu-moe".into());
                args.push(n_cpu.to_string());
            }
        }
    }

    if help_txt.is_some() {
        if !supports("--kv-unified-preempt") {
            filter_flag_with_val(&mut args, "--kv-unified-preempt", false);
        }
        if !supports("--kv-unified") {
            filter_flag_with_val(&mut args, "--kv-unified", false);
        }
        if !supports("--spec-type") {
            filter_flag_with_val(&mut args, "--spec-type", true);
        }
        if !supports("--cache-ram") {
            filter_flag_with_val(&mut args, "--cache-ram", true);
        }
        if !supports("--fit") {
            filter_flag_with_val(&mut args, "--fit", true);
        }
        if !supports("--flash-attn") {
            filter_flag_with_val(&mut args, "--flash-attn", true);
        }
    }

    let envs = if ld_joined.is_empty() {
        Vec::new()
    } else {
        vec![("LD_LIBRARY_PATH".to_string(), ld_joined)]
    };
    (bin, args, envs)
}

/// Returns true when native `prom-infer` should handle local GGUF serving (`PROM_LOCAL_ENGINE=prom-infer`).
pub fn prefer_prom_infer_engine(gguf_path: Option<&Path>) -> bool {
    let raw = std::env::var("PROM_LOCAL_ENGINE").unwrap_or_default();
    let val = raw.trim().to_ascii_lowercase();
    if matches!(val.as_str(), "prom-infer" | "prom_infer" | "native" | "wgpu") {
        return gguf_path.is_some();
    }
    if matches!(val.as_str(), "llama" | "llama-server" | "llama.cpp") {
        return false;
    }
    false
}

/// Build the launch plan `(prom_bin, args, env_vars)` for native `prom infer-serve`.
pub fn build_prom_infer_launch(
    route: &RouteDecision,
    host: &str,
    port: u16,
    local_gguf: &Path,
) -> (PathBuf, Vec<String>, Vec<(String, String)>) {
    let bin = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("prom"));
    let bind = format!("{host}:{}", port.max(1024));
    let model_name = route.model.id.split('#').next().unwrap_or(&route.model.id);
    let args = vec![
        "infer-serve".into(),
        "--gguf".into(),
        local_gguf.display().to_string(),
        "--bind".into(),
        bind,
        "--name".into(),
        model_name.to_string(),
    ];
    (bin, args, Vec::new())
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
        OnlineMode::Online => true,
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

/// Detect host system RAM in MiB (`/proc/meminfo` on Linux, `sysctl hw.memsize` on macOS).
pub fn detect_system_ram_mb() -> u64 {
    if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:")
                && let Some(kb_str) = rest.split_whitespace().next()
                && let Ok(kb) = kb_str.parse::<u64>()
            {
                return (kb / 1024).max(1024);
            }
        }
    }
    if cfg!(target_os = "macos")
        && let Ok(out) = std::process::Command::new("sysctl").args(["-n", "hw.memsize"]).output()
        && out.status.success()
        && let Ok(bytes) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>()
    {
        return (bytes / (1024 * 1024)).max(1024);
    }
    16384
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantFitMode {
    GpuOnly,
    MoeOffload,
    CpuOnly,
}

impl QuantFitMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            QuantFitMode::GpuOnly => "gpu-only",
            QuantFitMode::MoeOffload => "gpu+ram-offload",
            QuantFitMode::CpuOnly => "cpu-only",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantFitRecommendation {
    pub param_billions: f64,
    pub quant: String,
    pub mode: QuantFitMode,
    pub weights_gb: f64,
    pub kv_gb: f64,
    pub total_gb: f64,
    pub fits_vram: bool,
    pub recommended_gpu_layers: u32,
    pub context_cap: u32,
    pub notes: String,
}

/// Hardware-aware GGUF quantization & offload advisor (`AlexsJones/llmfit` fit model).
pub fn recommend_gguf_fit(
    param_billions: f64,
    total_vram_mb: u64,
    total_ram_mb: u64,
    ctx_len: u32,
) -> QuantFitRecommendation {
    let params = param_billions.max(0.5);
    let eff_ctx = ctx_len.clamp(2048, 131_072);
    // KV memory grows ~0.045 GB per 1B params per 8k context tokens (GQA typical).
    let kv_gb = ((params * 0.045) * (eff_ctx as f64 / 8192.0)).clamp(0.25, 24.0);
    let usable_vram_gb = (total_vram_mb.saturating_sub(1024) as f64) / 1024.0;
    let total_pool_gb = ((total_vram_mb + total_ram_mb.saturating_sub(4096)) as f64) / 1024.0;

    // Candidate quantizations ordered highest quality first (bytes per parameter including metadata).
    let candidates = [
        ("Q8_0", 1.08),
        ("Q6_K", 0.84),
        ("Q5_K_M", 0.72),
        ("Q4_K_M", 0.60),
        ("IQ4_XS", 0.54),
        ("Q3_K_M", 0.46),
    ];

    for (q, bpp) in candidates {
        let weights_gb = params * bpp;
        let total_gb = weights_gb + kv_gb;
        if total_gb <= usable_vram_gb {
            return QuantFitRecommendation {
                param_billions: params,
                quant: q.to_string(),
                mode: QuantFitMode::GpuOnly,
                weights_gb,
                kv_gb,
                total_gb,
                fits_vram: true,
                recommended_gpu_layers: 99,
                context_cap: eff_ctx,
                notes: format!(
                    "Fits 100% in VRAM ({total_gb:.1} GiB <= {usable_vram_gb:.1} GiB usable) at {q} @ {eff_ctx} ctx."
                ),
            };
        }
    }

    let (fallback_q, fallback_bpp) = if total_vram_mb >= 8192 { ("Q4_K_M", 0.60) } else { ("Q3_K_M", 0.46) };
    let weights_gb = params * fallback_bpp;
    let total_gb = weights_gb + kv_gb;
    if total_vram_mb >= 4096 && total_gb <= total_pool_gb {
        let gpu_frac = ((usable_vram_gb - kv_gb).max(0.5) / weights_gb.max(0.5)).clamp(0.1, 0.95);
        let ngl = (gpu_frac * 64.0).round() as u32;
        return QuantFitRecommendation {
            param_billions: params,
            quant: fallback_q.to_string(),
            mode: QuantFitMode::MoeOffload,
            weights_gb,
            kv_gb,
            total_gb,
            fits_vram: false,
            recommended_gpu_layers: ngl.max(8),
            context_cap: eff_ctx,
            notes: format!(
                "Exceeds VRAM ({total_gb:.1} GiB > {usable_vram_gb:.1} GiB); offload ~{ngl} layers to GPU + MoE/RAM ({:.1} GiB pool).",
                total_pool_gb
            ),
        };
    }

    QuantFitRecommendation {
        param_billions: params,
        quant: "IQ4_XS".into(),
        mode: QuantFitMode::CpuOnly,
        weights_gb: params * 0.54,
        kv_gb,
        total_gb: params * 0.54 + kv_gb,
        fits_vram: false,
        recommended_gpu_layers: 0,
        context_cap: eff_ctx.min(8192),
        notes: format!(
            "Tight hardware headroom (VRAM {:.1} GiB, pool {:.1} GiB); run CPU-only or route to NanoGPT TEE.",
            total_vram_mb as f64 / 1024.0,
            total_pool_gb
        ),
    }
}
