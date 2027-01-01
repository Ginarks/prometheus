//! Pure-Rust GGUF tensor engine & `wgpu` Vulkan/RADV WGSL compute kernels (`FerrousLLM`-inspired).
//!
//! Provides:
//! - Random-access GGUF v2/v3 tensor directory parsing & split-shard reading (`gguf_tensors`)
//! - Exact pure-Rust CPU reference & Rayon kernels (`cpu_ref`: F32 matmul, Q8_0 GEMV, Q4_0 dequant, RMSNorm, SiLU)
//! - Headless `wgpu 27` Vulkan/WGSL compute backend (`wgsl_compute`) targeting AMD RADV & portable GPUs
//!   with parity checks against the CPU oracle.

pub mod cpu_ref;
pub mod gguf_tensors;
pub mod gpu_forward;
pub mod moe_hybrid;
pub mod nemochonk;
pub mod openai_server;
pub mod qwen3;
pub mod qwen4_moe;
pub mod qwen4_vision;
pub mod tokenizer;
pub mod wgsl_compute;

pub use cpu_ref::{
    bf16_to_f32, dequant_iq4_nl_block, dequant_iq4_xs_block, dequant_mxfp4_block, dequant_q4_0_block,
    dequant_q4_k_block, dequant_q5_k_block, dequant_q6_k_block, dequant_q8_0_block,
    e8m0_to_fp32_half, f16_to_f32, gemv_any_cpu, gemv_bf16_cpu, gemv_f16_cpu, gemv_f32_cpu,
    gemv_iq4_nl_cpu, gemv_iq4_xs_cpu, gemv_mxfp4_cpu, gemv_q4_k_cpu, gemv_q5_k_cpu, gemv_q6_k_cpu,
    gemv_q8_0_cpu, matmul_f32_cpu, moe_topk_route, rmsnorm_cpu, rope_imrope_inplace,
    rope_neox_inplace, silu_swiglu_cpu, softmax_inplace,
};
pub use gguf_tensors::{GgmlType, GgufMetaVal, GgufTensorEntry, GgufTensorIndex};
pub use moe_hybrid::{MoeHybridConfig, MoeHybridProbeReport, probe_moe_layer_live};
pub use nemochonk::{NemochonkConfig, NemochonkModel};
pub use openai_server::{
    parse_qwen3_tool_calls, render_mistral_tekken, render_qwen3_chatml, serve_openai_http,
    serve_openai_http_with_opts,
};
pub use qwen3::{Qwen3Config, Qwen3GenStats, Qwen3Model, SamplingConfig, sample_from_logits};
pub use qwen4_moe::{Qwen4MoeConfig, Qwen4MoeModel};
pub use qwen4_vision::{
    DecodedRgbImage, EncodedImageTokens, Qwen4VisionConfig, Qwen4VisionModel,
    discover_mmproj_for_model, load_rgb_image_any,
};
pub use tokenizer::GgufBpeTokenizer;
pub use wgsl_compute::{
    FullAttnGpuScratch, FullAttnGpuState, FullAttnGpuWeights, GdnGpuLayerState, GdnGpuLayerWeights,
    GdnGpuScratch, GpuMoeExpert, HcMixGpuJob, InferGpuEngine, LinearHcFusedOut, MoeGpuScratch,
    ParityBenchReport, ResidentAttnSpec, ResidentLayerSpec, ResidentSlab3, ResidentTokenConfig,
};

use anyhow::Result;
use std::path::Path;

/// Unified inference model wrapper dispatching by GGUF architecture (`qwen3`, `qwen4exp`, `qwen3moe`, `nemochonk`).
pub enum LoadedModel {
    Qwen3(Box<Qwen3Model>),
    Qwen4Moe(Box<Qwen4MoeModel>),
    Nemochonk(Box<NemochonkModel>),
}

impl LoadedModel {
    pub fn load(path: &Path, use_gpu: bool) -> Result<Self> {
        Self::load_with_mmproj(path, None, use_gpu)
    }

    pub fn load_with_mmproj(path: &Path, mmproj: Option<&Path>, use_gpu: bool) -> Result<Self> {
        let idx = GgufTensorIndex::open(path)?;
        match idx.arch.as_str() {
            "qwen4exp" | "qwen3moe" => Ok(Self::Qwen4Moe(Box::new(Qwen4MoeModel::load_with_mmproj(path, mmproj, use_gpu)?))),
            "nemochonk" => Ok(Self::Nemochonk(Box::new(NemochonkModel::load(path, use_gpu)?))),
            _ => Ok(Self::Qwen3(Box::new(Qwen3Model::load(path, use_gpu)?))),
        }
    }

    pub fn has_vision_support(&self) -> bool {
        match self {
            Self::Qwen3(_) | Self::Nemochonk(_) => false,
            Self::Qwen4Moe(m) => m.has_vision_bridge(),
        }
    }

    pub fn summary(&self) -> (String, usize, usize) {
        match self {
            Self::Qwen3(m) => ("qwen3".to_string(), m.cfg.n_layers, m.cfg.emb_dim),
            Self::Qwen4Moe(m) => (m.cfg.arch.clone(), m.cfg.n_layers, m.cfg.emb_dim),
            Self::Nemochonk(m) => (m.cfg.arch.clone(), m.cfg.n_layers, m.cfg.emb_dim),
        }
    }

    pub fn prewarm(&self) -> Result<()> {
        match self {
            Self::Qwen3(_) => Ok(()),
            Self::Qwen4Moe(m) => m.prewarm(),
            Self::Nemochonk(m) => m.prewarm(),
        }
    }

    pub fn generate_greedy(&self, prompt: &str, max_tokens: usize) -> Result<Qwen3GenStats> {
        match self {
            Self::Qwen3(m) => m.generate_greedy(prompt, max_tokens),
            Self::Qwen4Moe(m) => m.generate_greedy(prompt, max_tokens),
            Self::Nemochonk(m) => m.generate_greedy(prompt, max_tokens),
        }
    }

    pub fn generate_stream_sampled<F>(
        &self,
        prompt: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        cached_prefix: &mut Vec<u32>,
        on_piece: F,
    ) -> Result<Qwen3GenStats>
    where
        F: FnMut(&str) -> bool,
    {
        self.generate_stream_multimodal(prompt, &[], max_tokens, sampling, cached_prefix, on_piece)
    }

    pub fn generate_stream_multimodal<F>(
        &self,
        prompt: &str,
        image_sources: &[String],
        max_tokens: usize,
        sampling: &SamplingConfig,
        cached_prefix: &mut Vec<u32>,
        on_piece: F,
    ) -> Result<Qwen3GenStats>
    where
        F: FnMut(&str) -> bool,
    {
        match self {
            Self::Qwen3(m) => {
                if !image_sources.is_empty() {
                    anyhow::bail!("multimodal vision input requires Qwen4/VL model with mmproj");
                }
                m.generate_stream_sampled(prompt, max_tokens, sampling, cached_prefix, on_piece)
            }
            Self::Qwen4Moe(m) => {
                m.generate_stream_multimodal(prompt, image_sources, max_tokens, sampling, cached_prefix, on_piece)
            }
            Self::Nemochonk(m) => {
                if !image_sources.is_empty() {
                    anyhow::bail!("multimodal vision input requires Qwen4/VL model with mmproj");
                }
                m.generate_stream_sampled(prompt, max_tokens, sampling, cached_prefix, on_piece)
            }
        }
    }
}
