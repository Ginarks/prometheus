//! Pure-Rust + AMD Vulkan (`wgpu`) execution engine for Mistral-5-Nano (`nemochonk` architecture:
//! 3-stream static Hyper-Connections + 3-step Householder Gated Delta Product + NoPE MQA
//! with sparse Lightning Indexer + Latent 512-Expert Top-10 `MXFP4` MoE).

use std::sync::Mutex;

use crate::qwen4_moe::config::{MatWeight, TensorSliceDesc};
use crate::tokenizer::GgufBpeTokenizer;
use crate::wgsl_compute::InferGpuEngine;

pub mod config;
mod forward;
mod loader;
mod slab;
mod state;

pub use self::config::{
    NemochonkConfig, nemochonk_gdp_step_cpu, nemochonk_hc_read_cpu, nemochonk_hc_write_cpu,
    nemochonk_layernorm_cpu, nemochonk_moe_route_cpu, nemochonk_relu_clamp_sqr_cpu,
};
pub use self::forward::draft_ngram_tokens;
use self::config::*;
use self::slab::*;
use self::state::*;

pub struct NemochonkModel {
    pub cfg: NemochonkConfig,
    pub tok: GgufBpeTokenizer,
    gpu: Option<InferGpuEngine>,
    shards: Vec<MappedShard>,
    tok_embd: TensorSliceDesc,
    hc_head_cpu: HcReadCpu,
    hc_head_gpu: Option<wgpu::Buffer>,
    output: MatWeight,
    layers: Vec<NemochonkLayer>,
    slab: Option<NemoExpertSlab>,
    experts_cache: Mutex<NemoExpertLru>,
    gpu_rt: Option<Mutex<NemoGpuRuntime>>,
    state: Mutex<NemochonkState>,
}
