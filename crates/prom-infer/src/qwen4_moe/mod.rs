//! Pure-Rust + AMD Vulkan (`wgpu`) execution engine for `qwen4exp` (`Qwen4-35B-A3B`,
//! Hyper-Connections + GatedDeltaNet + PLE N-gram Embeddings + Gated GQA + 256-Expert Top-K MoE)
//! and `qwen3moe` GGUF models.

use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use crate::qwen4_vision::Qwen4VisionModel;
use crate::tokenizer::GgufBpeTokenizer;
use crate::wgsl_compute::{
    FullAttnGpuScratch, GdnGpuScratch, InferGpuEngine, MoeGpuScratch,
    MoeTransientArena,
};


pub(crate) mod config;
mod forward;
mod loader;
mod slab;
mod state;

use self::config::*;
use self::slab::*;
use self::state::*;

pub use self::config::{
    PleHashSpec, Qwen4MoeConfig, gdn_recurrent_step, grouped_rmsnorm, hc_combine_inplace,
    ple_dilated_conv_step, ple_hash_row_indices,
};

pub struct Qwen4MoeModel {
    pub cfg: Qwen4MoeConfig,
    pub tok: GgufBpeTokenizer,
    gpu: Option<InferGpuEngine>,
    gpu_scratch: Option<Mutex<MoeGpuScratch>>,
    moe_arena: Option<Mutex<MoeTransientArena>>,
    gdn_scratch: Option<Mutex<GdnGpuScratch>>,
    full_scratch: Option<Mutex<FullAttnGpuScratch>>,
    shards: Vec<File>,
    tok_embd: TensorSliceDesc,
    ple_embd: Option<TensorSliceDesc>,
    layers: Vec<Qwen4MoeLayer>,
    hc_head: Option<HcMixerWeights>,
    output_norm: Option<Vec<f32>>,
    output: MatWeight,
    mtp: Option<Qwen4MtpBlock>,
    vram_slab: Option<ExpertVramSlab>,
    resident_ready: AtomicBool,
    experts_cache: Mutex<ExpertLruCache>,
    state: Mutex<Qwen4MoeState>,
    mmproj_path: Option<PathBuf>,
    vision: Mutex<Option<Arc<Qwen4VisionModel>>>,
}

type ResidentBatchOut = (Vec<f32>, Vec<f32>, Option<u32>);
type ResidentBatchArgmaxOut = (Vec<f32>, Vec<f32>, Vec<u32>);

