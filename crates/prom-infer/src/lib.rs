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
pub mod openai_server;
pub mod qwen3;
pub mod tokenizer;
pub mod wgsl_compute;

pub use cpu_ref::{
    dequant_q4_0_block, dequant_q4_k_block, dequant_q6_k_block, dequant_q8_0_block, f16_to_f32,
    gemv_q4_k_cpu, gemv_q6_k_cpu, gemv_q8_0_cpu, matmul_f32_cpu, rmsnorm_cpu, rope_neox_inplace,
    silu_swiglu_cpu, softmax_inplace,
};
pub use gguf_tensors::{GgmlType, GgufMetaVal, GgufTensorEntry, GgufTensorIndex};
pub use openai_server::{parse_qwen3_tool_calls, render_qwen3_chatml, serve_openai_http};
pub use qwen3::{Qwen3Config, Qwen3GenStats, Qwen3Model};
pub use tokenizer::GgufBpeTokenizer;
pub use wgsl_compute::{InferGpuEngine, ParityBenchReport};
