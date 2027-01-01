//! Pure-Rust GGUF tensor engine & `wgpu` Vulkan/RADV WGSL compute kernels (`FerrousLLM`-inspired).
//!
//! Provides:
//! - Random-access GGUF v2/v3 tensor directory parsing & split-shard reading (`gguf_tensors`)
//! - Exact pure-Rust CPU reference & Rayon kernels (`cpu_ref`: F32 matmul, Q8_0 GEMV, Q4_0 dequant, RMSNorm, SiLU)
//! - Headless `wgpu 27` Vulkan/WGSL compute backend (`wgsl_compute`) targeting AMD RADV & portable GPUs
//!   with parity checks against the CPU oracle.

pub mod cpu_ref;
pub mod gguf_tensors;
pub mod wgsl_compute;

pub use cpu_ref::{
    dequant_q4_0_block, dequant_q8_0_block, f16_to_f32, gemv_q8_0_cpu, matmul_f32_cpu,
    rmsnorm_cpu, silu_swiglu_cpu, softmax_inplace,
};
pub use gguf_tensors::{GgmlType, GgufTensorEntry, GgufTensorIndex};
pub use wgsl_compute::{InferGpuEngine, ParityBenchReport};
