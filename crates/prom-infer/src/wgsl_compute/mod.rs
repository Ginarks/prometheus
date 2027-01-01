//! Headless `wgpu 27` Vulkan/WGSL compute backend (`AMD RADV` Wave32 collaborative kernels).
//!
//! Uses 32-thread workgroup cooperative reductions per output row across packed `Q8_0`, `Q4_K`,
//! and `Q6_K` GGML blocks, batched multi-GEMV encoder submissions, and bit-exact WGSL `f16` decode.

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::Serialize;
use wgpu::util::DeviceExt;

use crate::cpu_ref::{gemv_q4_k_cpu, gemv_q6_k_cpu, gemv_q8_0_cpu, matmul_f32_cpu};
use crate::gguf_tensors::GgmlType;


mod attn;
mod hc_moe;
mod kernels_model;
mod kernels_quant;
mod nemochonk;
mod resident;

pub use self::nemochonk::{
    NemoFullAttnDims, NemoGdpDims, NemoGemvDims, NemoHcDims, NemoIndexerScoreDims,
    NemoMoeRouteDims, NemoSparseAttnDims,
};
use self::nemochonk::NemoPipelines;

use self::kernels_model::*;
use self::kernels_quant::*;
pub use self::kernels_quant::MATMUL_F32_WGSL;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct UniformDims {
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub pad: u32,
}

// SAFETY: UniformDims consists purely of tightly-packed `u32` fields with no padding.
unsafe impl bytemuck::Zeroable for UniformDims {}
unsafe impl bytemuck::Pod for UniformDims {}

#[derive(Debug, Clone, Serialize)]
pub struct ParityBenchReport {
    pub backend: String,
    pub adapter_name: String,
    pub f32_max_abs_err: f32,
    pub f32_gpu_ms: f64,
    pub q8_max_abs_err: f32,
    pub q8_gpu_ms: f64,
    pub q8_cpu_ms: f64,
    pub q4k_max_abs_err: f32,
    pub q4k_gpu_ms: f64,
    pub q6k_max_abs_err: f32,
    pub q6k_gpu_ms: f64,
    pub parity_ok: bool,
}

pub struct InferGpuEngine {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub backend_name: String,
    pub adapter_name: String,
    pub has_subgroups: bool,
    pub(super) matmul_pipe: wgpu::ComputePipeline,
    pub(super) gemv_f32_pipe: wgpu::ComputePipeline,
    pub(super) gemv_bf16_pipe: wgpu::ComputePipeline,
    pub(super) gemv_q8_pipe: wgpu::ComputePipeline,
    pub(super) gemv_q4k_pipe: wgpu::ComputePipeline,
    pub(super) gemv_q5k_pipe: wgpu::ComputePipeline,
    pub(super) gemv_q6k_pipe: wgpu::ComputePipeline,
    pub(super) gemv_iq4xs_pipe: wgpu::ComputePipeline,
    pub(super) gemv_mxfp4_pipe: wgpu::ComputePipeline,
    pub(super) gemm_f32_pipe: wgpu::ComputePipeline,
    pub(super) gemm_bf16_pipe: wgpu::ComputePipeline,
    pub(super) gemm_q8_pipe: wgpu::ComputePipeline,
    pub(super) gemm_q4k_pipe: wgpu::ComputePipeline,
    pub(super) gemm_q5k_pipe: wgpu::ComputePipeline,
    pub(super) gemm_q6k_pipe: wgpu::ComputePipeline,
    pub(super) gemm_iq4xs_pipe: wgpu::ComputePipeline,
    pub(super) gemm_mxfp4_pipe: wgpu::ComputePipeline,
    pub(super) moe_swiglu_pipe: wgpu::ComputePipeline,
    pub(super) moe_weighted_sum_pipe: wgpu::ComputePipeline,
    pub(super) moe_sum_hc_combine_pipe: wgpu::ComputePipeline,
    pub(super) moe_gather_sum_pipe: wgpu::ComputePipeline,
    pub(super) moe_slab_gu_q4k_pipe: wgpu::ComputePipeline,
    pub(super) moe_slab_gu_iq4xs_pipe: wgpu::ComputePipeline,
    pub(super) moe_slab_down_q4k_pipe: wgpu::ComputePipeline,
    pub(super) moe_slab_down_iq4xs_pipe: wgpu::ComputePipeline,
    pub(super) moe_gpu_route_pipe: wgpu::ComputePipeline,
    pub(super) moe_gpu_group_pipe: wgpu::ComputePipeline,
    pub(super) moe_slab3_gu_q4k_pipe: wgpu::ComputePipeline,
    pub(super) moe_slab3_gu_iq4xs_pipe: wgpu::ComputePipeline,
    pub(super) moe_slab3_down_q4k_pipe: wgpu::ComputePipeline,
    pub(super) moe_slab3_down_iq4xs_pipe: wgpu::ComputePipeline,
    pub(super) moe_slab3_gemm_gu_q4k_pipe: wgpu::ComputePipeline,
    pub(super) moe_slab3_gemm_gu_iq4xs_pipe: wgpu::ComputePipeline,
    pub(super) moe_slab3_gemm_down_q4k_pipe: wgpu::ComputePipeline,
    pub(super) moe_slab3_gemm_down_iq4xs_pipe: wgpu::ComputePipeline,
    pub(super) hc_rmsnorm_pipe: wgpu::ComputePipeline,
    pub(super) hc_scale_silu_pipe: wgpu::ComputePipeline,
    pub(super) hc_down_silu_q8_pipe: wgpu::ComputePipeline,
    pub(super) hc_up_mix_q6k_pipe: wgpu::ComputePipeline,
    pub(super) hc_gate_mix_pipe: wgpu::ComputePipeline,
    pub(super) hc_combine_pipe: wgpu::ComputePipeline,
    pub(super) gdn_conv_silu_pipe: wgpu::ComputePipeline,
    pub(super) gdn_delta_norm_pipe: wgpu::ComputePipeline,
    pub(super) gdn_delta_split_pipe: wgpu::ComputePipeline,
    pub(super) gdn_conv_batch_pipe: wgpu::ComputePipeline,
    pub(super) gdn_delta_batch_pipe: wgpu::ComputePipeline,
    pub(super) gdn_norm_gate_batch_pipe: wgpu::ComputePipeline,
    pub(crate) fused_gu_q4k_gemv_pipe: wgpu::ComputePipeline,
    pub(super) fused_gu_iq4xs_gemv_pipe: wgpu::ComputePipeline,
    pub(super) fused_gu_q8_gemv_pipe: wgpu::ComputePipeline,
    pub(super) full_attn_qk_rope_pipe: wgpu::ComputePipeline,
    pub(super) full_attn_gqa_pipe: wgpu::ComputePipeline,
    pub(super) full_attn_gqa_splitk_p1_pipe: wgpu::ComputePipeline,
    pub(super) full_attn_gqa_splitk_p2_pipe: wgpu::ComputePipeline,
    pub(super) full_attn_qk_rope_batch_pipe: wgpu::ComputePipeline,
    pub(super) full_attn_gqa_batch_pipe: wgpu::ComputePipeline,
    pub(super) argmax_p1_pipe: wgpu::ComputePipeline,
    pub(super) argmax_p2_pipe: wgpu::ComputePipeline,
    pub(in crate::wgsl_compute) nemo_pipes: NemoPipelines,
    pub(super) gemm_scratch: Mutex<GemmScratch>,
    pub(super) hc_scratch: Mutex<HcGpuScratch>,
}

/// Shared descriptor for a single Hyper-Connection mixer dispatch (+ optional MoE router projection).
pub struct HcMixGpuJob<'a> {
    pub hc: usize,
    pub emb_dim: usize,
    pub low_rank: usize,
    pub rms_eps: f32,
    pub norm_buf: &'a wgpu::Buffer,
    pub down_buf: &'a wgpu::Buffer,
    pub down_ty: GgmlType,
    pub has_inject: bool,
    pub up_buf: &'a wgpu::Buffer,
    pub up_ty: GgmlType,
    pub router: Option<(&'a wgpu::Buffer, GgmlType, usize)>,
}

/// Outputs of a fused GDN linear-attention + Hyper-Connection decode step.
pub struct LinearHcFusedOut {
    pub res_hc: Vec<f32>,
    pub ffn_in: Vec<f32>,
    pub ffn_inject: Vec<f32>,
    pub router_logits: Vec<f32>,
}

/// Resident 3-bank GPU MoE slab + expert directory descriptor (for 0-stall 1-submit token execution).
pub struct ResidentSlab3<'a> {
    pub slots_per_bank: usize,
    pub g_words: usize,
    pub u_words: usize,
    pub d_words: usize,
    pub g_banks: [&'a wgpu::Buffer; 3],
    pub u_banks: [&'a wgpu::Buffer; 3],
    pub d_banks: [&'a wgpu::Buffer; 3],
    pub dir_buf: &'a wgpu::Buffer,
}

pub enum ResidentAttnSpec<'a> {
    Linear {
        st: &'a GdnGpuLayerState,
        w: GdnGpuLayerWeights<'a>,
    },
    Full {
        kv_st: &'a mut FullAttnGpuState,
        w: FullAttnGpuWeights<'a>,
    },
}

pub struct ResidentLayerSpec<'a> {
    pub layer_idx: usize,
    pub attn_hc: HcMixGpuJob<'a>,
    pub ffn_hc: HcMixGpuJob<'a>,
    pub attn: ResidentAttnSpec<'a>,
    pub gdn_snaps: &'a [&'a GdnGpuLayerState],
    pub gate_ty: GgmlType,
    pub up_ty: GgmlType,
    pub down_ty: GgmlType,
    pub shexp_gate_inp: Option<&'a wgpu::Buffer>,
    pub shexp_gu: Option<(&'a wgpu::Buffer, GgmlType, &'a wgpu::Buffer, GgmlType)>,
    pub shexp_down: Option<(&'a wgpu::Buffer, GgmlType)>,
}

pub struct ResidentTokenConfig {
    pub hc: usize,
    pub emb_dim: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub h_k: usize,
    pub h_v: usize,
    pub s_k: usize,
    pub s_v: usize,
    pub d_conv: usize,
    pub pos: usize,
    pub kv_write_len: usize,
    pub freq_base: f32,
    pub vocab_size: usize,
    pub head_out_ty: GgmlType,
    pub readback_x_hc: bool,
    pub batch_m: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct MoeCombineUniform {
    pub(super) n_slots: u32,
    pub(super) dim: u32,
    pub(super) stride: u32,
    pub(super) hc: u32,
    pub(super) m: u32,
    pub(super) top_k: u32,
    pub(super) sh_base_f: u32,
    pub(super) has_shexp: u32,
}

unsafe impl bytemuck::Zeroable for MoeCombineUniform {}
unsafe impl bytemuck::Pod for MoeCombineUniform {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RouteParamsUniform {
    pub(super) layer_idx: u32,
    pub(super) n_experts: u32,
    pub(super) top_k: u32,
    pub(super) slots_per_bank: u32,
    pub(super) g_words: u32,
    pub(super) u_words: u32,
    pub(super) d_words: u32,
    pub(super) emb_dim: u32,
    pub(super) ffn_stride_f: u32,
    pub(super) emb_stride_f: u32,
    pub(super) has_shexp: u32,
    pub(super) _p0: u32,
}

// SAFETY: RouteParamsUniform consists purely of tightly-packed `u32` fields.
unsafe impl bytemuck::Zeroable for RouteParamsUniform {}
unsafe impl bytemuck::Pod for RouteParamsUniform {}

pub(super) struct HcGpuScratch {
    pub(super) x_buf: wgpu::Buffer,
    pub(super) x_cap: u64,
    pub(super) xn_buf: wgpu::Buffer,
    pub(super) xn_cap: u64,
    pub(super) li_buf: wgpu::Buffer,
    pub(super) li_cap: u64,
    pub(super) lo_buf: wgpu::Buffer,
    pub(super) lo_cap: u64,
    pub(super) inj_buf: wgpu::Buffer,
    pub(super) inj_cap: u64,
    pub(super) gate_buf: wgpu::Buffer,
    pub(super) gate_cap: u64,
    pub(super) mixed_buf: wgpu::Buffer,
    pub(super) mixed_cap: u64,
    pub(super) router_buf: wgpu::Buffer,
    pub(super) router_cap: u64,
    pub(super) staging_buf: wgpu::Buffer,
    pub(super) staging_cap: u64,
    pub(super) norm_dims_buf: wgpu::Buffer,
    pub(super) silu_dims_buf: wgpu::Buffer,
    pub(super) ffn_silu_dims_buf: wgpu::Buffer,
    pub(super) head_silu_dims_buf: wgpu::Buffer,
    pub(super) mix_dims_buf: wgpu::Buffer,
    pub(super) combine_dims_buf: wgpu::Buffer,
    pub(super) argmax_val_buf: wgpu::Buffer,
    pub(super) argmax_idx_buf: wgpu::Buffer,
    pub(super) argmax_dims_buf: wgpu::Buffer,
    pub(super) last_argmax_n: usize,
    pub(super) dims_cache: HashMap<(usize, usize, usize), wgpu::Buffer>,
    pub(super) batch_cache: HashMap<usize, wgpu::Buffer>,
    pub(super) alloc_epoch: u64,
    pub(super) bg_cache: HashMap<(u8, usize, usize, u64), wgpu::BindGroup>,
    pub(super) last_dims_sig: Option<[u32; 8]>,
}

impl HcGpuScratch {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let mk_rw = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let mk_uni = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<UniformDims>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let small = 64 * 1024;
        let big = 2 * 1024 * 1024;
        Self {
            x_buf: mk_rw("hc_x", big, rw),
            x_cap: big,
            xn_buf: mk_rw("hc_xn", big, rw),
            xn_cap: big,
            li_buf: mk_rw("hc_li", small, rw),
            li_cap: small,
            lo_buf: mk_rw("hc_lo", small, rw),
            lo_cap: small,
            inj_buf: mk_rw("hc_inj", 4096, rw),
            inj_cap: 4096,
            gate_buf: mk_rw("hc_gate", big, rw),
            gate_cap: big,
            mixed_buf: mk_rw("hc_mixed", 512 * 1024, rw),
            mixed_cap: 512 * 1024,
            router_buf: mk_rw("hc_router", small, rw),
            router_cap: small,
            staging_buf: mk_rw("hc_staging", big, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            staging_cap: big,
            norm_dims_buf: mk_uni("hc_norm_dims"),
            silu_dims_buf: mk_uni("hc_silu_dims"),
            ffn_silu_dims_buf: mk_uni("hc_ffn_silu_dims"),
            head_silu_dims_buf: mk_uni("hc_head_silu_dims"),
            mix_dims_buf: mk_uni("hc_mix_dims"),
            combine_dims_buf: mk_uni("hc_combine_dims"),
            argmax_val_buf: mk_rw("hc_argmax_val", 1024, rw),
            argmax_idx_buf: mk_rw("hc_argmax_idx", 1024, rw),
            argmax_dims_buf: mk_uni("hc_argmax_dims"),
            last_argmax_n: 0,
            dims_cache: HashMap::new(),
            batch_cache: HashMap::new(),
            alloc_epoch: 0,
            bg_cache: HashMap::new(),
            last_dims_sig: None,
        }
    }

    pub(super) fn ensure(device: &wgpu::Device, buf: &mut wgpu::Buffer, cap: &mut u64, needed: u64, label: &str, usage: wgpu::BufferUsages) -> bool {
        if needed > *cap {
            let new_cap = needed.next_power_of_two().max(4096);
            *buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: new_cap,
                usage,
                mapped_at_creation: false,
            });
            *cap = new_cap;
            true
        } else {
            false
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn ensure_all(
        &mut self,
        device: &wgpu::Device,
        x_bytes: u64,
        li_bytes: u64,
        lo_bytes: u64,
        inj_bytes: u64,
        mixed_bytes: u64,
        router_bytes: u64,
        total_stage: u64,
    ) {
        let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let mut changed = false;
        changed |= Self::ensure(device, &mut self.x_buf, &mut self.x_cap, x_bytes, "hc_x", rw);
        changed |= Self::ensure(device, &mut self.xn_buf, &mut self.xn_cap, x_bytes, "hc_xn", rw);
        changed |= Self::ensure(device, &mut self.li_buf, &mut self.li_cap, li_bytes, "hc_li", rw);
        changed |= Self::ensure(device, &mut self.lo_buf, &mut self.lo_cap, lo_bytes, "hc_lo", rw);
        changed |= Self::ensure(device, &mut self.inj_buf, &mut self.inj_cap, inj_bytes, "hc_inj", rw);
        changed |= Self::ensure(device, &mut self.gate_buf, &mut self.gate_cap, x_bytes, "hc_gate", rw);
        changed |= Self::ensure(device, &mut self.mixed_buf, &mut self.mixed_cap, mixed_bytes, "hc_mixed", rw);
        if router_bytes > 0 {
            changed |= Self::ensure(device, &mut self.router_buf, &mut self.router_cap, router_bytes, "hc_router", rw);
        }
        changed |= Self::ensure(
            device,
            &mut self.staging_buf,
            &mut self.staging_cap,
            total_stage,
            "hc_staging",
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        if changed {
            self.alloc_epoch = self.alloc_epoch.wrapping_add(1);
            self.bg_cache.clear();
        }
    }
}

pub(super) struct GemmScratch {
    pub(super) x_buf: wgpu::Buffer,
    pub(super) x_cap: u64,
    pub(super) out_buf: wgpu::Buffer,
    pub(super) out_cap: u64,
    pub(super) staging_buf: wgpu::Buffer,
    pub(super) staging_cap: u64,
    pub(super) dims_cache: HashMap<(usize, usize, usize), wgpu::Buffer>,
    pub(super) batch_cache: HashMap<usize, wgpu::Buffer>,
}

impl GemmScratch {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let mk = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let init_cap = 1024 * 1024;
        Self {
            x_buf: mk("gemm_sc_x", init_cap, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST),
            x_cap: init_cap,
            out_buf: mk("gemm_sc_out", init_cap, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC),
            out_cap: init_cap,
            staging_buf: mk("gemm_sc_staging", init_cap, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            staging_cap: init_cap,
            dims_cache: HashMap::new(),
            batch_cache: HashMap::new(),
        }
    }

    pub(super) fn ensure_x(&mut self, device: &wgpu::Device, bytes: u64) {
        if bytes > self.x_cap {
            let cap = bytes.next_power_of_two();
            self.x_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gemm_sc_x"),
                size: cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.x_cap = cap;
        }
    }

    pub(super) fn ensure_out(&mut self, device: &wgpu::Device, bytes: u64) {
        if bytes > self.out_cap {
            let cap = bytes.next_power_of_two();
            self.out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gemm_sc_out"),
                size: cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.out_cap = cap;
        }
        if bytes > self.staging_cap {
            let cap = bytes.next_power_of_two();
            self.staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gemm_sc_staging"),
                size: cap,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.staging_cap = cap;
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GdnUniformDims {
    pub h_k: u32,
    pub h_v: u32,
    pub s_k: u32,
    pub s_v: u32,
    pub n_qkv: u32,
    pub eps_bits: u32,
    pub _p0: u32,
    pub _p1: u32,
}

// SAFETY: GdnUniformDims consists purely of tightly-packed `u32` fields with no padding.
unsafe impl bytemuck::Zeroable for GdnUniformDims {}
unsafe impl bytemuck::Pod for GdnUniformDims {}

pub struct GdnGpuLayerState {
    pub conv_hist_buf: wgpu::Buffer,
    pub conv_hist_bytes: u64,
    pub ssm_state_buf: wgpu::Buffer,
    pub ssm_state_bytes: u64,
}

pub struct GdnGpuLayerWeights<'a> {
    pub qkv_gate_buf: &'a wgpu::Buffer,
    pub qkv_gate_ty: GgmlType,
    pub beta_alpha_buf: &'a wgpu::Buffer,
    pub beta_alpha_ty: GgmlType,
    pub conv1d_w_buf: &'a wgpu::Buffer,
    pub meta_buf: &'a wgpu::Buffer,
    pub ssm_out_buf: &'a wgpu::Buffer,
    pub ssm_out_ty: GgmlType,
}

pub struct GdnGpuScratch {
    pub(super) max_tokens: usize,
    pub(super) emb_dim: usize,
    pub(super) n_qkv: usize,
    pub(super) v_dim: usize,
    pub(super) qkvz_dim: usize,
    pub(super) ba_dim: usize,
    pub(super) x_buf: wgpu::Buffer,
    pub(super) qkvz_buf: wgpu::Buffer,
    pub(super) ba_buf: wgpu::Buffer,
    pub(super) qkv_silu_buf: wgpu::Buffer,
    pub(super) o_raw_buf: wgpu::Buffer,
    pub(super) normed_z_buf: wgpu::Buffer,
    pub(super) out_buf: wgpu::Buffer,
    pub(super) staging_buf: wgpu::Buffer,
    pub(super) conv_dims_buf: wgpu::Buffer,
    pub(super) gdn_dims_buf: wgpu::Buffer,
    pub(super) batch_m_buf: wgpu::Buffer,
    pub(super) qkv_dims_cache: HashMap<(usize, usize, usize), wgpu::Buffer>,
    pub(super) bg_cache: HashMap<(u8, usize, usize, u64), wgpu::BindGroup>,
    pub(super) last_dims_sig: Option<[u32; 8]>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FullAttnUniformDims {
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub pos: u32,
    pub kv_seq_len: u32,
    pub gated_q: u32,
    pub flags: u32,
    pub eps_bits: u32,
    pub freq_base_bits: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
    pub _p5: u32,
}

unsafe impl bytemuck::Zeroable for FullAttnUniformDims {}
unsafe impl bytemuck::Pod for FullAttnUniformDims {}

pub struct FullAttnGpuState {
    pub k_buf: wgpu::Buffer,
    pub v_buf: wgpu::Buffer,
    pub cap_tokens: usize,
    pub len_tokens: usize,
    pub kv_stride_f32: usize,
    pub kv_epoch: u64,
}

pub struct FullAttnGpuWeights<'a> {
    pub q_buf: &'a wgpu::Buffer,
    pub q_ty: GgmlType,
    pub q_rows: usize,
    pub k_buf: &'a wgpu::Buffer,
    pub k_ty: GgmlType,
    pub v_buf: &'a wgpu::Buffer,
    pub v_ty: GgmlType,
    pub o_buf: &'a wgpu::Buffer,
    pub o_ty: GgmlType,
    pub qk_norm_buf: &'a wgpu::Buffer,
    pub gated_q: bool,
    pub has_q_norm: bool,
    pub has_k_norm: bool,
}

pub struct FullAttnGpuScratch {
    pub(super) max_tokens: usize,
    pub(super) n_heads: usize,
    pub(super) n_kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) rope_dim: usize,
    pub(super) q_full_buf: wgpu::Buffer,
    pub(super) k_in_buf: wgpu::Buffer,
    pub(super) v_in_buf: wgpu::Buffer,
    pub(super) q_work_buf: wgpu::Buffer,
    pub(super) ctx_out_buf: wgpu::Buffer,
    pub(super) splitk_buf: wgpu::Buffer,
    pub(super) o_out_buf: wgpu::Buffer,
    pub(super) staging_buf: wgpu::Buffer,
    pub(super) dims_ring_buf: wgpu::Buffer,
    pub(super) mat_dims_cache: HashMap<(usize, usize, usize), wgpu::Buffer>,
    pub(super) bg_cache: HashMap<(u8, usize, usize, u64), wgpu::BindGroup>,
}

#[derive(Clone, Copy)]
pub struct GpuMoeExpert<'a> {
    pub weight: f32,
    pub gate_buf: &'a wgpu::Buffer,
    pub gate_ty: GgmlType,
    pub gate_off: u64,
    pub gate_sz: Option<NonZeroU64>,
    pub up_buf: &'a wgpu::Buffer,
    pub up_ty: GgmlType,
    pub up_off: u64,
    pub up_sz: Option<NonZeroU64>,
    pub down_buf: &'a wgpu::Buffer,
    pub down_ty: GgmlType,
    pub down_off: u64,
    pub down_sz: Option<NonZeroU64>,
}

impl<'a> GpuMoeExpert<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn whole(
        weight: f32,
        gate_buf: &'a wgpu::Buffer,
        gate_ty: GgmlType,
        up_buf: &'a wgpu::Buffer,
        up_ty: GgmlType,
        down_buf: &'a wgpu::Buffer,
        down_ty: GgmlType,
    ) -> Self {
        Self {
            weight,
            gate_buf,
            gate_ty,
            gate_off: 0,
            gate_sz: None,
            up_buf,
            up_ty,
            up_off: 0,
            up_sz: None,
            down_buf,
            down_ty,
            down_off: 0,
            down_sz: None,
        }
    }
}

pub struct MoeTransientArena {
    pub g_buf: wgpu::Buffer,
    pub(super) g_cap: u64,
    pub u_buf: wgpu::Buffer,
    pub(super) u_cap: u64,
    pub d_buf: wgpu::Buffer,
    pub(super) d_cap: u64,
}

pub(super) fn buf_slice_res<'a>(buf: &'a wgpu::Buffer, offset: u64, size: Option<NonZeroU64>) -> wgpu::BindingResource<'a> {
    if offset == 0 && size.is_none() {
        buf.as_entire_binding()
    } else {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: buf,
            offset,
            size,
        })
    }
}

pub struct MoeGpuScratch {
    pub(super) max_slots: usize,
    pub(super) max_tokens: usize,
    pub(super) emb_dim: usize,
    pub(super) ffn_dim: usize,
    pub(super) ffn_stride_f: usize,
    pub(super) emb_stride_f: usize,
    pub(super) w_stride_f: usize,
    pub(super) x_buf: wgpu::Buffer,
    pub(super) slot_x_buf: wgpu::Buffer,
    pub(super) gate_act_buf: wgpu::Buffer,
    pub(super) up_act_buf: wgpu::Buffer,
    pub(super) swiglu_buf: wgpu::Buffer,
    pub(super) down_out_buf: wgpu::Buffer,
    pub(super) weights_buf: wgpu::Buffer,
    pub(super) slot_idx_buf: wgpu::Buffer,
    pub(super) gu_slot_offs_buf: wgpu::Buffer,
    pub(super) down_slot_offs_buf: wgpu::Buffer,
    pub(super) grp_meta_buf: wgpu::Buffer,
    pub(super) dummy_shexp_inp: wgpu::Buffer,
    pub(super) sum_out_buf: wgpu::Buffer,
    pub(super) staging_buf: wgpu::Buffer,
    pub(super) swiglu_dims_buf: wgpu::Buffer,
    pub(super) gather_dims_buf: wgpu::Buffer,
    pub(super) sum_dims_cache: HashMap<usize, wgpu::Buffer>,
    pub(super) slab_gu_dims_cache: HashMap<(usize, usize, usize, usize), wgpu::Buffer>,
    pub(super) slab_down_dims_cache: HashMap<(usize, usize, usize, usize), wgpu::Buffer>,
    pub(super) gemv_dims_cache: HashMap<(usize, usize, usize), wgpu::Buffer>,
    pub(super) route_params_cache: HashMap<(usize, usize, usize), wgpu::Buffer>,
    pub(super) batch_dims_cache: HashMap<usize, wgpu::Buffer>,
    pub(super) bg_cache: HashMap<(u8, usize, usize, u64), wgpu::BindGroup>,
}

pub(crate) fn validate_and_create_pipeline_caps(
    device: &wgpu::Device,
    label: &str,
    src: &str,
    allow_subgroups: bool,
) -> Result<wgpu::ComputePipeline> {
    let module_naga = naga::front::wgsl::parse_str(src)
        .map_err(|e| anyhow::anyhow!("WGSL parse failed ({label}): {e:?}"))?;
    let caps = if allow_subgroups {
        naga::valid::Capabilities::SUBGROUP | naga::valid::Capabilities::SUBGROUP_BARRIER
    } else {
        naga::valid::Capabilities::empty()
    };
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        caps,
    );
    let _ = validator
        .validate(&module_naga)
        .map_err(|e| anyhow::anyhow!("WGSL validation failed ({label}): {e:?}"))?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    Ok(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    }))
}

pub(crate) fn validate_and_create_pipeline(
    device: &wgpu::Device,
    label: &str,
    src: &str,
) -> Result<wgpu::ComputePipeline> {
    validate_and_create_pipeline_caps(device, label, src, false)
}

pub(super) fn request_adapter(backends: wgpu::Backends, fallback: bool) -> Option<wgpu::Adapter> {
    let inst = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends,
        ..Default::default()
    });
    let prefs = if fallback {
        vec![wgpu::PowerPreference::None]
    } else {
        vec![wgpu::PowerPreference::HighPerformance, wgpu::PowerPreference::LowPower]
    };
    for pref in prefs {
        if let Ok(a) = futures::executor::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: pref,
            compatible_surface: None,
            force_fallback_adapter: fallback,
        })) {
            return Some(a);
        }
    }
    None
}

pub(super) fn pad_to_4(bytes: &[u8]) -> Vec<u8> {
    let mut v = bytes.to_vec();
    while !v.len().is_multiple_of(4) {
        v.push(0);
    }
    v
}


impl InferGpuEngine {
    pub fn new() -> Result<Self> {
        static GPU_INIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _init_guard = GPU_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let adapter = request_adapter(wgpu::Backends::VULKAN, false)
            .or_else(|| request_adapter(wgpu::Backends::GL, false))
            .or_else(|| request_adapter(wgpu::Backends::VULKAN, true))
            .or_else(|| request_adapter(wgpu::Backends::all(), true))
            .context("no Vulkan/GL wgpu compute adapter found")?;
        let info = adapter.get_info();
        let backend_name = format!("{:?}", info.backend);
        let adapter_name = info.name.clone();
        let has_subgroups = adapter.features().contains(wgpu::Features::SUBGROUP);
        let req_feats = if has_subgroups {
            wgpu::Features::SUBGROUP
        } else {
            wgpu::Features::empty()
        };

        let (device, queue) = futures::executor::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("prom-infer-device"),
                required_features: req_feats,
                required_limits: adapter.limits(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            },
        ))
        .map_err(|e| anyhow::anyhow!("request_device on {adapter_name} failed: {e}"))?;

        let matmul_pipe = validate_and_create_pipeline(&device, "matmul_f32", MATMUL_F32_WGSL)?;
        let gemv_f32_pipe = validate_and_create_pipeline_caps(&device, "gemv_f32", &build_gemv_f32_wgsl(has_subgroups), has_subgroups)?;
        let gemv_bf16_pipe = validate_and_create_pipeline_caps(&device, "gemv_bf16", &build_gemv_bf16_wgsl(has_subgroups), has_subgroups)?;
        let gemv_q8_pipe = validate_and_create_pipeline_caps(&device, "gemv_q8_0", &build_gemv_q8_wgsl(has_subgroups), has_subgroups)?;
        let gemv_q4k_pipe = validate_and_create_pipeline_caps(&device, "gemv_q4_k", &build_gemv_q4k_wgsl(has_subgroups), has_subgroups)?;
        let gemv_q5k_pipe = validate_and_create_pipeline_caps(&device, "gemv_q5_k", &build_gemv_q5k_wgsl(has_subgroups), has_subgroups)?;
        let gemv_q6k_pipe = validate_and_create_pipeline_caps(&device, "gemv_q6_k", &build_gemv_q6k_wgsl(has_subgroups), has_subgroups)?;
        let gemv_iq4xs_pipe = validate_and_create_pipeline_caps(&device, "gemv_iq4_xs", &build_gemv_iq4xs_wgsl(has_subgroups), has_subgroups)?;
        let gemv_mxfp4_pipe = validate_and_create_pipeline_caps(&device, "gemv_mxfp4", &build_gemv_mxfp4_wgsl(has_subgroups), has_subgroups)?;
        let gemm_f32_pipe = validate_and_create_pipeline(&device, "gemm_f32", &build_gemm_f32_wgsl())?;
        let gemm_bf16_pipe = validate_and_create_pipeline(&device, "gemm_bf16", &build_gemm_bf16_wgsl())?;
        let gemm_q8_pipe = validate_and_create_pipeline(&device, "gemm_q8_0", &build_gemm_q8_wgsl())?;
        let gemm_q4k_pipe = validate_and_create_pipeline_caps(&device, "gemm_q4_k", &build_gemm_q4k_wgsl(has_subgroups), has_subgroups)?;
        let gemm_q5k_pipe = validate_and_create_pipeline(&device, "gemm_q5_k", &build_gemm_q5k_wgsl())?;
        let gemm_q6k_pipe = validate_and_create_pipeline(&device, "gemm_q6_k", &build_gemm_q6k_wgsl())?;
        let gemm_iq4xs_pipe = validate_and_create_pipeline(&device, "gemm_iq4_xs", &build_gemm_iq4xs_wgsl())?;
        let gemm_mxfp4_pipe = validate_and_create_pipeline(&device, "gemm_mxfp4", &build_gemm_mxfp4_wgsl())?;
        let moe_swiglu_pipe = validate_and_create_pipeline(&device, "moe_swiglu", build_moe_swiglu_wgsl())?;
        let moe_weighted_sum_pipe = validate_and_create_pipeline(&device, "moe_weighted_sum", build_moe_weighted_sum_wgsl())?;
        let moe_sum_hc_combine_pipe = validate_and_create_pipeline(&device, "moe_sum_hc_combine", build_moe_sum_hc_combine_wgsl())?;
        let moe_gather_sum_pipe = validate_and_create_pipeline(&device, "moe_gather_sum", build_moe_weighted_gather_sum_wgsl())?;
        let moe_slab_gu_q4k_pipe = validate_and_create_pipeline_caps(&device, "moe_slab_gu_q4k", &build_slab_gu_q4k_gemv_wgsl(has_subgroups), has_subgroups)?;
        let moe_slab_gu_iq4xs_pipe = validate_and_create_pipeline_caps(&device, "moe_slab_gu_iq4xs", &build_slab_gu_iq4xs_gemv_wgsl(has_subgroups), has_subgroups)?;
        let moe_slab_down_q4k_pipe = validate_and_create_pipeline_caps(&device, "moe_slab_down_q4k", &build_slab_down_q4k_wgsl(has_subgroups), has_subgroups)?;
        let moe_slab_down_iq4xs_pipe = validate_and_create_pipeline_caps(&device, "moe_slab_down_iq4xs", &build_slab_down_iq4xs_wgsl(has_subgroups), has_subgroups)?;
        let moe_gpu_route_pipe = validate_and_create_pipeline(&device, "moe_gpu_route", build_moe_gpu_route_wgsl())?;
        let moe_gpu_group_pipe = validate_and_create_pipeline(&device, "moe_gpu_group", build_moe_gpu_group_wgsl())?;
        let moe_slab3_gu_q4k_pipe = validate_and_create_pipeline_caps(&device, "moe_slab3_gu_q4k", &build_slab3_gu_q4k_gemv_wgsl(has_subgroups), has_subgroups)?;
        let moe_slab3_gu_iq4xs_pipe = validate_and_create_pipeline_caps(&device, "moe_slab3_gu_iq4xs", &build_slab3_gu_iq4xs_gemv_wgsl(has_subgroups), has_subgroups)?;
        let moe_slab3_down_q4k_pipe = validate_and_create_pipeline_caps(&device, "moe_slab3_down_q4k", &build_slab3_down_q4k_wgsl(has_subgroups), has_subgroups)?;
        let moe_slab3_down_iq4xs_pipe = validate_and_create_pipeline_caps(&device, "moe_slab3_down_iq4xs", &build_slab3_down_iq4xs_wgsl(has_subgroups), has_subgroups)?;
        let moe_slab3_gemm_gu_q4k_pipe = validate_and_create_pipeline_caps(&device, "moe_slab3_gemm_gu_q4k", &build_slab3_gemm_gu_wgsl(has_subgroups, false), has_subgroups)?;
        let moe_slab3_gemm_gu_iq4xs_pipe = validate_and_create_pipeline_caps(&device, "moe_slab3_gemm_gu_iq4xs", &build_slab3_gemm_gu_wgsl(has_subgroups, true), has_subgroups)?;
        let moe_slab3_gemm_down_q4k_pipe = validate_and_create_pipeline_caps(&device, "moe_slab3_gemm_down_q4k", &build_slab3_gemm_down_wgsl(has_subgroups, false), has_subgroups)?;
        let moe_slab3_gemm_down_iq4xs_pipe = validate_and_create_pipeline_caps(&device, "moe_slab3_gemm_down_iq4xs", &build_slab3_gemm_down_wgsl(has_subgroups, true), has_subgroups)?;
        let hc_rmsnorm_pipe = validate_and_create_pipeline_caps(&device, "hc_rmsnorm", &build_hc_rmsnorm_wgsl(has_subgroups), has_subgroups)?;
        let hc_scale_silu_pipe = validate_and_create_pipeline(&device, "hc_scale_silu", build_hc_scale_silu_wgsl())?;
        let hc_down_silu_q8_pipe = validate_and_create_pipeline_caps(&device, "hc_down_silu_q8", &build_hc_down_silu_q8_wgsl(has_subgroups), has_subgroups)?;
        let hc_up_mix_q6k_pipe = validate_and_create_pipeline_caps(&device, "hc_up_mix_q6k", &build_hc_up_mix_q6k_wgsl(has_subgroups), has_subgroups)?;
        let hc_gate_mix_pipe = validate_and_create_pipeline(&device, "hc_gate_mix", build_hc_gate_mix_wgsl())?;
        let hc_combine_pipe = validate_and_create_pipeline(&device, "hc_combine", build_hc_combine_wgsl())?;
        let gdn_conv_silu_pipe = validate_and_create_pipeline(&device, "gdn_conv_silu", build_gdn_conv_silu_wgsl())?;
        let gdn_delta_norm_pipe = validate_and_create_pipeline_caps(&device, "gdn_delta_norm", &build_gdn_delta_norm_wgsl(has_subgroups), has_subgroups)?;
        let gdn_delta_split_pipe = validate_and_create_pipeline_caps(&device, "gdn_delta_split", &build_gdn_delta_split_wgsl(has_subgroups), has_subgroups)?;
        let gdn_conv_batch_pipe = validate_and_create_pipeline(&device, "gdn_conv_batch", build_gdn_conv_batch_wgsl())?;
        let gdn_delta_batch_pipe = validate_and_create_pipeline_caps(&device, "gdn_delta_batch", &build_gdn_delta_batch_wgsl(has_subgroups), has_subgroups)?;
        let gdn_norm_gate_batch_pipe = validate_and_create_pipeline_caps(&device, "gdn_norm_gate_batch", &build_gdn_norm_gate_batch_wgsl(has_subgroups), has_subgroups)?;
        let fused_gu_q4k_gemv_pipe = validate_and_create_pipeline_caps(&device, "fused_gu_q4k_gemv", &build_fused_gu_q4k_gemv_wgsl(has_subgroups), has_subgroups)?;
        let fused_gu_iq4xs_gemv_pipe = validate_and_create_pipeline_caps(&device, "fused_gu_iq4xs_gemv", &build_fused_gu_iq4xs_gemv_wgsl(has_subgroups), has_subgroups)?;
        let fused_gu_q8_gemv_pipe = validate_and_create_pipeline_caps(&device, "fused_gu_q8_gemv", &build_fused_gu_q8_gemv_wgsl(has_subgroups), has_subgroups)?;
        let full_attn_qk_rope_pipe = validate_and_create_pipeline_caps(&device, "full_attn_qk_rope", &build_full_attn_qk_rope_wgsl(has_subgroups), has_subgroups)?;
        let full_attn_gqa_pipe = validate_and_create_pipeline_caps(&device, "full_attn_gqa", &build_full_attn_gqa_wgsl(has_subgroups), has_subgroups)?;
        let full_attn_gqa_splitk_p1_pipe = validate_and_create_pipeline_caps(
            &device,
            "full_attn_gqa_splitk_p1",
            &build_full_attn_gqa_splitk_p1_wgsl(has_subgroups),
            has_subgroups,
        )?;
        let full_attn_gqa_splitk_p2_pipe = validate_and_create_pipeline(
            &device,
            "full_attn_gqa_splitk_p2",
            build_full_attn_gqa_splitk_p2_wgsl(),
        )?;
        let full_attn_qk_rope_batch_pipe = validate_and_create_pipeline_caps(&device, "full_attn_qk_rope_batch", &build_full_attn_qk_rope_wgsl_ex(has_subgroups, true), has_subgroups)?;
        let full_attn_gqa_batch_pipe = validate_and_create_pipeline_caps(&device, "full_attn_gqa_batch", &build_full_attn_gqa_wgsl_ex(has_subgroups, true), has_subgroups)?;
        let argmax_p1_pipe = validate_and_create_pipeline(&device, "argmax_p1", build_argmax_p1_wgsl())?;
        let argmax_p2_pipe = validate_and_create_pipeline(&device, "argmax_p2", build_argmax_p2_wgsl())?;
        let nemo_pipes = NemoPipelines::new(&device, has_subgroups)?;
        let gemm_scratch = Mutex::new(GemmScratch::new(&device));
        let hc_scratch = Mutex::new(HcGpuScratch::new(&device));

        Ok(Self {
            device,
            queue,
            backend_name,
            adapter_name,
            has_subgroups,
            matmul_pipe,
            gemv_f32_pipe,
            gemv_bf16_pipe,
            gemv_q8_pipe,
            gemv_q4k_pipe,
            gemv_q5k_pipe,
            gemv_q6k_pipe,
            gemv_iq4xs_pipe,
            gemv_mxfp4_pipe,
            gemm_f32_pipe,
            gemm_bf16_pipe,
            gemm_q8_pipe,
            gemm_q4k_pipe,
            gemm_q5k_pipe,
            gemm_q6k_pipe,
            gemm_iq4xs_pipe,
            gemm_mxfp4_pipe,
            moe_swiglu_pipe,
            moe_weighted_sum_pipe,
            moe_sum_hc_combine_pipe,
            moe_gather_sum_pipe,
            moe_slab_gu_q4k_pipe,
            moe_slab_gu_iq4xs_pipe,
            moe_slab_down_q4k_pipe,
            moe_slab_down_iq4xs_pipe,
            moe_gpu_route_pipe,
            moe_gpu_group_pipe,
            moe_slab3_gu_q4k_pipe,
            moe_slab3_gu_iq4xs_pipe,
            moe_slab3_down_q4k_pipe,
            moe_slab3_down_iq4xs_pipe,
            moe_slab3_gemm_gu_q4k_pipe,
            moe_slab3_gemm_gu_iq4xs_pipe,
            moe_slab3_gemm_down_q4k_pipe,
            moe_slab3_gemm_down_iq4xs_pipe,
            hc_rmsnorm_pipe,
            hc_scale_silu_pipe,
            hc_down_silu_q8_pipe,
            hc_up_mix_q6k_pipe,
            hc_gate_mix_pipe,
            hc_combine_pipe,
            gdn_conv_silu_pipe,
            gdn_delta_norm_pipe,
            gdn_delta_split_pipe,
            gdn_conv_batch_pipe,
            gdn_delta_batch_pipe,
            gdn_norm_gate_batch_pipe,
            fused_gu_q4k_gemv_pipe,
            fused_gu_iq4xs_gemv_pipe,
            fused_gu_q8_gemv_pipe,
            full_attn_qk_rope_pipe,
            full_attn_gqa_pipe,
            full_attn_gqa_splitk_p1_pipe,
            full_attn_gqa_splitk_p2_pipe,
            full_attn_qk_rope_batch_pipe,
            full_attn_gqa_batch_pipe,
            argmax_p1_pipe,
            argmax_p2_pipe,
            nemo_pipes,
            gemm_scratch,
            hc_scratch,
        })
    }

    pub fn flush_wait(&self) {
        self.queue.submit(std::iter::empty());
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    pub fn max_storage_buffer_binding_size(&self) -> u32 {
        self.device.limits().max_storage_buffer_binding_size
    }

    pub fn max_buffer_size(&self) -> u64 {
        self.device.limits().max_buffer_size
    }

    pub fn slab3_gu_pipe_and_block(&self, gate_ty: GgmlType, up_ty: GgmlType) -> Option<(&wgpu::ComputePipeline, usize)> {
        if gate_ty != up_ty {
            return None;
        }
        match gate_ty {
            GgmlType::Q4K => Some((&self.moe_slab3_gu_q4k_pipe, 256)),
            GgmlType::IQ4XS => Some((&self.moe_slab3_gu_iq4xs_pipe, 256)),
            _ => None,
        }
    }

    pub fn slab3_down_pipe_and_block(&self, down_ty: GgmlType) -> Option<(&wgpu::ComputePipeline, usize)> {
        match down_ty {
            GgmlType::Q4K => Some((&self.moe_slab3_down_q4k_pipe, 256)),
            GgmlType::IQ4XS => Some((&self.moe_slab3_down_iq4xs_pipe, 256)),
            _ => None,
        }
    }

    pub(super) fn slab3_gemm_gu_pipe(&self, gate_ty: GgmlType, up_ty: GgmlType) -> Option<&wgpu::ComputePipeline> {
        if gate_ty != up_ty {
            return None;
        }
        match gate_ty {
            GgmlType::Q4K => Some(&self.moe_slab3_gemm_gu_q4k_pipe),
            GgmlType::IQ4XS => Some(&self.moe_slab3_gemm_gu_iq4xs_pipe),
            _ => None,
        }
    }

    pub(super) fn slab3_gemm_down_pipe(&self, down_ty: GgmlType) -> Option<&wgpu::ComputePipeline> {
        match down_ty {
            GgmlType::Q4K => Some(&self.moe_slab3_gemm_down_q4k_pipe),
            GgmlType::IQ4XS => Some(&self.moe_slab3_gemm_down_iq4xs_pipe),
            _ => None,
        }
    }

    pub fn limits_summary(&self) -> String {
        let l = self.device.limits();
        format!(
            "subgroups={} sg=[{}..{}] max_buf={}MiB max_bind={}MiB",
            self.has_subgroups,
            l.min_subgroup_size,
            l.max_subgroup_size,
            l.max_buffer_size / (1024 * 1024),
            l.max_storage_buffer_binding_size / (1024 * 1024),
        )
    }

    pub fn new_storage_buffer(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16).next_multiple_of(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn write_buffer_region(&self, buf: &wgpu::Buffer, offset: u64, raw: &[u8]) {
        if raw.is_empty() {
            return;
        }
        if raw.len().is_multiple_of(4) {
            if let Some(mut view) = NonZeroU64::new(raw.len() as u64)
                .and_then(|sz| self.queue.write_buffer_with(buf, offset, sz))
            {
                view.copy_from_slice(raw);
            } else {
                self.queue.write_buffer(buf, offset, raw);
            }
        } else {
            let padded = pad_to_4(raw);
            self.queue.write_buffer(buf, offset, &padded);
        }
    }

    pub(super) fn fused_gu_pipe_and_block(&self, gate_ty: GgmlType, up_ty: GgmlType) -> Option<(&wgpu::ComputePipeline, usize)> {
        if gate_ty != up_ty {
            return None;
        }
        match gate_ty {
            GgmlType::Q4K => Some((&self.fused_gu_q4k_gemv_pipe, 256)),
            GgmlType::IQ4XS => Some((&self.fused_gu_iq4xs_gemv_pipe, 256)),
            GgmlType::Q8_0 => Some((&self.fused_gu_q8_gemv_pipe, 32)),
            _ => None,
        }
    }

    pub fn upload_storage_bytes(&self, label: &str, raw: &[u8]) -> wgpu::Buffer {
        let padded = pad_to_4(raw);
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &padded,
            usage: wgpu::BufferUsages::STORAGE,
        })
    }

    pub(crate) fn pipe_and_block(&self, ty: GgmlType) -> Result<(&wgpu::ComputePipeline, usize)> {
        match ty {
            GgmlType::F32 => Ok((&self.gemv_f32_pipe, 4)),
            GgmlType::BF16 => Ok((&self.gemv_bf16_pipe, 4)),
            GgmlType::Q4K => Ok((&self.gemv_q4k_pipe, 256)),
            GgmlType::Q5K => Ok((&self.gemv_q5k_pipe, 256)),
            GgmlType::Q6K => Ok((&self.gemv_q6k_pipe, 256)),
            GgmlType::Q8_0 => Ok((&self.gemv_q8_pipe, 32)),
            GgmlType::IQ4XS => Ok((&self.gemv_iq4xs_pipe, 256)),
            GgmlType::MXFP4 => Ok((&self.gemv_mxfp4_pipe, 32)),
            other => bail!("unsupported GPU gemv quant type {other:?}"),
        }
    }

    pub(crate) fn gemm_pipe_and_block(&self, ty: GgmlType) -> Result<(&wgpu::ComputePipeline, usize)> {
        match ty {
            GgmlType::F32 => Ok((&self.gemm_f32_pipe, 4)),
            GgmlType::BF16 => Ok((&self.gemm_bf16_pipe, 4)),
            GgmlType::Q4K => Ok((&self.gemm_q4k_pipe, 256)),
            GgmlType::Q5K => Ok((&self.gemm_q5k_pipe, 256)),
            GgmlType::Q6K => Ok((&self.gemm_q6k_pipe, 256)),
            GgmlType::Q8_0 => Ok((&self.gemm_q8_pipe, 32)),
            GgmlType::IQ4XS => Ok((&self.gemm_iq4xs_pipe, 256)),
            GgmlType::MXFP4 => Ok((&self.gemm_mxfp4_pipe, 32)),
            other => bail!("unsupported GPU gemm quant type {other:?}"),
        }
    }

    pub(crate) fn gemm_dispatch_xyz(&self, ty: GgmlType, rows: u32, m: u32) -> (u32, u32, u32) {
        let rx = match ty {
            GgmlType::Q8_0 => rows.div_ceil(16),
            _ => rows,
        };
        (rx.min(65535), rx.div_ceil(65535), m.div_ceil(16))
    }

    /// Execute a tiled quantized matrix multiply `[m, k] x [rows, k]^T -> [m, rows]`.
    pub fn compute_gemm_buf(
        &self,
        w_buf: &wgpu::Buffer,
        ty: GgmlType,
        x_mat: &[f32],
        m: usize,
        rows: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if m == 0 || x_mat.len() != m * k {
            bail!("gemm dimension mismatch: m={m} k={k} x.len={}", x_mat.len());
        }
        let (pipe, blk_elems) = self.gemm_pipe_and_block(ty)?;
        if !k.is_multiple_of(blk_elems) {
            bail!("k={k} not divisible by block_elems={blk_elems}");
        }
        let x_bytes = (m * k * 4) as u64;
        let out_size = (m * rows * 4) as u64;
        let mut sc = self.gemm_scratch.lock().unwrap();
        sc.ensure_x(&self.device, x_bytes);
        sc.ensure_out(&self.device, out_size);
        self.queue.write_buffer(&sc.x_buf, 0, bytemuck::cast_slice(x_mat));

        let dims_key = (rows, k, blk_elems);
        sc.dims_cache.entry(dims_key).or_insert_with(|| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gemm_dims"),
                contents: bytemuck::bytes_of(&UniformDims {
                    a: rows as u32,
                    b: k as u32,
                    c: (k / blk_elems) as u32,
                    pad: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        });
        sc.batch_cache.entry(m).or_insert_with(|| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gemm_batch"),
                contents: bytemuck::bytes_of(&UniformDims { a: m as u32, b: 0, c: 0, pad: 0 }),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        });
        let u_dims = &sc.dims_cache[&dims_key];
        let u_batch = &sc.batch_cache[&m];
        let x_sz = NonZeroU64::new(x_bytes);
        let out_sz = NonZeroU64::new(out_size);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gemm-bg"),
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_dims.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: w_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &sc.x_buf,
                        offset: 0,
                        size: x_sz,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &sc.out_buf,
                        offset: 0,
                        size: out_sz,
                    }),
                },
                wgpu::BindGroupEntry { binding: 4, resource: u_batch.as_entire_binding() },
            ],
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg, &[]);
            let (gx, gy, gz) = self.gemm_dispatch_xyz(ty, rows as u32, m as u32);
            pass.dispatch_workgroups(gx, gy, gz);
        }
        enc.copy_buffer_to_buffer(&sc.out_buf, 0, &sc.staging_buf, 0, out_size);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        sc.staging_buf.slice(..out_size).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("wgpu poll failed: {e:?}"))?;
        rx.recv().context("gemm staging closed")?.map_err(|e| anyhow::anyhow!("gemm map err: {e:?}"))?;
        let view = sc.staging_buf.slice(..out_size).get_mapped_range();
        let res = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        sc.staging_buf.unmap();
        Ok(res)
    }

    /// Execute multiple `[m, k] x [rows_i, k]^T` GEMM projections sharing input `x_mat` in ONE GPU submit.
    pub fn compute_gemm_batch_shared_x(
        &self,
        jobs: &[(&wgpu::Buffer, GgmlType, usize, usize)],
        x_mat: &[f32],
        m: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        if jobs.len() == 1 {
            let (w_buf, ty, rows, cols) = jobs[0];
            return Ok(vec![self.compute_gemm_buf(w_buf, ty, x_mat, m, rows, cols)?]);
        }
        let k = jobs[0].3;
        if m == 0 || x_mat.len() != m * k {
            bail!("shared gemm dimension mismatch: m={m} k={k} x.len={}", x_mat.len());
        }
        let min_align = (self.device.limits().min_storage_buffer_offset_alignment as u64).max(256);
        let mut out_offsets = Vec::with_capacity(jobs.len());
        let mut total_out_bytes = 0u64;
        for &(_, ty, rows, cols) in jobs {
            if cols != k {
                bail!("shared gemm jobs must share cols={k}, got {cols}");
            }
            let (_, blk_elems) = self.gemm_pipe_and_block(ty)?;
            if !k.is_multiple_of(blk_elems) {
                bail!("k={k} not divisible by block_elems={blk_elems}");
            }
            let sz = (m * rows * 4) as u64;
            out_offsets.push((total_out_bytes, sz));
            total_out_bytes += sz.next_multiple_of(min_align);
        }

        let x_bytes = (m * k * 4) as u64;
        let mut sc = self.gemm_scratch.lock().unwrap();
        sc.ensure_x(&self.device, x_bytes);
        sc.ensure_out(&self.device, total_out_bytes);
        self.queue.write_buffer(&sc.x_buf, 0, bytemuck::cast_slice(x_mat));

        sc.batch_cache.entry(m).or_insert_with(|| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gemm_batch"),
                contents: bytemuck::bytes_of(&UniformDims { a: m as u32, b: 0, c: 0, pad: 0 }),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        });
        for &(_, ty, rows, cols) in jobs {
            let (_, blk_elems) = self.gemm_pipe_and_block(ty)?;
            sc.dims_cache.entry((rows, cols, blk_elems)).or_insert_with(|| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gemm_dims"),
                    contents: bytemuck::bytes_of(&UniformDims {
                        a: rows as u32,
                        b: cols as u32,
                        c: (cols / blk_elems) as u32,
                        pad: 0,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            });
        }

        let x_sz = NonZeroU64::new(x_bytes);
        let u_batch = &sc.batch_cache[&m];
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            for (&(w_buf, ty, rows, cols), &(out_off, out_sz_raw)) in jobs.iter().zip(&out_offsets) {
                let (pipe, blk_elems) = self.gemm_pipe_and_block(ty)?;
                let u_dims = &sc.dims_cache[&(rows, cols, blk_elems)];
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: u_dims.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: w_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &sc.x_buf,
                                offset: 0,
                                size: x_sz,
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &sc.out_buf,
                                offset: out_off,
                                size: NonZeroU64::new(out_sz_raw),
                            }),
                        },
                        wgpu::BindGroupEntry { binding: 4, resource: u_batch.as_entire_binding() },
                    ],
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &bg, &[]);
                let (gx, gy, gz) = self.gemm_dispatch_xyz(ty, rows as u32, m as u32);
                pass.dispatch_workgroups(gx, gy, gz);
            }
        }
        enc.copy_buffer_to_buffer(&sc.out_buf, 0, &sc.staging_buf, 0, total_out_bytes);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        sc.staging_buf.slice(..total_out_bytes).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("wgpu poll failed: {e:?}"))?;
        rx.recv().context("shared gemm staging closed")?.map_err(|e| anyhow::anyhow!("shared gemm map err: {e:?}"))?;
        let view = sc.staging_buf.slice(..total_out_bytes).get_mapped_range();
        let all_bytes: &[u8] = &view;
        let mut results = Vec::with_capacity(jobs.len());
        for (out_off, out_sz_raw) in out_offsets {
            let s = out_off as usize;
            let e = s + out_sz_raw as usize;
            results.push(bytemuck::cast_slice(&all_bytes[s..e]).to_vec());
        }
        drop(view);
        sc.staging_buf.unmap();
        Ok(results)
    }


}

impl InferGpuEngine {
    pub fn compute_gemm_bytes(
        &self,
        q_bytes: &[u8],
        ty: GgmlType,
        x_mat: &[f32],
        m: usize,
        rows: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let w_buf = self.upload_storage_bytes("gemm_w", q_bytes);
        self.compute_gemm_buf(&w_buf, ty, x_mat, m, rows, k)
    }

    /// Execute multiple quantized GEMVs sharing the same input vector `x` in a SINGLE Vulkan submit+fence.
    pub fn compute_gemv_batch_shared_x(
        &self,
        jobs: &[(&wgpu::Buffer, GgmlType, usize, usize)],
        x: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        let x_buf = self.upload_storage_bytes("x_shared", bytemuck::cast_slice(x));
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut stagings: Vec<(wgpu::Buffer, usize)> = Vec::with_capacity(jobs.len());

        for (w_buf, ty, rows, k) in jobs {
            let (pipe, blk_elems) = self.pipe_and_block(*ty)?;
            if !k.is_multiple_of(blk_elems) || x.len() != *k {
                bail!("gemv dimension mismatch: k={k} x.len={}", x.len());
            }
            let out_size = (*rows * 4) as u64;
            let dims = UniformDims {
                a: *rows as u32,
                b: *k as u32,
                c: (*k / blk_elems) as u32,
                pad: 0,
            };
            let ubuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dims"),
                contents: bytemuck::bytes_of(&dims),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("out"),
                size: out_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging"),
                size: out_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bgl = pipe.get_bind_group_layout(0);
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gemv-bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: w_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: x_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
                ],
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &bg, &[]);
                let r_u32 = *rows as u32;
                pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);
            }
            enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_size);
            stagings.push((staging, *rows));
        }

        self.queue.submit(Some(enc.finish()));
        let mut rxs = Vec::with_capacity(stagings.len());
        for (st, _) in &stagings {
            let (tx, rx) = std::sync::mpsc::channel();
            st.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            rxs.push(rx);
        }
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("wgpu poll failed: {e:?}"))?;

        let mut results = Vec::with_capacity(stagings.len());
        for ((st, _rows), rx) in stagings.into_iter().zip(rxs) {
            rx.recv()
                .context("staging map channel closed")?
                .map_err(|e| anyhow::anyhow!("staging map failed: {e:?}"))?;
            let view = st.slice(..).get_mapped_range();
            let vec_f32: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
            drop(view);
            st.unmap();
            results.push(vec_f32);
        }
        Ok(results)
    }

    pub fn compute_matmul_f32(&self, a: &[f32], b_t: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
        if a.len() != m * k || b_t.len() != n * k {
            bail!("matmul dimension mismatch");
        }
        let b1 = self.upload_storage_bytes("a", bytemuck::cast_slice(a));
        let b2 = self.upload_storage_bytes("b_t", bytemuck::cast_slice(b_t));
        let out_size = (m * n * 4) as u64;
        let ubuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dims"),
            contents: bytemuck::bytes_of(&UniformDims { a: m as u32, b: k as u32, c: n as u32, pad: 0 }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = self.matmul_pipe.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matmul-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.matmul_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(8), (m as u32).div_ceil(8), 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_size);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("wgpu poll failed: {e:?}"))?;
        rx.recv().context("map closed")?.map_err(|e| anyhow::anyhow!("map err: {e:?}"))?;
        let view = staging.slice(..).get_mapped_range();
        let res = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        staging.unmap();
        Ok(res)
    }

    pub fn compute_gemv_q8_0(&self, q8_bytes: &[u8], x: &[f32], rows: usize, k: usize) -> Result<Vec<f32>> {
        if !k.is_multiple_of(32) || q8_bytes.len() != rows * (k / 32) * 34 {
            bail!("q8_bytes length mismatch");
        }
        let w_buf = self.upload_storage_bytes("q8", q8_bytes);
        Ok(self.compute_gemv_batch_shared_x(&[(&w_buf, GgmlType::Q8_0, rows, k)], x)?.remove(0))
    }

    pub fn compute_gemv_q4_k_buf(&self, w_buf: &wgpu::Buffer, x: &[f32], rows: usize, k: usize) -> Result<Vec<f32>> {
        Ok(self.compute_gemv_batch_shared_x(&[(w_buf, GgmlType::Q4K, rows, k)], x)?.remove(0))
    }

    pub fn compute_gemv_q6_k_buf(&self, w_buf: &wgpu::Buffer, x: &[f32], rows: usize, k: usize) -> Result<Vec<f32>> {
        Ok(self.compute_gemv_batch_shared_x(&[(w_buf, GgmlType::Q6K, rows, k)], x)?.remove(0))
    }

    pub fn compute_gemv_q4_k(&self, q4_bytes: &[u8], x: &[f32], rows: usize, k: usize) -> Result<Vec<f32>> {
        if !k.is_multiple_of(256) || q4_bytes.len() != rows * (k / 256) * 144 {
            bail!("q4_k length mismatch");
        }
        let w_buf = self.upload_storage_bytes("q4k", q4_bytes);
        self.compute_gemv_q4_k_buf(&w_buf, x, rows, k)
    }

    pub fn compute_gemv_q6_k(&self, q6_bytes: &[u8], x: &[f32], rows: usize, k: usize) -> Result<Vec<f32>> {
        if !k.is_multiple_of(256) || q6_bytes.len() != rows * (k / 256) * 210 {
            bail!("q6_k length mismatch");
        }
        let w_buf = self.upload_storage_bytes("q6k", q6_bytes);
        self.compute_gemv_q6_k_buf(&w_buf, x, rows, k)
    }


    pub fn run_parity_bench(&self) -> Result<ParityBenchReport> {
        let (m, k, n) = (32usize, 128usize, 64usize);
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        let b_t: Vec<f32> = (0..n * k).map(|i| ((i % 23) as f32 - 11.0) * 0.04).collect();
        let cpu_f32 = matmul_f32_cpu(&a, &b_t, m, k, n);
        let t_f32 = Instant::now();
        let gpu_f32 = self.compute_matmul_f32(&a, &b_t, m, k, n)?;
        let f32_gpu_ms = t_f32.elapsed().as_secs_f64() * 1000.0;
        let f32_max_abs_err = cpu_f32.iter().zip(gpu_f32.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);

        let (rows, qk) = (512usize, 512usize);
        let x: Vec<f32> = (0..qk).map(|i| ((i % 19) as f32 - 9.0) * 0.06).collect();
        let mut q8_bytes = Vec::with_capacity(rows * (qk / 32) * 34);
        for r in 0..rows {
            for b in 0..(qk / 32) {
                q8_bytes.extend_from_slice(&0x3800u16.to_le_bytes());
                for i in 0..32 {
                    q8_bytes.push(((((r + b + i) % 41) as i8) - 20) as u8);
                }
            }
        }
        let t_cpu = Instant::now();
        let cpu_q8 = gemv_q8_0_cpu(&q8_bytes, &x, rows, qk);
        let q8_cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;
        let q8_buf = self.upload_storage_bytes("q8_bench", &q8_bytes);
        let t_gpu = Instant::now();
        let gpu_q8 = self.compute_gemv_batch_shared_x(&[(&q8_buf, GgmlType::Q8_0, rows, qk)], &x)?.remove(0);
        let q8_gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
        let q8_max_abs_err = cpu_q8.iter().zip(gpu_q8.iter()).map(|(a_v, b_v)| (a_v - b_v).abs()).fold(0.0f32, f32::max);

        let mut q4_bytes = vec![0u8; rows * (qk / 256) * 144];
        for r in 0..rows {
            for b in 0..(qk / 256) {
                let off = (r * (qk / 256) + b) * 144;
                q4_bytes[off..off + 2].copy_from_slice(&0x3800u16.to_le_bytes());
                q4_bytes[off + 2..off + 4].copy_from_slice(&0x3400u16.to_le_bytes());
                for j in 0..12 {
                    q4_bytes[off + 4 + j] = ((r + b + j) % 251) as u8;
                }
                for j in 0..128 {
                    q4_bytes[off + 16 + j] = ((r * 7 + b * 13 + j) % 255) as u8;
                }
            }
        }
        let cpu_q4k = gemv_q4_k_cpu(&q4_bytes, &x, rows, qk);
        let q4_buf = self.upload_storage_bytes("q4k_bench", &q4_bytes);
        let t_q4 = Instant::now();
        let gpu_q4k = self.compute_gemv_q4_k_buf(&q4_buf, &x, rows, qk)?;
        let q4k_gpu_ms = t_q4.elapsed().as_secs_f64() * 1000.0;
        let q4k_max_abs_err = cpu_q4k.iter().zip(gpu_q4k.iter()).map(|(a_v, b_v)| (a_v - b_v).abs()).fold(0.0f32, f32::max);

        let mut q6_bytes = vec![0u8; rows * (qk / 256) * 210];
        for r in 0..rows {
            for b in 0..(qk / 256) {
                let off = (r * (qk / 256) + b) * 210;
                for j in 0..208 {
                    q6_bytes[off + j] = ((r * 5 + b * 11 + j) % 253) as u8;
                }
                q6_bytes[off + 208..off + 210].copy_from_slice(&0x3400u16.to_le_bytes());
            }
        }
        let cpu_q6k = gemv_q6_k_cpu(&q6_bytes, &x, rows, qk);
        let q6_buf = self.upload_storage_bytes("q6k_bench", &q6_bytes);
        let t_q6 = Instant::now();
        let gpu_q6k = self.compute_gemv_q6_k_buf(&q6_buf, &x, rows, qk)?;
        let q6k_gpu_ms = t_q6.elapsed().as_secs_f64() * 1000.0;
        let q6k_max_abs_err = cpu_q6k.iter().zip(gpu_q6k.iter()).map(|(a_v, b_v)| (a_v - b_v).abs()).fold(0.0f32, f32::max);

        Ok(ParityBenchReport {
            backend: self.backend_name.clone(),
            adapter_name: self.adapter_name.clone(),
            f32_max_abs_err,
            f32_gpu_ms,
            q8_max_abs_err,
            q8_gpu_ms,
            q8_cpu_ms,
            q4k_max_abs_err,
            q4k_gpu_ms,
            q6k_max_abs_err,
            q6k_gpu_ms,
            parity_ok: f32_max_abs_err < 1e-3
                && q8_max_abs_err < 1e-2
                && q4k_max_abs_err < 1e-2
                && q6k_max_abs_err < 1e-2,
        })
    }
}
