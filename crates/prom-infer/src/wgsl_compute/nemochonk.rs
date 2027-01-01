//! Mistral-5-Nano (`nemochonk`) WGSL shader generators and GPU compute helpers.
//!
//! Covers static 3-stream Hyper-Connections (`hc_read`, `hc_write`), 3-step Householder
//! Gated Delta Product (`gdp_step`, `gdp_norm_gate`), clamped squared ReLU (`relu(16*tanh(x/16))^2`),
//! NoPE MQA KV cache append, LayerNorm, and multi-bank `MXFP4` MoE expert dispatch + weighted norm.

use anyhow::{Result, bail};
use wgpu::util::DeviceExt;

use super::kernels_model::full_attn_wg_reduce_32_decl;
use super::kernels_quant::{WGSL_BIT_HELPERS, WGSL_MXFP4_HELPERS};
use super::{InferGpuEngine, validate_and_create_pipeline, validate_and_create_pipeline_caps};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NemoHcDims {
    pub emb_dim: u32,
    pub hc: u32,
    pub val_bits: u32,
    pub m: u32,
}

unsafe impl bytemuck::Zeroable for NemoHcDims {}
unsafe impl bytemuck::Pod for NemoHcDims {}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NemoGdpDims {
    pub h: u32,
    pub d: u32,
    pub v: u32,
    pub r: u32,
    pub n_qkv: u32,
    pub ab_stride: u32,
    pub eps_bits: u32,
    pub m: u32,
}

unsafe impl bytemuck::Zeroable for NemoGdpDims {}
unsafe impl bytemuck::Pod for NemoGdpDims {}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NemoGemvDims {
    pub rows: u32,
    pub k: u32,
    pub blocks_per_row: u32,
    pub limit_bits: u32,
}

unsafe impl bytemuck::Zeroable for NemoGemvDims {}
unsafe impl bytemuck::Pod for NemoGemvDims {}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NemoFullAttnDims {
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

unsafe impl bytemuck::Zeroable for NemoFullAttnDims {}
unsafe impl bytemuck::Pod for NemoFullAttnDims {}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NemoIndexerScoreDims {
    pub kv_len: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub m: u32,
    pub pos_start: u32,
    pub w_scale_bits: u32,
    pub _p0: u32,
    pub _p1: u32,
}

unsafe impl bytemuck::Zeroable for NemoIndexerScoreDims {}
unsafe impl bytemuck::Pod for NemoIndexerScoreDims {}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NemoSparseAttnDims {
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub top_k: u32,
    pub m: u32,
    pub scale_bits: u32,
    pub _p0: u32,
    pub _p1: u32,
}

unsafe impl bytemuck::Zeroable for NemoSparseAttnDims {}
unsafe impl bytemuck::Pod for NemoSparseAttnDims {}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NemoMoeRouteDims {
    pub n_experts: u32,
    pub top_k: u32,
    pub exp_ff: u32,
    pub lat: u32,
    pub layer_idx: u32,
    pub flags: u32,
    pub scale_bits: u32,
    pub _pad: u32,
}

unsafe impl bytemuck::Zeroable for NemoMoeRouteDims {}
unsafe impl bytemuck::Pod for NemoMoeRouteDims {}

pub(in crate::wgsl_compute) struct NemoPipelines {
    pub(super) hc_read_pipe: wgpu::ComputePipeline,
    pub(super) hc_write_pipe: wgpu::ComputePipeline,
    pub(super) gdp_step_pipe: wgpu::ComputePipeline,
    pub(super) gdp_norm_gate_pipe: wgpu::ComputePipeline,
    pub(super) kv_append_pipe: wgpu::ComputePipeline,
    pub(super) relu_clamp_sqr_pipe: wgpu::ComputePipeline,
    pub(super) gemv_q8_relu_sqr_pipe: wgpu::ComputePipeline,
    pub(super) moe_mxfp4_up_pipe: wgpu::ComputePipeline,
    pub(super) moe_mxfp4_down_pipe: wgpu::ComputePipeline,
    pub(super) moe_mxfp4_gemm_up_pipe: wgpu::ComputePipeline,
    pub(super) moe_mxfp4_gemm_down_pipe: wgpu::ComputePipeline,
    pub(super) moe_route_lut_pipe: wgpu::ComputePipeline,
    pub(super) moe_sum_norm_pipe: wgpu::ComputePipeline,
    pub(super) layernorm_pipe: wgpu::ComputePipeline,
    pub(super) indexer_score_pipe: wgpu::ComputePipeline,
    pub(super) mqa_sparse_attn_pipe: wgpu::ComputePipeline,
    pub(super) max_slab_banks: usize,
}

impl NemoPipelines {
    pub(super) fn new(device: &wgpu::Device, has_sg: bool) -> Result<Self> {
        let max_slab_banks = if device.limits().max_storage_buffers_per_shader_stage >= 12 {
            8
        } else {
            4
        };
        Ok(Self {
            hc_read_pipe: validate_and_create_pipeline_caps(
                device,
                "nemo_hc_read",
                &build_nemo_hc_read_wgsl(has_sg),
                has_sg,
            )?,
            hc_write_pipe: validate_and_create_pipeline(
                device,
                "nemo_hc_write",
                build_nemo_hc_write_wgsl(),
            )?,
            gdp_step_pipe: validate_and_create_pipeline_caps(
                device,
                "nemo_gdp_step",
                &build_nemo_gdp_step_wgsl(has_sg),
                has_sg,
            )?,
            gdp_norm_gate_pipe: validate_and_create_pipeline_caps(
                device,
                "nemo_gdp_norm_gate",
                &build_nemo_gdp_norm_gate_wgsl(has_sg),
                has_sg,
            )?,
            kv_append_pipe: validate_and_create_pipeline(
                device,
                "nemo_kv_append",
                build_nemo_kv_append_wgsl(),
            )?,
            relu_clamp_sqr_pipe: validate_and_create_pipeline(
                device,
                "nemo_relu_clamp_sqr",
                build_nemo_relu_clamp_sqr_wgsl(),
            )?,
            gemv_q8_relu_sqr_pipe: validate_and_create_pipeline_caps(
                device,
                "nemo_gemv_q8_relu_sqr",
                &build_nemo_gemv_q8_relu_sqr_wgsl(has_sg),
                has_sg,
            )?,
            moe_mxfp4_up_pipe: validate_and_create_pipeline_caps(
                device,
                "nemo_moe_mxfp4_up",
                &build_nemo_moe_mxfp4_wgsl(has_sg, max_slab_banks, true),
                has_sg,
            )?,
            moe_mxfp4_down_pipe: validate_and_create_pipeline_caps(
                device,
                "nemo_moe_mxfp4_down",
                &build_nemo_moe_mxfp4_wgsl(has_sg, max_slab_banks, false),
                has_sg,
            )?,
            moe_mxfp4_gemm_up_pipe: validate_and_create_pipeline_caps(
                device,
                "nemo_moe_mxfp4_gemm_up",
                &build_nemo_moe_mxfp4_gemm_wgsl(has_sg, max_slab_banks, true),
                has_sg,
            )?,
            moe_mxfp4_gemm_down_pipe: validate_and_create_pipeline_caps(
                device,
                "nemo_moe_mxfp4_gemm_down",
                &build_nemo_moe_mxfp4_gemm_wgsl(has_sg, max_slab_banks, false),
                has_sg,
            )?,
            moe_route_lut_pipe: validate_and_create_pipeline(
                device,
                "nemo_moe_route_lut",
                build_nemo_moe_route_lut_wgsl(),
            )?,
            moe_sum_norm_pipe: validate_and_create_pipeline_caps(
                device,
                "nemo_moe_sum_norm",
                &build_nemo_moe_sum_norm_wgsl(has_sg),
                has_sg,
            )?,
            layernorm_pipe: validate_and_create_pipeline_caps(
                device,
                "nemo_layernorm",
                &build_nemo_layernorm_wgsl(has_sg),
                has_sg,
            )?,
            indexer_score_pipe: validate_and_create_pipeline_caps(
                device,
                "nemo_indexer_score",
                &build_nemo_indexer_score_wgsl(has_sg),
                has_sg,
            )?,
            mqa_sparse_attn_pipe: validate_and_create_pipeline_caps(
                device,
                "nemo_mqa_sparse_attn",
                &build_nemo_mqa_sparse_attn_wgsl(has_sg),
                has_sg,
            )?,
            max_slab_banks,
        })
    }
}

fn reduce_256_decl(has_sg: bool) -> (&'static str, &'static str) {
    if has_sg {
        (
            r#"
var<workgroup> wg_sg: array<f32, 32>;

fn wg_reduce_256(val: f32, _tid: u32, sg_id: u32, sg_lane: u32, n_sg: u32) -> f32 {
    let s = subgroupAdd(val);
    if (sg_lane == 0u) {
        wg_sg[sg_id] = s;
    }
    workgroupBarrier();
    var tot: f32 = 0.0;
    for (var k: u32 = 0u; k < n_sg; k = k + 1u) {
        tot = tot + wg_sg[k];
    }
    workgroupBarrier();
    return tot;
}
"#,
            r#"
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(num_subgroups) n_sg: u32,
) {"#,
        )
    } else {
        (
            r#"
var<workgroup> wg_red: array<f32, 256>;

fn wg_reduce_256(val: f32, tid: u32, _sg_id: u32, _sg_lane: u32, _n_sg: u32) -> f32 {
    wg_red[tid] = val;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            wg_red[tid] = wg_red[tid] + wg_red[tid + s];
        }
        workgroupBarrier();
    }
    let tot = wg_red[0];
    workgroupBarrier();
    return tot;
}
"#,
            r#"
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sg_id = 0u;
    let sg_lane = lid.x;
    let n_sg = 1u;"#,
        )
    }
}

/// Weighted 3-stream Hyper-Connection read + RMSNorm (`val_bits = f32::to_bits(eps)`).
///
/// `w_norm` packs `[w_read[0..4], norm_weight[0..emb_dim]]` (`w_read` padded to 4 floats).
fn build_nemo_hc_read_wgsl(has_sg: bool) -> String {
    let (red, main_sig) = reduce_256_decl(has_sg);
    format!(
        r#"
struct NemoHcDims {{
    emb_dim: u32,
    hc: u32,
    val_bits: u32,
    m: u32,
}};

@group(0) @binding(0) var<uniform> dims: NemoHcDims;
@group(0) @binding(1) var<storage, read> streams: array<f32>;
@group(0) @binding(2) var<storage, read> w_norm: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_vec: array<f32>;

{red}

@compute @workgroup_size(256, 1, 1)
{main_sig}
    let t = wid.x;
    let tid = lid.x;
    if (t >= dims.m) {{
        return;
    }}
    let d = dims.emb_dim;
    let hc = dims.hc;
    let s_base = t * hc * d;
    let o_base = t * d;
    let w0 = w_norm[0];
    let w1 = w_norm[1];
    let w2 = w_norm[2];

    var sq: f32 = 0.0;
    for (var i: u32 = tid; i < d; i = i + 256u) {{
        var v = w0 * streams[s_base + i] + w1 * streams[s_base + d + i];
        if (hc > 2u) {{
            v = v + w2 * streams[s_base + 2u * d + i];
        }}
        out_vec[o_base + i] = v;
        sq = sq + v * v;
    }}
    let tot = wg_reduce_256(sq, tid, sg_id, sg_lane, n_sg);
    let inv = inverseSqrt(tot / f32(d) + bitcast<f32>(dims.val_bits));
    for (var i: u32 = tid; i < d; i = i + 256u) {{
        out_vec[o_base + i] = out_vec[o_base + i] * inv * w_norm[4u + i];
    }}
}}
"#
    )
}

/// Static 3-stream Hyper-Connection write (`streams = mix * streams + w_write * (upd_a + upd_b)`).
///
/// `mix_and_w` stores `mix[0..9]` row-major (`mix[out_s * 3 + in_s]`) followed by `w_write[0..3]`.
fn build_nemo_hc_write_wgsl() -> &'static str {
    r#"
struct NemoHcDims {
    emb_dim: u32,
    hc: u32,
    has_b: u32,
    m: u32,
};

@group(0) @binding(0) var<uniform> dims: NemoHcDims;
@group(0) @binding(1) var<storage, read_write> streams: array<f32>;
@group(0) @binding(2) var<storage, read> mix_and_w: array<f32>;
@group(0) @binding(3) var<storage, read> upd_a: array<f32>;
@group(0) @binding(4) var<storage, read> upd_b: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wid.x;
    let tid = lid.x;
    if (t >= dims.m) {
        return;
    }
    let d = dims.emb_dim;
    let s_base = t * 3u * d;
    let u_base = t * d;
    let m00 = mix_and_w[0]; let m01 = mix_and_w[1]; let m02 = mix_and_w[2];
    let m10 = mix_and_w[3]; let m11 = mix_and_w[4]; let m12 = mix_and_w[5];
    let m20 = mix_and_w[6]; let m21 = mix_and_w[7]; let m22 = mix_and_w[8];
    let w0 = mix_and_w[9];
    let w1 = mix_and_w[10];
    let w2 = mix_and_w[11];

    for (var i: u32 = tid; i < d; i = i + 256u) {
        let s0 = streams[s_base + i];
        let s1 = streams[s_base + d + i];
        let s2 = streams[s_base + 2u * d + i];
        var u = upd_a[u_base + i];
        if (dims.has_b != 0u) {
            u = u + upd_b[u_base + i];
        }
        streams[s_base + i] = m00 * s0 + m01 * s1 + m02 * s2 + w0 * u;
        streams[s_base + d + i] = m10 * s0 + m11 * s1 + m12 * s2 + w1 * u;
        streams[s_base + 2u * d + i] = m20 * s0 + m21 * s1 + m22 * s2 + w2 * u;
    }
}
"#
}

/// 3-step Householder Gated Delta Product recurrence on `[h=24, v=64, d=128]` state in registers.
fn build_nemo_gdp_step_wgsl(has_sg: bool) -> String {
    let (_hdr, red_block, main_sig) = full_attn_wg_reduce_32_decl(has_sg);
    format!(
        r#"
struct NemoGdpDims {{
    h: u32,
    d: u32,
    v: u32,
    r: u32,
    n_qkv: u32,
    ab_stride: u32,
    eps_bits: u32,
    m: u32,
}};

@group(0) @binding(0) var<uniform> dims: NemoGdpDims;
@group(0) @binding(1) var<storage, read> qkv_silu: array<f32>;
@group(0) @binding(2) var<storage, read> ab: array<f32>;
@group(0) @binding(3) var<storage, read> gdp_meta: array<f32>;
@group(0) @binding(4) var<storage, read_write> ssm_state: array<f32>;
@group(0) @binding(5) var<storage, read_write> o_raw: array<f32>;

{red_block}

@compute @workgroup_size(32, 1, 1)
{main_sig}
    let h = wid.x;
    let j0 = wid.y * 4u;
    let tid = lid.x;
    let d = dims.d;
    let v = dims.v;
    let n_h = dims.h;
    if (h >= n_h || j0 >= v) {{
        return;
    }}
    let eps = 1e-6;
    let scale = inverseSqrt(f32(d));
    let dt_bias = gdp_meta[h];
    let ssm_a = gdp_meta[n_h + h];
    let st_base = h * v * d;

    let i0 = tid;
    let i1 = tid + 32u;
    let i2 = tid + 64u;
    let i3 = tid + 96u;
    let a0 = i0 < d;
    let a1 = i1 < d;
    let a2 = i2 < d;
    let a3 = i3 < d;

    var s00: f32 = 0.0; var s01: f32 = 0.0; var s02: f32 = 0.0; var s03: f32 = 0.0;
    var s10: f32 = 0.0; var s11: f32 = 0.0; var s12: f32 = 0.0; var s13: f32 = 0.0;
    var s20: f32 = 0.0; var s21: f32 = 0.0; var s22: f32 = 0.0; var s23: f32 = 0.0;
    var s30: f32 = 0.0; var s31: f32 = 0.0; var s32: f32 = 0.0; var s33: f32 = 0.0;

    if (a0) {{
        s00 = ssm_state[st_base + (j0 + 0u) * d + i0];
        s10 = ssm_state[st_base + (j0 + 1u) * d + i0];
        s20 = ssm_state[st_base + (j0 + 2u) * d + i0];
        s30 = ssm_state[st_base + (j0 + 3u) * d + i0];
    }}
    if (a1) {{
        s01 = ssm_state[st_base + (j0 + 0u) * d + i1];
        s11 = ssm_state[st_base + (j0 + 1u) * d + i1];
        s21 = ssm_state[st_base + (j0 + 2u) * d + i1];
        s31 = ssm_state[st_base + (j0 + 3u) * d + i1];
    }}
    if (a2) {{
        s02 = ssm_state[st_base + (j0 + 0u) * d + i2];
        s12 = ssm_state[st_base + (j0 + 1u) * d + i2];
        s22 = ssm_state[st_base + (j0 + 2u) * d + i2];
        s32 = ssm_state[st_base + (j0 + 3u) * d + i2];
    }}
    if (a3) {{
        s03 = ssm_state[st_base + (j0 + 0u) * d + i3];
        s13 = ssm_state[st_base + (j0 + 1u) * d + i3];
        s23 = ssm_state[st_base + (j0 + 2u) * d + i3];
        s33 = ssm_state[st_base + (j0 + 3u) * d + i3];
    }}

    let hd = n_h * d;
    let hv = n_h * v;
    let r = dims.r;
    let k_offset = hd;
    let v_offset = hd * (1u + r);

    for (var t: u32 = 0u; t < dims.m; t = t + 1u) {{
        let t_off = t * dims.n_qkv;
        let ab_off = t * dims.ab_stride;

        let q_base = t_off + h * d;
        var qr0 = select(0.0, qkv_silu[q_base + i0], a0);
        var qr1 = select(0.0, qkv_silu[q_base + i1], a1);
        var qr2 = select(0.0, qkv_silu[q_base + i2], a2);
        var qr3 = select(0.0, qkv_silu[q_base + i3], a3);
        let q_sq = wg_reduce_32(qr0 * qr0 + qr1 * qr1 + qr2 * qr2 + qr3 * qr3, tid, sg_id, sg_lane, n_sg);
        let q_inv = inverseSqrt(q_sq + eps);
        qr0 = qr0 * q_inv; qr1 = qr1 * q_inv; qr2 = qr2 * q_inv; qr3 = qr3 * q_inv;

        let a_in = ab[ab_off + h] + dt_bias;
        let softp = select(log(1.0 + exp(a_in)), a_in, a_in > 20.0);
        let decay = exp(softp * ssm_a);
        s00 *= decay; s01 *= decay; s02 *= decay; s03 *= decay;
        s10 *= decay; s11 *= decay; s12 *= decay; s13 *= decay;
        s20 *= decay; s21 *= decay; s22 *= decay; s23 *= decay;
        s30 *= decay; s31 *= decay; s32 *= decay; s33 *= decay;

        for (var st: u32 = 0u; st < r; st = st + 1u) {{
            let kb = t_off + k_offset + st * hd + h * d;
            var kr0 = select(0.0, qkv_silu[kb + i0], a0);
            var kr1 = select(0.0, qkv_silu[kb + i1], a1);
            var kr2 = select(0.0, qkv_silu[kb + i2], a2);
            var kr3 = select(0.0, qkv_silu[kb + i3], a3);
            let k_sq = wg_reduce_32(kr0 * kr0 + kr1 * kr1 + kr2 * kr2 + kr3 * kr3, tid, sg_id, sg_lane, n_sg);
            let k_inv = inverseSqrt(k_sq + eps);
            kr0 = kr0 * k_inv; kr1 = kr1 * k_inv; kr2 = kr2 * k_inv; kr3 = kr3 * k_inv;

            let beta = 1.0 / (1.0 + exp(-ab[ab_off + n_h + st * n_h + h]));
            let vb = t_off + v_offset + st * hv + h * v + j0;

            let sk0 = wg_reduce_32(s00 * kr0 + s01 * kr1 + s02 * kr2 + s03 * kr3, tid, sg_id, sg_lane, n_sg);
            let d0 = (qkv_silu[vb + 0u] - sk0) * beta;
            s00 += d0 * kr0; s01 += d0 * kr1; s02 += d0 * kr2; s03 += d0 * kr3;

            let sk1 = wg_reduce_32(s10 * kr0 + s11 * kr1 + s12 * kr2 + s13 * kr3, tid, sg_id, sg_lane, n_sg);
            let d1 = (qkv_silu[vb + 1u] - sk1) * beta;
            s10 += d1 * kr0; s11 += d1 * kr1; s12 += d1 * kr2; s13 += d1 * kr3;

            let sk2 = wg_reduce_32(s20 * kr0 + s21 * kr1 + s22 * kr2 + s23 * kr3, tid, sg_id, sg_lane, n_sg);
            let d2 = (qkv_silu[vb + 2u] - sk2) * beta;
            s20 += d2 * kr0; s21 += d2 * kr1; s22 += d2 * kr2; s23 += d2 * kr3;

            let sk3 = wg_reduce_32(s30 * kr0 + s31 * kr1 + s32 * kr2 + s33 * kr3, tid, sg_id, sg_lane, n_sg);
            let d3 = (qkv_silu[vb + 3u] - sk3) * beta;
            s30 += d3 * kr0; s31 += d3 * kr1; s32 += d3 * kr2; s33 += d3 * kr3;
        }}

        let ob = t * hv + h * v + j0;
        let oq0 = wg_reduce_32(s00 * qr0 + s01 * qr1 + s02 * qr2 + s03 * qr3, tid, sg_id, sg_lane, n_sg);
        if (tid == 0u) {{ o_raw[ob + 0u] = oq0 * scale; }}
        let oq1 = wg_reduce_32(s10 * qr0 + s11 * qr1 + s12 * qr2 + s13 * qr3, tid, sg_id, sg_lane, n_sg);
        if (tid == 0u) {{ o_raw[ob + 1u] = oq1 * scale; }}
        let oq2 = wg_reduce_32(s20 * qr0 + s21 * qr1 + s22 * qr2 + s23 * qr3, tid, sg_id, sg_lane, n_sg);
        if (tid == 0u) {{ o_raw[ob + 2u] = oq2 * scale; }}
        let oq3 = wg_reduce_32(s30 * qr0 + s31 * qr1 + s32 * qr2 + s33 * qr3, tid, sg_id, sg_lane, n_sg);
        if (tid == 0u) {{ o_raw[ob + 3u] = oq3 * scale; }}
    }}

    if (a0) {{
        ssm_state[st_base + (j0 + 0u) * d + i0] = s00;
        ssm_state[st_base + (j0 + 1u) * d + i0] = s10;
        ssm_state[st_base + (j0 + 2u) * d + i0] = s20;
        ssm_state[st_base + (j0 + 3u) * d + i0] = s30;
    }}
    if (a1) {{
        ssm_state[st_base + (j0 + 0u) * d + i1] = s01;
        ssm_state[st_base + (j0 + 1u) * d + i1] = s11;
        ssm_state[st_base + (j0 + 2u) * d + i1] = s21;
        ssm_state[st_base + (j0 + 3u) * d + i1] = s31;
    }}
    if (a2) {{
        ssm_state[st_base + (j0 + 0u) * d + i2] = s02;
        ssm_state[st_base + (j0 + 1u) * d + i2] = s12;
        ssm_state[st_base + (j0 + 2u) * d + i2] = s22;
        ssm_state[st_base + (j0 + 3u) * d + i2] = s32;
    }}
    if (a3) {{
        ssm_state[st_base + (j0 + 0u) * d + i3] = s03;
        ssm_state[st_base + (j0 + 1u) * d + i3] = s13;
        ssm_state[st_base + (j0 + 2u) * d + i3] = s23;
        ssm_state[st_base + (j0 + 3u) * d + i3] = s33;
    }}
}}
"#
    )
}

/// Gate (`silu`) BEFORE per-head RMSNorm (`v=64`), then per-channel `ssm_norm[h * v + i]`.
fn build_nemo_gdp_norm_gate_wgsl(has_sg: bool) -> String {
    let (red, main_sig) = if has_sg {
        (
            r#"
var<workgroup> wg_sg: array<f32, 32>;

fn wg_reduce_64(val: f32, _tid: u32, sg_id: u32, sg_lane: u32, n_sg: u32) -> f32 {
    let s = subgroupAdd(val);
    if (sg_lane == 0u) {
        wg_sg[sg_id] = s;
    }
    workgroupBarrier();
    var tot: f32 = 0.0;
    for (var k: u32 = 0u; k < n_sg; k = k + 1u) {
        tot = tot + wg_sg[k];
    }
    workgroupBarrier();
    return tot;
}
"#,
            r#"
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(num_subgroups) n_sg: u32,
) {"#,
        )
    } else {
        (
            r#"
var<workgroup> wg_red: array<f32, 64>;

fn wg_reduce_64(val: f32, tid: u32, _sg_id: u32, _sg_lane: u32, _n_sg: u32) -> f32 {
    wg_red[tid] = val;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            wg_red[tid] = wg_red[tid] + wg_red[tid + s];
        }
        workgroupBarrier();
    }
    let tot = wg_red[0];
    workgroupBarrier();
    return tot;
}
"#,
            r#"
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sg_id = 0u;
    let sg_lane = lid.x;
    let n_sg = 1u;"#,
        )
    };
    format!(
        r#"
struct NemoGdpDims {{
    h: u32,
    d: u32,
    v: u32,
    r: u32,
    n_qkv: u32,
    ab_stride: u32,
    eps_bits: u32,
    m: u32,
}};

@group(0) @binding(0) var<uniform> dims: NemoGdpDims;
@group(0) @binding(1) var<storage, read> o_raw: array<f32>;
@group(0) @binding(2) var<storage, read> qkvz: array<f32>;
@group(0) @binding(3) var<storage, read> ssm_norm: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_vec: array<f32>;

{red}

@compute @workgroup_size(64, 1, 1)
{main_sig}
    let h = wid.x;
    let t = wid.y;
    let i = lid.x;
    if (h >= dims.h || t >= dims.m) {{
        return;
    }}
    let v = dims.v;
    let hv = dims.h * v;
    let is_active = i < v;
    let ch = h * v + i;
    let idx = t * hv + ch;
    var gated: f32 = 0.0;
    if (is_active) {{
        let g = qkvz[t * (dims.n_qkv + hv) + dims.n_qkv + ch];
        let silu_g = g / (1.0 + exp(-g));
        gated = o_raw[idx] * silu_g;
    }}
    let sq = wg_reduce_64(gated * gated, i, sg_id, sg_lane, n_sg);
    if (is_active) {{
        let rms_inv = inverseSqrt(sq / f32(v) + bitcast<f32>(dims.eps_bits));
        out_vec[idx] = gated * rms_inv * ssm_norm[ch];
    }}
}}
"#
    )
}

fn build_nemo_kv_append_wgsl() -> &'static str {
    r#"
struct UniformDims {
    a: u32,
    b: u32,
    c: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> dims: UniformDims;
@group(0) @binding(1) var<storage, read> k_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_cache: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = wid.x * 64u + lid.x;
    let t = wid.y;
    let kv_dim = dims.a;
    if (i >= kv_dim || t >= dims.c) {
        return;
    }
    let src = t * kv_dim + i;
    let dst = (dims.b + t) * kv_dim + i;
    k_cache[dst] = k_in[src];
    v_cache[dst] = v_in[src];
}
"#
}

fn build_nemo_relu_clamp_sqr_wgsl() -> &'static str {
    r#"
struct UniformDims {
    n: u32,
    limit_bits: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> dims: UniformDims;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= dims.n) {
        return;
    }
    let lim = bitcast<f32>(dims.limit_bits);
    let z = clamp(x_in[i] / lim, -15.0, 15.0);
    let r = max(lim * tanh(z), 0.0);
    y_out[i] = r * r;
}
"#
}

/// Multi-bank MXFP4 expert GEMV across `n_banks` storage buffers (`slot_offs[wid.z] = (bank, word_off, x_off_f, out_off_f)`).
fn build_nemo_moe_mxfp4_wgsl(has_sg: bool, n_banks: usize, is_up: bool) -> String {
    let mut bank_decls = String::new();
    let mut rd_cases = String::new();
    for b in 0..n_banks {
        bank_decls.push_str(&format!("@group(1) @binding({b}) var<storage, read> b{b}: array<u32>;\n"));
        if b + 1 == n_banks {
            rd_cases.push_str(&format!("    return b{b}[idx];\n"));
        } else {
            rd_cases.push_str(&format!("    if (bank == {b}u) {{ return b{b}[idx]; }}\n"));
        }
    }
    let finish_body = if is_up {
        r#"
    if (tid == 0u && row < dims.rows) {
        let lim = bitcast<f32>(dims.limit_bits);
        let z = clamp(tot / lim, -15.0, 15.0);
        let r = max(lim * tanh(z), 0.0);
        y_out[out_off + row] = r * r;
    }
"#
    } else {
        r#"
    if (tid == 0u && row < dims.rows) {
        y_out[out_off + row] = tot;
    }
"#
    };
    let (reduce_decl, main_sig) = if has_sg {
        (
            r#"
fn reduce_sum(val: f32, _tid: u32) -> f32 {
    return subgroupAdd(val);
}
"#,
            r#"
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {"#,
        )
    } else {
        (
            r#"
var<workgroup> wg_sum: array<f32, 32>;

fn reduce_sum(val: f32, tid: u32) -> f32 {
    wg_sum[tid] = val;
    workgroupBarrier();
    for (var s: u32 = 16u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            wg_sum[tid] = wg_sum[tid] + wg_sum[tid + s];
        }
        workgroupBarrier();
    }
    return wg_sum[0];
}
"#,
            r#"
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {"#,
        )
    };
    format!(
        r#"
struct NemoGemvDims {{
    rows: u32,
    k: u32,
    blocks_per_row: u32,
    limit_bits: u32,
}};

@group(0) @binding(0) var<uniform> dims: NemoGemvDims;
@group(0) @binding(1) var<storage, read> x_vec: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(3) var<storage, read> slot_offs: array<vec4<u32>>;
{bank_decls}

fn rd_w(bank: u32, idx: u32) -> u32 {{
{rd_cases}}}

fn rd_byte(bank: u32, byte_idx: u32) -> u32 {{
    let w = rd_w(bank, byte_idx >> 2u);
    return (w >> ((byte_idx & 3u) * 8u)) & 0xFFu;
}}

fn rd_u32_unaligned(bank: u32, byte_idx: u32) -> u32 {{
    let wi = byte_idx >> 2u;
    let sh = (byte_idx & 3u) * 8u;
    let w0 = rd_w(bank, wi);
    if (sh == 0u) {{ return w0; }}
    let w1 = rd_w(bank, wi + 1u);
    return (w0 >> sh) | (w1 << (32u - sh));
}}

{WGSL_MXFP4_HELPERS}
{reduce_decl}

@compute @workgroup_size(32, 1, 1)
{main_sig}
    let row = wid.x;
    let tid = lid.x;
    let sl = slot_offs[wid.z];
    let bank = sl.x;
    let base_byte = sl.y * 4u;
    let x_off = sl.z;
    let out_off = sl.w;
    var acc: f32 = 0.0;
    if (row < dims.rows) {{
        let row_byte_base = base_byte + row * dims.blocks_per_row * 17u;
        let sub_b = tid >> 2u;
        let sub_w = tid & 3u;
        let j4 = sub_w * 4u;
        var b: u32 = 0u;
        for (; b + 7u < dims.blocks_per_row; b = b + 8u) {{
            let bi = b + sub_b;
            let blk_off = row_byte_base + bi * 17u;
            let d = e8m0_to_fp32_half(rd_byte(bank, blk_off));
            let nw = rd_u32_unaligned(bank, blk_off + 1u + j4);
            let xb = x_off + bi * 32u + j4;
            let b0 = nw & 0xFFu;
            let b1 = (nw >> 8u) & 0xFFu;
            let b2 = (nw >> 16u) & 0xFFu;
            let b3 = (nw >> 24u) & 0xFFu;
            let lo = vec4<f32>(
                MXFP4_LUT[b0 & 0x0Fu],
                MXFP4_LUT[b1 & 0x0Fu],
                MXFP4_LUT[b2 & 0x0Fu],
                MXFP4_LUT[b3 & 0x0Fu],
            );
            let hi = vec4<f32>(
                MXFP4_LUT[b0 >> 4u],
                MXFP4_LUT[b1 >> 4u],
                MXFP4_LUT[b2 >> 4u],
                MXFP4_LUT[b3 >> 4u],
            );
            let xlo = vec4<f32>(x_vec[xb], x_vec[xb + 1u], x_vec[xb + 2u], x_vec[xb + 3u]);
            let xhi = vec4<f32>(x_vec[xb + 16u], x_vec[xb + 17u], x_vec[xb + 18u], x_vec[xb + 19u]);
            acc = acc + d * (dot(lo, xlo) + dot(hi, xhi));
        }}
        let j = tid & 15u;
        let sh = (tid >> 4u) * 4u;
        for (; b < dims.blocks_per_row; b = b + 1u) {{
            let blk_off = row_byte_base + b * 17u;
            let d = e8m0_to_fp32_half(rd_byte(bank, blk_off));
            let nib = (rd_byte(bank, blk_off + 1u + j) >> sh) & 0x0Fu;
            acc = acc + d * MXFP4_LUT[nib] * x_vec[x_off + b * 32u + tid];
        }}
    }}
    let tot = reduce_sum(acc, tid);
{finish_body}
}}
"#
    )
}

/// Weighted sum across `top_k` expert outputs + RMSNorm(`ffn_routed_norm`, `eps`).
fn build_nemo_moe_sum_norm_wgsl(has_sg: bool) -> String {
    let (red, main_sig) = reduce_256_decl(has_sg);
    format!(
        r#"
struct UniformDims {{
    dim: u32,
    top_k: u32,
    eps_bits: u32,
    m: u32,
}};

@group(0) @binding(0) var<uniform> dims: UniformDims;
@group(0) @binding(1) var<storage, read> down_buf: array<f32>;
@group(0) @binding(2) var<storage, read> weights_buf: array<f32>;
@group(0) @binding(3) var<storage, read> norm_w: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_vec: array<f32>;

{red}

@compute @workgroup_size(256, 1, 1)
{main_sig}
    let t = wid.x;
    let tid = lid.x;
    if (t >= dims.m) {{
        return;
    }}
    let d = dims.dim;
    let tk = dims.top_k;
    let w_base = t * tk;
    let o_base = t * d;
    var sq: f32 = 0.0;
    for (var i: u32 = tid; i < d; i = i + 256u) {{
        var s: f32 = 0.0;
        for (var k: u32 = 0u; k < tk; k = k + 1u) {{
            s = s + weights_buf[w_base + k] * down_buf[(w_base + k) * d + i];
        }}
        out_vec[o_base + i] = s;
        sq = sq + s * s;
    }}
    let tot = wg_reduce_256(sq, tid, sg_id, sg_lane, n_sg);
    let inv = inverseSqrt(tot / f32(d) + bitcast<f32>(dims.eps_bits));
    for (var i: u32 = tid; i < d; i = i + 256u) {{
        out_vec[o_base + i] = out_vec[o_base + i] * inv * norm_w[i];
    }}
}}
"#
    )
}

/// Standard LayerNorm (`mean`-subtracted, `weight` + `bias`) for indexer Q/K norms.
fn build_nemo_layernorm_wgsl(has_sg: bool) -> String {
    let (red, main_sig) = reduce_256_decl(has_sg);
    format!(
        r#"
struct UniformDims {{
    dim: u32,
    eps_bits: u32,
    m: u32,
    _pad: u32,
}};

@group(0) @binding(0) var<uniform> dims: UniformDims;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> w_and_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_vec: array<f32>;

{red}

@compute @workgroup_size(256, 1, 1)
{main_sig}
    let t = wid.x;
    let tid = lid.x;
    if (t >= dims.m) {{
        return;
    }}
    let d = dims.dim;
    let base = t * d;
    var s: f32 = 0.0;
    for (var i: u32 = tid; i < d; i = i + 256u) {{
        s = s + x_in[base + i];
    }}
    let mean = wg_reduce_256(s, tid, sg_id, sg_lane, n_sg) / f32(d);
    var v_sq: f32 = 0.0;
    for (var i: u32 = tid; i < d; i = i + 256u) {{
        let df = x_in[base + i] - mean;
        v_sq = v_sq + df * df;
    }}
    let var_tot = wg_reduce_256(v_sq, tid, sg_id, sg_lane, n_sg);
    let inv = inverseSqrt(var_tot / f32(d) + bitcast<f32>(dims.eps_bits));
    for (var i: u32 = tid; i < d; i = i + 256u) {{
        out_vec[base + i] = (x_in[base + i] - mean) * inv * w_and_b[i] + w_and_b[d + i];
    }}
}}
"#
    )
}

/// Fused Q8_0 GEMV + clamped squared ReLU (`relu(lim * tanh(x / lim))^2`), reading `lim` from `dims._pad`.
fn build_nemo_gemv_q8_relu_sqr_wgsl(has_sg: bool) -> String {
    let reduce = if has_sg {
        r#"
fn finish_row_reduce_relu_sqr(row: u32, tid: u32, partial: f32) {
    let s = subgroupAdd(partial);
    if (tid == 0u && row < dims.rows) {
        let lim = bitcast<f32>(dims._pad);
        let z = clamp(s / lim, -15.0, 15.0);
        let r = max(lim * tanh(z), 0.0);
        y_out[row] = r * r;
    }
}
"#
    } else {
        r#"
var<workgroup> wg_sum: array<f32, 32>;

fn finish_row_reduce_relu_sqr(row: u32, tid: u32, partial: f32) {
    wg_sum[tid] = partial;
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
        }
        workgroupBarrier();
    }
    if (tid == 0u && row < dims.rows) {
        let lim = bitcast<f32>(dims._pad);
        let z = clamp(wg_sum[0] / lim, -15.0, 15.0);
        let r = max(lim * tanh(z), 0.0);
        y_out[row] = r * r;
    }
}
"#
    };
    format!(
        "{WGSL_BIT_HELPERS}\n{reduce}\n{}",
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let tid = lid.x;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let row_byte_base = row * dims.blocks_per_row * 34u;
        let b_vec_end = dims.blocks_per_row & 0xFFFFFFFCu;
        let sub_b = tid >> 3u;
        let sub_w = tid & 7u;
        var b: u32 = 0u;
        for (; b < b_vec_end; b = b + 4u) {
            let bi = b + sub_b;
            let blk_off = row_byte_base + bi * 34u;
            let scale = half_to_f32(read_u16_at(blk_off));
            let qw = read_u32_at2(blk_off + 2u + sub_w * 4u);
            let xb = bi * 32u + sub_w * 4u;
            let xv = vec4<f32>(x_vec[xb], x_vec[xb + 1u], x_vec[xb + 2u], x_vec[xb + 3u]);
            acc = acc + scale * dot(unpack4_i8_f32(qw), xv);
        }
        for (; b < dims.blocks_per_row; b = b + 1u) {
            let blk_off = row_byte_base + b * 34u;
            let scale = half_to_f32(read_u16_at(blk_off));
            acc = acc + scale * read_i8_f32(blk_off + 2u + tid) * x_vec[b * 32u + tid];
        }
    }
    finish_row_reduce_relu_sqr(row, tid, acc);
}
"#
    )
}

/// Grouped (`<= 8` tokens/task) multi-bank `MXFP4` expert GEMM across `n_banks` storage buffers.
fn build_nemo_moe_mxfp4_gemm_wgsl(has_sg: bool, n_banks: usize, is_up: bool) -> String {
    let mut bank_decls = String::new();
    let mut rd_cases = String::new();
    for b in 0..n_banks {
        bank_decls.push_str(&format!("@group(1) @binding({b}) var<storage, read> b{b}: array<u32>;\n"));
        if b + 1 == n_banks {
            rd_cases.push_str(&format!("    return b{b}[idx];\n"));
        } else {
            rd_cases.push_str(&format!("    if (bank == {b}u) {{ return b{b}[idx]; }}\n"));
        }
    }
    let (_hdr, red_block, main_sig) = full_attn_wg_reduce_32_decl(has_sg);
    let mut xo_decls = String::new();
    let mut oo_decls = String::new();
    let mut acc_decls = String::new();
    let mut vec8_accum = String::new();
    let mut tail_accum = String::new();
    let mut finish_stores = String::new();
    for t in 0..8usize {
        xo_decls.push_str(&format!(
            "    let xo{t} = select(0u, grp_tok[gt + {t}u].x, {t}u < n_tok);\n"
        ));
        oo_decls.push_str(&format!(
            "    let oo{t} = select(0u, grp_tok[gt + {t}u].y, {t}u < n_tok);\n"
        ));
        acc_decls.push_str(&format!("    var a{t}: f32 = 0.0;\n"));
        let step_v = format!(
            "let xb{t} = xo{t} + bi * 32u + j4; a{t} = a{t} + ds * (dot(lo, vec4<f32>(x_vec[xb{t}], x_vec[xb{t}+1u], x_vec[xb{t}+2u], x_vec[xb{t}+3u])) + dot(hi, vec4<f32>(x_vec[xb{t}+16u], x_vec[xb{t}+17u], x_vec[xb{t}+18u], x_vec[xb{t}+19u])));"
        );
        let step_t = format!("a{t} = a{t} + w_val * x_vec[xo{t} + cx];");
        if t == 0 {
            vec8_accum.push_str(&format!("            {step_v}\n"));
            tail_accum.push_str(&format!("            {step_t}\n"));
        } else {
            vec8_accum.push_str(&format!("            if (n_tok > {t}u) {{ {step_v} }}\n"));
            tail_accum.push_str(&format!("            if (n_tok > {t}u) {{ {step_t} }}\n"));
        }
        let store_expr = if is_up {
            format!(
                "let z{t} = clamp(tot{t} / lim, -15.0, 15.0); let r{t} = max(lim * tanh(z{t}), 0.0); y_out[oo{t} + row] = r{t} * r{t};"
            )
        } else {
            format!("y_out[oo{t} + row] = tot{t};")
        };
        let reduce_block = format!(
            "    if (n_tok > {t}u) {{\n        let tot{t} = wg_reduce_32(a{t}, tid, sg_id, sg_lane, n_sg);\n        if (tid == 0u && row < dims.rows) {{ {store_expr} }}\n    }}\n"
        );
        finish_stores.push_str(&reduce_block);
    }
    let lim_decl = if is_up {
        "    let lim = bitcast<f32>(dims.limit_bits);\n"
    } else {
        ""
    };
    format!(
        r#"
struct NemoGemvDims {{
    rows: u32,
    k: u32,
    blocks_per_row: u32,
    limit_bits: u32,
}};

@group(0) @binding(0) var<uniform> dims: NemoGemvDims;
@group(0) @binding(1) var<storage, read> x_vec: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(3) var<storage, read> grp_hdr: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> grp_tok: array<vec2<u32>>;
{bank_decls}

fn rd_w(bank: u32, idx: u32) -> u32 {{
{rd_cases}}}

fn rd_byte(bank: u32, byte_idx: u32) -> u32 {{
    let w = rd_w(bank, byte_idx >> 2u);
    return (w >> ((byte_idx & 3u) * 8u)) & 0xFFu;
}}

fn rd_u32_unaligned(bank: u32, byte_idx: u32) -> u32 {{
    let wi = byte_idx >> 2u;
    let sh = (byte_idx & 3u) * 8u;
    let w0 = rd_w(bank, wi);
    if (sh == 0u) {{ return w0; }}
    let w1 = rd_w(bank, wi + 1u);
    return (w0 >> sh) | (w1 << (32u - sh));
}}

{WGSL_MXFP4_HELPERS}
{red_block}

@compute @workgroup_size(32, 1, 1)
{main_sig}
    let row = wid.x;
    let tid = lid.x;
    let g = wid.z;
    let hdr = grp_hdr[g];
    let bank = hdr.x;
    let base_byte = hdr.y * 4u;
    let n_tok = min(hdr.z, 8u);
    let gt = g * 8u;
{xo_decls}{oo_decls}{acc_decls}{lim_decl}    if (row < dims.rows && n_tok > 0u) {{
        let row_byte_base = base_byte + row * dims.blocks_per_row * 17u;
        let sub_b = tid >> 2u;
        let sub_w = tid & 3u;
        let j4 = sub_w * 4u;
        var b: u32 = 0u;
        for (; b + 7u < dims.blocks_per_row; b = b + 8u) {{
            let bi = b + sub_b;
            let blk_off = row_byte_base + bi * 17u;
            let ds = e8m0_to_fp32_half(rd_byte(bank, blk_off));
            let nw = rd_u32_unaligned(bank, blk_off + 1u + j4);
            let b0 = nw & 0xFFu;
            let b1 = (nw >> 8u) & 0xFFu;
            let b2 = (nw >> 16u) & 0xFFu;
            let b3 = (nw >> 24u) & 0xFFu;
            let lo = vec4<f32>(MXFP4_LUT[b0 & 0x0Fu], MXFP4_LUT[b1 & 0x0Fu], MXFP4_LUT[b2 & 0x0Fu], MXFP4_LUT[b3 & 0x0Fu]);
            let hi = vec4<f32>(MXFP4_LUT[b0 >> 4u], MXFP4_LUT[b1 >> 4u], MXFP4_LUT[b2 >> 4u], MXFP4_LUT[b3 >> 4u]);
{vec8_accum}        }}
        let j = tid & 15u;
        let sh = (tid >> 4u) * 4u;
        for (; b < dims.blocks_per_row; b = b + 1u) {{
            let blk_off = row_byte_base + b * 17u;
            let ds = e8m0_to_fp32_half(rd_byte(bank, blk_off));
            let nib = (rd_byte(bank, blk_off + 1u + j) >> sh) & 0x0Fu;
            let w_val = ds * MXFP4_LUT[nib];
            let cx = b * 32u + tid;
{tail_accum}        }}
    }}
{finish_stores}}}
"#
    )
}

/// Lightning Indexer score kernel (`[m, kv_len]`):
/// `score[t, ik] = sum_h max(dot(q_b[t, h], idx_k[ik]), 0.0) * weights[t, h] * w_scale`, masked for `ik > pos_start + t`.
fn build_nemo_indexer_score_wgsl(has_sg: bool) -> String {
    let (_hdr, red_block, main_sig) = full_attn_wg_reduce_32_decl(has_sg);
    format!(
        r#"
struct NemoIndexerScoreDims {{
    kv_len: u32,
    n_heads: u32,
    head_dim: u32,
    m: u32,
    pos_start: u32,
    w_scale_bits: u32,
    _p0: u32,
    _p1: u32,
}};

@group(0) @binding(0) var<uniform> dims: NemoIndexerScoreDims;
@group(0) @binding(1) var<storage, read> q_b: array<f32>;
@group(0) @binding(2) var<storage, read> idx_k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> scores_out: array<f32>;

{red_block}

@compute @workgroup_size(32, 1, 1)
{main_sig}
    let tid = lid.x;
    let t = wid.y;
    if (t >= dims.m) {{
        return;
    }}
    let kv_len = dims.kv_len;
    let nh = dims.n_heads;
    let hd = dims.head_dim;
    let w_scale = bitcast<f32>(dims.w_scale_bits);
    let q_pos = dims.pos_start + t;
    let i0 = tid;
    let i1 = tid + 32u;
    let i2 = tid + 64u;
    let i3 = tid + 96u;
    let a0 = i0 < hd;
    let a1 = i1 < hd;
    let a2 = i2 < hd;
    let a3 = i3 < hd;

    for (var ik: u32 = wid.x; ik < kv_len; ik = ik + 65535u) {{
        let k_base = ik * hd;
        let k0 = select(0.0, idx_k_cache[k_base + i0], a0);
        let k1 = select(0.0, idx_k_cache[k_base + i1], a1);
        let k2 = select(0.0, idx_k_cache[k_base + i2], a2);
        let k3 = select(0.0, idx_k_cache[k_base + i3], a3);
        var total: f32 = 0.0;
        for (var h: u32 = 0u; h < nh; h = h + 1u) {{
            let qb = (t * nh + h) * hd;
            let partial = select(0.0, q_b[qb + i0] * k0, a0)
                        + select(0.0, q_b[qb + i1] * k1, a1)
                        + select(0.0, q_b[qb + i2] * k2, a2)
                        + select(0.0, q_b[qb + i3] * k3, a3);
            let dot_hk = wg_reduce_32(partial, tid, sg_id, sg_lane, n_sg);
            if (tid == 0u) {{
                total = total + max(dot_hk, 0.0) * weights[t * nh + h] * w_scale;
            }}
        }}
        if (tid == 0u) {{
            scores_out[t * kv_len + ik] = select(-1e30, total, ik <= q_pos);
        }}
    }}
}}
"#
    )
}

/// Sparse MQA attention over `top_k` selected key indices (`top_idx[t, s]`), supporting `head_dim <= 256`.
fn build_nemo_mqa_sparse_attn_wgsl(has_sg: bool) -> String {
    let (_hdr, red_block, main_sig) = full_attn_wg_reduce_32_decl(has_sg);
    format!(
        r#"
struct NemoSparseAttnDims {{
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    top_k: u32,
    m: u32,
    scale_bits: u32,
    _p0: u32,
    _p1: u32,
}};

@group(0) @binding(0) var<uniform> dims: NemoSparseAttnDims;
@group(0) @binding(1) var<storage, read> q_work: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> v_cache: array<f32>;
@group(0) @binding(4) var<storage, read> top_idx: array<u32>;
@group(0) @binding(5) var<storage, read_write> ctx_out: array<f32>;

{red_block}

@compute @workgroup_size(32, 1, 1)
{main_sig}
    let h = wid.x;
    let t = wid.y;
    let tid = lid.x;
    let nh = dims.n_heads;
    let hd = dims.head_dim;
    if (h >= nh || t >= dims.m) {{
        return;
    }}
    let n_kv = max(dims.n_kv_heads, 1u);
    let gqa_div = max(nh / n_kv, 1u);
    let kv_h = h / gqa_div;
    let kv_stride = n_kv * hd;
    let scale = bitcast<f32>(dims.scale_bits);
    let q_base = (t * nh + h) * hd;

    let i0 = tid;
    let i1 = tid + 32u;
    let i2 = tid + 64u;
    let i3 = tid + 96u;
    let i4 = tid + 128u;
    let i5 = tid + 160u;
    let i6 = tid + 192u;
    let i7 = tid + 224u;
    let a0 = i0 < hd; let a1 = i1 < hd; let a2 = i2 < hd; let a3 = i3 < hd;
    let a4 = i4 < hd; let a5 = i5 < hd; let a6 = i6 < hd; let a7 = i7 < hd;

    let q0 = select(0.0, q_work[q_base + i0], a0);
    let q1 = select(0.0, q_work[q_base + i1], a1);
    let q2 = select(0.0, q_work[q_base + i2], a2);
    let q3 = select(0.0, q_work[q_base + i3], a3);
    let q4 = select(0.0, q_work[q_base + i4], a4);
    let q5 = select(0.0, q_work[q_base + i5], a5);
    let q6 = select(0.0, q_work[q_base + i6], a6);
    let q7 = select(0.0, q_work[q_base + i7], a7);

    var o0: f32 = 0.0; var o1: f32 = 0.0; var o2: f32 = 0.0; var o3: f32 = 0.0;
    var o4: f32 = 0.0; var o5: f32 = 0.0; var o6: f32 = 0.0; var o7: f32 = 0.0;
    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;

    let top_base = t * dims.top_k;
    for (var s: u32 = 0u; s < dims.top_k; s = s + 1u) {{
        let ik = top_idx[top_base + s];
        if (ik == 0xFFFFFFFFu) {{
            continue;
        }}
        let kv_off = ik * kv_stride + kv_h * hd;
        let k0 = select(0.0, k_cache[kv_off + i0], a0);
        let k1 = select(0.0, k_cache[kv_off + i1], a1);
        let k2 = select(0.0, k_cache[kv_off + i2], a2);
        let k3 = select(0.0, k_cache[kv_off + i3], a3);
        let k4 = select(0.0, k_cache[kv_off + i4], a4);
        let k5 = select(0.0, k_cache[kv_off + i5], a5);
        let k6 = select(0.0, k_cache[kv_off + i6], a6);
        let k7 = select(0.0, k_cache[kv_off + i7], a7);
        let partial = q0*k0 + q1*k1 + q2*k2 + q3*k3 + q4*k4 + q5*k5 + q6*k6 + q7*k7;
        let score = wg_reduce_32(partial, tid, sg_id, sg_lane, n_sg) * scale;
        let new_max = max(m_max, score);
        let alpha = exp(m_max - new_max);
        let p = exp(score - new_max);
        l_sum = l_sum * alpha + p;
        m_max = new_max;
        let v0 = select(0.0, v_cache[kv_off + i0], a0);
        let v1 = select(0.0, v_cache[kv_off + i1], a1);
        let v2 = select(0.0, v_cache[kv_off + i2], a2);
        let v3 = select(0.0, v_cache[kv_off + i3], a3);
        let v4 = select(0.0, v_cache[kv_off + i4], a4);
        let v5 = select(0.0, v_cache[kv_off + i5], a5);
        let v6 = select(0.0, v_cache[kv_off + i6], a6);
        let v7 = select(0.0, v_cache[kv_off + i7], a7);
        o0 = o0 * alpha + p * v0;
        o1 = o1 * alpha + p * v1;
        o2 = o2 * alpha + p * v2;
        o3 = o3 * alpha + p * v3;
        o4 = o4 * alpha + p * v4;
        o5 = o5 * alpha + p * v5;
        o6 = o6 * alpha + p * v6;
        o7 = o7 * alpha + p * v7;
    }}

    let inv_l = select(0.0, 1.0 / l_sum, l_sum > 0.0);
    if (a0) {{ ctx_out[q_base + i0] = o0 * inv_l; }}
    if (a1) {{ ctx_out[q_base + i1] = o1 * inv_l; }}
    if (a2) {{ ctx_out[q_base + i2] = o2 * inv_l; }}
    if (a3) {{ ctx_out[q_base + i3] = o3 * inv_l; }}
    if (a4) {{ ctx_out[q_base + i4] = o4 * inv_l; }}
    if (a5) {{ ctx_out[q_base + i5] = o5 * inv_l; }}
    if (a6) {{ ctx_out[q_base + i6] = o6 * inv_l; }}
    if (a7) {{ ctx_out[q_base + i7] = o7 * inv_l; }}
}}
"#
    )
}

/// GPU-side Top-K router + slab LUT lookup for `nemochonk` (`m >= 1` via `wid.x`, up to 1024 experts).
fn build_nemo_moe_route_lut_wgsl() -> &'static str {
    r#"
struct NemoMoeRouteDims {
    n_experts: u32,
    top_k: u32,
    exp_ff: u32,
    lat: u32,
    layer_idx: u32,
    flags: u32,
    scale_bits: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: NemoMoeRouteDims;
@group(0) @binding(1) var<storage, read> router_logits: array<f32>;
@group(0) @binding(2) var<storage, read> exp_bias: array<f32>;
@group(0) @binding(3) var<storage, read> slot_lut: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> slots_up: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> slots_dn: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> moe_w: array<f32>;
@group(0) @binding(7) var<storage, read_write> miss_flag: array<atomic<u32>>;

var<workgroup> wg_val: array<f32, 32>;
var<workgroup> wg_id: array<u32, 32>;
var<workgroup> wg_sig: array<f32, 32>;
var<workgroup> wg_pick_id: array<u32, 32>;
var<workgroup> wg_pick_sig: array<f32, 32>;

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wid.x;
    let tid = lid.x;
    let n = min(dims.n_experts, 1024u);
    let tk = min(dims.top_k, 32u);
    let router_base = t * dims.n_experts;
    let slot_base = t * tk;
    let bias_on_logits = (dims.flags & 1u) != 0u;
    let norm_w = (dims.flags & 2u) != 0u;
    let cols = (n + 31u) / 32u;

    var sel: array<f32, 32>;
    var sig: array<f32, 32>;
    for (var c: u32 = 0u; c < cols; c = c + 1u) {
        let eid = c * 32u + tid;
        if (eid < n) {
            let z = router_logits[router_base + eid];
            let s = 1.0 / (1.0 + exp(-clamp(z, -40.0, 40.0)));
            let b = exp_bias[eid];
            sig[c] = s;
            sel[c] = select(s + b, z + b, bias_on_logits);
        } else {
            sig[c] = 0.0;
            sel[c] = -1e30;
        }
    }

    var w_sum: f32 = 0.0;
    for (var k_i: u32 = 0u; k_i < tk; k_i = k_i + 1u) {
        var b_val: f32 = -1e30;
        var b_id: u32 = 0xFFFFFFFFu;
        var b_sig: f32 = 0.0;
        for (var c: u32 = 0u; c < cols; c = c + 1u) {
            let eid = c * 32u + tid;
            let v = sel[c];
            if (eid < n && (v > b_val || (v == b_val && eid < b_id))) {
                b_val = v;
                b_id = eid;
                b_sig = sig[c];
            }
        }
        wg_val[tid] = b_val;
        wg_id[tid] = b_id;
        wg_sig[tid] = b_sig;
        workgroupBarrier();
        if (tid == 0u) {
            var gv: f32 = -1e30;
            var gid: u32 = 0xFFFFFFFFu;
            var gsig: f32 = 0.0;
            for (var t: u32 = 0u; t < 32u; t = t + 1u) {
                let tv = wg_val[t];
                let tid_e = wg_id[t];
                if (tid_e < n && (tv > gv || (tv == gv && tid_e < gid))) {
                    gv = tv;
                    gid = tid_e;
                    gsig = wg_sig[t];
                }
            }
            wg_pick_id[k_i] = gid;
            wg_pick_sig[k_i] = gsig;
            w_sum = w_sum + gsig;
        }
        workgroupBarrier();
        let picked = wg_pick_id[k_i];
        if ((picked & 31u) == tid) {
            sel[picked >> 5u] = -1e30;
        }
    }

    if (tid == 0u) {
        let inv_sum = select(1.0, 1.0 / max(w_sum, 6.103515625e-5), norm_w);
        let scale = bitcast<f32>(dims.scale_bits);
        let scale_eff = select(1.0, scale, scale != 0.0 && scale != 1.0);
        let lut_base = dims.layer_idx * dims.n_experts;
        for (var k_i: u32 = 0u; k_i < tk; k_i = k_i + 1u) {
            let eid = wg_pick_id[k_i];
            let out_idx = slot_base + k_i;
            moe_w[out_idx] = wg_pick_sig[k_i] * inv_sum * scale_eff;
            let lut = slot_lut[lut_base + eid];
            if (lut.w == 0u) {
                atomicOr(&miss_flag[0], 1u);
            }
            slots_up[out_idx] = vec4<u32>(lut.x, lut.y, t * dims.lat, out_idx * dims.exp_ff);
            slots_dn[out_idx] = vec4<u32>(lut.x, lut.z, out_idx * dims.exp_ff, out_idx * dims.lat);
        }
    }
}
"#
}

impl InferGpuEngine {
    pub fn nemo_max_slab_banks(&self) -> usize {
        self.nemo_pipes.max_slab_banks
    }

    pub fn create_rw_buffer(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(64).next_multiple_of(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    pub fn create_uniform_bytes(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        })
    }

    pub fn create_staging_buffer(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(64).next_multiple_of(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn queue_write(&self, buf: &wgpu::Buffer, off: u64, bytes: &[u8]) {
        self.write_buffer_region(buf, off, bytes);
    }

    pub fn create_encoder(&self) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
    }

    pub fn submit_only(&self, enc: wgpu::CommandEncoder) {
        self.queue.submit(Some(enc.finish()));
    }

    pub fn submit_and_read_staging(
        &self,
        enc: wgpu::CommandEncoder,
        staging: &wgpu::Buffer,
        bytes: u64,
    ) -> Result<Vec<u8>> {
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..bytes).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()??;
        let view = staging.slice(..bytes).get_mapped_range();
        let out = view.to_vec();
        drop(view);
        staging.unmap();
        Ok(out)
    }

    pub fn bind_nemo_hc_read(
        &self,
        dims_buf: &wgpu::Buffer,
        streams: &wgpu::Buffer,
        w_norm: &wgpu::Buffer,
        out: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.nemo_pipes.hc_read_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: streams.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w_norm.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out.as_entire_binding() },
            ],
        })
    }

    pub fn bind_nemo_hc_write(
        &self,
        dims_buf: &wgpu::Buffer,
        streams: &wgpu::Buffer,
        mix_and_w: &wgpu::Buffer,
        upd_a: &wgpu::Buffer,
        upd_b: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.nemo_pipes.hc_write_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: streams.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: mix_and_w.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: upd_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: upd_b.as_entire_binding() },
            ],
        })
    }

    pub fn bind_nemo_gemv_or_gemm(
        &self,
        ty: crate::gguf_tensors::GgmlType,
        dims_buf: &wgpu::Buffer,
        w_buf: &wgpu::Buffer,
        x_buf: &wgpu::Buffer,
        y_buf: &wgpu::Buffer,
        batch_buf: Option<&wgpu::Buffer>,
    ) -> Result<wgpu::BindGroup> {
        let pipe = if batch_buf.is_some() {
            self.gemm_pipe_and_block(ty)?.0
        } else {
            self.pipe_and_block(ty)?.0
        };
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: w_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: x_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: y_buf.as_entire_binding() },
        ];
        if let Some(bb) = batch_buf {
            entries.push(wgpu::BindGroupEntry { binding: 4, resource: bb.as_entire_binding() });
        }
        Ok(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        }))
    }

    pub fn bind_nemo_conv_silu(
        &self,
        dims_buf: &wgpu::Buffer,
        qkvg: &wgpu::Buffer,
        conv_w: &wgpu::Buffer,
        conv_hist: &wgpu::Buffer,
        qkv_silu: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.gdn_conv_batch_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: qkvg.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: conv_w.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: conv_hist.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: qkv_silu.as_entire_binding() },
            ],
        })
    }

    pub fn bind_nemo_gdp_step(
        &self,
        dims_buf: &wgpu::Buffer,
        qkv_silu: &wgpu::Buffer,
        ab: &wgpu::Buffer,
        gdp_meta: &wgpu::Buffer,
        ssm_state: &wgpu::Buffer,
        o_raw: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.nemo_pipes.gdp_step_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: qkv_silu.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ab.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: gdp_meta.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ssm_state.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: o_raw.as_entire_binding() },
            ],
        })
    }

    pub fn bind_nemo_gdp_norm_gate(
        &self,
        dims_buf: &wgpu::Buffer,
        o_raw: &wgpu::Buffer,
        qkvg: &wgpu::Buffer,
        ssm_norm: &wgpu::Buffer,
        out: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.nemo_pipes.gdp_norm_gate_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: o_raw.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: qkvg.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ssm_norm.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out.as_entire_binding() },
            ],
        })
    }

    pub fn bind_nemo_kv_append(
        &self,
        dims_buf: &wgpu::Buffer,
        k_in: &wgpu::Buffer,
        v_in: &wgpu::Buffer,
        k_cache: &wgpu::Buffer,
        v_cache: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.nemo_pipes.kv_append_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: k_in.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: v_in.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: k_cache.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: v_cache.as_entire_binding() },
            ],
        })
    }

    pub fn bind_nemo_mqa_gqa(
        &self,
        is_batch: bool,
        dims_buf: &wgpu::Buffer,
        q: &wgpu::Buffer,
        k_cache: &wgpu::Buffer,
        v_cache: &wgpu::Buffer,
        ctx_out: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let pipe = if is_batch {
            &self.full_attn_gqa_batch_pipe
        } else {
            &self.full_attn_gqa_pipe
        };
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: q.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: k_cache.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: v_cache.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ctx_out.as_entire_binding() },
            ],
        })
    }

    pub fn bind_nemo_mqa_splitk(
        &self,
        dims_buf: &wgpu::Buffer,
        q: &wgpu::Buffer,
        k_cache: &wgpu::Buffer,
        v_cache: &wgpu::Buffer,
        splitk_buf: &wgpu::Buffer,
        ctx_out: &wgpu::Buffer,
    ) -> (wgpu::BindGroup, wgpu::BindGroup) {
        let bg1 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.full_attn_gqa_splitk_p1_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: q.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: k_cache.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: v_cache.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: splitk_buf.as_entire_binding() },
            ],
        });
        let bg2 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.full_attn_gqa_splitk_p2_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: q.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: splitk_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ctx_out.as_entire_binding() },
            ],
        });
        (bg1, bg2)
    }

    pub fn bind_nemo_relu_clamp_sqr(
        &self,
        dims_buf: &wgpu::Buffer,
        x_in: &wgpu::Buffer,
        y_out: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.nemo_pipes.relu_clamp_sqr_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_in.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: y_out.as_entire_binding() },
            ],
        })
    }

    pub fn bind_nemo_moe_mxfp4_g0(
        &self,
        is_up: bool,
        dims_buf: &wgpu::Buffer,
        x_vec: &wgpu::Buffer,
        y_out: &wgpu::Buffer,
        slot_offs: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let pipe = if is_up {
            &self.nemo_pipes.moe_mxfp4_up_pipe
        } else {
            &self.nemo_pipes.moe_mxfp4_down_pipe
        };
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_vec.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: y_out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: slot_offs.as_entire_binding() },
            ],
        })
    }

    pub fn bind_nemo_moe_mxfp4_banks(
        &self,
        is_up: bool,
        banks: &[wgpu::Buffer],
    ) -> Result<wgpu::BindGroup> {
        if banks.is_empty() {
            bail!("moe slab bank list cannot be empty");
        }
        let n = self.nemo_pipes.max_slab_banks;
        let pipe = if is_up {
            &self.nemo_pipes.moe_mxfp4_up_pipe
        } else {
            &self.nemo_pipes.moe_mxfp4_down_pipe
        };
        let entries: Vec<wgpu::BindGroupEntry<'_>> = (0..n)
            .map(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: banks.get(i).unwrap_or(&banks[0]).as_entire_binding(),
            })
            .collect();
        Ok(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(1),
            entries: &entries,
        }))
    }

    pub fn bind_nemo_moe_sum_norm(
        &self,
        dims_buf: &wgpu::Buffer,
        down_buf: &wgpu::Buffer,
        weights_buf: &wgpu::Buffer,
        norm_w: &wgpu::Buffer,
        out_vec: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.nemo_pipes.moe_sum_norm_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: down_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: weights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: norm_w.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_vec.as_entire_binding() },
            ],
        })
    }

    pub fn bind_nemo_layernorm(
        &self,
        dims_buf: &wgpu::Buffer,
        x_in: &wgpu::Buffer,
        w_and_b: &wgpu::Buffer,
        out_vec: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.nemo_pipes.layernorm_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_in.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w_and_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_vec.as_entire_binding() },
            ],
        })
    }

    pub fn bind_nemo_gemv_q8_relu_sqr(
        &self,
        dims_buf: &wgpu::Buffer,
        w_buf: &wgpu::Buffer,
        x_buf: &wgpu::Buffer,
        y_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.nemo_pipes.gemv_q8_relu_sqr_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: w_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: y_buf.as_entire_binding() },
            ],
        })
    }

    pub fn bind_nemo_moe_mxfp4_gemm_g0(
        &self,
        is_up: bool,
        dims_buf: &wgpu::Buffer,
        x_vec: &wgpu::Buffer,
        y_out: &wgpu::Buffer,
        grp_hdr: &wgpu::Buffer,
        grp_tok: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let pipe = if is_up {
            &self.nemo_pipes.moe_mxfp4_gemm_up_pipe
        } else {
            &self.nemo_pipes.moe_mxfp4_gemm_down_pipe
        };
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_vec.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: y_out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: grp_hdr.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: grp_tok.as_entire_binding() },
            ],
        })
    }

    pub fn bind_nemo_moe_mxfp4_gemm_banks(
        &self,
        is_up: bool,
        banks: &[wgpu::Buffer],
    ) -> Result<wgpu::BindGroup> {
        if banks.is_empty() {
            bail!("moe slab bank list cannot be empty");
        }
        let n = self.nemo_pipes.max_slab_banks;
        let pipe = if is_up {
            &self.nemo_pipes.moe_mxfp4_gemm_up_pipe
        } else {
            &self.nemo_pipes.moe_mxfp4_gemm_down_pipe
        };
        let entries: Vec<wgpu::BindGroupEntry<'_>> = (0..n)
            .map(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: banks.get(i).unwrap_or(&banks[0]).as_entire_binding(),
            })
            .collect();
        Ok(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(1),
            entries: &entries,
        }))
    }

    pub fn bind_nemo_indexer_score(
        &self,
        dims_buf: &wgpu::Buffer,
        q_b: &wgpu::Buffer,
        idx_k_cache: &wgpu::Buffer,
        weights: &wgpu::Buffer,
        scores_out: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.nemo_pipes.indexer_score_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: q_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: idx_k_cache.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: weights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: scores_out.as_entire_binding() },
            ],
        })
    }

    pub fn bind_nemo_mqa_sparse_attn(
        &self,
        dims_buf: &wgpu::Buffer,
        q_work: &wgpu::Buffer,
        k_cache: &wgpu::Buffer,
        v_cache: &wgpu::Buffer,
        top_idx: &wgpu::Buffer,
        ctx_out: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.nemo_pipes.mqa_sparse_attn_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: q_work.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: k_cache.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: v_cache.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: top_idx.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: ctx_out.as_entire_binding() },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bind_nemo_moe_route_lut(
        &self,
        dims_buf: &wgpu::Buffer,
        router_logits: &wgpu::Buffer,
        exp_bias: &wgpu::Buffer,
        slot_lut: &wgpu::Buffer,
        slots_up: &wgpu::Buffer,
        slots_dn: &wgpu::Buffer,
        moe_w: &wgpu::Buffer,
        miss_flag: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.nemo_pipes.moe_route_lut_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: router_logits.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: exp_bias.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: slot_lut.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: slots_up.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: slots_dn.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: moe_w.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: miss_flag.as_entire_binding() },
            ],
        })
    }

    pub fn bind_nemo_argmax(
        &self,
        dims_p1: &wgpu::Buffer,
        logits: &wgpu::Buffer,
        p1_vals: &wgpu::Buffer,
        p1_idxs: &wgpu::Buffer,
    ) -> (wgpu::BindGroup, wgpu::BindGroup) {
        let bg1 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.argmax_p1_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_p1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: logits.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: p1_vals.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: p1_idxs.as_entire_binding() },
            ],
        });
        let bg2 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.argmax_p2_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p1_vals.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: p1_idxs.as_entire_binding() },
            ],
        });
        (bg1, bg2)
    }

    pub fn record_nemo_hc_read(&self, pass: &mut wgpu::ComputePass<'_>, bg: &wgpu::BindGroup, m: u32) {
        pass.set_pipeline(&self.nemo_pipes.hc_read_pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(m.max(1), 1, 1);
    }

    pub fn record_nemo_hc_write(&self, pass: &mut wgpu::ComputePass<'_>, bg: &wgpu::BindGroup, m: u32) {
        pass.set_pipeline(&self.nemo_pipes.hc_write_pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(m.max(1), 1, 1);
    }

    pub fn record_nemo_gemv_or_gemm(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        ty: crate::gguf_tensors::GgmlType,
        bg: &wgpu::BindGroup,
        m: u32,
        rows: u32,
    ) -> Result<()> {
        if m <= 1 {
            let pipe = self.pipe_and_block(ty)?.0;
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(rows.min(65535), rows.div_ceil(65535), 1);
        } else {
            let pipe = self.gemm_pipe_and_block(ty)?.0;
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            let (gx, gy, gz) = self.gemm_dispatch_xyz(ty, rows, m);
            pass.dispatch_workgroups(gx, gy, gz);
        }
        Ok(())
    }

    pub fn record_nemo_conv_silu(&self, pass: &mut wgpu::ComputePass<'_>, bg: &wgpu::BindGroup, n_qkv: u32) {
        pass.set_pipeline(&self.gdn_conv_batch_pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(n_qkv.div_ceil(64), 1, 1);
    }

    pub fn record_nemo_gdp_step(&self, pass: &mut wgpu::ComputePass<'_>, bg: &wgpu::BindGroup, h: u32, v: u32) {
        pass.set_pipeline(&self.nemo_pipes.gdp_step_pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(h, v.div_ceil(4), 1);
    }

    pub fn record_nemo_gdp_norm_gate(&self, pass: &mut wgpu::ComputePass<'_>, bg: &wgpu::BindGroup, h: u32, m: u32) {
        pass.set_pipeline(&self.nemo_pipes.gdp_norm_gate_pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(h, m.max(1), 1);
    }

    pub fn record_nemo_kv_append(&self, pass: &mut wgpu::ComputePass<'_>, bg: &wgpu::BindGroup, kv_dim: u32, m: u32) {
        pass.set_pipeline(&self.nemo_pipes.kv_append_pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(kv_dim.div_ceil(64), m.max(1), 1);
    }

    pub fn record_nemo_mqa_attn(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        n_heads: u32,
        m: u32,
        kv_seq_len: u32,
        gqa_bg: &wgpu::BindGroup,
        splitk_bgs: Option<(&wgpu::BindGroup, &wgpu::BindGroup)>,
    ) {
        if m > 1 {
            pass.set_pipeline(&self.full_attn_gqa_batch_pipe);
            pass.set_bind_group(0, gqa_bg, &[]);
            pass.dispatch_workgroups(n_heads, m, 1);
        } else if kv_seq_len >= 64
            && let Some((bg1, bg2)) = splitk_bgs
        {
            let n_splits = (kv_seq_len / 8).clamp(1, 32);
            pass.set_pipeline(&self.full_attn_gqa_splitk_p1_pipe);
            pass.set_bind_group(0, bg1, &[]);
            pass.dispatch_workgroups(n_heads, n_splits, 1);
            pass.set_pipeline(&self.full_attn_gqa_splitk_p2_pipe);
            pass.set_bind_group(0, bg2, &[]);
            pass.dispatch_workgroups(n_heads, 1, 1);
        } else {
            pass.set_pipeline(&self.full_attn_gqa_pipe);
            pass.set_bind_group(0, gqa_bg, &[]);
            pass.dispatch_workgroups(n_heads, 1, 1);
        }
    }

    pub fn record_nemo_relu_clamp_sqr(&self, pass: &mut wgpu::ComputePass<'_>, bg: &wgpu::BindGroup, n: u32) {
        pass.set_pipeline(&self.nemo_pipes.relu_clamp_sqr_pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(n.div_ceil(256), 1, 1);
    }

    pub fn record_nemo_moe_mxfp4(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        is_up: bool,
        bg0: &wgpu::BindGroup,
        bg1: &wgpu::BindGroup,
        rows: u32,
        n_tasks: u32,
    ) {
        let pipe = if is_up {
            &self.nemo_pipes.moe_mxfp4_up_pipe
        } else {
            &self.nemo_pipes.moe_mxfp4_down_pipe
        };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bg0, &[]);
        pass.set_bind_group(1, bg1, &[]);
        pass.dispatch_workgroups(rows, 1, n_tasks.max(1));
    }

    pub fn record_nemo_moe_sum_norm(&self, pass: &mut wgpu::ComputePass<'_>, bg: &wgpu::BindGroup, m: u32) {
        pass.set_pipeline(&self.nemo_pipes.moe_sum_norm_pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(m.max(1), 1, 1);
    }

    pub fn record_nemo_layernorm(&self, pass: &mut wgpu::ComputePass<'_>, bg: &wgpu::BindGroup, m: u32) {
        pass.set_pipeline(&self.nemo_pipes.layernorm_pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(m.max(1), 1, 1);
    }

    pub fn record_nemo_gemv_q8_relu_sqr(&self, pass: &mut wgpu::ComputePass<'_>, bg: &wgpu::BindGroup, rows: u32) {
        pass.set_pipeline(&self.nemo_pipes.gemv_q8_relu_sqr_pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(rows.min(65535), rows.div_ceil(65535), 1);
    }

    pub fn record_nemo_moe_mxfp4_gemm(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        is_up: bool,
        bg0: &wgpu::BindGroup,
        bg1: &wgpu::BindGroup,
        rows: u32,
        n_groups: u32,
    ) {
        let pipe = if is_up {
            &self.nemo_pipes.moe_mxfp4_gemm_up_pipe
        } else {
            &self.nemo_pipes.moe_mxfp4_gemm_down_pipe
        };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bg0, &[]);
        pass.set_bind_group(1, bg1, &[]);
        pass.dispatch_workgroups(rows, 1, n_groups.max(1));
    }

    pub fn record_nemo_indexer_score(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bg: &wgpu::BindGroup,
        kv_len: u32,
        m: u32,
    ) {
        pass.set_pipeline(&self.nemo_pipes.indexer_score_pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(kv_len.clamp(1, 65535), m.max(1), 1);
    }

    pub fn record_nemo_mqa_sparse_attn(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bg: &wgpu::BindGroup,
        n_heads: u32,
        m: u32,
    ) {
        pass.set_pipeline(&self.nemo_pipes.mqa_sparse_attn_pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(n_heads, m.max(1), 1);
    }

    pub fn record_nemo_moe_route_lut(&self, pass: &mut wgpu::ComputePass<'_>, bg: &wgpu::BindGroup, m: u32) {
        pass.set_pipeline(&self.nemo_pipes.moe_route_lut_pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(m.max(1), 1, 1);
    }

    pub fn record_nemo_argmax(&self, pass: &mut wgpu::ComputePass<'_>, bg1: &wgpu::BindGroup, bg2: &wgpu::BindGroup) {
        pass.set_pipeline(&self.argmax_p1_pipe);
        pass.set_bind_group(0, bg1, &[]);
        pass.dispatch_workgroups(256, 1, 1);
        pass.set_pipeline(&self.argmax_p2_pipe);
        pass.set_bind_group(0, bg2, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Reference helper for unit-testing `nemo_gdp_step` + `nemo_gdp_norm_gate` on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_nemo_gdp_test(
        &self,
        qkv_silu: &[f32],
        qkvg: &[f32],
        ab: &[f32],
        dt_bias: &[f32],
        ssm_a: &[f32],
        ssm_norm: &[f32],
        ssm_state: &mut [f32],
        h: usize,
        d: usize,
        v: usize,
        r: usize,
        m: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let n_qkv = h * (d + r * (d + v));
        let hv = h * v;
        let ab_stride = h * (1 + r);
        let dims = NemoGdpDims {
            h: h as u32,
            d: d as u32,
            v: v as u32,
            r: r as u32,
            n_qkv: n_qkv as u32,
            ab_stride: ab_stride as u32,
            eps_bits: eps.to_bits(),
            m: m as u32,
        };
        let dims_b = self.create_uniform_bytes("nemo_gdp_dims", bytemuck::bytes_of(&dims));
        let silu_b = self.upload_storage_bytes("nemo_silu", bytemuck::cast_slice(qkv_silu));
        let qkvg_b = self.upload_storage_bytes("nemo_qkvg", bytemuck::cast_slice(qkvg));
        let ab_b = self.upload_storage_bytes("nemo_ab", bytemuck::cast_slice(ab));
        let mut meta = Vec::with_capacity(2 * h);
        meta.extend_from_slice(dt_bias);
        meta.extend_from_slice(ssm_a);
        let meta_b = self.upload_storage_bytes("nemo_meta", bytemuck::cast_slice(&meta));
        let norm_b = self.upload_storage_bytes("nemo_ssm_norm", bytemuck::cast_slice(ssm_norm));
        let st_b = self.create_rw_buffer("nemo_st", (ssm_state.len() * 4) as u64);
        self.queue_write(&st_b, 0, bytemuck::cast_slice(ssm_state));
        let o_raw_b = self.create_rw_buffer("nemo_oraw", (m * hv * 4) as u64);
        let out_b = self.create_rw_buffer("nemo_out", (m * hv * 4) as u64);
        let stg_b = self.create_staging_buffer("nemo_stg", ((m * hv + ssm_state.len()) * 4) as u64);

        let bg_step = self.bind_nemo_gdp_step(&dims_b, &silu_b, &ab_b, &meta_b, &st_b, &o_raw_b);
        let bg_ng = self.bind_nemo_gdp_norm_gate(&dims_b, &o_raw_b, &qkvg_b, &norm_b, &out_b);
        let mut enc = self.create_encoder();
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            self.record_nemo_gdp_step(&mut pass, &bg_step, h as u32, v as u32);
            self.record_nemo_gdp_norm_gate(&mut pass, &bg_ng, h as u32, m as u32);
        }
        let out_bytes = (m * hv * 4) as u64;
        let st_bytes = (ssm_state.len() * 4) as u64;
        enc.copy_buffer_to_buffer(&out_b, 0, &stg_b, 0, out_bytes);
        enc.copy_buffer_to_buffer(&st_b, 0, &stg_b, out_bytes, st_bytes);
        let raw = self.submit_and_read_staging(enc, &stg_b, out_bytes + st_bytes)?;
        let out_f: &[f32] = bytemuck::cast_slice(&raw[..out_bytes as usize]);
        let st_f: &[f32] = bytemuck::cast_slice(&raw[out_bytes as usize..]);
        ssm_state.copy_from_slice(st_f);
        Ok(out_f.to_vec())
    }
}
