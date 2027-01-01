//! Fully GPU-resident 36-layer Qwen3 decoder pass (`1` Vulkan `queue.submit` per token).
//!
//! Keeps intermediate hidden states, normalized vectors, Q/K/V, GQA FlashAttention KV caches,
//! SwiGLU activations, logits, and pre-built per-layer `BindGroup`s entirely in AMD RADV VRAM,
//! reading back only the 4-byte greedy token ID (or full logits on request).

use anyhow::{Context, Result, bail};
use wgpu::util::DeviceExt;

use crate::gguf_tensors::GgmlType;
use crate::qwen3::Qwen3Config;
use crate::wgsl_compute::{
    InferGpuEngine, UniformDims, validate_and_create_pipeline, validate_and_create_pipeline_caps,
};

const PREFILL_BATCH: usize = 64;

fn build_rmsnorm_wgsl(has_sg: bool) -> String {
    let body = if has_sg {
        r#"
var<workgroup> sm_sg: array<f32, 32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_id) sg_idx: u32,
    @builtin(num_subgroups) num_sg: u32,
) {
    let tid = lid.x;
    let row_off = wid.x * p.dim;
    var s: f32 = 0.0;
    for (var i: u32 = tid; i < p.dim; i = i + 256u) {
        let v = x_in[row_off + i];
        s = s + v * v;
    }
    let sg_sum = subgroupAdd(s);
    if (sg_id == 0u) { sm_sg[sg_idx] = sg_sum; }
    workgroupBarrier();
    var tot: f32 = 0.0;
    for (var j: u32 = 0u; j < num_sg; j = j + 1u) { tot = tot + sm_sg[j]; }
    let inv = inverseSqrt(tot / f32(p.dim) + p.eps);
    for (var i: u32 = tid; i < p.dim; i = i + 256u) {
        x_out[row_off + i] = x_in[row_off + i] * inv * weight[i];
    }
}
"#
    } else {
        r#"
var<workgroup> sm_sq: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let row_off = wid.x * p.dim;
    var s: f32 = 0.0;
    for (var i: u32 = tid; i < p.dim; i = i + 256u) {
        let v = x_in[row_off + i];
        s = s + v * v;
    }
    sm_sq[tid] = s;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (tid < st) { sm_sq[tid] = sm_sq[tid] + sm_sq[tid + st]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(sm_sq[0] / f32(p.dim) + p.eps);
    for (var i: u32 = tid; i < p.dim; i = i + 256u) {
        x_out[row_off + i] = x_in[row_off + i] * inv * weight[i];
    }
}
"#
    };
    format!(
        r#"
struct NormParams {{
    dim: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
}};
@group(0) @binding(0) var<uniform> p: NormParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> x_out: array<f32>;
{body}
"#
    )
}

fn build_q_rope_wgsl(has_sg: bool) -> String {
    let body = if has_sg {
        r#"
var<workgroup> sm_sg: array<f32, 16>;
var<workgroup> sm_head: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_id) sg_idx: u32,
    @builtin(num_subgroups) num_sg: u32,
) {
    let h = wid.x;
    let t = wid.y;
    let d = lid.x;
    let hd = sp.head_dim;
    let base = (t * sp.n_heads + h) * hd;
    let v = select(0.0, q_buf[base + d], d < hd);
    let sg_sum = subgroupAdd(v * v);
    if (sg_id == 0u) { sm_sg[sg_idx] = sg_sum; }
    workgroupBarrier();
    var tot: f32 = 0.0;
    for (var j: u32 = 0u; j < num_sg; j = j + 1u) { tot = tot + sm_sg[j]; }
    let inv = inverseSqrt(tot / f32(hd) + sp.rms_eps);
    if (d < hd) {
        sm_head[d] = v * inv * q_norm[d];
    }
    workgroupBarrier();
    let half = hd >> 1u;
    if (d < half) {
        let freq = 1.0 / pow(sp.freq_base, f32(2u * d) / f32(hd));
        let angle = f32(sp.pos + t) * freq;
        let c = cos(angle);
        let s = sin(angle);
        let x0 = sm_head[d];
        let x1 = sm_head[d + half];
        q_buf[base + d] = x0 * c - x1 * s;
        q_buf[base + d + half] = x1 * c + x0 * s;
    }
}
"#
    } else {
        r#"
var<workgroup> sm_sq: array<f32, 128>;
var<workgroup> sm_head: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wid.x;
    let t = wid.y;
    let d = lid.x;
    let hd = sp.head_dim;
    let base = (t * sp.n_heads + h) * hd;
    let v = select(0.0, q_buf[base + d], d < hd);
    sm_sq[d] = v * v;
    workgroupBarrier();
    for (var st: u32 = 64u; st > 0u; st = st >> 1u) {
        if (d < st) { sm_sq[d] = sm_sq[d] + sm_sq[d + st]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(sm_sq[0] / f32(hd) + sp.rms_eps);
    if (d < hd) {
        sm_head[d] = v * inv * q_norm[d];
    }
    workgroupBarrier();
    let half = hd >> 1u;
    if (d < half) {
        let freq = 1.0 / pow(sp.freq_base, f32(2u * d) / f32(hd));
        let angle = f32(sp.pos + t) * freq;
        let c = cos(angle);
        let s = sin(angle);
        let x0 = sm_head[d];
        let x1 = sm_head[d + half];
        q_buf[base + d] = x0 * c - x1 * s;
        q_buf[base + d + half] = x1 * c + x0 * s;
    }
}
"#
    };
    format!(
        r#"
struct StepParams {{
    pos: u32,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    freq_base: f32,
    rms_eps: f32,
}};
@group(0) @binding(0) var<uniform> sp: StepParams;
@group(0) @binding(1) var<storage, read_write> q_buf: array<f32>;
@group(0) @binding(2) var<storage, read> q_norm: array<f32>;
{body}
"#
    )
}

fn build_kv_cache_wgsl(has_sg: bool) -> String {
    let body = if has_sg {
        r#"
var<workgroup> sm_sg: array<f32, 16>;
var<workgroup> sm_head: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_id) sg_idx: u32,
    @builtin(num_subgroups) num_sg: u32,
) {
    let kh = wid.x;
    let t = wid.y;
    let d = lid.x;
    let hd = sp.head_dim;
    let in_base = t * sp.kv_dim + kh * hd;
    let dst_base = (sp.pos + t) * sp.kv_dim + kh * hd;
    let v = select(0.0, k_in[in_base + d], d < hd);
    let sg_sum = subgroupAdd(v * v);
    if (sg_id == 0u) { sm_sg[sg_idx] = sg_sum; }
    workgroupBarrier();
    var tot: f32 = 0.0;
    for (var j: u32 = 0u; j < num_sg; j = j + 1u) { tot = tot + sm_sg[j]; }
    let inv = inverseSqrt(tot / f32(hd) + sp.rms_eps);
    if (d < hd) {
        sm_head[d] = v * inv * k_norm[d];
        kv_v[dst_base + d] = v_in[in_base + d];
    }
    workgroupBarrier();
    let half = hd >> 1u;
    if (d < half) {
        let freq = 1.0 / pow(sp.freq_base, f32(2u * d) / f32(hd));
        let angle = f32(sp.pos + t) * freq;
        let c = cos(angle);
        let s = sin(angle);
        let x0 = sm_head[d];
        let x1 = sm_head[d + half];
        kv_k[dst_base + d] = x0 * c - x1 * s;
        kv_k[dst_base + d + half] = x1 * c + x0 * s;
    }
}
"#
    } else {
        r#"
var<workgroup> sm_sq: array<f32, 128>;
var<workgroup> sm_head: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let kh = wid.x;
    let t = wid.y;
    let d = lid.x;
    let hd = sp.head_dim;
    let in_base = t * sp.kv_dim + kh * hd;
    let dst_base = (sp.pos + t) * sp.kv_dim + kh * hd;
    let v = select(0.0, k_in[in_base + d], d < hd);
    sm_sq[d] = v * v;
    workgroupBarrier();
    for (var st: u32 = 64u; st > 0u; st = st >> 1u) {
        if (d < st) { sm_sq[d] = sm_sq[d] + sm_sq[d + st]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(sm_sq[0] / f32(hd) + sp.rms_eps);
    if (d < hd) {
        sm_head[d] = v * inv * k_norm[d];
        kv_v[dst_base + d] = v_in[in_base + d];
    }
    workgroupBarrier();
    let half = hd >> 1u;
    if (d < half) {
        let freq = 1.0 / pow(sp.freq_base, f32(2u * d) / f32(hd));
        let angle = f32(sp.pos + t) * freq;
        let c = cos(angle);
        let s = sin(angle);
        let x0 = sm_head[d];
        let x1 = sm_head[d + half];
        kv_k[dst_base + d] = x0 * c - x1 * s;
        kv_k[dst_base + d + half] = x1 * c + x0 * s;
    }
}
"#
    };
    format!(
        r#"
struct StepParams {{
    pos: u32,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    freq_base: f32,
    rms_eps: f32,
}};
@group(0) @binding(0) var<uniform> sp: StepParams;
@group(0) @binding(1) var<storage, read> k_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read> k_norm: array<f32>;
@group(0) @binding(4) var<storage, read_write> kv_k: array<f32>;
@group(0) @binding(5) var<storage, read_write> kv_v: array<f32>;
{body}
"#
    )
}

fn build_gqa_attn_wgsl(has_sg: bool) -> String {
    let body = if has_sg {
        r#"
var<workgroup> sm_sg: array<f32, 16>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_id) sg_idx: u32,
    @builtin(num_subgroups) num_sg: u32,
) {
    let h = wid.x;
    let t_q = wid.y;
    let d = lid.x;
    let hd = sp.head_dim;
    let gqa = max(sp.n_heads / sp.n_kv_heads, 1u);
    let kh_off = (h / gqa) * hd;
    let q_off = (t_q * sp.n_heads + h) * hd + d;
    let q_val = select(0.0, q_buf[q_off], d < hd);
    let scale = inverseSqrt(f32(hd));
    let causal_len = sp.pos + t_q + 1u;

    var m_i: f32 = -1e30;
    var d_i: f32 = 0.0;
    var acc_i: f32 = 0.0;

    for (var t: u32 = 0u; t < causal_len; t = t + 1u) {
        let kv_idx = t * sp.kv_dim + kh_off + d;
        let sg_dot = subgroupAdd(select(0.0, q_val * kv_k[kv_idx], d < hd));
        if (sg_id == 0u) { sm_sg[sg_idx] = sg_dot; }
        workgroupBarrier();
        var dot_tot: f32 = 0.0;
        for (var j: u32 = 0u; j < num_sg; j = j + 1u) { dot_tot = dot_tot + sm_sg[j]; }
        workgroupBarrier();
        let score = dot_tot * scale;
        let new_m = max(m_i, score);
        let alpha = exp(m_i - new_m);
        let beta = exp(score - new_m);
        let v_val = select(0.0, kv_v[kv_idx], d < hd);
        acc_i = acc_i * alpha + beta * v_val;
        d_i = d_i * alpha + beta;
        m_i = new_m;
    }
    if (d < hd) {
        attn_out[q_off] = acc_i / max(d_i, 1e-12);
    }
}
"#
    } else {
        r#"
var<workgroup> sm_dot: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wid.x;
    let t_q = wid.y;
    let d = lid.x;
    let hd = sp.head_dim;
    let gqa = max(sp.n_heads / sp.n_kv_heads, 1u);
    let kh_off = (h / gqa) * hd;
    let q_off = (t_q * sp.n_heads + h) * hd + d;
    let q_val = select(0.0, q_buf[q_off], d < hd);
    let scale = inverseSqrt(f32(hd));
    let causal_len = sp.pos + t_q + 1u;

    var m_i: f32 = -1e30;
    var d_i: f32 = 0.0;
    var acc_i: f32 = 0.0;

    for (var t: u32 = 0u; t < causal_len; t = t + 1u) {
        let kv_idx = t * sp.kv_dim + kh_off + d;
        sm_dot[d] = select(0.0, q_val * kv_k[kv_idx], d < hd);
        workgroupBarrier();
        for (var st: u32 = 64u; st > 0u; st = st >> 1u) {
            if (d < st) { sm_dot[d] = sm_dot[d] + sm_dot[d + st]; }
            workgroupBarrier();
        }
        let score = sm_dot[0] * scale;
        let new_m = max(m_i, score);
        let alpha = exp(m_i - new_m);
        let beta = exp(score - new_m);
        let v_val = select(0.0, kv_v[kv_idx], d < hd);
        acc_i = acc_i * alpha + beta * v_val;
        d_i = d_i * alpha + beta;
        m_i = new_m;
    }
    if (d < hd) {
        attn_out[q_off] = acc_i / max(d_i, 1e-12);
    }
}
"#
    };
    format!(
        r#"
struct StepParams {{
    pos: u32,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    freq_base: f32,
    rms_eps: f32,
}};
@group(0) @binding(0) var<uniform> sp: StepParams;
@group(0) @binding(1) var<storage, read> q_buf: array<f32>;
@group(0) @binding(2) var<storage, read> kv_k: array<f32>;
@group(0) @binding(3) var<storage, read> kv_v: array<f32>;
@group(0) @binding(4) var<storage, read_write> attn_out: array<f32>;
{body}
"#
    )
}

const RESIDUAL_ADD_WGSL: &str = r#"
struct VecLen { len: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<uniform> vl: VecLen;
@group(0) @binding(1) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> add_buf: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < vl.len) {
        x_buf[i] = x_buf[i] + add_buf[i];
    }
}
"#;

const SWIGLU_WGSL: &str = r#"
struct VecLen { len: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<uniform> vl: VecLen;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> act: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < vl.len) {
        let g = gate[i];
        act[i] = (g / (1.0 + exp(-g))) * up[i];
    }
}
"#;

const ARGMAX_WGSL: &str = r#"
struct VecLen { len: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<uniform> vl: VecLen;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> best_out: array<u32>;
var<workgroup> sm_val: array<f32, 256>;
var<workgroup> sm_idx: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var bv: f32 = -1e30;
    var bi: u32 = 0u;
    for (var i: u32 = tid; i < vl.len; i = i + 256u) {
        let v = logits[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
    sm_val[tid] = bv;
    sm_idx[tid] = bi;
    workgroupBarrier();
    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (tid < st && sm_val[tid + st] > sm_val[tid]) {
            sm_val[tid] = sm_val[tid + st];
            sm_idx[tid] = sm_idx[tid + st];
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        best_out[0] = sm_idx[0];
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct NormParams {
    dim: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
}
unsafe impl bytemuck::Zeroable for NormParams {}
unsafe impl bytemuck::Pod for NormParams {}

#[repr(C)]
#[derive(Clone, Copy)]
struct StepParams {
    pos: u32,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    freq_base: f32,
    rms_eps: f32,
}
unsafe impl bytemuck::Zeroable for StepParams {}
unsafe impl bytemuck::Pod for StepParams {}

pub(crate) struct GemvOp {
    pub(crate) ty: GgmlType,
    pub(crate) rows: u32,
    pub(crate) bg: wgpu::BindGroup,
    pub(crate) b_bg: wgpu::BindGroup,
}

struct GpuLayerBgs {
    attn_norm_bg: wgpu::BindGroup,
    b_attn_norm_bg: wgpu::BindGroup,
    q: GemvOp,
    k: GemvOp,
    v: GemvOp,
    q_norm_rope_bg: wgpu::BindGroup,
    b_q_norm_rope_bg: wgpu::BindGroup,
    kv_cache_bg: wgpu::BindGroup,
    b_kv_cache_bg: wgpu::BindGroup,
    attn_bg: wgpu::BindGroup,
    b_attn_bg: wgpu::BindGroup,
    attn_proj: GemvOp,
    ffn_norm_bg: wgpu::BindGroup,
    b_ffn_norm_bg: wgpu::BindGroup,
    gate: GemvOp,
    up: GemvOp,
    fused_gu_bg: Option<(u32, wgpu::BindGroup)>,
    down: GemvOp,
}

/// Persistent GPU graph executing an entire 36-layer Qwen3 step in ONE Vulkan submit
/// (1-token Wave32 GEMV for decode, 32-token Wave32 `1x16` tiled GEMM for prefill).
pub(crate) struct Qwen3GpuGraph {
    cfg: Qwen3Config,
    max_seq: usize,
    rmsnorm_pipe: wgpu::ComputePipeline,
    q_rope_pipe: wgpu::ComputePipeline,
    kv_cache_pipe: wgpu::ComputePipeline,
    attn_pipe: wgpu::ComputePipeline,
    residual_pipe: wgpu::ComputePipeline,
    swiglu_pipe: wgpu::ComputePipeline,
    argmax_pipe: wgpu::ComputePipeline,
    x_buf: wgpu::Buffer,
    bx_buf: wgpu::Buffer,
    step_ubuf: wgpu::Buffer,
    batch_len_u: wgpu::Buffer,
    bemb_len_u: wgpu::Buffer,
    bffn_len_u: wgpu::Buffer,
    best_id_buf: wgpu::Buffer,
    best_id_staging: wgpu::Buffer,
    logits_buf: wgpu::Buffer,
    logits_staging: wgpu::Buffer,
    resid_bg: wgpu::BindGroup,
    bresid_bg: wgpu::BindGroup,
    swiglu_bg: wgpu::BindGroup,
    bswiglu_bg: wgpu::BindGroup,
    out_norm_bg: wgpu::BindGroup,
    lm_head: Option<GemvOp>,
    argmax_bg: wgpu::BindGroup,
    layers: Vec<GpuLayerBgs>,
}

fn mk_bg(
    dev: &wgpu::Device,
    pipe: &wgpu::ComputePipeline,
    bufs: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = bufs
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("qwen3-gpu-bg"),
        layout: &pipe.get_bind_group_layout(0),
        entries: &entries,
    })
}

#[allow(clippy::too_many_arguments)]
fn mk_gemv_op(
    eng: &InferGpuEngine,
    w_buf: &wgpu::Buffer,
    x_buf: &wgpu::Buffer,
    y_buf: &wgpu::Buffer,
    bx_buf: &wgpu::Buffer,
    by_buf: &wgpu::Buffer,
    batch_len_u: &wgpu::Buffer,
    ty: GgmlType,
    rows: usize,
    k: usize,
) -> Result<GemvOp> {
    let (pipe, blk_elems) = eng.pipe_and_block(ty)?;
    let (gemm_pipe, _) = eng.gemm_pipe_and_block(ty)?;
    if !k.is_multiple_of(blk_elems) {
        bail!("k={k} not divisible by block_elems={blk_elems}");
    }
    let dims = UniformDims {
        a: rows as u32,
        b: k as u32,
        c: (k / blk_elems) as u32,
        pad: 0,
    };
    let ubuf = eng.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("gemv-dims"),
        contents: bytemuck::bytes_of(&dims),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bg = mk_bg(&eng.device, pipe, &[&ubuf, w_buf, x_buf, y_buf]);
    let b_bg = mk_bg(&eng.device, gemm_pipe, &[&ubuf, w_buf, bx_buf, by_buf, batch_len_u]);
    Ok(GemvOp {
        ty,
        rows: rows as u32,
        bg,
        b_bg,
    })
}

fn mk_f32_buf(dev: &wgpu::Device, label: &str, elems: usize, extra: wgpu::BufferUsages) -> wgpu::Buffer {
    dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (elems.max(1) * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | extra,
        mapped_at_creation: false,
    })
}

pub(crate) struct LayerWeightRefs<'a> {
    pub attn_norm: &'a [f32],
    pub attn_q_norm: &'a [f32],
    pub attn_k_norm: &'a [f32],
    pub attn_q: (&'a wgpu::Buffer, GgmlType, usize, usize),
    pub attn_k: (&'a wgpu::Buffer, GgmlType, usize, usize),
    pub attn_v: (&'a wgpu::Buffer, GgmlType, usize, usize),
    pub attn_out: (&'a wgpu::Buffer, GgmlType, usize, usize),
    pub ffn_norm: &'a [f32],
    pub ffn_gate: (&'a wgpu::Buffer, GgmlType, usize, usize),
    pub ffn_up: (&'a wgpu::Buffer, GgmlType, usize, usize),
    pub ffn_down: (&'a wgpu::Buffer, GgmlType, usize, usize),
}

impl Qwen3GpuGraph {
    pub(crate) fn build(
        eng: &InferGpuEngine,
        cfg: Qwen3Config,
        max_seq: usize,
        output_norm: &[f32],
        lm_head: Option<(&wgpu::Buffer, GgmlType, usize, usize)>,
        layer_refs: &[LayerWeightRefs<'_>],
    ) -> Result<Self> {
        let dev = &eng.device;
        let sg = eng.has_subgroups;
        let rmsnorm_pipe = validate_and_create_pipeline_caps(dev, "rmsnorm", &build_rmsnorm_wgsl(sg), sg)?;
        let q_rope_pipe = validate_and_create_pipeline_caps(dev, "q_rope", &build_q_rope_wgsl(sg), sg)?;
        let kv_cache_pipe = validate_and_create_pipeline_caps(dev, "kv_cache", &build_kv_cache_wgsl(sg), sg)?;
        let attn_pipe = validate_and_create_pipeline_caps(dev, "gqa_attn", &build_gqa_attn_wgsl(sg), sg)?;
        let residual_pipe = validate_and_create_pipeline(dev, "resid_add", RESIDUAL_ADD_WGSL)?;
        let swiglu_pipe = validate_and_create_pipeline(dev, "swiglu", SWIGLU_WGSL)?;
        let argmax_pipe = validate_and_create_pipeline(dev, "argmax", ARGMAX_WGSL)?;

        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let x_buf = mk_f32_buf(dev, "x_buf", cfg.emb_dim, wgpu::BufferUsages::COPY_DST);
        let xn_buf = mk_f32_buf(dev, "xn_buf", cfg.emb_dim, wgpu::BufferUsages::empty());
        let q_buf = mk_f32_buf(dev, "q_buf", q_dim, wgpu::BufferUsages::empty());
        let k_buf = mk_f32_buf(dev, "k_buf", kv_dim, wgpu::BufferUsages::empty());
        let v_buf = mk_f32_buf(dev, "v_buf", kv_dim, wgpu::BufferUsages::empty());
        let attn_cat_buf = mk_f32_buf(dev, "attn_cat", q_dim, wgpu::BufferUsages::empty());
        let proj_buf = mk_f32_buf(dev, "proj_buf", cfg.emb_dim, wgpu::BufferUsages::empty());
        let gate_buf = mk_f32_buf(dev, "gate_buf", cfg.ffn_dim, wgpu::BufferUsages::empty());
        let up_buf = mk_f32_buf(dev, "up_buf", cfg.ffn_dim, wgpu::BufferUsages::empty());
        let act_buf = mk_f32_buf(dev, "act_buf", cfg.ffn_dim, wgpu::BufferUsages::empty());

        let bx_buf = mk_f32_buf(dev, "bx_buf", PREFILL_BATCH * cfg.emb_dim, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        let bxn_buf = mk_f32_buf(dev, "bxn_buf", PREFILL_BATCH * cfg.emb_dim, wgpu::BufferUsages::empty());
        let bq_buf = mk_f32_buf(dev, "bq_buf", PREFILL_BATCH * q_dim, wgpu::BufferUsages::empty());
        let bk_buf = mk_f32_buf(dev, "bk_buf", PREFILL_BATCH * kv_dim, wgpu::BufferUsages::empty());
        let bv_buf = mk_f32_buf(dev, "bv_buf", PREFILL_BATCH * kv_dim, wgpu::BufferUsages::empty());
        let battn_cat_buf = mk_f32_buf(dev, "battn_cat", PREFILL_BATCH * q_dim, wgpu::BufferUsages::empty());
        let bproj_buf = mk_f32_buf(dev, "bproj_buf", PREFILL_BATCH * cfg.emb_dim, wgpu::BufferUsages::empty());
        let bgate_buf = mk_f32_buf(dev, "bgate_buf", PREFILL_BATCH * cfg.ffn_dim, wgpu::BufferUsages::empty());
        let bup_buf = mk_f32_buf(dev, "bup_buf", PREFILL_BATCH * cfg.ffn_dim, wgpu::BufferUsages::empty());
        let bact_buf = mk_f32_buf(dev, "bact_buf", PREFILL_BATCH * cfg.ffn_dim, wgpu::BufferUsages::empty());
        let logits_buf = mk_f32_buf(dev, "logits_buf", cfg.vocab_size, wgpu::BufferUsages::COPY_SRC);
        let best_id_buf = mk_f32_buf(dev, "best_id", 1, wgpu::BufferUsages::COPY_SRC);
        let best_id_staging = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("best_id_staging"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let logits_staging = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("logits_staging"),
            size: (cfg.vocab_size.max(1) * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let emb_norm_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("emb_norm_u"),
            contents: bytemuck::bytes_of(&NormParams { dim: cfg.emb_dim as u32, eps: cfg.rms_eps, _p0: 0, _p1: 0 }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let emb_len_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("emb_len_u"),
            contents: bytemuck::bytes_of(&UniformDims { a: cfg.emb_dim as u32, b: 0, c: 0, pad: 0 }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let ffn_len_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ffn_len_u"),
            contents: bytemuck::bytes_of(&UniformDims { a: cfg.ffn_dim as u32, b: 0, c: 0, pad: 0 }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let batch_len_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("batch_len_u"),
            contents: bytemuck::bytes_of(&UniformDims { a: 1, b: 0, c: 0, pad: 0 }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bemb_len_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bemb_len_u"),
            contents: bytemuck::bytes_of(&UniformDims { a: cfg.emb_dim as u32, b: 0, c: 0, pad: 0 }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bffn_len_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bffn_len_u"),
            contents: bytemuck::bytes_of(&UniformDims { a: cfg.ffn_dim as u32, b: 0, c: 0, pad: 0 }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let vocab_len_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vocab_len_u"),
            contents: bytemuck::bytes_of(&UniformDims { a: cfg.vocab_size as u32, b: 0, c: 0, pad: 0 }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let step_ubuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("step_u"),
            contents: bytemuck::bytes_of(&StepParams {
                pos: 0,
                seq_len: 1,
                n_heads: cfg.n_heads as u32,
                n_kv_heads: cfg.n_kv_heads as u32,
                head_dim: cfg.head_dim as u32,
                kv_dim: kv_dim as u32,
                freq_base: cfg.rope_freq_base,
                rms_eps: cfg.rms_eps,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let resid_bg = mk_bg(dev, &residual_pipe, &[&emb_len_u, &x_buf, &proj_buf]);
        let bresid_bg = mk_bg(dev, &residual_pipe, &[&bemb_len_u, &bx_buf, &bproj_buf]);
        let swiglu_bg = mk_bg(dev, &swiglu_pipe, &[&ffn_len_u, &gate_buf, &up_buf, &act_buf]);
        let bswiglu_bg = mk_bg(dev, &swiglu_pipe, &[&bffn_len_u, &bgate_buf, &bup_buf, &bact_buf]);
        let out_norm_w = eng.upload_storage_bytes("out_norm_w", bytemuck::cast_slice(output_norm));
        let out_norm_bg = mk_bg(dev, &rmsnorm_pipe, &[&emb_norm_u, &x_buf, &out_norm_w, &xn_buf]);
        let lm_op = match lm_head {
            Some((b, ty, rows, cols)) => Some(mk_gemv_op(
                eng, b, &xn_buf, &logits_buf, &bxn_buf, &logits_buf, &batch_len_u, ty, rows, cols,
            )?),
            None => None,
        };
        let argmax_bg = mk_bg(dev, &argmax_pipe, &[&vocab_len_u, &logits_buf, &best_id_buf]);

        let mut layers = Vec::with_capacity(layer_refs.len());
        for (i, lr) in layer_refs.iter().enumerate() {
            let an_w = eng.upload_storage_bytes("an_w", bytemuck::cast_slice(lr.attn_norm));
            let qn_w = eng.upload_storage_bytes("qn_w", bytemuck::cast_slice(lr.attn_q_norm));
            let kn_w = eng.upload_storage_bytes("kn_w", bytemuck::cast_slice(lr.attn_k_norm));
            let fn_w = eng.upload_storage_bytes("fn_w", bytemuck::cast_slice(lr.ffn_norm));
            let kv_k = mk_f32_buf(dev, &format!("kv_k_{i}"), max_seq * kv_dim, wgpu::BufferUsages::empty());
            let kv_v = mk_f32_buf(dev, &format!("kv_v_{i}"), max_seq * kv_dim, wgpu::BufferUsages::empty());
            let fused_gu_bg = if lr.ffn_gate.1 == GgmlType::Q4K
                && lr.ffn_up.1 == GgmlType::Q4K
                && lr.ffn_gate.2 == lr.ffn_up.2
                && lr.ffn_gate.3 == lr.ffn_up.3
            {
                let fdims = UniformDims {
                    a: lr.ffn_gate.2 as u32,
                    b: lr.ffn_gate.3 as u32,
                    c: (lr.ffn_gate.3 / 256) as u32,
                    pad: 0,
                };
                let fubuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("fgu-dims"),
                    contents: bytemuck::bytes_of(&fdims),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                Some((
                    lr.ffn_gate.2 as u32,
                    mk_bg(dev, &eng.fused_gu_q4k_gemv_pipe, &[&fubuf, lr.ffn_gate.0, lr.ffn_up.0, &xn_buf, &act_buf]),
                ))
            } else {
                None
            };
            layers.push(GpuLayerBgs {
                attn_norm_bg: mk_bg(dev, &rmsnorm_pipe, &[&emb_norm_u, &x_buf, &an_w, &xn_buf]),
                b_attn_norm_bg: mk_bg(dev, &rmsnorm_pipe, &[&emb_norm_u, &bx_buf, &an_w, &bxn_buf]),
                q: mk_gemv_op(eng, lr.attn_q.0, &xn_buf, &q_buf, &bxn_buf, &bq_buf, &batch_len_u, lr.attn_q.1, lr.attn_q.2, lr.attn_q.3)?,
                k: mk_gemv_op(eng, lr.attn_k.0, &xn_buf, &k_buf, &bxn_buf, &bk_buf, &batch_len_u, lr.attn_k.1, lr.attn_k.2, lr.attn_k.3)?,
                v: mk_gemv_op(eng, lr.attn_v.0, &xn_buf, &v_buf, &bxn_buf, &bv_buf, &batch_len_u, lr.attn_v.1, lr.attn_v.2, lr.attn_v.3)?,
                q_norm_rope_bg: mk_bg(dev, &q_rope_pipe, &[&step_ubuf, &q_buf, &qn_w]),
                b_q_norm_rope_bg: mk_bg(dev, &q_rope_pipe, &[&step_ubuf, &bq_buf, &qn_w]),
                kv_cache_bg: mk_bg(dev, &kv_cache_pipe, &[&step_ubuf, &k_buf, &v_buf, &kn_w, &kv_k, &kv_v]),
                b_kv_cache_bg: mk_bg(dev, &kv_cache_pipe, &[&step_ubuf, &bk_buf, &bv_buf, &kn_w, &kv_k, &kv_v]),
                attn_bg: mk_bg(dev, &attn_pipe, &[&step_ubuf, &q_buf, &kv_k, &kv_v, &attn_cat_buf]),
                b_attn_bg: mk_bg(dev, &attn_pipe, &[&step_ubuf, &bq_buf, &kv_k, &kv_v, &battn_cat_buf]),
                attn_proj: mk_gemv_op(eng, lr.attn_out.0, &attn_cat_buf, &proj_buf, &battn_cat_buf, &bproj_buf, &batch_len_u, lr.attn_out.1, lr.attn_out.2, lr.attn_out.3)?,
                ffn_norm_bg: mk_bg(dev, &rmsnorm_pipe, &[&emb_norm_u, &x_buf, &fn_w, &xn_buf]),
                b_ffn_norm_bg: mk_bg(dev, &rmsnorm_pipe, &[&emb_norm_u, &bx_buf, &fn_w, &bxn_buf]),
                gate: mk_gemv_op(eng, lr.ffn_gate.0, &xn_buf, &gate_buf, &bxn_buf, &bgate_buf, &batch_len_u, lr.ffn_gate.1, lr.ffn_gate.2, lr.ffn_gate.3)?,
                up: mk_gemv_op(eng, lr.ffn_up.0, &xn_buf, &up_buf, &bxn_buf, &bup_buf, &batch_len_u, lr.ffn_up.1, lr.ffn_up.2, lr.ffn_up.3)?,
                fused_gu_bg,
                down: mk_gemv_op(eng, lr.ffn_down.0, &act_buf, &proj_buf, &bact_buf, &bproj_buf, &batch_len_u, lr.ffn_down.1, lr.ffn_down.2, lr.ffn_down.3)?,
            });
        }

        Ok(Self {
            cfg,
            max_seq,
            rmsnorm_pipe,
            q_rope_pipe,
            kv_cache_pipe,
            attn_pipe,
            residual_pipe,
            swiglu_pipe,
            argmax_pipe,
            x_buf,
            bx_buf,
            step_ubuf,
            batch_len_u,
            bemb_len_u,
            bffn_len_u,
            best_id_buf,
            best_id_staging,
            logits_buf,
            logits_staging,
            resid_bg,
            bresid_bg,
            swiglu_bg,
            bswiglu_bg,
            out_norm_bg,
            lm_head: lm_op,
            argmax_bg,
            layers,
        })
    }

    fn encode_token_compute_pass(
        &self,
        eng: &InferGpuEngine,
        enc: &mut wgpu::CommandEncoder,
        compute_head: bool,
        want_full_logits: bool,
    ) {
        let emb_wg = (self.cfg.emb_dim as u32).div_ceil(256);
        let ffn_wg = (self.cfg.ffn_dim as u32).div_ceil(256);
        let disp_gemv = |pass: &mut wgpu::ComputePass<'_>, op: &GemvOp| {
            let pipe = eng.pipe_and_block(op.ty).expect("valid gemv op").0;
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &op.bg, &[]);
            pass.dispatch_workgroups(op.rows.min(65535), op.rows.div_ceil(65535), 1);
        };
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            for layer in &self.layers {
                pass.set_pipeline(&self.rmsnorm_pipe);
                pass.set_bind_group(0, &layer.attn_norm_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                disp_gemv(&mut pass, &layer.q);
                disp_gemv(&mut pass, &layer.k);
                disp_gemv(&mut pass, &layer.v);

                pass.set_pipeline(&self.q_rope_pipe);
                pass.set_bind_group(0, &layer.q_norm_rope_bg, &[]);
                pass.dispatch_workgroups(self.cfg.n_heads as u32, 1, 1);

                pass.set_pipeline(&self.kv_cache_pipe);
                pass.set_bind_group(0, &layer.kv_cache_bg, &[]);
                pass.dispatch_workgroups(self.cfg.n_kv_heads as u32, 1, 1);

                pass.set_pipeline(&self.attn_pipe);
                pass.set_bind_group(0, &layer.attn_bg, &[]);
                pass.dispatch_workgroups(self.cfg.n_heads as u32, 1, 1);

                disp_gemv(&mut pass, &layer.attn_proj);

                pass.set_pipeline(&self.residual_pipe);
                pass.set_bind_group(0, &self.resid_bg, &[]);
                pass.dispatch_workgroups(emb_wg, 1, 1);

                pass.set_pipeline(&self.rmsnorm_pipe);
                pass.set_bind_group(0, &layer.ffn_norm_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                if let Some((frows, fbg)) = &layer.fused_gu_bg {
                    pass.set_pipeline(&eng.fused_gu_q4k_gemv_pipe);
                    pass.set_bind_group(0, fbg, &[]);
                    pass.dispatch_workgroups((*frows).min(65535), (*frows).div_ceil(65535), 1);
                } else {
                    disp_gemv(&mut pass, &layer.gate);
                    disp_gemv(&mut pass, &layer.up);

                    pass.set_pipeline(&self.swiglu_pipe);
                    pass.set_bind_group(0, &self.swiglu_bg, &[]);
                    pass.dispatch_workgroups(ffn_wg, 1, 1);
                }

                disp_gemv(&mut pass, &layer.down);

                pass.set_pipeline(&self.residual_pipe);
                pass.set_bind_group(0, &self.resid_bg, &[]);
                pass.dispatch_workgroups(emb_wg, 1, 1);
            }

            if compute_head && let Some(head) = &self.lm_head {
                pass.set_pipeline(&self.rmsnorm_pipe);
                pass.set_bind_group(0, &self.out_norm_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                disp_gemv(&mut pass, head);

                if !want_full_logits {
                    pass.set_pipeline(&self.argmax_pipe);
                    pass.set_bind_group(0, &self.argmax_bg, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
            }
        }
        if compute_head && self.lm_head.is_some() {
            if want_full_logits {
                enc.copy_buffer_to_buffer(&self.logits_buf, 0, &self.logits_staging, 0, (self.cfg.vocab_size * 4) as u64);
            } else {
                enc.copy_buffer_to_buffer(&self.best_id_buf, 0, &self.best_id_staging, 0, 4);
            }
        }
    }

    fn encode_batch_prefill_pass(
        &self,
        eng: &InferGpuEngine,
        enc: &mut wgpu::CommandEncoder,
        m: usize,
        compute_head: bool,
        want_full_logits: bool,
    ) {
        let m_u32 = m as u32;
        let z_tiles = m_u32.div_ceil(16);
        let emb_wg = (m * self.cfg.emb_dim).div_ceil(256) as u32;
        let ffn_wg = (m * self.cfg.ffn_dim).div_ceil(256) as u32;
        let disp_gemm = |pass: &mut wgpu::ComputePass<'_>, op: &GemvOp| {
            let pipe = eng.gemm_pipe_and_block(op.ty).expect("valid gemm op").0;
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &op.b_bg, &[]);
            let (gx, gy, _) = eng.gemm_dispatch_xyz(op.ty, op.rows, m_u32);
            pass.dispatch_workgroups(gx, gy, z_tiles);
        };
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            for layer in &self.layers {
                pass.set_pipeline(&self.rmsnorm_pipe);
                pass.set_bind_group(0, &layer.b_attn_norm_bg, &[]);
                pass.dispatch_workgroups(m_u32, 1, 1);

                disp_gemm(&mut pass, &layer.q);
                disp_gemm(&mut pass, &layer.k);
                disp_gemm(&mut pass, &layer.v);

                pass.set_pipeline(&self.q_rope_pipe);
                pass.set_bind_group(0, &layer.b_q_norm_rope_bg, &[]);
                pass.dispatch_workgroups(self.cfg.n_heads as u32, m_u32, 1);

                pass.set_pipeline(&self.kv_cache_pipe);
                pass.set_bind_group(0, &layer.b_kv_cache_bg, &[]);
                pass.dispatch_workgroups(self.cfg.n_kv_heads as u32, m_u32, 1);

                pass.set_pipeline(&self.attn_pipe);
                pass.set_bind_group(0, &layer.b_attn_bg, &[]);
                pass.dispatch_workgroups(self.cfg.n_heads as u32, m_u32, 1);

                disp_gemm(&mut pass, &layer.attn_proj);

                pass.set_pipeline(&self.residual_pipe);
                pass.set_bind_group(0, &self.bresid_bg, &[]);
                pass.dispatch_workgroups(emb_wg, 1, 1);

                pass.set_pipeline(&self.rmsnorm_pipe);
                pass.set_bind_group(0, &layer.b_ffn_norm_bg, &[]);
                pass.dispatch_workgroups(m_u32, 1, 1);

                disp_gemm(&mut pass, &layer.gate);
                disp_gemm(&mut pass, &layer.up);

                pass.set_pipeline(&self.swiglu_pipe);
                pass.set_bind_group(0, &self.bswiglu_bg, &[]);
                pass.dispatch_workgroups(ffn_wg, 1, 1);

                disp_gemm(&mut pass, &layer.down);

                pass.set_pipeline(&self.residual_pipe);
                pass.set_bind_group(0, &self.bresid_bg, &[]);
                pass.dispatch_workgroups(emb_wg, 1, 1);
            }
        }
        if compute_head && let Some(head) = &self.lm_head {
            let last_off = ((m - 1) * self.cfg.emb_dim * 4) as u64;
            let emb_bytes = (self.cfg.emb_dim * 4) as u64;
            enc.copy_buffer_to_buffer(&self.bx_buf, last_off, &self.x_buf, 0, emb_bytes);
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.rmsnorm_pipe);
                pass.set_bind_group(0, &self.out_norm_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                let pipe = eng.pipe_and_block(head.ty).expect("valid gemv op").0;
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &head.bg, &[]);
                pass.dispatch_workgroups(head.rows.min(65535), head.rows.div_ceil(65535), 1);

                if !want_full_logits {
                    pass.set_pipeline(&self.argmax_pipe);
                    pass.set_bind_group(0, &self.argmax_bg, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
            }
            if want_full_logits {
                enc.copy_buffer_to_buffer(&self.logits_buf, 0, &self.logits_staging, 0, (self.cfg.vocab_size * 4) as u64);
            } else {
                enc.copy_buffer_to_buffer(&self.best_id_buf, 0, &self.best_id_staging, 0, 4);
            }
        }
    }

    fn read_argmax_staging(&self, eng: &InferGpuEngine) -> Result<u32> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.best_id_staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        eng.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("wgpu poll failed: {e:?}"))?;
        rx.recv().context("argmax map closed")?.map_err(|e| anyhow::anyhow!("argmax map err: {e:?}"))?;
        let view = self.best_id_staging.slice(..).get_mapped_range();
        let best_id = bytemuck::cast_slice::<u8, u32>(&view)[0];
        drop(view);
        self.best_id_staging.unmap();
        Ok(best_id)
    }

    fn read_logits_staging(&self, eng: &InferGpuEngine) -> Result<Vec<f32>> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.logits_staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        eng.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("wgpu poll failed: {e:?}"))?;
        rx.recv().context("logits map closed")?.map_err(|e| anyhow::anyhow!("logits map err: {e:?}"))?;
        let view = self.logits_staging.slice(..).get_mapped_range();
        let logits = bytemuck::cast_slice::<u8, f32>(&view).to_vec();
        drop(view);
        self.logits_staging.unmap();
        Ok(logits)
    }

    /// Tiled/batched prefill (`PREFILL_BATCH = 32` tokens per Wave32 `1x16` GEMM submit),
    /// returning either the greedy argmax token ID or full logits when stochastic/penalty sampling is requested.
    pub(crate) fn prefill_chunked_logits_or_argmax(
        &self,
        eng: &InferGpuEngine,
        embs: &[Vec<f32>],
        start_pos: usize,
        want_full_logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>)> {
        if embs.is_empty() {
            bail!("empty prefill embs");
        }
        if start_pos + embs.len() > self.max_seq {
            bail!("prefill exceeded GPU KV max_seq {}", self.max_seq);
        }
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;

        let mut last_tok = 0u32;
        let mut last_logits = None;
        for (chunk_idx, chunk) in embs.chunks(PREFILL_BATCH).enumerate() {
            let base_pos = start_pos + chunk_idx * PREFILL_BATCH;
            let is_final_chunk = base_pos + chunk.len() == start_pos + embs.len();
            if chunk.len() == 1 {
                let (tok_opt, log_opt) =
                    self.step_token_logits_or_argmax(eng, &chunk[0], base_pos, is_final_chunk, want_full_logits)?;
                if let Some(t) = tok_opt {
                    last_tok = t;
                }
                if log_opt.is_some() {
                    last_logits = log_opt;
                }
                continue;
            }

            let m = chunk.len();
            let mut flat_emb = Vec::with_capacity(m * self.cfg.emb_dim);
            for e in chunk {
                flat_emb.extend_from_slice(e);
            }
            let sp = StepParams {
                pos: base_pos as u32,
                seq_len: (base_pos + m) as u32,
                n_heads: self.cfg.n_heads as u32,
                n_kv_heads: self.cfg.n_kv_heads as u32,
                head_dim: self.cfg.head_dim as u32,
                kv_dim: kv_dim as u32,
                freq_base: self.cfg.rope_freq_base,
                rms_eps: self.cfg.rms_eps,
            };
            eng.queue.write_buffer(&self.bx_buf, 0, bytemuck::cast_slice(&flat_emb));
            eng.queue.write_buffer(&self.step_ubuf, 0, bytemuck::bytes_of(&sp));
            eng.queue.write_buffer(
                &self.batch_len_u,
                0,
                bytemuck::bytes_of(&UniformDims { a: m as u32, b: 0, c: 0, pad: 0 }),
            );
            eng.queue.write_buffer(
                &self.bemb_len_u,
                0,
                bytemuck::bytes_of(&UniformDims { a: (m * self.cfg.emb_dim) as u32, b: 0, c: 0, pad: 0 }),
            );
            eng.queue.write_buffer(
                &self.bffn_len_u,
                0,
                bytemuck::bytes_of(&UniformDims { a: (m * self.cfg.ffn_dim) as u32, b: 0, c: 0, pad: 0 }),
            );

            let mut enc = eng.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            self.encode_batch_prefill_pass(eng, &mut enc, m, is_final_chunk, want_full_logits);
            eng.queue.submit(Some(enc.finish()));
            if is_final_chunk && self.lm_head.is_some() {
                if want_full_logits {
                    last_logits = Some(self.read_logits_staging(eng)?);
                } else {
                    last_tok = self.read_argmax_staging(eng)?;
                }
            } else {
                let _ = eng.device.poll(wgpu::PollType::wait_indefinitely());
            }
        }
        Ok((last_tok, last_logits))
    }

    pub(crate) fn step_token_logits_or_argmax(
        &self,
        eng: &InferGpuEngine,
        emb: &[f32],
        pos: usize,
        compute_head: bool,
        want_full_logits: bool,
    ) -> Result<(Option<u32>, Option<Vec<f32>>)> {
        if pos >= self.max_seq {
            bail!("pos {pos} exceeded GPU KV max_seq {}", self.max_seq);
        }
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let sp = StepParams {
            pos: pos as u32,
            seq_len: (pos + 1) as u32,
            n_heads: self.cfg.n_heads as u32,
            n_kv_heads: self.cfg.n_kv_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            kv_dim: kv_dim as u32,
            freq_base: self.cfg.rope_freq_base,
            rms_eps: self.cfg.rms_eps,
        };
        eng.queue.write_buffer(&self.x_buf, 0, bytemuck::cast_slice(emb));
        eng.queue.write_buffer(&self.step_ubuf, 0, bytemuck::bytes_of(&sp));

        let mut enc = eng.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        self.encode_token_compute_pass(eng, &mut enc, compute_head, want_full_logits);
        eng.queue.submit(Some(enc.finish()));
        if !compute_head || self.lm_head.is_none() {
            let _ = eng.device.poll(wgpu::PollType::wait_indefinitely());
            return Ok((None, None));
        }
        if want_full_logits {
            Ok((None, Some(self.read_logits_staging(eng)?)))
        } else {
            Ok((Some(self.read_argmax_staging(eng)?), None))
        }
    }
}
