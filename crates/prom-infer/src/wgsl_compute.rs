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

fn sg_header(_has_subgroups: bool) -> &'static str {
    ""
}

const WGSL_BIT_HELPERS: &str = r#"
struct GemvDims {
    rows: u32,
    k: u32,
    blocks_per_row: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: GemvDims;
@group(0) @binding(1) var<storage, read> q_words: array<u32>;
@group(0) @binding(2) var<storage, read> x_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

fn read_u8(byte_idx: u32) -> u32 {
    let w = q_words[byte_idx >> 2u];
    return (w >> ((byte_idx & 3u) * 8u)) & 0xFFu;
}

fn read_i8_f32(byte_idx: u32) -> f32 {
    let ub = read_u8(byte_idx);
    return f32(select(i32(ub), i32(ub) - 256, ub >= 128u));
}

fn read_u16_at(byte_idx: u32) -> u32 {
    let w = q_words[byte_idx >> 2u];
    return (w >> ((byte_idx & 2u) * 8u)) & 0xFFFFu;
}

fn read_u32_at2(byte_idx: u32) -> u32 {
    let wi = byte_idx >> 2u;
    let is_hi = (byte_idx & 2u) != 0u;
    let u0 = q_words[wi];
    return select(u0, (u0 >> 16u) | (q_words[wi + 1u] << 16u), is_hi);
}

fn unpack4_i8_f32(w: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(bitcast<i32>(w << 24u) >> 24),
        f32(bitcast<i32>(w << 16u) >> 24),
        f32(bitcast<i32>(w << 8u) >> 24),
        f32(bitcast<i32>(w) >> 24),
    );
}

fn half_to_f32(bits: u32) -> f32 {
    let sign = (bits & 0x8000u) << 16u;
    let exp = (bits >> 10u) & 0x1Fu;
    let mant = bits & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return bitcast<f32>(sign);
        }
        return bitcast<f32>(sign | (113u << 23u)) * f32(mant) * 0.0009765625;
    }
    if (exp == 31u) {
        return bitcast<f32>(sign | 0x7F800000u | (mant << 13u));
    }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

fn sc_byte(w0: u32, w1: u32, w2: u32, idx: u32) -> u32 {
    let w = select(select(w2, w1, idx < 8u), w0, idx < 4u);
    return (w >> ((idx & 3u) * 8u)) & 0xFFu;
}

fn get_scale_min_k4_w(w0: u32, w1: u32, w2: u32, j: u32) -> vec2<f32> {
    if (j < 4u) {
        return vec2<f32>(f32(sc_byte(w0, w1, w2, j) & 63u), f32(sc_byte(w0, w1, w2, j + 4u) & 63u));
    }
    let b_hi = sc_byte(w0, w1, w2, j + 4u);
    let b_lo1 = sc_byte(w0, w1, w2, j - 4u);
    let b_lo2 = sc_byte(w0, w1, w2, j);
    return vec2<f32>(
        f32((b_hi & 0x0Fu) | ((b_lo1 >> 6u) << 4u)),
        f32((b_hi >> 4u) | ((b_lo2 >> 6u) << 4u))
    );
}

fn get_scale_min_k4(sc_off: u32, j: u32) -> vec2<f32> {
    if (j < 4u) {
        let sc = f32(read_u8(sc_off + j) & 63u);
        let mn = f32(read_u8(sc_off + j + 4u) & 63u);
        return vec2<f32>(sc, mn);
    }
    let b_hi = read_u8(sc_off + j + 4u);
    let b_lo1 = read_u8(sc_off + j - 4u);
    let b_lo2 = read_u8(sc_off + j);
    let sc = f32((b_hi & 0x0Fu) | ((b_lo1 >> 6u) << 4u));
    let mn = f32((b_hi >> 4u) | ((b_lo2 >> 6u) << 4u));
    return vec2<f32>(sc, mn);
}

const IQ4NL_LUT: array<f32, 16> = array<f32, 16>(
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
    1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0
);

fn iq4nl_val(idx: u32) -> f32 {
    return IQ4NL_LUT[idx & 15u];
}
"#;

const WGSL_IQ4NL_HELPERS: &str = r#"
const IQ4NL_LUT: array<f32, 16> = array<f32, 16>(
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
    1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0
);

fn iq4nl_val(idx: u32) -> f32 {
    return IQ4NL_LUT[idx & 15u];
}
"#;


fn wgsl_common_helpers(has_subgroups: bool) -> &'static str {
    if has_subgroups {
        r#"
fn finish_row_reduce_at(dst_idx: u32, row: u32, tid: u32, partial: f32) {
    let s = subgroupAdd(partial);
    if (tid == 0u && row < dims.rows) {
        y_out[dst_idx] = s;
    }
}
fn finish_row_reduce(row: u32, tid: u32, partial: f32) {
    finish_row_reduce_at(row, row, tid, partial);
}
"#
    } else {
        r#"
var<workgroup> wg_sum: array<f32, 32>;

fn finish_row_reduce_at(dst_idx: u32, row: u32, tid: u32, partial: f32) {
    wg_sum[tid] = partial;
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
        }
        workgroupBarrier();
    }
    if (tid == 0u && row < dims.rows) {
        y_out[dst_idx] = wg_sum[0];
    }
}
fn finish_row_reduce(row: u32, tid: u32, partial: f32) {
    finish_row_reduce_at(row, row, tid, partial);
}
"#
    }
}

const WGSL_GEMM_HELPERS: &str = r#"
struct BatchParams {
    m: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};
@group(0) @binding(4) var<uniform> batch: BatchParams;

var<workgroup> wg_gemm: array<f32, 528>;

fn finish_gemm_reduce(row: u32, tid: u32, t_base: u32, m_eff: u32) {
    workgroupBarrier();
    if (tid < m_eff && row < dims.rows) {
        let base = tid * 33u;
        var sum: f32 = 0.0;
        for (var i: u32 = 0u; i < 32u; i = i + 1u) {
            sum = sum + wg_gemm[base + i];
        }
        y_out[(t_base + tid) * dims.rows + row] = sum;
    }
}
"#;

pub const MATMUL_F32_WGSL: &str = r#"
struct Dims {
    m: u32,
    k: u32,
    n: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b_t: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    if (row >= dims.m || col >= dims.n) {
        return;
    }
    var acc: f32 = 0.0;
    let a_base = row * dims.k;
    let b_base = col * dims.k;
    for (var p: u32 = 0u; p < dims.k; p = p + 1u) {
        acc = acc + a[a_base + p] * b_t[b_base + p];
    }
    c[row * dims.n + col] = acc;
}
"#;

const WGSL_MXFP4_HELPERS: &str = r#"
const MXFP4_LUT: array<f32, 16> = array<f32, 16>(
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
    0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0
);

fn e8m0_to_fp32_half(e: u32) -> f32 {
    let bits = select((e - 1u) << 23u, 0x00200000u << e, e < 2u);
    return bitcast<f32>(bits);
}
"#;

fn build_gemv_q8_wgsl(has_sg: bool) -> String {
    let hdr = sg_header(has_sg);
    let common = wgsl_common_helpers(has_sg);
    format!(
        "{hdr}{WGSL_BIT_HELPERS}\n{common}\n{}",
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
    finish_row_reduce(row, tid, acc);
}
"#
    )
}

fn build_gemv_mxfp4_wgsl(has_sg: bool) -> String {
    let hdr = sg_header(has_sg);
    let common = wgsl_common_helpers(has_sg);
    format!(
        "{hdr}{WGSL_BIT_HELPERS}\n{WGSL_MXFP4_HELPERS}\n{common}\n{}",
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let tid = lid.x;
    let j = tid & 15u;
    let sh = (tid >> 4u) * 4u;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let row_byte_base = row * dims.blocks_per_row * 17u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let blk_off = row_byte_base + b * 17u;
            let d = e8m0_to_fp32_half(read_u8(blk_off));
            let nib = (read_u8(blk_off + 1u + j) >> sh) & 0x0Fu;
            acc = acc + d * MXFP4_LUT[nib] * x_vec[b * 32u + tid];
        }
    }
    finish_row_reduce(row, tid, acc);
}
"#
    )
}

const WGSL_GEMV_PREFIX_3BANK: &str = r#"
struct GemvDims {
    rows: u32,
    k: u32,
    blocks_per_row: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: GemvDims;
@group(0) @binding(1) var<storage, read> x_vec: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(3) var<storage, read> slot_offs: array<vec4<u32>>;
@group(1) @binding(0) var<storage, read> d0: array<u32>;
@group(1) @binding(1) var<storage, read> d1: array<u32>;
@group(1) @binding(2) var<storage, read> d2: array<u32>;

fn rd_w(bank: u32, idx: u32) -> u32 {
    if (bank == 0u) { return d0[idx]; }
    if (bank == 1u) { return d1[idx]; }
    return d2[idx];
}

fn half_to_f32(bits: u32) -> f32 {
    let sign = (bits & 0x8000u) << 16u;
    let exp = (bits >> 10u) & 0x1Fu;
    let mant = bits & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) { return bitcast<f32>(sign); }
        return bitcast<f32>(sign | (113u << 23u)) * f32(mant) * 0.0009765625;
    }
    if (exp == 31u) { return bitcast<f32>(sign | 0x7F800000u | (mant << 13u)); }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

fn sc_byte(w0: u32, w1: u32, w2: u32, idx: u32) -> u32 {
    let w = select(select(w2, w1, idx < 8u), w0, idx < 4u);
    return (w >> ((idx & 3u) * 8u)) & 0xFFu;
}

fn get_scale_min_k4_w(w0: u32, w1: u32, w2: u32, j: u32) -> vec2<f32> {
    if (j < 4u) {
        return vec2<f32>(f32(sc_byte(w0, w1, w2, j) & 63u), f32(sc_byte(w0, w1, w2, j + 4u) & 63u));
    }
    let b_hi = sc_byte(w0, w1, w2, j + 4u);
    let b_lo1 = sc_byte(w0, w1, w2, j - 4u);
    let b_lo2 = sc_byte(w0, w1, w2, j);
    return vec2<f32>(f32((b_hi & 0x0Fu) | ((b_lo1 >> 6u) << 4u)), f32((b_hi >> 4u) | ((b_lo2 >> 6u) << 4u)));
}
"#;

fn build_moe_gpu_route_wgsl() -> &'static str {
    r#"
struct RouteParams {
    layer_idx: u32,
    n_experts: u32,
    top_k: u32,
    slots_per_bank: u32,
    g_words: u32,
    u_words: u32,
    d_words: u32,
    emb_dim: u32,
    ffn_stride_f: u32,
    emb_stride_f: u32,
    has_shexp: u32,
    _p0: u32,
};

@group(0) @binding(0) var<uniform> p: RouteParams;
@group(0) @binding(1) var<storage, read> router_logits: array<f32>;
@group(0) @binding(2) var<storage, read> ffn_in: array<f32>;
@group(0) @binding(3) var<storage, read> shexp_gate_inp: array<f32>;
@group(0) @binding(4) var<storage, read> dir_table: array<u32>;
@group(0) @binding(5) var<storage, read_write> gu_slot_offs: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> down_slot_offs: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> weights_out: array<f32>;

var<workgroup> wg_probs: array<f32, 512>;
var<workgroup> wg_red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let t = wid.x;
    let r_off = t * p.n_experts;
    let x_off = t * p.emb_dim;
    var my_max: f32 = -1e30;
    for (var i: u32 = tid; i < p.n_experts; i = i + 256u) {
        let v = router_logits[r_off + i];
        wg_probs[i] = v;
        my_max = max(my_max, v);
    }
    wg_red[tid] = my_max;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            wg_red[tid] = max(wg_red[tid], wg_red[tid + s]);
        }
        workgroupBarrier();
    }
    let gmax = wg_red[0];
    workgroupBarrier();

    var my_sum: f32 = 0.0;
    for (var i: u32 = tid; i < p.n_experts; i = i + 256u) {
        let e = exp(wg_probs[i] - gmax);
        wg_probs[i] = e;
        my_sum = my_sum + e;
    }
    wg_red[tid] = my_sum;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            wg_red[tid] = wg_red[tid] + wg_red[tid + s];
        }
        workgroupBarrier();
    }
    let gsum = wg_red[0];
    workgroupBarrier();
    let inv_sum = select(0.0, 1.0 / gsum, gsum > 0.0);
    for (var i: u32 = tid; i < p.n_experts; i = i + 256u) {
        wg_probs[i] = wg_probs[i] * inv_sum;
    }

    var my_dot: f32 = 0.0;
    if (p.has_shexp != 0u) {
        for (var d: u32 = tid; d < p.emb_dim; d = d + 256u) {
            my_dot = my_dot + ffn_in[x_off + d] * shexp_gate_inp[d];
        }
    }
    wg_red[tid] = my_dot;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            wg_red[tid] = wg_red[tid] + wg_red[tid + s];
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        let tk = min(p.top_k, 16u);
        let n_slots = tk + select(0u, 1u, p.has_shexp != 0u);
        let w_base = t * n_slots;
        if (p.has_shexp != 0u) {
            weights_out[w_base + tk] = 1.0 / (1.0 + exp(-wg_red[0]));
        }
        var picked_i: array<u32, 16>;
        var picked_w: array<f32, 16>;
        var wsum: f32 = 0.0;
        for (var k: u32 = 0u; k < tk; k = k + 1u) {
            var best_i: u32 = 0u;
            var best_v: f32 = -1.0;
            for (var j: u32 = 0u; j < p.n_experts; j = j + 1u) {
                let pv = wg_probs[j];
                if (pv > best_v) {
                    best_v = pv;
                    best_i = j;
                }
            }
            wg_probs[best_i] = -1.0;
            picked_i[k] = best_i;
            picked_w[k] = max(best_v, 0.0);
            wsum = wsum + picked_w[k];
        }
        let w_inv = select(0.0, 1.0 / wsum, wsum > 0.0);
        let base_dir = p.layer_idx * p.n_experts;
        let slot_base = t * tk;
        for (var k: u32 = 0u; k < tk; k = k + 1u) {
            let s_idx = dir_table[base_dir + picked_i[k]];
            let bank = s_idx / p.slots_per_bank;
            let loc = s_idx % p.slots_per_bank;
            let sid = slot_base + k;
            gu_slot_offs[sid] = vec4<u32>(bank, loc * p.g_words, loc * p.u_words, (t << 16u) | sid);
            down_slot_offs[sid] = vec4<u32>(bank, loc * p.d_words, sid * p.ffn_stride_f, sid * p.emb_stride_f);
            weights_out[w_base + k] = picked_w[k] * w_inv;
        }
    }
}
"#
}

fn build_gemv_q4k_ex(has_sg: bool, slab_mode: u8) -> String {
    let hdr = sg_header(has_sg);
    let common = wgsl_common_helpers(has_sg);
    let (prefix, slot_bind, slot_init) = match slab_mode {
        0 => (
            format!("{WGSL_BIT_HELPERS}\nfn rd_w(bank: u32, idx: u32) -> u32 {{ return q_words[idx]; }}\n"),
            "",
            "    let bank = 0u;\n    let w_off = 0u;\n    let x_base_off = 0u;\n    let out_off = 0u;",
        ),
        1 => (
            format!("{WGSL_BIT_HELPERS}\nfn rd_w(bank: u32, idx: u32) -> u32 {{ return q_words[idx]; }}\n"),
            "@group(0) @binding(4) var<uniform> slot_offs: array<vec4<u32>, 16>;\n",
            "    let sl = slot_offs[wid.z];\n    let bank = 0u;\n    let w_off = sl.x;\n    let x_base_off = sl.y;\n    let out_off = sl.z;",
        ),
        _ => (
            WGSL_GEMV_PREFIX_3BANK.to_string(),
            "",
            "    let sl = slot_offs[wid.z];\n    let bank = sl.x;\n    let w_off = sl.y;\n    let x_base_off = sl.z;\n    let out_off = sl.w;",
        ),
    };
    format!(
        "{hdr}{prefix}\n{slot_bind}{common}\n@compute @workgroup_size(32, 1, 1)\nfn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n    let row = wid.x + wid.y * 65535u;\n    let l = lid.x;\n    let c = l >> 3u;\n    let l8 = l & 7u;\n    let is = c * 2u;\n{slot_init}\n    var acc: f32 = 0.0;\n    if (row < dims.rows) {{\n        let bw = w_off + row * dims.blocks_per_row * 36u;\n        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {{\n            let bo = bw + b * 36u;\n            let dm = rd_w(bank, bo);\n            let d = half_to_f32(dm & 0xFFFFu);\n            let dmin = half_to_f32(dm >> 16u);\n            let w0s = rd_w(bank, bo + 1u);\n            let w1s = rd_w(bank, bo + 2u);\n            let w2s = rd_w(bank, bo + 3u);\n            let sm0 = get_scale_min_k4_w(w0s, w1s, w2s, is);\n            let sm1 = get_scale_min_k4_w(w0s, w1s, w2s, is + 1u);\n            let qv = rd_w(bank, bo + 4u + l);\n            let d0 = d * sm0.x; let m0 = dmin * sm0.y;\n            let d1 = d * sm1.x; let m1 = dmin * sm1.y;\n            let xb = x_base_off + b * 256u + c * 64u + (l8 << 2u);\n            let wv0 = vec4<f32>(d0 * f32(qv & 0x0Fu) - m0, d0 * f32((qv >> 8u) & 0x0Fu) - m0, d0 * f32((qv >> 16u) & 0x0Fu) - m0, d0 * f32((qv >> 24u) & 0x0Fu) - m0);\n            let wv1 = vec4<f32>(d1 * f32((qv >> 4u) & 0x0Fu) - m1, d1 * f32((qv >> 12u) & 0x0Fu) - m1, d1 * f32((qv >> 20u) & 0x0Fu) - m1, d1 * f32((qv >> 28u) & 0x0Fu) - m1);\n            let xv0 = vec4<f32>(x_vec[xb], x_vec[xb + 1u], x_vec[xb + 2u], x_vec[xb + 3u]);\n            let xv1 = vec4<f32>(x_vec[xb + 32u], x_vec[xb + 33u], x_vec[xb + 34u], x_vec[xb + 35u]);\n            acc = acc + dot(wv0, xv0) + dot(wv1, xv1);\n        }}\n    }}\n    finish_row_reduce_at(out_off + row, row, l, acc);\n}}\n"
    )
}

fn build_gemv_q4k_wgsl(has_sg: bool) -> String {
    build_gemv_q4k_ex(has_sg, 0)
}

fn build_slab_down_q4k_wgsl(has_sg: bool) -> String {
    build_gemv_q4k_ex(has_sg, 1)
}

fn build_slab3_down_q4k_wgsl(has_sg: bool) -> String {
    build_gemv_q4k_ex(has_sg, 2)
}

fn build_argmax_p1_wgsl() -> &'static str {
    r#"
struct ArgmaxDims {
    n: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> dims: ArgmaxDims;
@group(0) @binding(1) var<storage, read> vals: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_vals: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_idxs: array<u32>;

var<workgroup> wg_v: array<f32, 256>;
var<workgroup> wg_i: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = lid.x;
    var bv: f32 = -3.402823e38;
    var bi: u32 = 0u;
    var has: bool = false;
    for (var i: u32 = gid.x; i < dims.n; i = i + 65536u) {
        let v = vals[i];
        if (!has || v > bv) {
            bv = v;
            bi = i;
            has = true;
        }
    }
    wg_v[tid] = bv;
    wg_i[tid] = bi;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            if (wg_v[tid + s] > wg_v[tid]) {
                wg_v[tid] = wg_v[tid + s];
                wg_i[tid] = wg_i[tid + s];
            }
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        out_vals[wid.x] = wg_v[0];
        out_idxs[wid.x] = wg_i[0];
    }
}
"#
}

fn build_argmax_p2_wgsl() -> &'static str {
    r#"
@group(0) @binding(0) var<storage, read> in_vals: array<f32>;
@group(0) @binding(1) var<storage, read_write> inout_idxs: array<u32>;

var<workgroup> wg_v: array<f32, 256>;
var<workgroup> wg_i: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    wg_v[tid] = in_vals[tid];
    wg_i[tid] = inout_idxs[tid];
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            if (wg_v[tid + s] > wg_v[tid]) {
                wg_v[tid] = wg_v[tid + s];
                wg_i[tid] = wg_i[tid + s];
            }
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        inout_idxs[0] = wg_i[0];
    }
}
"#
}

fn build_gemv_q6k_wgsl(has_sg: bool) -> String {
    let hdr = sg_header(has_sg);
    let common = wgsl_common_helpers(has_sg);
    format!(
        "{hdr}{WGSL_BIT_HELPERS}\n{common}\n@compute @workgroup_size(32, 1, 1)\n{}",
        r#"
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let l = lid.x;
    let is = l >> 4u;
    let sc_sh0 = is * 8u;
    let sc_sh1 = (is + 2u) * 8u;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let row_byte_base = row * dims.blocks_per_row * 210u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let blk_off = row_byte_base + b * 210u;
            let d = half_to_f32(read_u16_at(blk_off + 208u));
            let x_base = b * 256u + l;
            for (var n: u32 = 0u; n < 2u; n = n + 1u) {
                let ql0 = read_u8(blk_off + n * 64u + l);
                let ql1 = read_u8(blk_off + n * 64u + l + 32u);
                let qh_v = read_u8(blk_off + 128u + n * 32u + l);
                let s01 = read_u32_at2(blk_off + 192u + n * 8u);
                let s23 = read_u32_at2(blk_off + 196u + n * 8u);
                let sc0 = f32(bitcast<i32>((s01 >> sc_sh0) << 24u) >> 24);
                let sc2 = f32(bitcast<i32>((s01 >> sc_sh1) << 24u) >> 24);
                let sc4 = f32(bitcast<i32>((s23 >> sc_sh0) << 24u) >> 24);
                let sc6 = f32(bitcast<i32>((s23 >> sc_sh1) << 24u) >> 24);
                let q1 = f32(i32((ql0 & 0x0Fu) | ((qh_v & 0x03u) << 4u)) - 32);
                let q2 = f32(i32((ql1 & 0x0Fu) | (((qh_v >> 2u) & 0x03u) << 4u)) - 32);
                let q3 = f32(i32((ql0 >> 4u) | (((qh_v >> 4u) & 0x03u) << 4u)) - 32);
                let q4 = f32(i32((ql1 >> 4u) | (((qh_v >> 6u) & 0x03u) << 4u)) - 32);
                let x_h = x_base + n * 128u;
                acc = acc + d * (
                      sc0 * q1 * x_vec[x_h]
                    + sc2 * q2 * x_vec[x_h + 32u]
                    + sc4 * q3 * x_vec[x_h + 64u]
                    + sc6 * q4 * x_vec[x_h + 96u]
                );
            }
        }
    }
    finish_row_reduce(row, l, acc);
}
"#
    )
}

fn build_gemm_q8_wgsl() -> String {
    format!(
        "{WGSL_BIT_HELPERS}\n{WGSL_GEMM_HELPERS}\n{}",
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let tid = lid.x;
    let t_base = wid.z * 16u;
    let m_eff = select(0u, min(16u, batch.m - t_base), batch.m > t_base);
    let k = dims.k;
    let o0 = select(0u, t_base * k, 0u < m_eff);
    let o1 = select(0u, (t_base + 1u) * k, 1u < m_eff);
    let o2 = select(0u, (t_base + 2u) * k, 2u < m_eff);
    let o3 = select(0u, (t_base + 3u) * k, 3u < m_eff);
    let o4 = select(0u, (t_base + 4u) * k, 4u < m_eff);
    let o5 = select(0u, (t_base + 5u) * k, 5u < m_eff);
    let o6 = select(0u, (t_base + 6u) * k, 6u < m_eff);
    let o7 = select(0u, (t_base + 7u) * k, 7u < m_eff);
    let o8 = select(0u, (t_base + 8u) * k, 8u < m_eff);
    let o9 = select(0u, (t_base + 9u) * k, 9u < m_eff);
    let o10 = select(0u, (t_base + 10u) * k, 10u < m_eff);
    let o11 = select(0u, (t_base + 11u) * k, 11u < m_eff);
    let o12 = select(0u, (t_base + 12u) * k, 12u < m_eff);
    let o13 = select(0u, (t_base + 13u) * k, 13u < m_eff);
    let o14 = select(0u, (t_base + 14u) * k, 14u < m_eff);
    let o15 = select(0u, (t_base + 15u) * k, 15u < m_eff);
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var a8: f32 = 0.0; var a9: f32 = 0.0; var a10: f32 = 0.0; var a11: f32 = 0.0;
    var a12: f32 = 0.0; var a13: f32 = 0.0; var a14: f32 = 0.0; var a15: f32 = 0.0;
    if (row < dims.rows && m_eff > 0u) {
        let row_byte_base = row * dims.blocks_per_row * 34u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let blk_off = row_byte_base + b * 34u;
            let scale = half_to_f32(read_u8(blk_off) | (read_u8(blk_off + 1u) << 8u));
            let w = scale * read_i8_f32(blk_off + 2u + tid);
            let cx = b * 32u + tid;
            a0 += w * x_vec[o0 + cx]; a1 += w * x_vec[o1 + cx];
            a2 += w * x_vec[o2 + cx]; a3 += w * x_vec[o3 + cx];
            a4 += w * x_vec[o4 + cx]; a5 += w * x_vec[o5 + cx];
            a6 += w * x_vec[o6 + cx]; a7 += w * x_vec[o7 + cx];
            a8 += w * x_vec[o8 + cx]; a9 += w * x_vec[o9 + cx];
            a10 += w * x_vec[o10 + cx]; a11 += w * x_vec[o11 + cx];
            a12 += w * x_vec[o12 + cx]; a13 += w * x_vec[o13 + cx];
            a14 += w * x_vec[o14 + cx]; a15 += w * x_vec[o15 + cx];
        }
    }
    wg_gemm[0u * 33u + tid] = a0; wg_gemm[1u * 33u + tid] = a1;
    wg_gemm[2u * 33u + tid] = a2; wg_gemm[3u * 33u + tid] = a3;
    wg_gemm[4u * 33u + tid] = a4; wg_gemm[5u * 33u + tid] = a5;
    wg_gemm[6u * 33u + tid] = a6; wg_gemm[7u * 33u + tid] = a7;
    wg_gemm[8u * 33u + tid] = a8; wg_gemm[9u * 33u + tid] = a9;
    wg_gemm[10u * 33u + tid] = a10; wg_gemm[11u * 33u + tid] = a11;
    wg_gemm[12u * 33u + tid] = a12; wg_gemm[13u * 33u + tid] = a13;
    wg_gemm[14u * 33u + tid] = a14; wg_gemm[15u * 33u + tid] = a15;
    finish_gemm_reduce(row, tid, t_base, m_eff);
}
"#
    )
}

fn build_gemm_mxfp4_wgsl() -> String {
    format!(
        "{WGSL_BIT_HELPERS}\n{WGSL_MXFP4_HELPERS}\n{WGSL_GEMM_HELPERS}\n{}",
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let tid = lid.x;
    let j = tid & 15u;
    let sh = (tid >> 4u) * 4u;
    let t_base = wid.z * 16u;
    let m_eff = select(0u, min(16u, batch.m - t_base), batch.m > t_base);
    let k = dims.k;
    let o0 = select(0u, t_base * k, 0u < m_eff);
    let o1 = select(0u, (t_base + 1u) * k, 1u < m_eff);
    let o2 = select(0u, (t_base + 2u) * k, 2u < m_eff);
    let o3 = select(0u, (t_base + 3u) * k, 3u < m_eff);
    let o4 = select(0u, (t_base + 4u) * k, 4u < m_eff);
    let o5 = select(0u, (t_base + 5u) * k, 5u < m_eff);
    let o6 = select(0u, (t_base + 6u) * k, 6u < m_eff);
    let o7 = select(0u, (t_base + 7u) * k, 7u < m_eff);
    let o8 = select(0u, (t_base + 8u) * k, 8u < m_eff);
    let o9 = select(0u, (t_base + 9u) * k, 9u < m_eff);
    let o10 = select(0u, (t_base + 10u) * k, 10u < m_eff);
    let o11 = select(0u, (t_base + 11u) * k, 11u < m_eff);
    let o12 = select(0u, (t_base + 12u) * k, 12u < m_eff);
    let o13 = select(0u, (t_base + 13u) * k, 13u < m_eff);
    let o14 = select(0u, (t_base + 14u) * k, 14u < m_eff);
    let o15 = select(0u, (t_base + 15u) * k, 15u < m_eff);
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var a8: f32 = 0.0; var a9: f32 = 0.0; var a10: f32 = 0.0; var a11: f32 = 0.0;
    var a12: f32 = 0.0; var a13: f32 = 0.0; var a14: f32 = 0.0; var a15: f32 = 0.0;
    if (row < dims.rows && m_eff > 0u) {
        let row_byte_base = row * dims.blocks_per_row * 17u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let blk_off = row_byte_base + b * 17u;
            let d = e8m0_to_fp32_half(read_u8(blk_off));
            let nib = (read_u8(blk_off + 1u + j) >> sh) & 0x0Fu;
            let w = d * MXFP4_LUT[nib];
            let cx = b * 32u + tid;
            a0 += w * x_vec[o0 + cx]; a1 += w * x_vec[o1 + cx];
            a2 += w * x_vec[o2 + cx]; a3 += w * x_vec[o3 + cx];
            a4 += w * x_vec[o4 + cx]; a5 += w * x_vec[o5 + cx];
            a6 += w * x_vec[o6 + cx]; a7 += w * x_vec[o7 + cx];
            a8 += w * x_vec[o8 + cx]; a9 += w * x_vec[o9 + cx];
            a10 += w * x_vec[o10 + cx]; a11 += w * x_vec[o11 + cx];
            a12 += w * x_vec[o12 + cx]; a13 += w * x_vec[o13 + cx];
            a14 += w * x_vec[o14 + cx]; a15 += w * x_vec[o15 + cx];
        }
    }
    wg_gemm[0u * 33u + tid] = a0; wg_gemm[1u * 33u + tid] = a1;
    wg_gemm[2u * 33u + tid] = a2; wg_gemm[3u * 33u + tid] = a3;
    wg_gemm[4u * 33u + tid] = a4; wg_gemm[5u * 33u + tid] = a5;
    wg_gemm[6u * 33u + tid] = a6; wg_gemm[7u * 33u + tid] = a7;
    wg_gemm[8u * 33u + tid] = a8; wg_gemm[9u * 33u + tid] = a9;
    wg_gemm[10u * 33u + tid] = a10; wg_gemm[11u * 33u + tid] = a11;
    wg_gemm[12u * 33u + tid] = a12; wg_gemm[13u * 33u + tid] = a13;
    wg_gemm[14u * 33u + tid] = a14; wg_gemm[15u * 33u + tid] = a15;
    finish_gemm_reduce(row, tid, t_base, m_eff);
}
"#
    )
}

fn build_gemm_q4k_wgsl(has_sg: bool) -> String {
    let body = if has_sg {
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let l = lid.x;
    let c = l >> 3u;
    let l8 = l & 7u;
    let is = c * 2u;
    let t_base = wid.z * 16u;
    let m_eff = select(0u, min(16u, batch.m - t_base), batch.m > t_base);
    let k = dims.k;
    let o0 = select(0u, t_base * k, 0u < m_eff);
    let o1 = select(0u, (t_base + 1u) * k, 1u < m_eff);
    let o2 = select(0u, (t_base + 2u) * k, 2u < m_eff);
    let o3 = select(0u, (t_base + 3u) * k, 3u < m_eff);
    let o4 = select(0u, (t_base + 4u) * k, 4u < m_eff);
    let o5 = select(0u, (t_base + 5u) * k, 5u < m_eff);
    let o6 = select(0u, (t_base + 6u) * k, 6u < m_eff);
    let o7 = select(0u, (t_base + 7u) * k, 7u < m_eff);
    let o8 = select(0u, (t_base + 8u) * k, 8u < m_eff);
    let o9 = select(0u, (t_base + 9u) * k, 9u < m_eff);
    let o10 = select(0u, (t_base + 10u) * k, 10u < m_eff);
    let o11 = select(0u, (t_base + 11u) * k, 11u < m_eff);
    let o12 = select(0u, (t_base + 12u) * k, 12u < m_eff);
    let o13 = select(0u, (t_base + 13u) * k, 13u < m_eff);
    let o14 = select(0u, (t_base + 14u) * k, 14u < m_eff);
    let o15 = select(0u, (t_base + 15u) * k, 15u < m_eff);
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var a8: f32 = 0.0; var a9: f32 = 0.0; var a10: f32 = 0.0; var a11: f32 = 0.0;
    var a12: f32 = 0.0; var a13: f32 = 0.0; var a14: f32 = 0.0; var a15: f32 = 0.0;
    if (row < dims.rows && m_eff > 0u) {
        let bw = row * dims.blocks_per_row * 36u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let bo = bw + b * 36u;
            let dm = q_words[bo];
            let d = half_to_f32(dm & 0xFFFFu);
            let dmin = half_to_f32(dm >> 16u);
            let w0s = q_words[bo + 1u]; let w1s = q_words[bo + 2u]; let w2s = q_words[bo + 3u];
            let sm0 = get_scale_min_k4_w(w0s, w1s, w2s, is);
            let sm1 = get_scale_min_k4_w(w0s, w1s, w2s, is + 1u);
            let qv = q_words[bo + 4u + l];
            let d0 = d * sm0.x; let m0 = dmin * sm0.y;
            let d1 = d * sm1.x; let m1 = dmin * sm1.y;
            let xb = b * 256u + c * 64u + (l8 << 2u);
            let wv0 = vec4<f32>(d0 * f32(qv & 0x0Fu) - m0, d0 * f32((qv >> 8u) & 0x0Fu) - m0, d0 * f32((qv >> 16u) & 0x0Fu) - m0, d0 * f32((qv >> 24u) & 0x0Fu) - m0);
            let wv1 = vec4<f32>(d1 * f32((qv >> 4u) & 0x0Fu) - m1, d1 * f32((qv >> 12u) & 0x0Fu) - m1, d1 * f32((qv >> 20u) & 0x0Fu) - m1, d1 * f32((qv >> 28u) & 0x0Fu) - m1);
            let xb1 = xb + 32u;
            a0 += dot(wv0, vec4<f32>(x_vec[o0 + xb], x_vec[o0 + xb + 1u], x_vec[o0 + xb + 2u], x_vec[o0 + xb + 3u])) + dot(wv1, vec4<f32>(x_vec[o0 + xb1], x_vec[o0 + xb1 + 1u], x_vec[o0 + xb1 + 2u], x_vec[o0 + xb1 + 3u]));
            a1 += dot(wv0, vec4<f32>(x_vec[o1 + xb], x_vec[o1 + xb + 1u], x_vec[o1 + xb + 2u], x_vec[o1 + xb + 3u])) + dot(wv1, vec4<f32>(x_vec[o1 + xb1], x_vec[o1 + xb1 + 1u], x_vec[o1 + xb1 + 2u], x_vec[o1 + xb1 + 3u]));
            a2 += dot(wv0, vec4<f32>(x_vec[o2 + xb], x_vec[o2 + xb + 1u], x_vec[o2 + xb + 2u], x_vec[o2 + xb + 3u])) + dot(wv1, vec4<f32>(x_vec[o2 + xb1], x_vec[o2 + xb1 + 1u], x_vec[o2 + xb1 + 2u], x_vec[o2 + xb1 + 3u]));
            a3 += dot(wv0, vec4<f32>(x_vec[o3 + xb], x_vec[o3 + xb + 1u], x_vec[o3 + xb + 2u], x_vec[o3 + xb + 3u])) + dot(wv1, vec4<f32>(x_vec[o3 + xb1], x_vec[o3 + xb1 + 1u], x_vec[o3 + xb1 + 2u], x_vec[o3 + xb1 + 3u]));
            a4 += dot(wv0, vec4<f32>(x_vec[o4 + xb], x_vec[o4 + xb + 1u], x_vec[o4 + xb + 2u], x_vec[o4 + xb + 3u])) + dot(wv1, vec4<f32>(x_vec[o4 + xb1], x_vec[o4 + xb1 + 1u], x_vec[o4 + xb1 + 2u], x_vec[o4 + xb1 + 3u]));
            a5 += dot(wv0, vec4<f32>(x_vec[o5 + xb], x_vec[o5 + xb + 1u], x_vec[o5 + xb + 2u], x_vec[o5 + xb + 3u])) + dot(wv1, vec4<f32>(x_vec[o5 + xb1], x_vec[o5 + xb1 + 1u], x_vec[o5 + xb1 + 2u], x_vec[o5 + xb1 + 3u]));
            a6 += dot(wv0, vec4<f32>(x_vec[o6 + xb], x_vec[o6 + xb + 1u], x_vec[o6 + xb + 2u], x_vec[o6 + xb + 3u])) + dot(wv1, vec4<f32>(x_vec[o6 + xb1], x_vec[o6 + xb1 + 1u], x_vec[o6 + xb1 + 2u], x_vec[o6 + xb1 + 3u]));
            a7 += dot(wv0, vec4<f32>(x_vec[o7 + xb], x_vec[o7 + xb + 1u], x_vec[o7 + xb + 2u], x_vec[o7 + xb + 3u])) + dot(wv1, vec4<f32>(x_vec[o7 + xb1], x_vec[o7 + xb1 + 1u], x_vec[o7 + xb1 + 2u], x_vec[o7 + xb1 + 3u]));
            a8 += dot(wv0, vec4<f32>(x_vec[o8 + xb], x_vec[o8 + xb + 1u], x_vec[o8 + xb + 2u], x_vec[o8 + xb + 3u])) + dot(wv1, vec4<f32>(x_vec[o8 + xb1], x_vec[o8 + xb1 + 1u], x_vec[o8 + xb1 + 2u], x_vec[o8 + xb1 + 3u]));
            a9 += dot(wv0, vec4<f32>(x_vec[o9 + xb], x_vec[o9 + xb + 1u], x_vec[o9 + xb + 2u], x_vec[o9 + xb + 3u])) + dot(wv1, vec4<f32>(x_vec[o9 + xb1], x_vec[o9 + xb1 + 1u], x_vec[o9 + xb1 + 2u], x_vec[o9 + xb1 + 3u]));
            a10 += dot(wv0, vec4<f32>(x_vec[o10 + xb], x_vec[o10 + xb + 1u], x_vec[o10 + xb + 2u], x_vec[o10 + xb + 3u])) + dot(wv1, vec4<f32>(x_vec[o10 + xb1], x_vec[o10 + xb1 + 1u], x_vec[o10 + xb1 + 2u], x_vec[o10 + xb1 + 3u]));
            a11 += dot(wv0, vec4<f32>(x_vec[o11 + xb], x_vec[o11 + xb + 1u], x_vec[o11 + xb + 2u], x_vec[o11 + xb + 3u])) + dot(wv1, vec4<f32>(x_vec[o11 + xb1], x_vec[o11 + xb1 + 1u], x_vec[o11 + xb1 + 2u], x_vec[o11 + xb1 + 3u]));
            a12 += dot(wv0, vec4<f32>(x_vec[o12 + xb], x_vec[o12 + xb + 1u], x_vec[o12 + xb + 2u], x_vec[o12 + xb + 3u])) + dot(wv1, vec4<f32>(x_vec[o12 + xb1], x_vec[o12 + xb1 + 1u], x_vec[o12 + xb1 + 2u], x_vec[o12 + xb1 + 3u]));
            a13 += dot(wv0, vec4<f32>(x_vec[o13 + xb], x_vec[o13 + xb + 1u], x_vec[o13 + xb + 2u], x_vec[o13 + xb + 3u])) + dot(wv1, vec4<f32>(x_vec[o13 + xb1], x_vec[o13 + xb1 + 1u], x_vec[o13 + xb1 + 2u], x_vec[o13 + xb1 + 3u]));
            a14 += dot(wv0, vec4<f32>(x_vec[o14 + xb], x_vec[o14 + xb + 1u], x_vec[o14 + xb + 2u], x_vec[o14 + xb + 3u])) + dot(wv1, vec4<f32>(x_vec[o14 + xb1], x_vec[o14 + xb1 + 1u], x_vec[o14 + xb1 + 2u], x_vec[o14 + xb1 + 3u]));
            a15 += dot(wv0, vec4<f32>(x_vec[o15 + xb], x_vec[o15 + xb + 1u], x_vec[o15 + xb + 2u], x_vec[o15 + xb + 3u])) + dot(wv1, vec4<f32>(x_vec[o15 + xb1], x_vec[o15 + xb1 + 1u], x_vec[o15 + xb1 + 2u], x_vec[o15 + xb1 + 3u]));
        }
    }
    let s0 = subgroupAdd(a0); let s1 = subgroupAdd(a1); let s2 = subgroupAdd(a2); let s3 = subgroupAdd(a3);
    let s4 = subgroupAdd(a4); let s5 = subgroupAdd(a5); let s6 = subgroupAdd(a6); let s7 = subgroupAdd(a7);
    let s8 = subgroupAdd(a8); let s9 = subgroupAdd(a9); let s10 = subgroupAdd(a10); let s11 = subgroupAdd(a11);
    let s12 = subgroupAdd(a12); let s13 = subgroupAdd(a13); let s14 = subgroupAdd(a14); let s15 = subgroupAdd(a15);
    if (l == 0u && row < dims.rows) {
        if (0u < m_eff) { y_out[(t_base + 0u) * dims.rows + row] = s0; }
        if (1u < m_eff) { y_out[(t_base + 1u) * dims.rows + row] = s1; }
        if (2u < m_eff) { y_out[(t_base + 2u) * dims.rows + row] = s2; }
        if (3u < m_eff) { y_out[(t_base + 3u) * dims.rows + row] = s3; }
        if (4u < m_eff) { y_out[(t_base + 4u) * dims.rows + row] = s4; }
        if (5u < m_eff) { y_out[(t_base + 5u) * dims.rows + row] = s5; }
        if (6u < m_eff) { y_out[(t_base + 6u) * dims.rows + row] = s6; }
        if (7u < m_eff) { y_out[(t_base + 7u) * dims.rows + row] = s7; }
        if (8u < m_eff) { y_out[(t_base + 8u) * dims.rows + row] = s8; }
        if (9u < m_eff) { y_out[(t_base + 9u) * dims.rows + row] = s9; }
        if (10u < m_eff) { y_out[(t_base + 10u) * dims.rows + row] = s10; }
        if (11u < m_eff) { y_out[(t_base + 11u) * dims.rows + row] = s11; }
        if (12u < m_eff) { y_out[(t_base + 12u) * dims.rows + row] = s12; }
        if (13u < m_eff) { y_out[(t_base + 13u) * dims.rows + row] = s13; }
        if (14u < m_eff) { y_out[(t_base + 14u) * dims.rows + row] = s14; }
        if (15u < m_eff) { y_out[(t_base + 15u) * dims.rows + row] = s15; }
    }
}
"#
    } else {
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let l = lid.x;
    let t_base = wid.z * 16u;
    let m_eff = select(0u, min(16u, batch.m - t_base), batch.m > t_base);
    let k = dims.k;
    let o0 = select(0u, t_base * k, 0u < m_eff);
    let o1 = select(0u, (t_base + 1u) * k, 1u < m_eff);
    let o2 = select(0u, (t_base + 2u) * k, 2u < m_eff);
    let o3 = select(0u, (t_base + 3u) * k, 3u < m_eff);
    let o4 = select(0u, (t_base + 4u) * k, 4u < m_eff);
    let o5 = select(0u, (t_base + 5u) * k, 5u < m_eff);
    let o6 = select(0u, (t_base + 6u) * k, 6u < m_eff);
    let o7 = select(0u, (t_base + 7u) * k, 7u < m_eff);
    let o8 = select(0u, (t_base + 8u) * k, 8u < m_eff);
    let o9 = select(0u, (t_base + 9u) * k, 9u < m_eff);
    let o10 = select(0u, (t_base + 10u) * k, 10u < m_eff);
    let o11 = select(0u, (t_base + 11u) * k, 11u < m_eff);
    let o12 = select(0u, (t_base + 12u) * k, 12u < m_eff);
    let o13 = select(0u, (t_base + 13u) * k, 13u < m_eff);
    let o14 = select(0u, (t_base + 14u) * k, 14u < m_eff);
    let o15 = select(0u, (t_base + 15u) * k, 15u < m_eff);
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var a8: f32 = 0.0; var a9: f32 = 0.0; var a10: f32 = 0.0; var a11: f32 = 0.0;
    var a12: f32 = 0.0; var a13: f32 = 0.0; var a14: f32 = 0.0; var a15: f32 = 0.0;
    if (row < dims.rows && m_eff > 0u) {
        let row_byte_base = row * dims.blocks_per_row * 144u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let blk_off = row_byte_base + b * 144u;
            let d = half_to_f32(read_u8(blk_off) | (read_u8(blk_off + 1u) << 8u));
            let dmin = half_to_f32(read_u8(blk_off + 2u) | (read_u8(blk_off + 3u) << 8u));
            let sc_off = blk_off + 4u;
            let qs_off = blk_off + 16u;
            let x_base = b * 256u;
            for (var c: u32 = 0u; c < 4u; c = c + 1u) {
                let is = c * 2u;
                let sm0 = get_scale_min_k4(sc_off, is);
                let sm1 = get_scale_min_k4(sc_off, is + 1u);
                let qv = read_u8(qs_off + c * 32u + l);
                let w0 = (d * sm0.x) * f32(qv & 0x0Fu) - (dmin * sm0.y);
                let w1 = (d * sm1.x) * f32(qv >> 4u) - (dmin * sm1.y);
                let c0 = x_base + c * 64u + l;
                let c1 = c0 + 32u;
                a0 += w0 * x_vec[o0 + c0] + w1 * x_vec[o0 + c1];
                a1 += w0 * x_vec[o1 + c0] + w1 * x_vec[o1 + c1];
                a2 += w0 * x_vec[o2 + c0] + w1 * x_vec[o2 + c1];
                a3 += w0 * x_vec[o3 + c0] + w1 * x_vec[o3 + c1];
                a4 += w0 * x_vec[o4 + c0] + w1 * x_vec[o4 + c1];
                a5 += w0 * x_vec[o5 + c0] + w1 * x_vec[o5 + c1];
                a6 += w0 * x_vec[o6 + c0] + w1 * x_vec[o6 + c1];
                a7 += w0 * x_vec[o7 + c0] + w1 * x_vec[o7 + c1];
                a8 += w0 * x_vec[o8 + c0] + w1 * x_vec[o8 + c1];
                a9 += w0 * x_vec[o9 + c0] + w1 * x_vec[o9 + c1];
                a10 += w0 * x_vec[o10 + c0] + w1 * x_vec[o10 + c1];
                a11 += w0 * x_vec[o11 + c0] + w1 * x_vec[o11 + c1];
                a12 += w0 * x_vec[o12 + c0] + w1 * x_vec[o12 + c1];
                a13 += w0 * x_vec[o13 + c0] + w1 * x_vec[o13 + c1];
                a14 += w0 * x_vec[o14 + c0] + w1 * x_vec[o14 + c1];
                a15 += w0 * x_vec[o15 + c0] + w1 * x_vec[o15 + c1];
            }
        }
    }
    wg_gemm[0u * 33u + l] = a0; wg_gemm[1u * 33u + l] = a1;
    wg_gemm[2u * 33u + l] = a2; wg_gemm[3u * 33u + l] = a3;
    wg_gemm[4u * 33u + l] = a4; wg_gemm[5u * 33u + l] = a5;
    wg_gemm[6u * 33u + l] = a6; wg_gemm[7u * 33u + l] = a7;
    wg_gemm[8u * 33u + l] = a8; wg_gemm[9u * 33u + l] = a9;
    wg_gemm[10u * 33u + l] = a10; wg_gemm[11u * 33u + l] = a11;
    wg_gemm[12u * 33u + l] = a12; wg_gemm[13u * 33u + l] = a13;
    wg_gemm[14u * 33u + l] = a14; wg_gemm[15u * 33u + l] = a15;
    finish_gemm_reduce(row, l, t_base, m_eff);
}
"#
    };
    format!("{WGSL_BIT_HELPERS}\n{WGSL_GEMM_HELPERS}\n{body}")
}

fn build_gemm_q6k_wgsl() -> String {
    format!(
        "{WGSL_BIT_HELPERS}\n{WGSL_GEMM_HELPERS}\n{}",
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let l = lid.x;
    let t_base = wid.z * 16u;
    let m_eff = select(0u, min(16u, batch.m - t_base), batch.m > t_base);
    let k = dims.k;
    let o0 = select(0u, t_base * k, 0u < m_eff);
    let o1 = select(0u, (t_base + 1u) * k, 1u < m_eff);
    let o2 = select(0u, (t_base + 2u) * k, 2u < m_eff);
    let o3 = select(0u, (t_base + 3u) * k, 3u < m_eff);
    let o4 = select(0u, (t_base + 4u) * k, 4u < m_eff);
    let o5 = select(0u, (t_base + 5u) * k, 5u < m_eff);
    let o6 = select(0u, (t_base + 6u) * k, 6u < m_eff);
    let o7 = select(0u, (t_base + 7u) * k, 7u < m_eff);
    let o8 = select(0u, (t_base + 8u) * k, 8u < m_eff);
    let o9 = select(0u, (t_base + 9u) * k, 9u < m_eff);
    let o10 = select(0u, (t_base + 10u) * k, 10u < m_eff);
    let o11 = select(0u, (t_base + 11u) * k, 11u < m_eff);
    let o12 = select(0u, (t_base + 12u) * k, 12u < m_eff);
    let o13 = select(0u, (t_base + 13u) * k, 13u < m_eff);
    let o14 = select(0u, (t_base + 14u) * k, 14u < m_eff);
    let o15 = select(0u, (t_base + 15u) * k, 15u < m_eff);
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var a8: f32 = 0.0; var a9: f32 = 0.0; var a10: f32 = 0.0; var a11: f32 = 0.0;
    var a12: f32 = 0.0; var a13: f32 = 0.0; var a14: f32 = 0.0; var a15: f32 = 0.0;
    if (row < dims.rows && m_eff > 0u) {
        let row_byte_base = row * dims.blocks_per_row * 210u;
        let is = l >> 4u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let blk_off = row_byte_base + b * 210u;
            let d = half_to_f32(read_u8(blk_off + 208u) | (read_u8(blk_off + 209u) << 8u));
            let x_base = b * 256u;
            for (var n: u32 = 0u; n < 2u; n = n + 1u) {
                let ql0 = read_u8(blk_off + n * 64u + l);
                let ql1 = read_u8(blk_off + n * 64u + l + 32u);
                let qh_v = read_u8(blk_off + 128u + n * 32u + l);
                let sc_base = blk_off + 192u + n * 8u + is;
                let w1 = d * read_i8_f32(sc_base) * f32(i32((ql0 & 0x0Fu) | ((qh_v & 0x03u) << 4u)) - 32);
                let w2 = d * read_i8_f32(sc_base + 2u) * f32(i32((ql1 & 0x0Fu) | (((qh_v >> 2u) & 0x03u) << 4u)) - 32);
                let w3 = d * read_i8_f32(sc_base + 4u) * f32(i32((ql0 >> 4u) | (((qh_v >> 4u) & 0x03u) << 4u)) - 32);
                let w4 = d * read_i8_f32(sc_base + 6u) * f32(i32((ql1 >> 4u) | (((qh_v >> 6u) & 0x03u) << 4u)) - 32);
                let x0 = x_base + n * 128u + l;
                let x1 = x0 + 32u; let x2 = x0 + 64u; let x3 = x0 + 96u;
                a0 += w1 * x_vec[o0 + x0] + w2 * x_vec[o0 + x1] + w3 * x_vec[o0 + x2] + w4 * x_vec[o0 + x3];
                a1 += w1 * x_vec[o1 + x0] + w2 * x_vec[o1 + x1] + w3 * x_vec[o1 + x2] + w4 * x_vec[o1 + x3];
                a2 += w1 * x_vec[o2 + x0] + w2 * x_vec[o2 + x1] + w3 * x_vec[o2 + x2] + w4 * x_vec[o2 + x3];
                a3 += w1 * x_vec[o3 + x0] + w2 * x_vec[o3 + x1] + w3 * x_vec[o3 + x2] + w4 * x_vec[o3 + x3];
                a4 += w1 * x_vec[o4 + x0] + w2 * x_vec[o4 + x1] + w3 * x_vec[o4 + x2] + w4 * x_vec[o4 + x3];
                a5 += w1 * x_vec[o5 + x0] + w2 * x_vec[o5 + x1] + w3 * x_vec[o5 + x2] + w4 * x_vec[o5 + x3];
                a6 += w1 * x_vec[o6 + x0] + w2 * x_vec[o6 + x1] + w3 * x_vec[o6 + x2] + w4 * x_vec[o6 + x3];
                a7 += w1 * x_vec[o7 + x0] + w2 * x_vec[o7 + x1] + w3 * x_vec[o7 + x2] + w4 * x_vec[o7 + x3];
                a8 += w1 * x_vec[o8 + x0] + w2 * x_vec[o8 + x1] + w3 * x_vec[o8 + x2] + w4 * x_vec[o8 + x3];
                a9 += w1 * x_vec[o9 + x0] + w2 * x_vec[o9 + x1] + w3 * x_vec[o9 + x2] + w4 * x_vec[o9 + x3];
                a10 += w1 * x_vec[o10 + x0] + w2 * x_vec[o10 + x1] + w3 * x_vec[o10 + x2] + w4 * x_vec[o10 + x3];
                a11 += w1 * x_vec[o11 + x0] + w2 * x_vec[o11 + x1] + w3 * x_vec[o11 + x2] + w4 * x_vec[o11 + x3];
                a12 += w1 * x_vec[o12 + x0] + w2 * x_vec[o12 + x1] + w3 * x_vec[o12 + x2] + w4 * x_vec[o12 + x3];
                a13 += w1 * x_vec[o13 + x0] + w2 * x_vec[o13 + x1] + w3 * x_vec[o13 + x2] + w4 * x_vec[o13 + x3];
                a14 += w1 * x_vec[o14 + x0] + w2 * x_vec[o14 + x1] + w3 * x_vec[o14 + x2] + w4 * x_vec[o14 + x3];
                a15 += w1 * x_vec[o15 + x0] + w2 * x_vec[o15 + x1] + w3 * x_vec[o15 + x2] + w4 * x_vec[o15 + x3];
            }
        }
    }
    wg_gemm[0u * 33u + l] = a0; wg_gemm[1u * 33u + l] = a1;
    wg_gemm[2u * 33u + l] = a2; wg_gemm[3u * 33u + l] = a3;
    wg_gemm[4u * 33u + l] = a4; wg_gemm[5u * 33u + l] = a5;
    wg_gemm[6u * 33u + l] = a6; wg_gemm[7u * 33u + l] = a7;
    wg_gemm[8u * 33u + l] = a8; wg_gemm[9u * 33u + l] = a9;
    wg_gemm[10u * 33u + l] = a10; wg_gemm[11u * 33u + l] = a11;
    wg_gemm[12u * 33u + l] = a12; wg_gemm[13u * 33u + l] = a13;
    wg_gemm[14u * 33u + l] = a14; wg_gemm[15u * 33u + l] = a15;
    finish_gemm_reduce(row, l, t_base, m_eff);
}
"#
    )
}

fn build_gemv_q5k_wgsl(has_sg: bool) -> String {
    let hdr = sg_header(has_sg);
    let common = wgsl_common_helpers(has_sg);
    format!(
        "{hdr}{WGSL_BIT_HELPERS}\n{common}\n{}",
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let l = lid.x;
    let l_w = l >> 2u;
    let l_sh = (l & 3u) * 8u;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let bw = row * dims.blocks_per_row * 44u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let bo = bw + b * 44u;
            let dm = q_words[bo];
            let d = half_to_f32(dm & 0xFFFFu);
            let dmin = half_to_f32(dm >> 16u);
            let w0s = q_words[bo + 1u];
            let w1s = q_words[bo + 2u];
            let w2s = q_words[bo + 3u];
            let qh = (q_words[bo + 4u + l_w] >> l_sh) & 0xFFu;
            let x_base = b * 256u;
            for (var c: u32 = 0u; c < 4u; c = c + 1u) {
                let is = c * 2u;
                let sm0 = get_scale_min_k4_w(w0s, w1s, w2s, is);
                let sm1 = get_scale_min_k4_w(w0s, w1s, w2s, is + 1u);
                let qv = (q_words[bo + 12u + c * 8u + l_w] >> l_sh) & 0xFFu;
                let h0 = select(0.0, 16.0, (qh & (1u << (c * 2u))) != 0u);
                let h1 = select(0.0, 16.0, (qh & (2u << (c * 2u))) != 0u);
                let w0 = (d * sm0.x) * (f32(qv & 0x0Fu) + h0) - (dmin * sm0.y);
                let w1 = (d * sm1.x) * (f32(qv >> 4u) + h1) - (dmin * sm1.y);
                let c_x = x_base + c * 64u + l;
                acc = acc + w0 * x_vec[c_x] + w1 * x_vec[c_x + 32u];
            }
        }
    }
    finish_row_reduce(row, l, acc);
}
"#
    )
}

fn build_gemv_iq4xs_ex(has_sg: bool, slab_mode: u8) -> String {
    let hdr = sg_header(has_sg);
    let common = wgsl_common_helpers(has_sg);
    let (prefix, slot_bind, slot_init) = match slab_mode {
        0 => (
            format!("{WGSL_BIT_HELPERS}\nfn rd_w(bank: u32, idx: u32) -> u32 {{ return q_words[idx]; }}\n"),
            "",
            "    let bank = 0u;\n    let w_off = 0u;\n    let x_base_off = 0u;\n    let out_off = 0u;",
        ),
        1 => (
            format!("{WGSL_BIT_HELPERS}\nfn rd_w(bank: u32, idx: u32) -> u32 {{ return q_words[idx]; }}\n"),
            "@group(0) @binding(4) var<uniform> slot_offs: array<vec4<u32>, 16>;\n",
            "    let sl = slot_offs[wid.z];\n    let bank = 0u;\n    let w_off = sl.x;\n    let x_base_off = sl.y;\n    let out_off = sl.z;",
        ),
        _ => (
            format!("{WGSL_GEMV_PREFIX_3BANK}\n{WGSL_IQ4NL_HELPERS}\n"),
            "",
            "    let sl = slot_offs[wid.z];\n    let bank = sl.x;\n    let w_off = sl.y;\n    let x_base_off = sl.z;\n    let out_off = sl.w;",
        ),
    };
    format!(
        "{hdr}{prefix}\n{slot_bind}{common}\n@compute @workgroup_size(32, 1, 1)\nfn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n    let row = wid.x + wid.y * 65535u;\n    let l = lid.x;\n    let sub_id = l >> 4u;\n    let j = l & 15u;\n{slot_init}\n    var acc: f32 = 0.0;\n    if (row < dims.rows) {{\n        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {{\n            let blk_w = w_off + (row * dims.blocks_per_row + b) * 34u;\n            let w0_hdr = rd_w(bank, blk_w);\n            let d = half_to_f32(w0_hdr & 0xFFFFu);\n            let scales_h = w0_hdr >> 16u;\n            let sc_lo_w = rd_w(bank, blk_w + 1u);\n            let x_base = x_base_off + b * 256u;\n            for (var p: u32 = 0u; p < 4u; p = p + 1u) {{\n                let ib = p * 2u + sub_id;\n                let sl_sc = (sc_lo_w >> ((ib >> 1u) * 8u)) & 0xFFu;\n                let ls = ((sl_sc >> (4u * (ib & 1u))) & 0x0Fu) | (((scales_h >> (2u * ib)) & 3u) << 4u);\n                let dl = d * f32(i32(ls) - 32);\n                let qw = rd_w(bank, blk_w + 2u + ib * 4u + (j >> 2u));\n                let qv = (qw >> ((j & 3u) * 8u)) & 0xFFu;\n                let w0 = dl * iq4nl_val(qv & 0x0Fu);\n                let w1 = dl * iq4nl_val(qv >> 4u);\n                let x0 = x_base + ib * 32u + j;\n                acc = acc + w0 * x_vec[x0] + w1 * x_vec[x0 + 16u];\n            }}\n        }}\n    }}\n    finish_row_reduce_at(out_off + row, row, l, acc);\n}}\n"
    )
}

fn build_gemv_iq4xs_wgsl(has_sg: bool) -> String {
    build_gemv_iq4xs_ex(has_sg, 0)
}

fn build_slab_down_iq4xs_wgsl(has_sg: bool) -> String {
    build_gemv_iq4xs_ex(has_sg, 1)
}

fn build_slab3_down_iq4xs_wgsl(has_sg: bool) -> String {
    build_gemv_iq4xs_ex(has_sg, 2)
}

fn build_gemv_f32_wgsl(has_sg: bool) -> String {
    let hdr = sg_header(has_sg);
    let common = wgsl_common_helpers(has_sg);
    format!(
        "{hdr}{WGSL_BIT_HELPERS}\n{common}\n{}",
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let l = lid.x;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let base = row * dims.k;
        var i: u32 = l * 4u;
        loop {
            if (i + 3u >= dims.k) { break; }
            let wv = vec4<f32>(
                bitcast<f32>(q_words[base + i]),
                bitcast<f32>(q_words[base + i + 1u]),
                bitcast<f32>(q_words[base + i + 2u]),
                bitcast<f32>(q_words[base + i + 3u]),
            );
            let xv = vec4<f32>(x_vec[i], x_vec[i + 1u], x_vec[i + 2u], x_vec[i + 3u]);
            acc = acc + dot(wv, xv);
            i = i + 128u;
        }
    }
    finish_row_reduce(row, l, acc);
}
"#
    )
}

fn build_gemm_f32_wgsl() -> String {
    format!(
        "{WGSL_BIT_HELPERS}\n{WGSL_GEMM_HELPERS}\n{}",
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let tid = lid.x;
    let t_base = wid.z * 16u;
    let m_eff = select(0u, min(16u, batch.m - t_base), batch.m > t_base);
    let k = dims.k;
    let o0 = select(0u, t_base * k, 0u < m_eff);
    let o1 = select(0u, (t_base + 1u) * k, 1u < m_eff);
    let o2 = select(0u, (t_base + 2u) * k, 2u < m_eff);
    let o3 = select(0u, (t_base + 3u) * k, 3u < m_eff);
    let o4 = select(0u, (t_base + 4u) * k, 4u < m_eff);
    let o5 = select(0u, (t_base + 5u) * k, 5u < m_eff);
    let o6 = select(0u, (t_base + 6u) * k, 6u < m_eff);
    let o7 = select(0u, (t_base + 7u) * k, 7u < m_eff);
    let o8 = select(0u, (t_base + 8u) * k, 8u < m_eff);
    let o9 = select(0u, (t_base + 9u) * k, 9u < m_eff);
    let o10 = select(0u, (t_base + 10u) * k, 10u < m_eff);
    let o11 = select(0u, (t_base + 11u) * k, 11u < m_eff);
    let o12 = select(0u, (t_base + 12u) * k, 12u < m_eff);
    let o13 = select(0u, (t_base + 13u) * k, 13u < m_eff);
    let o14 = select(0u, (t_base + 14u) * k, 14u < m_eff);
    let o15 = select(0u, (t_base + 15u) * k, 15u < m_eff);
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var a8: f32 = 0.0; var a9: f32 = 0.0; var a10: f32 = 0.0; var a11: f32 = 0.0;
    var a12: f32 = 0.0; var a13: f32 = 0.0; var a14: f32 = 0.0; var a15: f32 = 0.0;
    if (row < dims.rows && m_eff > 0u) {
        let base = row * k;
        var i: u32 = tid * 4u;
        loop {
            if (i + 3u >= k) { break; }
            let wv = vec4<f32>(
                bitcast<f32>(q_words[base + i]),
                bitcast<f32>(q_words[base + i + 1u]),
                bitcast<f32>(q_words[base + i + 2u]),
                bitcast<f32>(q_words[base + i + 3u]),
            );
            a0 = a0 + dot(wv, vec4<f32>(x_vec[o0 + i], x_vec[o0 + i + 1u], x_vec[o0 + i + 2u], x_vec[o0 + i + 3u]));
            a1 = a1 + dot(wv, vec4<f32>(x_vec[o1 + i], x_vec[o1 + i + 1u], x_vec[o1 + i + 2u], x_vec[o1 + i + 3u]));
            a2 = a2 + dot(wv, vec4<f32>(x_vec[o2 + i], x_vec[o2 + i + 1u], x_vec[o2 + i + 2u], x_vec[o2 + i + 3u]));
            a3 = a3 + dot(wv, vec4<f32>(x_vec[o3 + i], x_vec[o3 + i + 1u], x_vec[o3 + i + 2u], x_vec[o3 + i + 3u]));
            a4 = a4 + dot(wv, vec4<f32>(x_vec[o4 + i], x_vec[o4 + i + 1u], x_vec[o4 + i + 2u], x_vec[o4 + i + 3u]));
            a5 = a5 + dot(wv, vec4<f32>(x_vec[o5 + i], x_vec[o5 + i + 1u], x_vec[o5 + i + 2u], x_vec[o5 + i + 3u]));
            a6 = a6 + dot(wv, vec4<f32>(x_vec[o6 + i], x_vec[o6 + i + 1u], x_vec[o6 + i + 2u], x_vec[o6 + i + 3u]));
            a7 = a7 + dot(wv, vec4<f32>(x_vec[o7 + i], x_vec[o7 + i + 1u], x_vec[o7 + i + 2u], x_vec[o7 + i + 3u]));
            a8 = a8 + dot(wv, vec4<f32>(x_vec[o8 + i], x_vec[o8 + i + 1u], x_vec[o8 + i + 2u], x_vec[o8 + i + 3u]));
            a9 = a9 + dot(wv, vec4<f32>(x_vec[o9 + i], x_vec[o9 + i + 1u], x_vec[o9 + i + 2u], x_vec[o9 + i + 3u]));
            a10 = a10 + dot(wv, vec4<f32>(x_vec[o10 + i], x_vec[o10 + i + 1u], x_vec[o10 + i + 2u], x_vec[o10 + i + 3u]));
            a11 = a11 + dot(wv, vec4<f32>(x_vec[o11 + i], x_vec[o11 + i + 1u], x_vec[o11 + i + 2u], x_vec[o11 + i + 3u]));
            a12 = a12 + dot(wv, vec4<f32>(x_vec[o12 + i], x_vec[o12 + i + 1u], x_vec[o12 + i + 2u], x_vec[o12 + i + 3u]));
            a13 = a13 + dot(wv, vec4<f32>(x_vec[o13 + i], x_vec[o13 + i + 1u], x_vec[o13 + i + 2u], x_vec[o13 + i + 3u]));
            a14 = a14 + dot(wv, vec4<f32>(x_vec[o14 + i], x_vec[o14 + i + 1u], x_vec[o14 + i + 2u], x_vec[o14 + i + 3u]));
            a15 = a15 + dot(wv, vec4<f32>(x_vec[o15 + i], x_vec[o15 + i + 1u], x_vec[o15 + i + 2u], x_vec[o15 + i + 3u]));
            i = i + 128u;
        }
    }
    wg_gemm[0u * 33u + tid] = a0; wg_gemm[1u * 33u + tid] = a1;
    wg_gemm[2u * 33u + tid] = a2; wg_gemm[3u * 33u + tid] = a3;
    wg_gemm[4u * 33u + tid] = a4; wg_gemm[5u * 33u + tid] = a5;
    wg_gemm[6u * 33u + tid] = a6; wg_gemm[7u * 33u + tid] = a7;
    wg_gemm[8u * 33u + tid] = a8; wg_gemm[9u * 33u + tid] = a9;
    wg_gemm[10u * 33u + tid] = a10; wg_gemm[11u * 33u + tid] = a11;
    wg_gemm[12u * 33u + tid] = a12; wg_gemm[13u * 33u + tid] = a13;
    wg_gemm[14u * 33u + tid] = a14; wg_gemm[15u * 33u + tid] = a15;
    finish_gemm_reduce(row, tid, t_base, m_eff);
}
"#
    )
}

fn build_gemv_bf16_wgsl(has_sg: bool) -> String {
    let hdr = sg_header(has_sg);
    let common = wgsl_common_helpers(has_sg);
    format!(
        "{hdr}{WGSL_BIT_HELPERS}\n{common}\n{}",
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let l = lid.x;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let base_w = row * (dims.k >> 1u);
        var i: u32 = l * 4u;
        loop {
            if (i + 3u >= dims.k) { break; }
            let w0 = q_words[base_w + (i >> 1u)];
            let w1 = q_words[base_w + (i >> 1u) + 1u];
            let wv = vec4<f32>(
                bitcast<f32>((w0 & 0xFFFFu) << 16u),
                bitcast<f32>(w0 & 0xFFFF0000u),
                bitcast<f32>((w1 & 0xFFFFu) << 16u),
                bitcast<f32>(w1 & 0xFFFF0000u),
            );
            let xv = vec4<f32>(x_vec[i], x_vec[i + 1u], x_vec[i + 2u], x_vec[i + 3u]);
            acc = acc + dot(wv, xv);
            i = i + 128u;
        }
    }
    finish_row_reduce(row, l, acc);
}
"#
    )
}

fn build_gemm_bf16_wgsl() -> String {
    format!(
        "{WGSL_BIT_HELPERS}\n{WGSL_GEMM_HELPERS}\n{}",
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let tid = lid.x;
    let t_base = wid.z * 16u;
    let m_eff = select(0u, min(16u, batch.m - t_base), batch.m > t_base);
    let k = dims.k;
    let o0 = select(0u, t_base * k, 0u < m_eff);
    let o1 = select(0u, (t_base + 1u) * k, 1u < m_eff);
    let o2 = select(0u, (t_base + 2u) * k, 2u < m_eff);
    let o3 = select(0u, (t_base + 3u) * k, 3u < m_eff);
    let o4 = select(0u, (t_base + 4u) * k, 4u < m_eff);
    let o5 = select(0u, (t_base + 5u) * k, 5u < m_eff);
    let o6 = select(0u, (t_base + 6u) * k, 6u < m_eff);
    let o7 = select(0u, (t_base + 7u) * k, 7u < m_eff);
    let o8 = select(0u, (t_base + 8u) * k, 8u < m_eff);
    let o9 = select(0u, (t_base + 9u) * k, 9u < m_eff);
    let o10 = select(0u, (t_base + 10u) * k, 10u < m_eff);
    let o11 = select(0u, (t_base + 11u) * k, 11u < m_eff);
    let o12 = select(0u, (t_base + 12u) * k, 12u < m_eff);
    let o13 = select(0u, (t_base + 13u) * k, 13u < m_eff);
    let o14 = select(0u, (t_base + 14u) * k, 14u < m_eff);
    let o15 = select(0u, (t_base + 15u) * k, 15u < m_eff);
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var a8: f32 = 0.0; var a9: f32 = 0.0; var a10: f32 = 0.0; var a11: f32 = 0.0;
    var a12: f32 = 0.0; var a13: f32 = 0.0; var a14: f32 = 0.0; var a15: f32 = 0.0;
    if (row < dims.rows && m_eff > 0u) {
        let base_w = row * (k >> 1u);
        var i: u32 = tid * 4u;
        loop {
            if (i + 3u >= k) { break; }
            let w0 = q_words[base_w + (i >> 1u)];
            let w1 = q_words[base_w + (i >> 1u) + 1u];
            let wv = vec4<f32>(
                bitcast<f32>((w0 & 0xFFFFu) << 16u),
                bitcast<f32>(w0 & 0xFFFF0000u),
                bitcast<f32>((w1 & 0xFFFFu) << 16u),
                bitcast<f32>(w1 & 0xFFFF0000u),
            );
            a0 = a0 + dot(wv, vec4<f32>(x_vec[o0 + i], x_vec[o0 + i + 1u], x_vec[o0 + i + 2u], x_vec[o0 + i + 3u]));
            a1 = a1 + dot(wv, vec4<f32>(x_vec[o1 + i], x_vec[o1 + i + 1u], x_vec[o1 + i + 2u], x_vec[o1 + i + 3u]));
            a2 = a2 + dot(wv, vec4<f32>(x_vec[o2 + i], x_vec[o2 + i + 1u], x_vec[o2 + i + 2u], x_vec[o2 + i + 3u]));
            a3 = a3 + dot(wv, vec4<f32>(x_vec[o3 + i], x_vec[o3 + i + 1u], x_vec[o3 + i + 2u], x_vec[o3 + i + 3u]));
            a4 = a4 + dot(wv, vec4<f32>(x_vec[o4 + i], x_vec[o4 + i + 1u], x_vec[o4 + i + 2u], x_vec[o4 + i + 3u]));
            a5 = a5 + dot(wv, vec4<f32>(x_vec[o5 + i], x_vec[o5 + i + 1u], x_vec[o5 + i + 2u], x_vec[o5 + i + 3u]));
            a6 = a6 + dot(wv, vec4<f32>(x_vec[o6 + i], x_vec[o6 + i + 1u], x_vec[o6 + i + 2u], x_vec[o6 + i + 3u]));
            a7 = a7 + dot(wv, vec4<f32>(x_vec[o7 + i], x_vec[o7 + i + 1u], x_vec[o7 + i + 2u], x_vec[o7 + i + 3u]));
            a8 = a8 + dot(wv, vec4<f32>(x_vec[o8 + i], x_vec[o8 + i + 1u], x_vec[o8 + i + 2u], x_vec[o8 + i + 3u]));
            a9 = a9 + dot(wv, vec4<f32>(x_vec[o9 + i], x_vec[o9 + i + 1u], x_vec[o9 + i + 2u], x_vec[o9 + i + 3u]));
            a10 = a10 + dot(wv, vec4<f32>(x_vec[o10 + i], x_vec[o10 + i + 1u], x_vec[o10 + i + 2u], x_vec[o10 + i + 3u]));
            a11 = a11 + dot(wv, vec4<f32>(x_vec[o11 + i], x_vec[o11 + i + 1u], x_vec[o11 + i + 2u], x_vec[o11 + i + 3u]));
            a12 = a12 + dot(wv, vec4<f32>(x_vec[o12 + i], x_vec[o12 + i + 1u], x_vec[o12 + i + 2u], x_vec[o12 + i + 3u]));
            a13 = a13 + dot(wv, vec4<f32>(x_vec[o13 + i], x_vec[o13 + i + 1u], x_vec[o13 + i + 2u], x_vec[o13 + i + 3u]));
            a14 = a14 + dot(wv, vec4<f32>(x_vec[o14 + i], x_vec[o14 + i + 1u], x_vec[o14 + i + 2u], x_vec[o14 + i + 3u]));
            a15 = a15 + dot(wv, vec4<f32>(x_vec[o15 + i], x_vec[o15 + i + 1u], x_vec[o15 + i + 2u], x_vec[o15 + i + 3u]));
            i = i + 128u;
        }
    }
    wg_gemm[0u * 33u + tid] = a0; wg_gemm[1u * 33u + tid] = a1;
    wg_gemm[2u * 33u + tid] = a2; wg_gemm[3u * 33u + tid] = a3;
    wg_gemm[4u * 33u + tid] = a4; wg_gemm[5u * 33u + tid] = a5;
    wg_gemm[6u * 33u + tid] = a6; wg_gemm[7u * 33u + tid] = a7;
    wg_gemm[8u * 33u + tid] = a8; wg_gemm[9u * 33u + tid] = a9;
    wg_gemm[10u * 33u + tid] = a10; wg_gemm[11u * 33u + tid] = a11;
    wg_gemm[12u * 33u + tid] = a12; wg_gemm[13u * 33u + tid] = a13;
    wg_gemm[14u * 33u + tid] = a14; wg_gemm[15u * 33u + tid] = a15;
    finish_gemm_reduce(row, tid, t_base, m_eff);
}
"#
    )
}

fn build_moe_swiglu_wgsl() -> &'static str {
    r#"
struct MoeDims {
    n_slots: u32,
    dim: u32,
    stride: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: MoeDims;
@group(0) @binding(1) var<storage, read> gate_buf: array<f32>;
@group(0) @binding(2) var<storage, read> up_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> act_buf: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = dims.n_slots * dims.dim;
    if (gid.x >= total) {
        return;
    }
    let slot = gid.x / dims.dim;
    let j = gid.x % dims.dim;
    let idx = slot * dims.stride + j;
    let g = gate_buf[idx];
    act_buf[idx] = (g / (1.0 + exp(-g))) * up_buf[idx];
}
"#
}

fn build_moe_sum_hc_combine_wgsl() -> &'static str {
    r#"
struct MoeCombineDims {
    n_slots: u32,
    dim: u32,
    stride: u32,
    hc: u32,
    m: u32,
    top_k: u32,
    sh_base_f: u32,
    has_shexp: u32,
};

@group(0) @binding(0) var<uniform> dims: MoeCombineDims;
@group(0) @binding(1) var<storage, read> down_buf: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> res_hc: array<f32>;
@group(0) @binding(4) var<storage, read> inject: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    let t = gid.y;
    if (d >= dims.dim || t >= dims.m) {
        return;
    }
    var acc: f32 = 0.0;
    let w_base = t * dims.n_slots;
    let r_base = t * dims.top_k;
    for (var s: u32 = 0u; s < dims.top_k; s = s + 1u) {
        acc = acc + weights[w_base + s] * down_buf[(r_base + s) * dims.stride + d];
    }
    if (dims.has_shexp != 0u) {
        acc = acc + weights[w_base + dims.top_k] * down_buf[dims.sh_base_f + t * dims.stride + d];
    }
    let inj_base = t * dims.hc;
    let x_base = t * dims.hc * dims.dim;
    for (var c: u32 = 0u; c < dims.hc; c = c + 1u) {
        let scale = 2.0 / (1.0 + exp(-inject[inj_base + c]));
        let idx = x_base + c * dims.dim + d;
        res_hc[idx] = res_hc[idx] + acc * scale;
    }
}
"#
}

fn build_moe_weighted_sum_wgsl() -> &'static str {
    r#"
struct MoeDims {
    n_slots: u32,
    dim: u32,
    stride: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: MoeDims;
@group(0) @binding(1) var<storage, read> down_buf: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= dims.dim) {
        return;
    }
    var acc: f32 = 0.0;
    for (var s: u32 = 0u; s < dims.n_slots; s = s + 1u) {
        acc = acc + weights[s] * down_buf[s * dims.stride + gid.x];
    }
    out_buf[gid.x] = acc;
}
"#
}

fn build_moe_weighted_gather_sum_wgsl() -> &'static str {
    r#"
struct GatherDims {
    m: u32,
    dim: u32,
    stride_emb: u32,
    w_stride: u32,
};

@group(0) @binding(0) var<uniform> dims: GatherDims;
@group(0) @binding(1) var<storage, read> down_buf: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read> slot_indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let d = gid.x;
    if (t >= dims.m || d >= dims.dim) {
        return;
    }
    let meta_base = t * dims.w_stride;
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < dims.w_stride; j = j + 1u) {
        let slot = slot_indices[meta_base + j];
        if (slot == 0xFFFFFFFFu) {
            break;
        }
        acc = acc + weights[meta_base + j] * down_buf[slot * dims.stride_emb + d];
    }
    out_buf[t * dims.stride_emb + d] = acc;
}
"#
}

fn build_hc_rmsnorm_wgsl(has_sg: bool) -> String {
    let (_hdr, red_decl, main_sig) = full_attn_wg_reduce_32_decl(has_sg);
    format!(
        r#"{red_decl}
struct HcNormDims {{
    hc: u32,
    emb_dim: u32,
    m: u32,
    eps_bits: u32,
}};

@group(0) @binding(0) var<uniform> dims: HcNormDims;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> norm_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> xn_out: array<f32>;

@compute @workgroup_size(32, 1, 1)
{main_sig}
    let c = wid.x;
    let t = wid.y;
    let tid = lid.x;
    if (c >= dims.hc || t >= dims.m) {{
        return;
    }}
    let hc_dim = dims.hc * dims.emb_dim;
    let base = t * hc_dim + c * dims.emb_dim;
    let w_base = c * dims.emb_dim;
    var ss: f32 = 0.0;
    for (var d: u32 = tid; d < dims.emb_dim; d = d + 32u) {{
        let v = x_in[base + d];
        ss = ss + v * v;
    }}
    let sq = wg_reduce_32(ss, tid, sg_id, sg_lane, n_sg);
    let eps = bitcast<f32>(dims.eps_bits);
    let inv = inverseSqrt(sq / f32(dims.emb_dim) + eps);
    for (var d: u32 = tid; d < dims.emb_dim; d = d + 32u) {{
        xn_out[base + d] = x_in[base + d] * inv * norm_w[w_base + d];
    }}
}}
"#
    )
}

fn build_hc_down_silu_q8_wgsl(has_sg: bool) -> String {
    let red_fn = if has_sg {
        r#"
fn reduce_row_32(val: f32, _tid: u32) -> f32 {
    return subgroupAdd(val);
}
"#
    } else {
        r#"
var<workgroup> wg_sum: array<f32, 32>;

fn reduce_row_32(val: f32, tid: u32) -> f32 {
    wg_sum[tid] = val;
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
        }
        workgroupBarrier();
    }
    return wg_sum[0];
}
"#
    };
    format!(
        "{WGSL_BIT_HELPERS}\n{red_fn}\n{}",
        r#"
struct HcSiluDims {
    m: u32,
    low_rank: u32,
    stride: u32,
    inv_hc_bits: u32,
};

@group(0) @binding(4) var<storage, read_write> inj_out: array<f32>;
@group(0) @binding(5) var<uniform> silu: HcSiluDims;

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
    let tot = reduce_row_32(acc, tid);
    if (tid == 0u && row < dims.rows) {
        let v = tot * bitcast<f32>(silu.inv_hc_bits);
        if (row < silu.low_rank) {
            y_out[row] = v / (1.0 + exp(-v));
        } else {
            inj_out[row - silu.low_rank] = v;
        }
    }
}
"#
    )
}

fn build_hc_scale_silu_wgsl() -> &'static str {
    r#"
struct HcSiluDims {
    m: u32,
    low_rank: u32,
    stride: u32,
    inv_hc_bits: u32,
};

@group(0) @binding(0) var<uniform> dims: HcSiluDims;
@group(0) @binding(1) var<storage, read> li_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> lo_out: array<f32>;
@group(0) @binding(3) var<storage, read_write> inj_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = dims.m * dims.stride;
    if (idx >= total) {
        return;
    }
    let t = idx / dims.stride;
    let col = idx % dims.stride;
    let inv_hc = bitcast<f32>(dims.inv_hc_bits);
    let v = li_in[idx] * inv_hc;
    if (col < dims.low_rank) {
        lo_out[t * dims.low_rank + col] = v / (1.0 + exp(-v));
    } else {
        let hc = dims.stride - dims.low_rank;
        inj_out[t * hc + (col - dims.low_rank)] = v;
    }
}
"#
}

fn build_hc_gate_mix_wgsl() -> &'static str {
    r#"
struct HcMixDims {
    hc: u32,
    emb_dim: u32,
    m: u32,
    inv_hc_bits: u32,
};

@group(0) @binding(0) var<uniform> dims: HcMixDims;
@group(0) @binding(1) var<storage, read> xn_in: array<f32>;
@group(0) @binding(2) var<storage, read> gate_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> mixed_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    let t = gid.y;
    if (d >= dims.emb_dim || t >= dims.m) {
        return;
    }
    let hc_dim = dims.hc * dims.emb_dim;
    var acc: f32 = 0.0;
    for (var c: u32 = 0u; c < dims.hc; c = c + 1u) {
        let i = t * hc_dim + c * dims.emb_dim + d;
        let g = gate_in[i];
        acc = acc + xn_in[i] * (1.0 / (1.0 + exp(-g)));
    }
    mixed_out[t * dims.emb_dim + d] = acc * bitcast<f32>(dims.inv_hc_bits);
}
"#
}

fn build_hc_combine_wgsl() -> &'static str {
    r#"
struct HcCombineDims {
    hc: u32,
    emb_dim: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> dims: HcCombineDims;
@group(0) @binding(1) var<storage, read_write> res_hc: array<f32>;
@group(0) @binding(2) var<storage, read> block_out: array<f32>;
@group(0) @binding(3) var<storage, read> inject: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    let c = gid.y;
    let t = gid.z;
    if (d >= dims.emb_dim || c >= dims.hc) {
        return;
    }
    let scale = 2.0 / (1.0 + exp(-inject[t * dims.hc + c]));
    let idx = (t * dims.hc + c) * dims.emb_dim + d;
    res_hc[idx] = res_hc[idx] + block_out[t * dims.emb_dim + d] * scale;
}
"#
}

fn build_gdn_conv_silu_wgsl() -> &'static str {
    r#"
struct ConvDims {
    n_qkv: u32,
    d_conv: u32,
    hist_slots: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: ConvDims;
@group(0) @binding(1) var<storage, read> qkvz: array<f32>;
@group(0) @binding(2) var<storage, read> conv_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> conv_hist: array<f32>;
@group(0) @binding(4) var<storage, read_write> qkv_silu: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch = gid.x;
    if (ch >= dims.n_qkv) {
        return;
    }
    let w_base = ch * dims.d_conv;
    let x_cur = qkvz[ch];
    var acc: f32 = conv_w[w_base + dims.hist_slots] * x_cur;
    for (var k: u32 = 0u; k < dims.hist_slots; k = k + 1u) {
        acc = acc + conv_w[w_base + k] * conv_hist[k * dims.n_qkv + ch];
    }
    qkv_silu[ch] = acc / (1.0 + exp(-acc));
    for (var k: u32 = 0u; k + 1u < dims.hist_slots; k = k + 1u) {
        conv_hist[k * dims.n_qkv + ch] = conv_hist[(k + 1u) * dims.n_qkv + ch];
    }
    if (dims.hist_slots > 0u) {
        conv_hist[(dims.hist_slots - 1u) * dims.n_qkv + ch] = x_cur;
    }
}
"#
}

fn build_gdn_delta_norm_wgsl(has_sg: bool) -> String {
    let red_block = if has_sg {
        r#"
var<workgroup> wg_sg: array<f32, 32>;

fn wg_reduce_128(val: f32, tid: u32, sg_id: u32, sg_lane: u32, n_sg: u32) -> f32 {
    let sg_sum = subgroupAdd(val);
    if (sg_lane == 0u) {
        wg_sg[sg_id] = sg_sum;
    }
    workgroupBarrier();
    var tot: f32 = 0.0;
    for (var k: u32 = 0u; k < n_sg; k = k + 1u) {
        tot = tot + wg_sg[k];
    }
    workgroupBarrier();
    return tot;
}
"#
    } else {
        r#"
var<workgroup> wg_red: array<f32, 128>;

fn wg_reduce_128(val: f32, tid: u32, _sg_id: u32, _sg_lane: u32, _n_sg: u32) -> f32 {
    wg_red[tid] = val;
    workgroupBarrier();
    for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            wg_red[tid] = wg_red[tid] + wg_red[tid + stride];
        }
        workgroupBarrier();
    }
    let tot = wg_red[0];
    workgroupBarrier();
    return tot;
}
"#
    };

    let main_sig = if has_sg {
        r#"
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(num_subgroups) n_sg: u32,
) {"#
    } else {
        r#"
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sg_id = 0u;
    let sg_lane = lid.x;
    let n_sg = 1u;"#
    };

    format!(
        r#"
struct GdnDims {{
    h_k: u32,
    h_v: u32,
    s_k: u32,
    s_v: u32,
    n_qkv: u32,
    eps_bits: u32,
    _p0: u32,
    _p1: u32,
}};

@group(0) @binding(0) var<uniform> dims: GdnDims;
@group(0) @binding(1) var<storage, read> qkvz: array<f32>;
@group(0) @binding(2) var<storage, read> qkv_silu: array<f32>;
@group(0) @binding(3) var<storage, read> ba: array<f32>;
@group(0) @binding(4) var<storage, read> gdn_meta: array<f32>;
@group(0) @binding(5) var<storage, read_write> ssm_state: array<f32>;
@group(0) @binding(6) var<storage, read_write> normed_z: array<f32>;

{red_block}
var<workgroup> sg_out: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
{main_sig}
    let h = wid.x;
    let i = lid.x;
    if (h >= dims.h_v) {{
        return;
    }}
    let s_k = dims.s_k;
    let s_v = dims.s_v;
    let h_k = dims.h_k;
    let h_v = dims.h_v;
    let qk_dim = h_k * s_k;
    let iq = h % h_k;
    let eps = bitcast<f32>(dims.eps_bits);
    let active_k = i < s_k;

    let q_raw = select(0.0, qkv_silu[iq * s_k + i], active_k);
    let k_raw = select(0.0, qkv_silu[qk_dim + iq * s_k + i], active_k);
    let q_sq = wg_reduce_128(q_raw * q_raw, i, sg_id, sg_lane, n_sg);
    let k_sq = wg_reduce_128(k_raw * k_raw, i, sg_id, sg_lane, n_sg);
    let qi = q_raw * inverseSqrt(q_sq + eps);
    let ki = k_raw * inverseSqrt(k_sq + eps);

    let beta_raw = ba[h];
    let beta = 1.0 / (1.0 + exp(-beta_raw));
    let dt_bias = gdn_meta[h];
    let ssm_a = gdn_meta[h_v + h];
    let a_in = ba[h_v + h] + dt_bias;
    let softp = select(log(1.0 + exp(a_in)), a_in, a_in > 20.0);
    let decay = exp(softp * ssm_a);
    let scale = inverseSqrt(f32(s_k));

    let st_base = h * (s_v * s_k);
    let v_base = 2u * qk_dim + h * s_v;
    for (var j: u32 = 0u; j < s_v; j = j + 1u) {{
        let st_idx = st_base + j * s_k + i;
        let s_dec = select(0.0, ssm_state[st_idx] * decay, active_k);
        let sk_dot = wg_reduce_128(s_dec * ki, i, sg_id, sg_lane, n_sg);
        let vj = qkv_silu[v_base + j];
        let delta = (vj - sk_dot) * beta;
        let s_new = s_dec + delta * ki;
        if (active_k) {{
            ssm_state[st_idx] = s_new;
        }}
        let sq_dot = wg_reduce_128(s_new * qi, i, sg_id, sg_lane, n_sg);
        if (i == 0u) {{
            sg_out[j] = sq_dot * scale;
        }}
    }}
    workgroupBarrier();

    let active_v = i < s_v;
    let out_i = select(0.0, sg_out[i], active_v);
    let out_sq = wg_reduce_128(out_i * out_i, i, sg_id, sg_lane, n_sg);
    let rms_inv = inverseSqrt(out_sq / f32(s_v) + eps);
    if (active_v) {{
        let norm_w = gdn_meta[2u * h_v + i];
        let z_i = qkvz[dims.n_qkv + h * s_v + i];
        let sig_z = 1.0 / (1.0 + exp(-z_i));
        normed_z[h * s_v + i] = out_i * rms_inv * norm_w * sig_z;
    }}
}}
"#
    )
}

fn build_gdn_delta_split_wgsl(has_sg: bool) -> String {
    let (_hdr, red_block, main_sig) = full_attn_wg_reduce_32_decl(has_sg);
    format!(
        r#"
struct GdnDims {{
    h_k: u32,
    h_v: u32,
    s_k: u32,
    s_v: u32,
    n_qkv: u32,
    eps_bits: u32,
    m: u32,
    d_conv: u32,
}};

@group(0) @binding(0) var<uniform> dims: GdnDims;
@group(0) @binding(1) var<storage, read> qkv_silu: array<f32>;
@group(0) @binding(2) var<storage, read> ba: array<f32>;
@group(0) @binding(3) var<storage, read> gdn_meta: array<f32>;
@group(0) @binding(4) var<storage, read_write> ssm_state: array<f32>;
@group(0) @binding(5) var<storage, read_write> o_raw: array<f32>;

{red_block}

@compute @workgroup_size(32, 1, 1)
{main_sig}
    let h = wid.x;
    let j0 = wid.y * 4u;
    let tid = lid.x;
    let s_k = dims.s_k;
    let s_v = dims.s_v;
    if (h >= dims.h_v || j0 >= s_v) {{
        return;
    }}
    let h_k = dims.h_k;
    let h_v = dims.h_v;
    let qk_dim = h_k * s_k;
    let iq = h % h_k;
    let eps = bitcast<f32>(dims.eps_bits);
    let i0 = tid;
    let i1 = tid + 32u;
    let i2 = tid + 64u;
    let i3 = tid + 96u;
    let a0 = i0 < s_k;
    let a1 = i1 < s_k;
    let a2 = i2 < s_k;
    let a3 = i3 < s_k;

    let q0 = select(0.0, qkv_silu[iq * s_k + i0], a0);
    let q1 = select(0.0, qkv_silu[iq * s_k + i1], a1);
    let q2 = select(0.0, qkv_silu[iq * s_k + i2], a2);
    let q3 = select(0.0, qkv_silu[iq * s_k + i3], a3);
    let k0 = select(0.0, qkv_silu[qk_dim + iq * s_k + i0], a0);
    let k1 = select(0.0, qkv_silu[qk_dim + iq * s_k + i1], a1);
    let k2 = select(0.0, qkv_silu[qk_dim + iq * s_k + i2], a2);
    let k3 = select(0.0, qkv_silu[qk_dim + iq * s_k + i3], a3);
    let q_inv = inverseSqrt(wg_reduce_32(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3, tid, sg_id, sg_lane, n_sg) + eps);
    let k_inv = inverseSqrt(wg_reduce_32(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3, tid, sg_id, sg_lane, n_sg) + eps);
    let qi0 = q0 * q_inv; let qi1 = q1 * q_inv; let qi2 = q2 * q_inv; let qi3 = q3 * q_inv;
    let ki0 = k0 * k_inv; let ki1 = k1 * k_inv; let ki2 = k2 * k_inv; let ki3 = k3 * k_inv;

    let beta = 1.0 / (1.0 + exp(-ba[h]));
    let a_in = ba[h_v + h] + gdn_meta[h];
    let softp = select(log(1.0 + exp(a_in)), a_in, a_in > 20.0);
    let decay = exp(softp * gdn_meta[h_v + h]);
    let scale = inverseSqrt(f32(s_k));

    let st_base = h * (s_v * s_k);
    let v_base = 2u * qk_dim + h * s_v;
    for (var dj: u32 = 0u; dj < 4u; dj = dj + 1u) {{
        let j = j0 + dj;
        let r_off = st_base + j * s_k;
        let sd0 = select(0.0, ssm_state[r_off + i0] * decay, a0);
        let sd1 = select(0.0, ssm_state[r_off + i1] * decay, a1);
        let sd2 = select(0.0, ssm_state[r_off + i2] * decay, a2);
        let sd3 = select(0.0, ssm_state[r_off + i3] * decay, a3);
        let sk = wg_reduce_32(sd0 * ki0 + sd1 * ki1 + sd2 * ki2 + sd3 * ki3, tid, sg_id, sg_lane, n_sg);
        let delta = (qkv_silu[v_base + j] - sk) * beta;
        let sn0 = sd0 + delta * ki0;
        let sn1 = sd1 + delta * ki1;
        let sn2 = sd2 + delta * ki2;
        let sn3 = sd3 + delta * ki3;
        if (a0) {{ ssm_state[r_off + i0] = sn0; }}
        if (a1) {{ ssm_state[r_off + i1] = sn1; }}
        if (a2) {{ ssm_state[r_off + i2] = sn2; }}
        if (a3) {{ ssm_state[r_off + i3] = sn3; }}
        let sq = wg_reduce_32(sn0 * qi0 + sn1 * qi1 + sn2 * qi2 + sn3 * qi3, tid, sg_id, sg_lane, n_sg);
        if (tid == 0u) {{
            o_raw[h * s_v + j] = sq * scale;
        }}
    }}
}}
"#
    )
}

fn build_gdn_conv_batch_wgsl() -> &'static str {
    r#"
struct GdnDims {
    h_k: u32,
    h_v: u32,
    s_k: u32,
    s_v: u32,
    n_qkv: u32,
    eps_bits: u32,
    m: u32,
    d_conv: u32,
};

@group(0) @binding(0) var<uniform> dims: GdnDims;
@group(0) @binding(1) var<storage, read> qkvz: array<f32>;
@group(0) @binding(2) var<storage, read> conv_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> conv_hist: array<f32>;
@group(0) @binding(4) var<storage, read_write> qkv_silu: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch = gid.x;
    if (ch >= dims.n_qkv) {
        return;
    }
    let hist_slots = select(dims.d_conv - 1u, 0u, dims.d_conv == 0u);
    let qkvz_stride = dims.n_qkv + dims.h_v * dims.s_v;
    let w_base = ch * dims.d_conv;
    var h0: f32 = select(0.0, conv_hist[ch], hist_slots > 0u);
    var h1: f32 = select(0.0, conv_hist[dims.n_qkv + ch], hist_slots > 1u);
    var h2: f32 = select(0.0, conv_hist[2u * dims.n_qkv + ch], hist_slots > 2u);
    let w0 = select(0.0, conv_w[w_base], hist_slots > 0u);
    let w1 = select(0.0, conv_w[w_base + 1u], hist_slots > 1u);
    let w2 = select(0.0, conv_w[w_base + 2u], hist_slots > 2u);
    let w_cur = conv_w[w_base + hist_slots];
    for (var t: u32 = 0u; t < dims.m; t = t + 1u) {
        let x_cur = qkvz[t * qkvz_stride + ch];
        var acc = w_cur * x_cur;
        if (hist_slots > 0u) { acc = acc + w0 * h0; }
        if (hist_slots > 1u) { acc = acc + w1 * h1; }
        if (hist_slots > 2u) { acc = acc + w2 * h2; }
        qkv_silu[t * dims.n_qkv + ch] = acc / (1.0 + exp(-acc));
        if (hist_slots == 1u) {
            h0 = x_cur;
        } else if (hist_slots == 2u) {
            h0 = h1;
            h1 = x_cur;
        } else if (hist_slots == 3u) {
            h0 = h1;
            h1 = h2;
            h2 = x_cur;
        }
    }
    if (hist_slots > 0u) { conv_hist[ch] = h0; }
    if (hist_slots > 1u) { conv_hist[dims.n_qkv + ch] = h1; }
    if (hist_slots > 2u) { conv_hist[2u * dims.n_qkv + ch] = h2; }
}
"#
}

fn build_gdn_delta_batch_wgsl(has_sg: bool) -> String {
    let red_decl = if has_sg {
        r#"
var<workgroup> wg_sg: array<f32, 32>;

fn wg_reduce_128(val: f32, tid: u32, sg_id: u32, sg_lane: u32, n_sg: u32) -> f32 {
    let sg_sum = subgroupAdd(val);
    if (sg_lane == 0u) {
        wg_sg[sg_id] = sg_sum;
    }
    workgroupBarrier();
    var tot: f32 = 0.0;
    for (var k: u32 = 0u; k < n_sg; k = k + 1u) {
        tot = tot + wg_sg[k];
    }
    workgroupBarrier();
    return tot;
}
"#
    } else {
        r#"
var<workgroup> wg_red: array<f32, 128>;

fn wg_reduce_128(val: f32, tid: u32, _sg_id: u32, _sg_lane: u32, _n_sg: u32) -> f32 {
    wg_red[tid] = val;
    workgroupBarrier();
    for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            wg_red[tid] = wg_red[tid] + wg_red[tid + stride];
        }
        workgroupBarrier();
    }
    let tot = wg_red[0];
    workgroupBarrier();
    return tot;
}
"#
    };
    let main_sig = if has_sg {
        r#"
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(num_subgroups) n_sg: u32,
) {"#
    } else {
        r#"
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sg_id = 0u;
    let sg_lane = lid.x;
    let n_sg = 1u;"#
    };
    format!(
        r#"
struct GdnDims {{
    h_k: u32,
    h_v: u32,
    s_k: u32,
    s_v: u32,
    n_qkv: u32,
    eps_bits: u32,
    m: u32,
    d_conv: u32,
}};

@group(0) @binding(0) var<uniform> dims: GdnDims;
@group(0) @binding(1) var<storage, read> qkv_silu: array<f32>;
@group(0) @binding(2) var<storage, read> ba: array<f32>;
@group(0) @binding(3) var<storage, read> gdn_meta: array<f32>;
@group(0) @binding(4) var<storage, read_write> ssm_state: array<f32>;
@group(0) @binding(5) var<storage, read_write> o_raw: array<f32>;

{red_decl}
var<workgroup> S_tile: array<f32, 2048>;

@compute @workgroup_size(128, 1, 1)
{main_sig}
    let h = wid.x;
    let j0 = wid.y * 16u;
    let i = lid.x;
    if (h >= dims.h_v || j0 >= dims.s_v) {{
        return;
    }}
    let s_k = dims.s_k;
    let s_v = dims.s_v;
    let h_k = dims.h_k;
    let h_v = dims.h_v;
    let qk_dim = h_k * s_k;
    let v_dim = h_v * s_v;
    let ba_dim = 2u * h_v;
    let iq = h % h_k;
    let eps = bitcast<f32>(dims.eps_bits);
    let active_k = i < s_k;
    let scale = inverseSqrt(f32(s_k));
    let dt_bias = gdn_meta[h];
    let ssm_a = gdn_meta[h_v + h];
    let st_base = h * (s_v * s_k);
    let rows = min(16u, s_v - j0);

    for (var jj: u32 = 0u; jj < rows; jj = jj + 1u) {{
        if (active_k) {{
            S_tile[jj * 128u + i] = ssm_state[st_base + (j0 + jj) * s_k + i];
        }} else {{
            S_tile[jj * 128u + i] = 0.0;
        }}
    }}

    for (var t: u32 = 0u; t < dims.m; t = t + 1u) {{
        let silu_base = t * dims.n_qkv;
        let q_raw = select(0.0, qkv_silu[silu_base + iq * s_k + i], active_k);
        let k_raw = select(0.0, qkv_silu[silu_base + qk_dim + iq * s_k + i], active_k);
        let q_sq = wg_reduce_128(q_raw * q_raw, i, sg_id, sg_lane, n_sg);
        let k_sq = wg_reduce_128(k_raw * k_raw, i, sg_id, sg_lane, n_sg);
        let qi = q_raw * inverseSqrt(q_sq + eps);
        let ki = k_raw * inverseSqrt(k_sq + eps);

        let ba_base = t * ba_dim;
        let beta = 1.0 / (1.0 + exp(-ba[ba_base + h]));
        let a_in = ba[ba_base + h_v + h] + dt_bias;
        let softp = select(log(1.0 + exp(a_in)), a_in, a_in > 20.0);
        let decay = exp(softp * ssm_a);
        let v_base = silu_base + 2u * qk_dim + h * s_v + j0;
        let o_base = t * v_dim + h * s_v + j0;

        for (var jj: u32 = 0u; jj < rows; jj = jj + 1u) {{
            let s_dec = S_tile[jj * 128u + i] * decay;
            let sk_dot = wg_reduce_128(select(0.0, s_dec * ki, active_k), i, sg_id, sg_lane, n_sg);
            let vj = qkv_silu[v_base + jj];
            let s_new = s_dec + ((vj - sk_dot) * beta) * ki;
            S_tile[jj * 128u + i] = s_new;
            let sq_dot = wg_reduce_128(select(0.0, s_new * qi, active_k), i, sg_id, sg_lane, n_sg);
            if (i == 0u) {{
                o_raw[o_base + jj] = sq_dot * scale;
            }}
        }}
    }}

    if (active_k) {{
        for (var jj: u32 = 0u; jj < rows; jj = jj + 1u) {{
            ssm_state[st_base + (j0 + jj) * s_k + i] = S_tile[jj * 128u + i];
        }}
    }}
}}
"#
    )
}

fn build_gdn_norm_gate_batch_wgsl(has_sg: bool) -> String {
    let red_decl = if has_sg {
        r#"
var<workgroup> wg_sg: array<f32, 32>;

fn wg_reduce_128(val: f32, tid: u32, sg_id: u32, sg_lane: u32, n_sg: u32) -> f32 {
    let sg_sum = subgroupAdd(val);
    if (sg_lane == 0u) {
        wg_sg[sg_id] = sg_sum;
    }
    workgroupBarrier();
    var tot: f32 = 0.0;
    for (var k: u32 = 0u; k < n_sg; k = k + 1u) {
        tot = tot + wg_sg[k];
    }
    workgroupBarrier();
    return tot;
}
"#
    } else {
        r#"
var<workgroup> wg_red: array<f32, 128>;

fn wg_reduce_128(val: f32, tid: u32, _sg_id: u32, _sg_lane: u32, _n_sg: u32) -> f32 {
    wg_red[tid] = val;
    workgroupBarrier();
    for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            wg_red[tid] = wg_red[tid] + wg_red[tid + stride];
        }
        workgroupBarrier();
    }
    let tot = wg_red[0];
    workgroupBarrier();
    return tot;
}
"#
    };
    let main_sig = if has_sg {
        r#"
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(num_subgroups) n_sg: u32,
) {"#
    } else {
        r#"
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sg_id = 0u;
    let sg_lane = lid.x;
    let n_sg = 1u;"#
    };
    format!(
        r#"
struct GdnDims {{
    h_k: u32,
    h_v: u32,
    s_k: u32,
    s_v: u32,
    n_qkv: u32,
    eps_bits: u32,
    m: u32,
    d_conv: u32,
}};

@group(0) @binding(0) var<uniform> dims: GdnDims;
@group(0) @binding(1) var<storage, read> o_raw: array<f32>;
@group(0) @binding(2) var<storage, read> qkvz: array<f32>;
@group(0) @binding(3) var<storage, read> gdn_meta: array<f32>;
@group(0) @binding(4) var<storage, read_write> normed_z: array<f32>;

{red_decl}

@compute @workgroup_size(128, 1, 1)
{main_sig}
    let h = wid.x;
    let t = wid.y;
    let i = lid.x;
    if (h >= dims.h_v || t >= dims.m) {{
        return;
    }}
    let s_v = dims.s_v;
    let v_dim = dims.h_v * s_v;
    let active_v = i < s_v;
    let idx = t * v_dim + h * s_v + i;
    let out_i = select(0.0, o_raw[idx], active_v);
    let out_sq = wg_reduce_128(out_i * out_i, i, sg_id, sg_lane, n_sg);
    let rms_inv = inverseSqrt(out_sq / f32(s_v) + bitcast<f32>(dims.eps_bits));
    if (active_v) {{
        let norm_w = gdn_meta[2u * dims.h_v + i];
        let z_i = qkvz[t * (dims.n_qkv + v_dim) + dims.n_qkv + h * s_v + i];
        let sig_z = 1.0 / (1.0 + exp(-z_i));
        normed_z[idx] = out_i * rms_inv * norm_w * sig_z;
    }}
}}
"#
    )
}

fn build_full_attn_qk_rope_wgsl_ex(is_batch: bool) -> String {
    let dims_decl = if is_batch {
        "@group(0) @binding(0) var<storage, read> dims_arr: array<FullAttnDims>;"
    } else {
        "@group(0) @binding(0) var<uniform> dims: FullAttnDims;"
    };
    let batch_init = if is_batch {
        r#"    let t = wid.y;
    let dims = dims_arr[t];
    let qf_base = t * dims._p3;
    let ki_base = t * dims._p4;
    let vi_base = t * dims._p4;
    let qw_stride = dims.n_heads * dims.head_dim * select(1u, 2u, dims.gated_q != 0u);
    let qw_base = t * qw_stride;"#
    } else {
        r#"    let qf_base = 0u;
    let ki_base = 0u;
    let vi_base = 0u;
    let qw_base = 0u;"#
    };
    format!(
        r#"
struct FullAttnDims {{
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rope_dim: u32,
    pos: u32,
    kv_seq_len: u32,
    gated_q: u32,
    flags: u32,
    eps_bits: u32,
    freq_base_bits: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
    _p5: u32,
}};

{dims_decl}
@group(0) @binding(1) var<storage, read> q_full: array<f32>;
@group(0) @binding(2) var<storage, read> k_in: array<f32>;
@group(0) @binding(3) var<storage, read> v_in: array<f32>;
@group(0) @binding(4) var<storage, read> qk_norm_w: array<f32>;
@group(0) @binding(5) var<storage, read_write> q_work: array<f32>;
@group(0) @binding(6) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(7) var<storage, read_write> v_cache: array<f32>;

var<workgroup> wg_head: array<f32, 256>;
var<workgroup> wg_sq: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
{batch_init}
    let tid = lid.x;
    let hd = dims.head_dim;
    let half = dims.rope_dim >> 1u;
    let is_q = wid.x < dims.n_heads;
    let h = select(wid.x - dims.n_heads, wid.x, is_q);
    let q_stride = select(hd, 2u * hd, dims.gated_q != 0u);
    let do_norm = select((dims.flags & 2u) != 0u, (dims.flags & 1u) != 0u, is_q);
    let w_off = select(hd, 0u, is_q);

    var ss: f32 = 0.0;
    for (var d: u32 = tid; d < hd; d = d + 64u) {{
        let v = select(k_in[ki_base + h * hd + d], q_full[qf_base + h * q_stride + d], is_q);
        wg_head[d] = v;
        ss = ss + v * v;
    }}
    wg_sq[tid] = ss;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {{
        if (tid < s) {{
            wg_sq[tid] = wg_sq[tid] + wg_sq[tid + s];
        }}
        workgroupBarrier();
    }}
    if (do_norm) {{
        let eps = bitcast<f32>(dims.eps_bits);
        let inv = inverseSqrt(wg_sq[0] / f32(hd) + eps);
        for (var d: u32 = tid; d < hd; d = d + 64u) {{
            wg_head[d] = wg_head[d] * inv * qk_norm_w[w_off + d];
        }}
    }}
    workgroupBarrier();

    let freq_base = bitcast<f32>(dims.freq_base_bits);
    let mrope_on = (dims._p2 & 0x80000000u) != 0u;
    let sec1 = (dims._p2 >> 8u) & 0xFFu;
    let sec2 = (dims._p2 >> 16u) & 0xFFu;
    let rdim_f = f32(dims.rope_dim);
    for (var i: u32 = tid; i < half; i = i + 64u) {{
        var pos_f = f32(dims.pos);
        if (mrope_on) {{
            let rm = i % 3u;
            if (rm == 1u && i < 3u * sec1) {{
                pos_f = f32(dims._p0);
            }} else if (rm == 2u && i < 3u * sec2) {{
                pos_f = f32(dims._p1);
            }}
        }}
        let freq = 1.0 / pow(freq_base, f32(2u * i) / rdim_f);
        let angle = pos_f * freq;
        let cs = cos(angle);
        let sn = sin(angle);
        let x0 = wg_head[i];
        let x1 = wg_head[i + half];
        wg_head[i] = x0 * cs - x1 * sn;
        wg_head[i + half] = x1 * cs + x0 * sn;
    }}
    workgroupBarrier();

    if (is_q) {{
        for (var d: u32 = tid; d < hd; d = d + 64u) {{
            q_work[qw_base + h * hd + d] = wg_head[d];
            if (dims.gated_q != 0u) {{
                q_work[qw_base + dims.n_heads * hd + h * hd + d] = q_full[qf_base + h * q_stride + hd + d];
            }}
        }}
    }} else {{
        let write_base = (dims.kv_seq_len - 1u) * (dims.n_kv_heads * hd) + h * hd;
        for (var d: u32 = tid; d < hd; d = d + 64u) {{
            k_cache[write_base + d] = wg_head[d];
            v_cache[write_base + d] = v_in[vi_base + h * hd + d];
        }}
    }}
}}
"#
    )
}

fn build_full_attn_qk_rope_wgsl() -> String {
    build_full_attn_qk_rope_wgsl_ex(false)
}

fn full_attn_wg_reduce_32_decl(has_sg: bool) -> (&'static str, &'static str, &'static str) {
    let hdr = sg_header(has_sg);
    let red_decl = if has_sg {
        r#"
var<workgroup> wg_sg: array<f32, 32>;

fn wg_reduce_32(val: f32, _tid: u32, sg_id: u32, sg_lane: u32, n_sg: u32) -> f32 {
    let s = subgroupAdd(val);
    if (n_sg == 1u) {
        return s;
    }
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
"#
    } else {
        r#"
var<workgroup> wg_tmp: array<f32, 32>;

fn wg_reduce_32(val: f32, tid: u32, _sg_id: u32, _sg_lane: u32, _n_sg: u32) -> f32 {
    wg_tmp[tid] = val;
    workgroupBarrier();
    for (var s: u32 = 16u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            wg_tmp[tid] = wg_tmp[tid] + wg_tmp[tid + s];
        }
        workgroupBarrier();
    }
    let tot = wg_tmp[0];
    workgroupBarrier();
    return tot;
}
"#
    };
    let main_sig = if has_sg {
        r#"
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(num_subgroups) n_sg: u32,
) {"#
    } else {
        r#"
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sg_id = 0u;
    let sg_lane = lid.x;
    let n_sg = 1u;"#
    };
    (hdr, red_decl, main_sig)
}

fn build_full_attn_gqa_wgsl_ex(has_sg: bool, is_batch: bool) -> String {
    let (hdr, red_decl, main_sig) = full_attn_wg_reduce_32_decl(has_sg);
    let dims_decl = if is_batch {
        "@group(0) @binding(0) var<storage, read> dims_arr: array<FullAttnDims>;"
    } else {
        "@group(0) @binding(0) var<uniform> dims: FullAttnDims;"
    };
    let batch_init = if is_batch {
        r#"    let t_tok = wid.y;
    let dims = dims_arr[t_tok];
    let qw_stride = dims.n_heads * dims.head_dim * select(1u, 2u, dims.gated_q != 0u);
    let qw_base = t_tok * qw_stride;
    let co_base = t_tok * dims._p5;"#
    } else {
        r#"    let qw_base = 0u;
    let co_base = 0u;"#
    };

    format!(
        "{hdr}\n{red_decl}\nstruct FullAttnDims {{\n    n_heads: u32,\n    n_kv_heads: u32,\n    head_dim: u32,\n    rope_dim: u32,\n    pos: u32,\n    kv_seq_len: u32,\n    gated_q: u32,\n    flags: u32,\n    eps_bits: u32,\n    freq_base_bits: u32,\n    _p0: u32,\n    _p1: u32,\n    _p2: u32,\n    _p3: u32,\n    _p4: u32,\n    _p5: u32,\n}};\n\n{dims_decl}\n@group(0) @binding(1) var<storage, read> q_work: array<f32>;\n@group(0) @binding(2) var<storage, read> k_cache: array<f32>;\n@group(0) @binding(3) var<storage, read> v_cache: array<f32>;\n@group(0) @binding(4) var<storage, read_write> ctx_out: array<f32>;\n\n@compute @workgroup_size(32, 1, 1)\n{main_sig}\n{batch_init}\n{}",
        r#"
    let h = wid.x;
    let l = lid.x;
    let hd = dims.head_dim;
    if (h >= dims.n_heads) {
        return;
    }
    let q_base = qw_base + h * hd;
    let q0 = select(0.0, q_work[q_base + l], l < hd);
    let q1 = select(0.0, q_work[q_base + l + 32u], l + 32u < hd);
    let q2 = select(0.0, q_work[q_base + l + 64u], l + 64u < hd);
    let q3 = select(0.0, q_work[q_base + l + 96u], l + 96u < hd);
    let q4 = select(0.0, q_work[q_base + l + 128u], l + 128u < hd);
    let q5 = select(0.0, q_work[q_base + l + 160u], l + 160u < hd);
    let q6 = select(0.0, q_work[q_base + l + 192u], l + 192u < hd);
    let q7 = select(0.0, q_work[q_base + l + 224u], l + 224u < hd);

    let gqa_group = max(dims.n_heads / max(dims.n_kv_heads, 1u), 1u);
    let kv_h = h / gqa_group;
    let kv_stride = dims.n_kv_heads * hd;
    let scale = 1.0 / sqrt(f32(hd));

    var m_max: f32 = -1e30;
    var l_den: f32 = 0.0;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    var acc4: f32 = 0.0;
    var acc5: f32 = 0.0;
    var acc6: f32 = 0.0;
    var acc7: f32 = 0.0;

    for (var t: u32 = 0u; t < dims.kv_seq_len; t = t + 1u) {
        let kb = t * kv_stride + kv_h * hd;
        var dot: f32 = 0.0;
        if (l < hd) { dot = dot + q0 * k_cache[kb + l]; }
        if (l + 32u < hd) { dot = dot + q1 * k_cache[kb + l + 32u]; }
        if (l + 64u < hd) { dot = dot + q2 * k_cache[kb + l + 64u]; }
        if (l + 96u < hd) { dot = dot + q3 * k_cache[kb + l + 96u]; }
        if (l + 128u < hd) { dot = dot + q4 * k_cache[kb + l + 128u]; }
        if (l + 160u < hd) { dot = dot + q5 * k_cache[kb + l + 160u]; }
        if (l + 192u < hd) { dot = dot + q6 * k_cache[kb + l + 192u]; }
        if (l + 224u < hd) { dot = dot + q7 * k_cache[kb + l + 224u]; }
        let score = wg_reduce_32(dot, l, sg_id, sg_lane, n_sg) * scale;
        let m_new = max(m_max, score);
        let alpha = exp(m_max - m_new);
        let pw = exp(score - m_new);
        l_den = l_den * alpha + pw;
        m_max = m_new;
        if (l < hd) { acc0 = acc0 * alpha + pw * v_cache[kb + l]; }
        if (l + 32u < hd) { acc1 = acc1 * alpha + pw * v_cache[kb + l + 32u]; }
        if (l + 64u < hd) { acc2 = acc2 * alpha + pw * v_cache[kb + l + 64u]; }
        if (l + 96u < hd) { acc3 = acc3 * alpha + pw * v_cache[kb + l + 96u]; }
        if (l + 128u < hd) { acc4 = acc4 * alpha + pw * v_cache[kb + l + 128u]; }
        if (l + 160u < hd) { acc5 = acc5 * alpha + pw * v_cache[kb + l + 160u]; }
        if (l + 192u < hd) { acc6 = acc6 * alpha + pw * v_cache[kb + l + 192u]; }
        if (l + 224u < hd) { acc7 = acc7 * alpha + pw * v_cache[kb + l + 224u]; }
    }

    let inv_den = 1.0 / max(l_den, 1e-20);
    let qg_base = qw_base + dims.n_heads * hd + h * hd;
    let out_base = co_base + h * hd;
    if (l < hd) {
        var val = acc0 * inv_den;
        if (dims.gated_q != 0u) { val = val * (1.0 / (1.0 + exp(-q_work[qg_base + l]))); }
        ctx_out[out_base + l] = val;
    }
    if (l + 32u < hd) {
        var val = acc1 * inv_den;
        if (dims.gated_q != 0u) { val = val * (1.0 / (1.0 + exp(-q_work[qg_base + l + 32u]))); }
        ctx_out[out_base + l + 32u] = val;
    }
    if (l + 64u < hd) {
        var val = acc2 * inv_den;
        if (dims.gated_q != 0u) { val = val * (1.0 / (1.0 + exp(-q_work[qg_base + l + 64u]))); }
        ctx_out[out_base + l + 64u] = val;
    }
    if (l + 96u < hd) {
        var val = acc3 * inv_den;
        if (dims.gated_q != 0u) { val = val * (1.0 / (1.0 + exp(-q_work[qg_base + l + 96u]))); }
        ctx_out[out_base + l + 96u] = val;
    }
    if (l + 128u < hd) {
        var val = acc4 * inv_den;
        if (dims.gated_q != 0u) { val = val * (1.0 / (1.0 + exp(-q_work[qg_base + l + 128u]))); }
        ctx_out[out_base + l + 128u] = val;
    }
    if (l + 160u < hd) {
        var val = acc5 * inv_den;
        if (dims.gated_q != 0u) { val = val * (1.0 / (1.0 + exp(-q_work[qg_base + l + 160u]))); }
        ctx_out[out_base + l + 160u] = val;
    }
    if (l + 192u < hd) {
        var val = acc6 * inv_den;
        if (dims.gated_q != 0u) { val = val * (1.0 / (1.0 + exp(-q_work[qg_base + l + 192u]))); }
        ctx_out[out_base + l + 192u] = val;
    }
    if (l + 224u < hd) {
        var val = acc7 * inv_den;
        if (dims.gated_q != 0u) { val = val * (1.0 / (1.0 + exp(-q_work[qg_base + l + 224u]))); }
        ctx_out[out_base + l + 224u] = val;
    }
}
"#
    )
}

fn build_full_attn_gqa_splitk_p1_wgsl(has_sg: bool) -> String {
    let (hdr, red_decl, main_sig) = full_attn_wg_reduce_32_decl(has_sg);
    format!(
        "{hdr}\n{red_decl}\nstruct FullAttnDims {{\n    n_heads: u32,\n    n_kv_heads: u32,\n    head_dim: u32,\n    rope_dim: u32,\n    pos: u32,\n    kv_seq_len: u32,\n    gated_q: u32,\n    flags: u32,\n    eps_bits: u32,\n    freq_base_bits: u32,\n    _p0: u32,\n    _p1: u32,\n    _p2: u32,\n    _p3: u32,\n    _p4: u32,\n    _p5: u32,\n}};\n\n@group(0) @binding(0) var<uniform> dims: FullAttnDims;\n@group(0) @binding(1) var<storage, read> q_work: array<f32>;\n@group(0) @binding(2) var<storage, read> k_cache: array<f32>;\n@group(0) @binding(3) var<storage, read> v_cache: array<f32>;\n@group(0) @binding(4) var<storage, read_write> splitk_out: array<f32>;\n\n@compute @workgroup_size(32, 1, 1)\n{main_sig}\n{}",
        r#"
    let h = wid.x;
    let sp = wid.y;
    let l = lid.x;
    let hd = dims.head_dim;
    let n_splits = clamp(dims.kv_seq_len / 8u, 1u, 32u);
    if (h >= dims.n_heads || sp >= n_splits) {
        return;
    }
    let out_base = (h * n_splits + sp) * (2u + hd);
    let t_start = (sp * dims.kv_seq_len) / n_splits;
    let t_end = ((sp + 1u) * dims.kv_seq_len) / n_splits;
    if (t_start >= t_end) {
        if (l == 0u) {
            splitk_out[out_base] = -1e30;
            splitk_out[out_base + 1u] = 0.0;
        }
        return;
    }
    let q_base = h * hd;
    let q0 = select(0.0, q_work[q_base + l], l < hd);
    let q1 = select(0.0, q_work[q_base + l + 32u], l + 32u < hd);
    let q2 = select(0.0, q_work[q_base + l + 64u], l + 64u < hd);
    let q3 = select(0.0, q_work[q_base + l + 96u], l + 96u < hd);
    let q4 = select(0.0, q_work[q_base + l + 128u], l + 128u < hd);
    let q5 = select(0.0, q_work[q_base + l + 160u], l + 160u < hd);
    let q6 = select(0.0, q_work[q_base + l + 192u], l + 192u < hd);
    let q7 = select(0.0, q_work[q_base + l + 224u], l + 224u < hd);

    let gqa_group = max(dims.n_heads / max(dims.n_kv_heads, 1u), 1u);
    let kv_h = h / gqa_group;
    let kv_stride = dims.n_kv_heads * hd;
    let scale = 1.0 / sqrt(f32(hd));

    var m_max: f32 = -1e30;
    var l_den: f32 = 0.0;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    var acc4: f32 = 0.0;
    var acc5: f32 = 0.0;
    var acc6: f32 = 0.0;
    var acc7: f32 = 0.0;

    for (var t: u32 = t_start; t < t_end; t = t + 1u) {
        let kb = t * kv_stride + kv_h * hd;
        var dot: f32 = 0.0;
        if (l < hd) { dot = dot + q0 * k_cache[kb + l]; }
        if (l + 32u < hd) { dot = dot + q1 * k_cache[kb + l + 32u]; }
        if (l + 64u < hd) { dot = dot + q2 * k_cache[kb + l + 64u]; }
        if (l + 96u < hd) { dot = dot + q3 * k_cache[kb + l + 96u]; }
        if (l + 128u < hd) { dot = dot + q4 * k_cache[kb + l + 128u]; }
        if (l + 160u < hd) { dot = dot + q5 * k_cache[kb + l + 160u]; }
        if (l + 192u < hd) { dot = dot + q6 * k_cache[kb + l + 192u]; }
        if (l + 224u < hd) { dot = dot + q7 * k_cache[kb + l + 224u]; }
        let score = wg_reduce_32(dot, l, sg_id, sg_lane, n_sg) * scale;
        let m_new = max(m_max, score);
        let alpha = exp(m_max - m_new);
        let pw = exp(score - m_new);
        l_den = l_den * alpha + pw;
        m_max = m_new;
        if (l < hd) { acc0 = acc0 * alpha + pw * v_cache[kb + l]; }
        if (l + 32u < hd) { acc1 = acc1 * alpha + pw * v_cache[kb + l + 32u]; }
        if (l + 64u < hd) { acc2 = acc2 * alpha + pw * v_cache[kb + l + 64u]; }
        if (l + 96u < hd) { acc3 = acc3 * alpha + pw * v_cache[kb + l + 96u]; }
        if (l + 128u < hd) { acc4 = acc4 * alpha + pw * v_cache[kb + l + 128u]; }
        if (l + 160u < hd) { acc5 = acc5 * alpha + pw * v_cache[kb + l + 160u]; }
        if (l + 192u < hd) { acc6 = acc6 * alpha + pw * v_cache[kb + l + 192u]; }
        if (l + 224u < hd) { acc7 = acc7 * alpha + pw * v_cache[kb + l + 224u]; }
    }

    if (l == 0u) {
        splitk_out[out_base] = m_max;
        splitk_out[out_base + 1u] = l_den;
    }
    let ab = out_base + 2u;
    if (l < hd) { splitk_out[ab + l] = acc0; }
    if (l + 32u < hd) { splitk_out[ab + l + 32u] = acc1; }
    if (l + 64u < hd) { splitk_out[ab + l + 64u] = acc2; }
    if (l + 96u < hd) { splitk_out[ab + l + 96u] = acc3; }
    if (l + 128u < hd) { splitk_out[ab + l + 128u] = acc4; }
    if (l + 160u < hd) { splitk_out[ab + l + 160u] = acc5; }
    if (l + 192u < hd) { splitk_out[ab + l + 192u] = acc6; }
    if (l + 224u < hd) { splitk_out[ab + l + 224u] = acc7; }
}
"#
    )
}

fn build_full_attn_gqa_splitk_p2_wgsl() -> &'static str {
    r#"
struct FullAttnDims {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rope_dim: u32,
    pos: u32,
    kv_seq_len: u32,
    gated_q: u32,
    flags: u32,
    eps_bits: u32,
    freq_base_bits: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
    _p5: u32,
};

@group(0) @binding(0) var<uniform> dims: FullAttnDims;
@group(0) @binding(1) var<storage, read> q_work: array<f32>;
@group(0) @binding(2) var<storage, read> splitk_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> ctx_out: array<f32>;

@compute @workgroup_size(32, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wid.x;
    let l = lid.x;
    let hd = dims.head_dim;
    if (h >= dims.n_heads) {
        return;
    }
    let n_splits = clamp(dims.kv_seq_len / 8u, 1u, 32u);
    var m_max: f32 = -1e30;
    var l_den: f32 = 0.0;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    var acc4: f32 = 0.0;
    var acc5: f32 = 0.0;
    var acc6: f32 = 0.0;
    var acc7: f32 = 0.0;

    for (var sp: u32 = 0u; sp < n_splits; sp = sp + 1u) {
        let in_base = (h * n_splits + sp) * (2u + hd);
        let l_s = splitk_in[in_base + 1u];
        if (l_s > 0.0) {
            let m_s = splitk_in[in_base];
            let m_new = max(m_max, m_s);
            let alpha = select(0.0, exp(m_max - m_new), l_den > 0.0);
            let beta = exp(m_s - m_new);
            l_den = l_den * alpha + l_s * beta;
            m_max = m_new;
            let ab = in_base + 2u;
            if (l < hd) { acc0 = acc0 * alpha + beta * splitk_in[ab + l]; }
            if (l + 32u < hd) { acc1 = acc1 * alpha + beta * splitk_in[ab + l + 32u]; }
            if (l + 64u < hd) { acc2 = acc2 * alpha + beta * splitk_in[ab + l + 64u]; }
            if (l + 96u < hd) { acc3 = acc3 * alpha + beta * splitk_in[ab + l + 96u]; }
            if (l + 128u < hd) { acc4 = acc4 * alpha + beta * splitk_in[ab + l + 128u]; }
            if (l + 160u < hd) { acc5 = acc5 * alpha + beta * splitk_in[ab + l + 160u]; }
            if (l + 192u < hd) { acc6 = acc6 * alpha + beta * splitk_in[ab + l + 192u]; }
            if (l + 224u < hd) { acc7 = acc7 * alpha + beta * splitk_in[ab + l + 224u]; }
        }
    }

    let inv_den = 1.0 / max(l_den, 1e-20);
    let qg_base = dims.n_heads * hd + h * hd;
    let out_base = h * hd;
    if (l < hd) {
        var val = acc0 * inv_den;
        if (dims.gated_q != 0u) { val = val * (1.0 / (1.0 + exp(-q_work[qg_base + l]))); }
        ctx_out[out_base + l] = val;
    }
    if (l + 32u < hd) {
        var val = acc1 * inv_den;
        if (dims.gated_q != 0u) { val = val * (1.0 / (1.0 + exp(-q_work[qg_base + l + 32u]))); }
        ctx_out[out_base + l + 32u] = val;
    }
    if (l + 64u < hd) {
        var val = acc2 * inv_den;
        if (dims.gated_q != 0u) { val = val * (1.0 / (1.0 + exp(-q_work[qg_base + l + 64u]))); }
        ctx_out[out_base + l + 64u] = val;
    }
    if (l + 96u < hd) {
        var val = acc3 * inv_den;
        if (dims.gated_q != 0u) { val = val * (1.0 / (1.0 + exp(-q_work[qg_base + l + 96u]))); }
        ctx_out[out_base + l + 96u] = val;
    }
    if (l + 128u < hd) {
        var val = acc4 * inv_den;
        if (dims.gated_q != 0u) { val = val * (1.0 / (1.0 + exp(-q_work[qg_base + l + 128u]))); }
        ctx_out[out_base + l + 128u] = val;
    }
    if (l + 160u < hd) {
        var val = acc5 * inv_den;
        if (dims.gated_q != 0u) { val = val * (1.0 / (1.0 + exp(-q_work[qg_base + l + 160u]))); }
        ctx_out[out_base + l + 160u] = val;
    }
    if (l + 192u < hd) {
        var val = acc6 * inv_den;
        if (dims.gated_q != 0u) { val = val * (1.0 / (1.0 + exp(-q_work[qg_base + l + 192u]))); }
        ctx_out[out_base + l + 192u] = val;
    }
    if (l + 224u < hd) {
        var val = acc7 * inv_den;
        if (dims.gated_q != 0u) { val = val * (1.0 / (1.0 + exp(-q_work[qg_base + l + 224u]))); }
        ctx_out[out_base + l + 224u] = val;
    }
}
"#
}

fn build_full_attn_gqa_wgsl(has_sg: bool) -> String {
    build_full_attn_gqa_wgsl_ex(has_sg, false)
}

fn wrap_fused_gu_wgsl(has_sg: bool, slab_mode: u8, extra_helpers: &str, init_vars: &str, blk_accum: &str) -> String {
    let hdr = sg_header(has_sg);
    let shared_prefix = match slab_mode {
        2 => r#"
struct GemvDims {
    rows: u32,
    k: u32,
    blocks_per_row: u32,
    _pad: u32,
};
@group(0) @binding(0) var<uniform> dims: GemvDims;
@group(0) @binding(1) var<storage, read> x_vec: array<f32>;
@group(0) @binding(2) var<storage, read_write> act_out: array<f32>;
@group(0) @binding(3) var<storage, read> slot_offs: array<vec4<u32>>;
@group(1) @binding(0) var<storage, read> g0: array<u32>;
@group(1) @binding(1) var<storage, read> g1: array<u32>;
@group(1) @binding(2) var<storage, read> g2: array<u32>;
@group(1) @binding(3) var<storage, read> u0: array<u32>;
@group(1) @binding(4) var<storage, read> u1: array<u32>;
@group(1) @binding(5) var<storage, read> u2: array<u32>;

fn rg_w(bank: u32, idx: u32) -> u32 {
    if (bank == 0u) { return g0[idx]; }
    if (bank == 1u) { return g1[idx]; }
    return g2[idx];
}
fn ru_w(bank: u32, idx: u32) -> u32 {
    if (bank == 0u) { return u0[idx]; }
    if (bank == 1u) { return u1[idx]; }
    return u2[idx];
}

fn half_to_f32(bits: u32) -> f32 {
    let sign = (bits & 0x8000u) << 16u;
    let exp = (bits >> 10u) & 0x1Fu;
    let mant = bits & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) { return bitcast<f32>(sign); }
        return bitcast<f32>(sign | (113u << 23u)) * f32(mant) * 0.0009765625;
    }
    if (exp == 31u) { return bitcast<f32>(sign | 0x7F800000u | (mant << 13u)); }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}
"#,
        _ => r#"
struct GemvDims {
    rows: u32,
    k: u32,
    blocks_per_row: u32,
    _pad: u32,
};
@group(0) @binding(0) var<uniform> dims: GemvDims;
@group(0) @binding(1) var<storage, read> q_gate: array<u32>;
@group(0) @binding(2) var<storage, read> q_up: array<u32>;
@group(0) @binding(3) var<storage, read> x_vec: array<f32>;
@group(0) @binding(4) var<storage, read_write> act_out: array<f32>;

fn rg_w(bank: u32, idx: u32) -> u32 { return q_gate[idx]; }
fn ru_w(bank: u32, idx: u32) -> u32 { return q_up[idx]; }

fn half_to_f32(bits: u32) -> f32 {
    let sign = (bits & 0x8000u) << 16u;
    let exp = (bits >> 10u) & 0x1Fu;
    let mant = bits & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) { return bitcast<f32>(sign); }
        return bitcast<f32>(sign | (113u << 23u)) * f32(mant) * 0.0009765625;
    }
    if (exp == 31u) { return bitcast<f32>(sign | 0x7F800000u | (mant << 13u)); }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}
"#,
    };
    let slot_bind = if slab_mode == 1 {
        "@group(0) @binding(5) var<uniform> slot_offs: array<vec4<u32>, 16>;\n"
    } else {
        ""
    };
    let slot_init = match slab_mode {
        1 => "    let sl_gu = slot_offs[wid.z];\n    let bank = 0u;\n    let g_off = sl_gu.x;\n    let u_off = sl_gu.y;\n    let x_tok_off = 0u;\n    let out_base = sl_gu.z * dims._pad;\n",
        2 => "    let sl_gu = slot_offs[wid.z];\n    let bank = sl_gu.x;\n    let g_off = sl_gu.y;\n    let u_off = sl_gu.z;\n    let x_tok_off = (sl_gu.w >> 16u) * dims.k;\n    let out_base = (sl_gu.w & 0xFFFFu) * dims._pad;\n",
        _ => "    let bank = 0u;\n    let g_off = 0u;\n    let u_off = 0u;\n    let x_tok_off = 0u;\n    let out_base = 0u;\n",
    };
    let sg_decls = if has_sg {
        ""
    } else {
        "var<workgroup> wg_g: array<f32, 32>;\nvar<workgroup> wg_u: array<f32, 32>;\n"
    };
    let reduce = if has_sg {
        r#"
    let sg_g = subgroupAdd(ag);
    let sg_u = subgroupAdd(au);
    if (l == 0u && row < dims.rows) {
        act_out[out_base + row] = (sg_g / (1.0 + exp(-sg_g))) * sg_u;
    }
"#
    } else {
        r#"
    wg_g[l] = ag; wg_u[l] = au; workgroupBarrier();
    for (var s: u32 = 16u; s > 0u; s = s >> 1u) {
        if (l < s) { wg_g[l] += wg_g[l + s]; wg_u[l] += wg_u[l + s]; }
        workgroupBarrier();
    }
    if (l == 0u && row < dims.rows) { act_out[out_base + row] = (wg_g[0] / (1.0 + exp(-wg_g[0]))) * wg_u[0]; }
"#
    };
    format!(
        "{hdr}{shared_prefix}{slot_bind}{extra_helpers}\n{sg_decls}@compute @workgroup_size(32, 1, 1)\nfn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n    let row = wid.x + wid.y * 65535u;\n    let l = lid.x;\n{slot_init}{init_vars}\n    var ag: f32 = 0.0;\n    var au: f32 = 0.0;\n    if (row < dims.rows) {{\n{blk_accum}\n    }}\n{reduce}\n}}\n"
    )
}

fn build_fused_gu_q4k_gemv_ex(has_sg: bool, slab_mode: u8) -> String {
    let helpers = r#"
fn sc_byte(w0: u32, w1: u32, w2: u32, idx: u32) -> u32 {
    let w = select(select(w2, w1, idx < 8u), w0, idx < 4u);
    return (w >> ((idx & 3u) * 8u)) & 0xFFu;
}
fn get_scale_min_k4_w(w0: u32, w1: u32, w2: u32, j: u32) -> vec2<f32> {
    if (j < 4u) {
        return vec2<f32>(f32(sc_byte(w0, w1, w2, j) & 63u), f32(sc_byte(w0, w1, w2, j + 4u) & 63u));
    }
    let b_hi = sc_byte(w0, w1, w2, j + 4u);
    let b_lo1 = sc_byte(w0, w1, w2, j - 4u);
    let b_lo2 = sc_byte(w0, w1, w2, j);
    return vec2<f32>(f32((b_hi & 0x0Fu) | ((b_lo1 >> 6u) << 4u)), f32((b_hi >> 4u) | ((b_lo2 >> 6u) << 4u)));
}
"#;
    let init = "    let c = l >> 3u; let l8 = l & 7u; let is = c * 2u;";
    let accum = r#"
        let row_w = row * dims.blocks_per_row * 36u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let b_rel = row_w + b * 36u;
            let bog = g_off + b_rel;
            let bou = u_off + b_rel;
            let xb = x_tok_off + b * 256u + c * 64u + (l8 << 2u);
            let xv0 = vec4<f32>(x_vec[xb], x_vec[xb + 1u], x_vec[xb + 2u], x_vec[xb + 3u]);
            let xv1 = vec4<f32>(x_vec[xb + 32u], x_vec[xb + 33u], x_vec[xb + 34u], x_vec[xb + 35u]);

            let dmg = rg_w(bank, bog);
            let dg = half_to_f32(dmg & 0xFFFFu); let dming = half_to_f32(dmg >> 16u);
            let w0g = rg_w(bank, bog + 1u); let w1g = rg_w(bank, bog + 2u); let w2g = rg_w(bank, bog + 3u);
            let sm0g = get_scale_min_k4_w(w0g, w1g, w2g, is); let sm1g = get_scale_min_k4_w(w0g, w1g, w2g, is + 1u);
            let qvg = rg_w(bank, bog + 4u + l);
            let dg0 = dg * sm0g.x; let mg0 = dming * sm0g.y; let dg1 = dg * sm1g.x; let mg1 = dming * sm1g.y;
            let wg0 = vec4<f32>(dg0 * f32(qvg & 0x0Fu) - mg0, dg0 * f32((qvg >> 8u) & 0x0Fu) - mg0, dg0 * f32((qvg >> 16u) & 0x0Fu) - mg0, dg0 * f32((qvg >> 24u) & 0x0Fu) - mg0);
            let wg1 = vec4<f32>(dg1 * f32((qvg >> 4u) & 0x0Fu) - mg1, dg1 * f32((qvg >> 12u) & 0x0Fu) - mg1, dg1 * f32((qvg >> 20u) & 0x0Fu) - mg1, dg1 * f32((qvg >> 28u) & 0x0Fu) - mg1);
            ag = ag + dot(wg0, xv0) + dot(wg1, xv1);

            let dmu = ru_w(bank, bou);
            let du = half_to_f32(dmu & 0xFFFFu); let dminu = half_to_f32(dmu >> 16u);
            let w0u = ru_w(bank, bou + 1u); let w1u = ru_w(bank, bou + 2u); let w2u = ru_w(bank, bou + 3u);
            let sm0u = get_scale_min_k4_w(w0u, w1u, w2u, is); let sm1u = get_scale_min_k4_w(w0u, w1u, w2u, is + 1u);
            let qvu = ru_w(bank, bou + 4u + l);
            let du0 = du * sm0u.x; let mu0 = dminu * sm0u.y; let du1 = du * sm1u.x; let mu1 = dminu * sm1u.y;
            let wu0 = vec4<f32>(du0 * f32(qvu & 0x0Fu) - mu0, du0 * f32((qvu >> 8u) & 0x0Fu) - mu0, du0 * f32((qvu >> 16u) & 0x0Fu) - mu0, du0 * f32((qvu >> 24u) & 0x0Fu) - mu0);
            let wu1 = vec4<f32>(du1 * f32((qvu >> 4u) & 0x0Fu) - mu1, du1 * f32((qvu >> 12u) & 0x0Fu) - mu1, du1 * f32((qvu >> 20u) & 0x0Fu) - mu1, du1 * f32((qvu >> 28u) & 0x0Fu) - mu1);
            au = au + dot(wu0, xv0) + dot(wu1, xv1);
        }
"#;
    wrap_fused_gu_wgsl(has_sg, slab_mode, helpers, init, accum)
}

fn build_fused_gu_q4k_gemv_wgsl(has_sg: bool) -> String {
    build_fused_gu_q4k_gemv_ex(has_sg, 0)
}

fn build_slab_gu_q4k_gemv_wgsl(has_sg: bool) -> String {
    build_fused_gu_q4k_gemv_ex(has_sg, 1)
}

fn build_slab3_gu_q4k_gemv_wgsl(has_sg: bool) -> String {
    build_fused_gu_q4k_gemv_ex(has_sg, 2)
}

fn build_fused_gu_iq4xs_gemv_ex(has_sg: bool, slab_mode: u8) -> String {
    let init = "    let sub_id = l >> 4u; let j = l & 15u;";
    let accum = r#"
        let row_w = row * dims.blocks_per_row * 34u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let b_rel = row_w + b * 34u;
            let bg_w = g_off + b_rel;
            let bu_w = u_off + b_rel;
            let hg = rg_w(bank, bg_w);
            let dg = half_to_f32(hg & 0xFFFFu); let shg = hg >> 16u; let sc_lg = rg_w(bank, bg_w + 1u);
            let hu = ru_w(bank, bu_w);
            let du = half_to_f32(hu & 0xFFFFu); let shu = hu >> 16u; let sc_lu = ru_w(bank, bu_w + 1u);
            let x_base = x_tok_off + b * 256u;
            for (var p: u32 = 0u; p < 4u; p = p + 1u) {
                let ib = p * 2u + sub_id;
                let x0 = x_base + ib * 32u + j;
                let xv0 = x_vec[x0];
                let xv1 = x_vec[x0 + 16u];

                let slg = (sc_lg >> ((ib >> 1u) * 8u)) & 0xFFu;
                let lsg = ((slg >> (4u * (ib & 1u))) & 0x0Fu) | (((shg >> (2u * ib)) & 3u) << 4u);
                let dlg = dg * f32(i32(lsg) - 32);
                let qvg = (rg_w(bank, bg_w + 2u + ib * 4u + (j >> 2u)) >> ((j & 3u) * 8u)) & 0xFFu;
                ag = ag + (dlg * iq4nl_val(qvg & 0x0Fu)) * xv0 + (dlg * iq4nl_val(qvg >> 4u)) * xv1;

                let slu = (sc_lu >> ((ib >> 1u) * 8u)) & 0xFFu;
                let lsu = ((slu >> (4u * (ib & 1u))) & 0x0Fu) | (((shu >> (2u * ib)) & 3u) << 4u);
                let dlu = du * f32(i32(lsu) - 32);
                let qvu = (ru_w(bank, bu_w + 2u + ib * 4u + (j >> 2u)) >> ((j & 3u) * 8u)) & 0xFFu;
                au = au + (dlu * iq4nl_val(qvu & 0x0Fu)) * xv0 + (dlu * iq4nl_val(qvu >> 4u)) * xv1;
            }
        }
"#;
    wrap_fused_gu_wgsl(has_sg, slab_mode, WGSL_IQ4NL_HELPERS, init, accum)
}

fn build_fused_gu_iq4xs_gemv_wgsl(has_sg: bool) -> String {
    build_fused_gu_iq4xs_gemv_ex(has_sg, 0)
}

fn build_slab_gu_iq4xs_gemv_wgsl(has_sg: bool) -> String {
    build_fused_gu_iq4xs_gemv_ex(has_sg, 1)
}

fn build_slab3_gu_iq4xs_gemv_wgsl(has_sg: bool) -> String {
    build_fused_gu_iq4xs_gemv_ex(has_sg, 2)
}

fn build_fused_gu_q8_gemv_wgsl(has_sg: bool) -> String {
    let helpers = r#"
fn q8_scale_g(bo: u32) -> f32 {
    return half_to_f32((q_gate[bo >> 2u] >> ((bo & 2u) * 8u)) & 0xFFFFu);
}
fn q8_scale_u(bo: u32) -> f32 {
    return half_to_f32((q_up[bo >> 2u] >> ((bo & 2u) * 8u)) & 0xFFFFu);
}
fn q8_val_g(idx: u32) -> f32 {
    let b = (q_gate[idx >> 2u] >> ((idx & 3u) * 8u)) & 0xFFu;
    return f32(i32(b << 24u) >> 24u);
}
fn q8_val_u(idx: u32) -> f32 {
    let b = (q_up[idx >> 2u] >> ((idx & 3u) * 8u)) & 0xFFu;
    return f32(i32(b << 24u) >> 24u);
}
"#;
    let accum = r#"
        let row_byte = row * dims.blocks_per_row * 34u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let bo = row_byte + b * 34u;
            let x_val = x_vec[b * 32u + l];
            ag = ag + q8_scale_g(bo) * q8_val_g(bo + 2u + l) * x_val;
            au = au + q8_scale_u(bo) * q8_val_u(bo + 2u + l) * x_val;
        }
"#;
    wrap_fused_gu_wgsl(has_sg, 0, helpers, "", accum)
}

fn build_gemm_q5k_wgsl() -> String {
    format!(
        "{WGSL_BIT_HELPERS}\n{WGSL_GEMM_HELPERS}\n{}",
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let l = lid.x;
    let t_base = wid.z * 16u;
    let m_eff = select(0u, min(16u, batch.m - t_base), batch.m > t_base);
    let k = dims.k;
    let o0 = select(0u, t_base * k, 0u < m_eff);
    let o1 = select(0u, (t_base + 1u) * k, 1u < m_eff);
    let o2 = select(0u, (t_base + 2u) * k, 2u < m_eff);
    let o3 = select(0u, (t_base + 3u) * k, 3u < m_eff);
    let o4 = select(0u, (t_base + 4u) * k, 4u < m_eff);
    let o5 = select(0u, (t_base + 5u) * k, 5u < m_eff);
    let o6 = select(0u, (t_base + 6u) * k, 6u < m_eff);
    let o7 = select(0u, (t_base + 7u) * k, 7u < m_eff);
    let o8 = select(0u, (t_base + 8u) * k, 8u < m_eff);
    let o9 = select(0u, (t_base + 9u) * k, 9u < m_eff);
    let o10 = select(0u, (t_base + 10u) * k, 10u < m_eff);
    let o11 = select(0u, (t_base + 11u) * k, 11u < m_eff);
    let o12 = select(0u, (t_base + 12u) * k, 12u < m_eff);
    let o13 = select(0u, (t_base + 13u) * k, 13u < m_eff);
    let o14 = select(0u, (t_base + 14u) * k, 14u < m_eff);
    let o15 = select(0u, (t_base + 15u) * k, 15u < m_eff);
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var a8: f32 = 0.0; var a9: f32 = 0.0; var a10: f32 = 0.0; var a11: f32 = 0.0;
    var a12: f32 = 0.0; var a13: f32 = 0.0; var a14: f32 = 0.0; var a15: f32 = 0.0;
    if (row < dims.rows && m_eff > 0u) {
        let row_byte_base = row * dims.blocks_per_row * 176u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let blk_off = row_byte_base + b * 176u;
            let d = half_to_f32(read_u8(blk_off) | (read_u8(blk_off + 1u) << 8u));
            let dmin = half_to_f32(read_u8(blk_off + 2u) | (read_u8(blk_off + 3u) << 8u));
            let sc_off = blk_off + 4u;
            let qh = read_u8(blk_off + 16u + l);
            let qs_off = blk_off + 48u;
            let x_base = b * 256u;
            for (var c: u32 = 0u; c < 4u; c = c + 1u) {
                let is = c * 2u;
                let sm0 = get_scale_min_k4(sc_off, is);
                let sm1 = get_scale_min_k4(sc_off, is + 1u);
                let qv = read_u8(qs_off + c * 32u + l);
                let h0 = select(0.0, 16.0, (qh & (1u << (c * 2u))) != 0u);
                let h1 = select(0.0, 16.0, (qh & (2u << (c * 2u))) != 0u);
                let w0 = (d * sm0.x) * (f32(qv & 0x0Fu) + h0) - (dmin * sm0.y);
                let w1 = (d * sm1.x) * (f32(qv >> 4u) + h1) - (dmin * sm1.y);
                let c0 = x_base + c * 64u + l;
                let c1 = c0 + 32u;
                a0 += w0 * x_vec[o0 + c0] + w1 * x_vec[o0 + c1];
                a1 += w0 * x_vec[o1 + c0] + w1 * x_vec[o1 + c1];
                a2 += w0 * x_vec[o2 + c0] + w1 * x_vec[o2 + c1];
                a3 += w0 * x_vec[o3 + c0] + w1 * x_vec[o3 + c1];
                a4 += w0 * x_vec[o4 + c0] + w1 * x_vec[o4 + c1];
                a5 += w0 * x_vec[o5 + c0] + w1 * x_vec[o5 + c1];
                a6 += w0 * x_vec[o6 + c0] + w1 * x_vec[o6 + c1];
                a7 += w0 * x_vec[o7 + c0] + w1 * x_vec[o7 + c1];
                a8 += w0 * x_vec[o8 + c0] + w1 * x_vec[o8 + c1];
                a9 += w0 * x_vec[o9 + c0] + w1 * x_vec[o9 + c1];
                a10 += w0 * x_vec[o10 + c0] + w1 * x_vec[o10 + c1];
                a11 += w0 * x_vec[o11 + c0] + w1 * x_vec[o11 + c1];
                a12 += w0 * x_vec[o12 + c0] + w1 * x_vec[o12 + c1];
                a13 += w0 * x_vec[o13 + c0] + w1 * x_vec[o13 + c1];
                a14 += w0 * x_vec[o14 + c0] + w1 * x_vec[o14 + c1];
                a15 += w0 * x_vec[o15 + c0] + w1 * x_vec[o15 + c1];
            }
        }
    }
    wg_gemm[0u * 33u + l] = a0; wg_gemm[1u * 33u + l] = a1;
    wg_gemm[2u * 33u + l] = a2; wg_gemm[3u * 33u + l] = a3;
    wg_gemm[4u * 33u + l] = a4; wg_gemm[5u * 33u + l] = a5;
    wg_gemm[6u * 33u + l] = a6; wg_gemm[7u * 33u + l] = a7;
    wg_gemm[8u * 33u + l] = a8; wg_gemm[9u * 33u + l] = a9;
    wg_gemm[10u * 33u + l] = a10; wg_gemm[11u * 33u + l] = a11;
    wg_gemm[12u * 33u + l] = a12; wg_gemm[13u * 33u + l] = a13;
    wg_gemm[14u * 33u + l] = a14; wg_gemm[15u * 33u + l] = a15;
    finish_gemm_reduce(row, l, t_base, m_eff);
}
"#
    )
}

fn build_gemm_iq4xs_wgsl() -> String {
    format!(
        "{WGSL_BIT_HELPERS}\n{WGSL_GEMM_HELPERS}\n{}",
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let l = lid.x;
    let sub_id = l >> 4u;
    let j = l & 15u;
    let t_base = wid.z * 16u;
    let m_eff = select(0u, min(16u, batch.m - t_base), batch.m > t_base);
    let k = dims.k;
    let o0 = select(0u, t_base * k, 0u < m_eff);
    let o1 = select(0u, (t_base + 1u) * k, 1u < m_eff);
    let o2 = select(0u, (t_base + 2u) * k, 2u < m_eff);
    let o3 = select(0u, (t_base + 3u) * k, 3u < m_eff);
    let o4 = select(0u, (t_base + 4u) * k, 4u < m_eff);
    let o5 = select(0u, (t_base + 5u) * k, 5u < m_eff);
    let o6 = select(0u, (t_base + 6u) * k, 6u < m_eff);
    let o7 = select(0u, (t_base + 7u) * k, 7u < m_eff);
    let o8 = select(0u, (t_base + 8u) * k, 8u < m_eff);
    let o9 = select(0u, (t_base + 9u) * k, 9u < m_eff);
    let o10 = select(0u, (t_base + 10u) * k, 10u < m_eff);
    let o11 = select(0u, (t_base + 11u) * k, 11u < m_eff);
    let o12 = select(0u, (t_base + 12u) * k, 12u < m_eff);
    let o13 = select(0u, (t_base + 13u) * k, 13u < m_eff);
    let o14 = select(0u, (t_base + 14u) * k, 14u < m_eff);
    let o15 = select(0u, (t_base + 15u) * k, 15u < m_eff);
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var a8: f32 = 0.0; var a9: f32 = 0.0; var a10: f32 = 0.0; var a11: f32 = 0.0;
    var a12: f32 = 0.0; var a13: f32 = 0.0; var a14: f32 = 0.0; var a15: f32 = 0.0;
    if (row < dims.rows && m_eff > 0u) {
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let blk_w = (row * dims.blocks_per_row + b) * 34u;
            let w0_hdr = q_words[blk_w];
            let d = half_to_f32(w0_hdr & 0xFFFFu);
            let scales_h = w0_hdr >> 16u;
            let sc_lo_w = q_words[blk_w + 1u];
            let x_base = b * 256u;
            for (var p: u32 = 0u; p < 4u; p = p + 1u) {
                let ib = p * 2u + sub_id;
                let sl = (sc_lo_w >> ((ib >> 1u) * 8u)) & 0xFFu;
                let ls = ((sl >> (4u * (ib & 1u))) & 0x0Fu) | (((scales_h >> (2u * ib)) & 3u) << 4u);
                let dl = d * f32(i32(ls) - 32);
                let qw = q_words[blk_w + 2u + ib * 4u + (j >> 2u)];
                let qv = (qw >> ((j & 3u) * 8u)) & 0xFFu;
                let w0 = dl * iq4nl_val(qv & 0x0Fu);
                let w1 = dl * iq4nl_val(qv >> 4u);
                let x0 = x_base + ib * 32u + j;
                let x1 = x0 + 16u;
                a0 += w0 * x_vec[o0 + x0] + w1 * x_vec[o0 + x1];
                a1 += w0 * x_vec[o1 + x0] + w1 * x_vec[o1 + x1];
                a2 += w0 * x_vec[o2 + x0] + w1 * x_vec[o2 + x1];
                a3 += w0 * x_vec[o3 + x0] + w1 * x_vec[o3 + x1];
                a4 += w0 * x_vec[o4 + x0] + w1 * x_vec[o4 + x1];
                a5 += w0 * x_vec[o5 + x0] + w1 * x_vec[o5 + x1];
                a6 += w0 * x_vec[o6 + x0] + w1 * x_vec[o6 + x1];
                a7 += w0 * x_vec[o7 + x0] + w1 * x_vec[o7 + x1];
                a8 += w0 * x_vec[o8 + x0] + w1 * x_vec[o8 + x1];
                a9 += w0 * x_vec[o9 + x0] + w1 * x_vec[o9 + x1];
                a10 += w0 * x_vec[o10 + x0] + w1 * x_vec[o10 + x1];
                a11 += w0 * x_vec[o11 + x0] + w1 * x_vec[o11 + x1];
                a12 += w0 * x_vec[o12 + x0] + w1 * x_vec[o12 + x1];
                a13 += w0 * x_vec[o13 + x0] + w1 * x_vec[o13 + x1];
                a14 += w0 * x_vec[o14 + x0] + w1 * x_vec[o14 + x1];
                a15 += w0 * x_vec[o15 + x0] + w1 * x_vec[o15 + x1];
            }
        }
    }
    wg_gemm[0u * 33u + l] = a0; wg_gemm[1u * 33u + l] = a1;
    wg_gemm[2u * 33u + l] = a2; wg_gemm[3u * 33u + l] = a3;
    wg_gemm[4u * 33u + l] = a4; wg_gemm[5u * 33u + l] = a5;
    wg_gemm[6u * 33u + l] = a6; wg_gemm[7u * 33u + l] = a7;
    wg_gemm[8u * 33u + l] = a8; wg_gemm[9u * 33u + l] = a9;
    wg_gemm[10u * 33u + l] = a10; wg_gemm[11u * 33u + l] = a11;
    wg_gemm[12u * 33u + l] = a12; wg_gemm[13u * 33u + l] = a13;
    wg_gemm[14u * 33u + l] = a14; wg_gemm[15u * 33u + l] = a15;
    finish_gemm_reduce(row, l, t_base, m_eff);
}
"#
    )
}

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
    matmul_pipe: wgpu::ComputePipeline,
    gemv_f32_pipe: wgpu::ComputePipeline,
    gemv_bf16_pipe: wgpu::ComputePipeline,
    gemv_q8_pipe: wgpu::ComputePipeline,
    gemv_q4k_pipe: wgpu::ComputePipeline,
    gemv_q5k_pipe: wgpu::ComputePipeline,
    gemv_q6k_pipe: wgpu::ComputePipeline,
    gemv_iq4xs_pipe: wgpu::ComputePipeline,
    gemv_mxfp4_pipe: wgpu::ComputePipeline,
    gemm_f32_pipe: wgpu::ComputePipeline,
    gemm_bf16_pipe: wgpu::ComputePipeline,
    gemm_q8_pipe: wgpu::ComputePipeline,
    gemm_q4k_pipe: wgpu::ComputePipeline,
    gemm_q5k_pipe: wgpu::ComputePipeline,
    gemm_q6k_pipe: wgpu::ComputePipeline,
    gemm_iq4xs_pipe: wgpu::ComputePipeline,
    gemm_mxfp4_pipe: wgpu::ComputePipeline,
    moe_swiglu_pipe: wgpu::ComputePipeline,
    moe_weighted_sum_pipe: wgpu::ComputePipeline,
    moe_sum_hc_combine_pipe: wgpu::ComputePipeline,
    moe_gather_sum_pipe: wgpu::ComputePipeline,
    moe_slab_gu_q4k_pipe: wgpu::ComputePipeline,
    moe_slab_gu_iq4xs_pipe: wgpu::ComputePipeline,
    moe_slab_down_q4k_pipe: wgpu::ComputePipeline,
    moe_slab_down_iq4xs_pipe: wgpu::ComputePipeline,
    moe_gpu_route_pipe: wgpu::ComputePipeline,
    moe_slab3_gu_q4k_pipe: wgpu::ComputePipeline,
    moe_slab3_gu_iq4xs_pipe: wgpu::ComputePipeline,
    moe_slab3_down_q4k_pipe: wgpu::ComputePipeline,
    moe_slab3_down_iq4xs_pipe: wgpu::ComputePipeline,
    hc_rmsnorm_pipe: wgpu::ComputePipeline,
    hc_scale_silu_pipe: wgpu::ComputePipeline,
    hc_down_silu_q8_pipe: wgpu::ComputePipeline,
    hc_gate_mix_pipe: wgpu::ComputePipeline,
    hc_combine_pipe: wgpu::ComputePipeline,
    gdn_conv_silu_pipe: wgpu::ComputePipeline,
    gdn_delta_norm_pipe: wgpu::ComputePipeline,
    gdn_delta_split_pipe: wgpu::ComputePipeline,
    gdn_conv_batch_pipe: wgpu::ComputePipeline,
    gdn_delta_batch_pipe: wgpu::ComputePipeline,
    gdn_norm_gate_batch_pipe: wgpu::ComputePipeline,
    pub(crate) fused_gu_q4k_gemv_pipe: wgpu::ComputePipeline,
    fused_gu_iq4xs_gemv_pipe: wgpu::ComputePipeline,
    fused_gu_q8_gemv_pipe: wgpu::ComputePipeline,
    full_attn_qk_rope_pipe: wgpu::ComputePipeline,
    full_attn_gqa_pipe: wgpu::ComputePipeline,
    full_attn_gqa_splitk_p1_pipe: wgpu::ComputePipeline,
    full_attn_gqa_splitk_p2_pipe: wgpu::ComputePipeline,
    full_attn_qk_rope_batch_pipe: wgpu::ComputePipeline,
    full_attn_gqa_batch_pipe: wgpu::ComputePipeline,
    argmax_p1_pipe: wgpu::ComputePipeline,
    argmax_p2_pipe: wgpu::ComputePipeline,
    gemm_scratch: Mutex<GemmScratch>,
    hc_scratch: Mutex<HcGpuScratch>,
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
struct MoeCombineUniform {
    n_slots: u32,
    dim: u32,
    stride: u32,
    hc: u32,
    m: u32,
    top_k: u32,
    sh_base_f: u32,
    has_shexp: u32,
}

unsafe impl bytemuck::Zeroable for MoeCombineUniform {}
unsafe impl bytemuck::Pod for MoeCombineUniform {}

#[repr(C)]
#[derive(Clone, Copy)]
struct RouteParamsUniform {
    layer_idx: u32,
    n_experts: u32,
    top_k: u32,
    slots_per_bank: u32,
    g_words: u32,
    u_words: u32,
    d_words: u32,
    emb_dim: u32,
    ffn_stride_f: u32,
    emb_stride_f: u32,
    has_shexp: u32,
    _p0: u32,
}

// SAFETY: RouteParamsUniform consists purely of tightly-packed `u32` fields.
unsafe impl bytemuck::Zeroable for RouteParamsUniform {}
unsafe impl bytemuck::Pod for RouteParamsUniform {}

struct HcGpuScratch {
    x_buf: wgpu::Buffer,
    x_cap: u64,
    xn_buf: wgpu::Buffer,
    xn_cap: u64,
    li_buf: wgpu::Buffer,
    li_cap: u64,
    lo_buf: wgpu::Buffer,
    lo_cap: u64,
    inj_buf: wgpu::Buffer,
    inj_cap: u64,
    gate_buf: wgpu::Buffer,
    gate_cap: u64,
    mixed_buf: wgpu::Buffer,
    mixed_cap: u64,
    router_buf: wgpu::Buffer,
    router_cap: u64,
    staging_buf: wgpu::Buffer,
    staging_cap: u64,
    norm_dims_buf: wgpu::Buffer,
    silu_dims_buf: wgpu::Buffer,
    ffn_silu_dims_buf: wgpu::Buffer,
    head_silu_dims_buf: wgpu::Buffer,
    mix_dims_buf: wgpu::Buffer,
    combine_dims_buf: wgpu::Buffer,
    argmax_val_buf: wgpu::Buffer,
    argmax_idx_buf: wgpu::Buffer,
    argmax_dims_buf: wgpu::Buffer,
    last_argmax_n: usize,
    dims_cache: HashMap<(usize, usize, usize), wgpu::Buffer>,
    batch_cache: HashMap<usize, wgpu::Buffer>,
    alloc_epoch: u64,
    bg_cache: HashMap<(u8, usize, usize, u64), wgpu::BindGroup>,
    last_dims_sig: Option<[u32; 8]>,
}

impl HcGpuScratch {
    fn new(device: &wgpu::Device) -> Self {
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

    fn ensure(device: &wgpu::Device, buf: &mut wgpu::Buffer, cap: &mut u64, needed: u64, label: &str, usage: wgpu::BufferUsages) -> bool {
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
    fn ensure_all(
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

struct GemmScratch {
    x_buf: wgpu::Buffer,
    x_cap: u64,
    out_buf: wgpu::Buffer,
    out_cap: u64,
    staging_buf: wgpu::Buffer,
    staging_cap: u64,
    dims_cache: HashMap<(usize, usize, usize), wgpu::Buffer>,
    batch_cache: HashMap<usize, wgpu::Buffer>,
}

impl GemmScratch {
    fn new(device: &wgpu::Device) -> Self {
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

    fn ensure_x(&mut self, device: &wgpu::Device, bytes: u64) {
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

    fn ensure_out(&mut self, device: &wgpu::Device, bytes: u64) {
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
    max_tokens: usize,
    emb_dim: usize,
    n_qkv: usize,
    v_dim: usize,
    qkvz_dim: usize,
    ba_dim: usize,
    x_buf: wgpu::Buffer,
    qkvz_buf: wgpu::Buffer,
    ba_buf: wgpu::Buffer,
    qkv_silu_buf: wgpu::Buffer,
    o_raw_buf: wgpu::Buffer,
    normed_z_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    conv_dims_buf: wgpu::Buffer,
    gdn_dims_buf: wgpu::Buffer,
    batch_m_buf: wgpu::Buffer,
    qkv_dims_cache: HashMap<(usize, usize, usize), wgpu::Buffer>,
    bg_cache: HashMap<(u8, usize, usize, u64), wgpu::BindGroup>,
    last_dims_sig: Option<[u32; 8]>,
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
    max_tokens: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    q_full_buf: wgpu::Buffer,
    k_in_buf: wgpu::Buffer,
    v_in_buf: wgpu::Buffer,
    q_work_buf: wgpu::Buffer,
    ctx_out_buf: wgpu::Buffer,
    splitk_buf: wgpu::Buffer,
    o_out_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    dims_ring_buf: wgpu::Buffer,
    mat_dims_cache: HashMap<(usize, usize, usize), wgpu::Buffer>,
    bg_cache: HashMap<(u8, usize, usize, u64), wgpu::BindGroup>,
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
    g_cap: u64,
    pub u_buf: wgpu::Buffer,
    u_cap: u64,
    pub d_buf: wgpu::Buffer,
    d_cap: u64,
}

fn buf_slice_res<'a>(buf: &'a wgpu::Buffer, offset: u64, size: Option<NonZeroU64>) -> wgpu::BindingResource<'a> {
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
    max_slots: usize,
    max_tokens: usize,
    emb_dim: usize,
    ffn_dim: usize,
    ffn_stride_f: usize,
    emb_stride_f: usize,
    w_stride_f: usize,
    x_buf: wgpu::Buffer,
    slot_x_buf: wgpu::Buffer,
    gate_act_buf: wgpu::Buffer,
    up_act_buf: wgpu::Buffer,
    swiglu_buf: wgpu::Buffer,
    down_out_buf: wgpu::Buffer,
    weights_buf: wgpu::Buffer,
    slot_idx_buf: wgpu::Buffer,
    gu_slot_offs_buf: wgpu::Buffer,
    down_slot_offs_buf: wgpu::Buffer,
    dummy_shexp_inp: wgpu::Buffer,
    sum_out_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    swiglu_dims_buf: wgpu::Buffer,
    gather_dims_buf: wgpu::Buffer,
    sum_dims_cache: HashMap<usize, wgpu::Buffer>,
    slab_gu_dims_cache: HashMap<(usize, usize, usize, usize), wgpu::Buffer>,
    slab_down_dims_cache: HashMap<(usize, usize, usize, usize), wgpu::Buffer>,
    gemv_dims_cache: HashMap<(usize, usize, usize), wgpu::Buffer>,
    route_params_cache: HashMap<(usize, usize, usize), wgpu::Buffer>,
    batch_dims_cache: HashMap<usize, wgpu::Buffer>,
    bg_cache: HashMap<(u8, usize, usize, u64), wgpu::BindGroup>,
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

fn request_adapter(backends: wgpu::Backends, fallback: bool) -> Option<wgpu::Adapter> {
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

fn pad_to_4(bytes: &[u8]) -> Vec<u8> {
    let mut v = bytes.to_vec();
    while !v.len().is_multiple_of(4) {
        v.push(0);
    }
    v
}

impl InferGpuEngine {
    pub fn new() -> Result<Self> {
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
        let moe_slab3_gu_q4k_pipe = validate_and_create_pipeline_caps(&device, "moe_slab3_gu_q4k", &build_slab3_gu_q4k_gemv_wgsl(has_subgroups), has_subgroups)?;
        let moe_slab3_gu_iq4xs_pipe = validate_and_create_pipeline_caps(&device, "moe_slab3_gu_iq4xs", &build_slab3_gu_iq4xs_gemv_wgsl(has_subgroups), has_subgroups)?;
        let moe_slab3_down_q4k_pipe = validate_and_create_pipeline_caps(&device, "moe_slab3_down_q4k", &build_slab3_down_q4k_wgsl(has_subgroups), has_subgroups)?;
        let moe_slab3_down_iq4xs_pipe = validate_and_create_pipeline_caps(&device, "moe_slab3_down_iq4xs", &build_slab3_down_iq4xs_wgsl(has_subgroups), has_subgroups)?;
        let hc_rmsnorm_pipe = validate_and_create_pipeline_caps(&device, "hc_rmsnorm", &build_hc_rmsnorm_wgsl(has_subgroups), has_subgroups)?;
        let hc_scale_silu_pipe = validate_and_create_pipeline(&device, "hc_scale_silu", build_hc_scale_silu_wgsl())?;
        let hc_down_silu_q8_pipe = validate_and_create_pipeline_caps(&device, "hc_down_silu_q8", &build_hc_down_silu_q8_wgsl(has_subgroups), has_subgroups)?;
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
        let full_attn_qk_rope_pipe = validate_and_create_pipeline(&device, "full_attn_qk_rope", &build_full_attn_qk_rope_wgsl())?;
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
        let full_attn_qk_rope_batch_pipe = validate_and_create_pipeline(&device, "full_attn_qk_rope_batch", &build_full_attn_qk_rope_wgsl_ex(true))?;
        let full_attn_gqa_batch_pipe = validate_and_create_pipeline_caps(&device, "full_attn_gqa_batch", &build_full_attn_gqa_wgsl_ex(has_subgroups, true), has_subgroups)?;
        let argmax_p1_pipe = validate_and_create_pipeline(&device, "argmax_p1", build_argmax_p1_wgsl())?;
        let argmax_p2_pipe = validate_and_create_pipeline(&device, "argmax_p2", build_argmax_p2_wgsl())?;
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
            moe_slab3_gu_q4k_pipe,
            moe_slab3_gu_iq4xs_pipe,
            moe_slab3_down_q4k_pipe,
            moe_slab3_down_iq4xs_pipe,
            hc_rmsnorm_pipe,
            hc_scale_silu_pipe,
            hc_down_silu_q8_pipe,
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
        if raw.len().is_multiple_of(4) {
            self.queue.write_buffer(buf, offset, raw);
        } else {
            let padded = pad_to_4(raw);
            self.queue.write_buffer(buf, offset, &padded);
        }
    }

    fn fused_gu_pipe_and_block(&self, gate_ty: GgmlType, up_ty: GgmlType) -> Option<(&wgpu::ComputePipeline, usize)> {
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
            let r_u32 = rows as u32;
            pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), (m as u32).div_ceil(16));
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
                let r_u32 = rows as u32;
                pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), (m as u32).div_ceil(16));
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

    pub fn new_moe_transient_arena(&self, init_bytes: u64) -> MoeTransientArena {
        let cap = init_bytes.max(1024 * 1024);
        let mk = |label: &str| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        MoeTransientArena {
            g_buf: mk("moe_arena_g"),
            g_cap: cap,
            u_buf: mk("moe_arena_u"),
            u_cap: cap,
            d_buf: mk("moe_arena_d"),
            d_cap: cap,
        }
    }

    pub fn write_moe_transient_arena(
        &self,
        arena: &mut MoeTransientArena,
        g_bytes: &[u8],
        u_bytes: &[u8],
        d_bytes: &[u8],
    ) {
        let ensure = |buf: &mut wgpu::Buffer, cap: &mut u64, needed: usize, label: &str| {
            let nb = needed as u64;
            if nb > *cap {
                let new_cap = nb.next_power_of_two().max(1024 * 1024);
                *buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: new_cap,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                *cap = new_cap;
            }
        };
        if !g_bytes.is_empty() {
            ensure(&mut arena.g_buf, &mut arena.g_cap, g_bytes.len(), "moe_arena_g");
            self.queue.write_buffer(&arena.g_buf, 0, g_bytes);
        }
        if !u_bytes.is_empty() {
            ensure(&mut arena.u_buf, &mut arena.u_cap, u_bytes.len(), "moe_arena_u");
            self.queue.write_buffer(&arena.u_buf, 0, u_bytes);
        }
        if !d_bytes.is_empty() {
            ensure(&mut arena.d_buf, &mut arena.d_cap, d_bytes.len(), "moe_arena_d");
            self.queue.write_buffer(&arena.d_buf, 0, d_bytes);
        }
    }

    fn ensure_hc_dim(
        &self,
        cache: &mut HashMap<(usize, usize, usize), wgpu::Buffer>,
        label: &str,
        rows: usize,
        cols: usize,
        ty: GgmlType,
        m: usize,
    ) -> Result<usize> {
        let blk = if m == 1 {
            self.pipe_and_block(ty)?.1
        } else {
            self.gemm_pipe_and_block(ty)?.1
        };
        if !cols.is_multiple_of(blk) {
            bail!("{label} cols={cols} not divisible by block={blk}");
        }
        cache.entry((rows, cols, blk)).or_insert_with(|| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(&UniformDims {
                    a: rows as u32,
                    b: cols as u32,
                    c: (cols / blk) as u32,
                    pad: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        });
        Ok(blk)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_hc_mix_dispatches(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        sc: &mut HcGpuScratch,
        silu_kind: u8,
        job: &HcMixGpuJob<'_>,
        m: usize,
        d_blk: usize,
        u_blk: usize,
        r_blk: Option<(usize, GgmlType, usize)>,
    ) -> Result<()> {
        let hc_dim = job.hc * job.emb_dim;
        let stride = if job.has_inject { job.low_rank + job.hc } else { job.low_rank };
        let x_bytes = (m * hc_dim * 4) as u64;
        let li_bytes = (m * stride * 4) as u64;
        let lo_bytes = (m * job.low_rank * 4) as u64;
        let mixed_bytes = (m * job.emb_dim * 4) as u64;
        let router_bytes = job.router.map(|(_, _, n_exp)| (m * n_exp * 4) as u64).unwrap_or(0);
        let silu_id = silu_kind as usize;

        let n_key = (1u8, job.norm_buf as *const wgpu::Buffer as usize, x_bytes as usize, m as u64);
        if !sc.bg_cache.contains_key(&n_key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.hc_rmsnorm_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: sc.norm_dims_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sc.x_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: job.norm_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: sc.xn_buf.as_entire_binding() },
                ],
            });
            sc.bg_cache.insert(n_key, bg);
        }
        pass.set_pipeline(&self.hc_rmsnorm_pipe);
        pass.set_bind_group(0, &sc.bg_cache[&n_key], &[]);
        pass.dispatch_workgroups(job.hc as u32, m as u32, 1);

        let proj_dispatch = |pass: &mut wgpu::ComputePass<'_>,
                             cache: &mut HashMap<(u8, usize, usize, u64), wgpu::BindGroup>,
                             tag: u8,
                             dims_map: &HashMap<(usize, usize, usize), wgpu::Buffer>,
                             batch_map: &HashMap<usize, wgpu::Buffer>,
                             w_buf: &wgpu::Buffer,
                             ty: GgmlType,
                             blk: usize,
                             rows: usize,
                             cols: usize,
                             x_buf: &wgpu::Buffer,
                             x_sz_b: u64,
                             y_buf: &wgpu::Buffer,
                             y_sz_b: u64|
         -> Result<()> {
            let r_u32 = rows as u32;
            let key = (tag, w_buf as *const wgpu::Buffer as usize, (rows << 20) ^ cols, m as u64);
        let (pipe, _) = if m == 1 { self.pipe_and_block(ty)? } else { self.gemm_pipe_and_block(ty)? };
        let bg = match cache.entry(key) {
            std::collections::hash_map::Entry::Occupied(occ) => occ.into_mut(),
            std::collections::hash_map::Entry::Vacant(vac) => {
                let created = if m == 1 {
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: dims_map[&(rows, cols, blk)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: w_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: x_buf,
                                    offset: 0,
                                    size: NonZeroU64::new(x_sz_b),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: y_buf,
                                    offset: 0,
                                    size: NonZeroU64::new(y_sz_b),
                                }),
                            },
                        ],
                    })
                } else {
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: dims_map[&(rows, cols, blk)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: w_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: x_buf,
                                    offset: 0,
                                    size: NonZeroU64::new(x_sz_b),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: y_buf,
                                    offset: 0,
                                    size: NonZeroU64::new(y_sz_b),
                                }),
                            },
                            wgpu::BindGroupEntry { binding: 4, resource: batch_map[&m].as_entire_binding() },
                        ],
                    })
                };
                vac.insert(created)
            }
        };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &*bg, &[]);
        if m == 1 {
            pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);
        } else {
            pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), (m as u32).div_ceil(16));
        }
            Ok(())
        };

        if m == 1 && job.down_ty == GgmlType::Q8_0 {
            let silu_buf_ref = match silu_kind {
                1 => &sc.ffn_silu_dims_buf,
                2 => &sc.head_silu_dims_buf,
                _ => &sc.silu_dims_buf,
            };
            let d_key = (
                11u8,
                job.down_buf as *const wgpu::Buffer as usize,
                (stride << 20) ^ hc_dim,
                (sc.alloc_epoch << 4) ^ (silu_id as u64),
            );
            if !sc.bg_cache.contains_key(&d_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.hc_down_silu_q8_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: sc.dims_cache[&(stride, hc_dim, d_blk)].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: job.down_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &sc.xn_buf,
                                offset: 0,
                                size: NonZeroU64::new(x_bytes),
                            }),
                        },
                        wgpu::BindGroupEntry { binding: 3, resource: sc.lo_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: sc.inj_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: silu_buf_ref.as_entire_binding() },
                    ],
                });
                sc.bg_cache.insert(d_key, bg);
            }
            let r_u32 = stride as u32;
            pass.set_pipeline(&self.hc_down_silu_q8_pipe);
            pass.set_bind_group(0, &sc.bg_cache[&d_key], &[]);
            pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);
        } else {
            proj_dispatch(pass, &mut sc.bg_cache, 2, &sc.dims_cache, &sc.batch_cache, job.down_buf, job.down_ty, d_blk, stride, hc_dim, &sc.xn_buf, x_bytes, &sc.li_buf, li_bytes)?;

            let s_key = (3u8, silu_id, li_bytes as usize, m as u64);
            if !sc.bg_cache.contains_key(&s_key) {
                let silu_buf_ref = match silu_kind {
                    1 => &sc.ffn_silu_dims_buf,
                    2 => &sc.head_silu_dims_buf,
                    _ => &sc.silu_dims_buf,
                };
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.hc_scale_silu_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: silu_buf_ref.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: sc.li_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: sc.lo_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: sc.inj_buf.as_entire_binding() },
                    ],
                });
                sc.bg_cache.insert(s_key, bg);
            }
            pass.set_pipeline(&self.hc_scale_silu_pipe);
            pass.set_bind_group(0, &sc.bg_cache[&s_key], &[]);
            pass.dispatch_workgroups(((m * stride) as u32).div_ceil(64), 1, 1);
        }

        proj_dispatch(pass, &mut sc.bg_cache, 4, &sc.dims_cache, &sc.batch_cache, job.up_buf, job.up_ty, u_blk, hc_dim, job.low_rank, &sc.lo_buf, lo_bytes, &sc.gate_buf, x_bytes)?;

        let m_key = (5u8, mixed_bytes as usize, x_bytes as usize, m as u64);
        if !sc.bg_cache.contains_key(&m_key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.hc_gate_mix_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: sc.mix_dims_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sc.xn_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: sc.gate_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: sc.mixed_buf.as_entire_binding() },
                ],
            });
            sc.bg_cache.insert(m_key, bg);
        }
        pass.set_pipeline(&self.hc_gate_mix_pipe);
        pass.set_bind_group(0, &sc.bg_cache[&m_key], &[]);
        pass.dispatch_workgroups((job.emb_dim as u32).div_ceil(64), m as u32, 1);

        if let (Some((rbuf, _, _)), Some((rb, rty, n_exp))) = (job.router, r_blk) {
            proj_dispatch(pass, &mut sc.bg_cache, 6, &sc.dims_cache, &sc.batch_cache, rbuf, rty, rb, n_exp, job.emb_dim, &sc.mixed_buf, mixed_bytes, &sc.router_buf, router_bytes)?;
        }
        Ok(())
    }

    /// Execute fused Hyper-Connection mixer (+ optional MoE router) in ONE single GPU pass & submit.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_hc_mix_gpu(
        &self,
        x_hc: &[f32],
        m: usize,
        hc: usize,
        emb_dim: usize,
        low_rank: usize,
        rms_eps: f32,
        norm_buf: &wgpu::Buffer,
        down_buf: &wgpu::Buffer,
        down_ty: GgmlType,
        has_inject: bool,
        up_buf: &wgpu::Buffer,
        up_ty: GgmlType,
        router: Option<(&wgpu::Buffer, GgmlType, usize)>,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let hc_dim = hc * emb_dim;
        if m == 0 || x_hc.len() != m * hc_dim {
            bail!("hc_mix_gpu mismatch: m={m} hc_dim={hc_dim} x={}", x_hc.len());
        }
        let stride = if has_inject { low_rank + hc } else { low_rank };
        let inv_hc = 1.0f32 / (hc as f32);

        let x_bytes = (m * hc_dim * 4) as u64;
        let li_bytes = (m * stride * 4) as u64;
        let lo_bytes = (m * low_rank * 4) as u64;
        let inj_bytes = if has_inject { (m * hc * 4) as u64 } else { 64 };
        let mixed_bytes = (m * emb_dim * 4) as u64;
        let router_bytes = router.map(|(_, _, n_exp)| (m * n_exp * 4) as u64).unwrap_or(0);

        let off_mixed = 0u64;
        let inj_copy = if has_inject { (m * hc * 4) as u64 } else { 0 };
        let off_inj = mixed_bytes.next_multiple_of(256);
        let off_router = off_inj + inj_copy.next_multiple_of(256);
        let total_stage = (off_router + router_bytes).max(64);

        let mut sc_guard = self.hc_scratch.lock().unwrap();
        let sc = &mut *sc_guard;
        sc.ensure_all(&self.device, x_bytes, li_bytes, lo_bytes, inj_bytes, mixed_bytes, router_bytes, total_stage);
        sc.last_dims_sig = None;

        self.queue.write_buffer(&sc.x_buf, 0, bytemuck::cast_slice(x_hc));
        self.queue.write_buffer(
            &sc.norm_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims {
                a: hc as u32,
                b: emb_dim as u32,
                c: m as u32,
                pad: rms_eps.to_bits(),
            }),
        );
        self.queue.write_buffer(
            &sc.silu_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims {
                a: m as u32,
                b: low_rank as u32,
                c: stride as u32,
                pad: inv_hc.to_bits(),
            }),
        );
        self.queue.write_buffer(
            &sc.mix_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims {
                a: hc as u32,
                b: emb_dim as u32,
                c: m as u32,
                pad: inv_hc.to_bits(),
            }),
        );

        let d_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", stride, hc_dim, down_ty, m)?;
        let u_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", hc_dim, low_rank, up_ty, m)?;
        let r_blk = if let Some((_, rty, n_exp)) = router {
            Some((self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", n_exp, emb_dim, rty, m)?, rty, n_exp))
        } else {
            None
        };
        if m > 1 {
            sc.batch_cache.entry(m).or_insert_with(|| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("hc_batch_m"),
                    contents: bytemuck::bytes_of(&UniformDims { a: m as u32, b: 0, c: 0, pad: 0 }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            });
        }

        let job = HcMixGpuJob {
            hc,
            emb_dim,
            low_rank,
            rms_eps,
            norm_buf,
            down_buf,
            down_ty,
            has_inject,
            up_buf,
            up_ty,
            router,
        };

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            self.record_hc_mix_dispatches(&mut pass, sc, 0, &job, m, d_blk, u_blk, r_blk)?;
        }

        enc.copy_buffer_to_buffer(&sc.mixed_buf, 0, &sc.staging_buf, off_mixed, mixed_bytes);
        if inj_copy > 0 {
            enc.copy_buffer_to_buffer(&sc.inj_buf, 0, &sc.staging_buf, off_inj, inj_copy);
        }
        if router_bytes > 0 {
            enc.copy_buffer_to_buffer(&sc.router_buf, 0, &sc.staging_buf, off_router, router_bytes);
        }
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        sc.staging_buf.slice(..total_stage).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()??;
        let view = sc.staging_buf.slice(..total_stage).get_mapped_range();
        let all_bytes: &[u8] = &view;
        let mixed: Vec<f32> = bytemuck::cast_slice(&all_bytes[off_mixed as usize..(off_mixed + mixed_bytes) as usize]).to_vec();
        let inject: Vec<f32> = if inj_copy > 0 {
            bytemuck::cast_slice(&all_bytes[off_inj as usize..(off_inj + inj_copy) as usize]).to_vec()
        } else {
            Vec::new()
        };
        let router_out: Vec<f32> = if router_bytes > 0 {
            bytemuck::cast_slice(&all_bytes[off_router as usize..(off_router + router_bytes) as usize]).to_vec()
        } else {
            Vec::new()
        };
        drop(view);
        sc.staging_buf.unmap();
        Ok((mixed, inject, router_out))
    }

    #[allow(clippy::too_many_arguments)]
    fn write_hc_fused_uniforms(
        &self,
        sc: &mut HcGpuScratch,
        m: usize,
        hc: usize,
        emb_dim: usize,
        attn_low_rank: usize,
        attn_stride: usize,
        ffn_low_rank: usize,
        ffn_stride: usize,
        head_low_rank: usize,
        head_stride: usize,
        rms_eps: f32,
    ) {
        let sig = [
            ((m as u32) << 16) | (hc as u32 & 0xFFFF),
            emb_dim as u32,
            attn_low_rank as u32,
            attn_stride as u32,
            ffn_low_rank as u32,
            ffn_stride as u32,
            rms_eps.to_bits(),
            ((head_low_rank as u32) << 16) | (head_stride as u32 & 0xFFFF),
        ];
        if sc.last_dims_sig == Some(sig) {
            return;
        }
        sc.last_dims_sig = Some(sig);
        let inv_hc = 1.0f32 / (hc as f32);
        let m_u32 = m as u32;
        self.queue.write_buffer(
            &sc.norm_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims { a: hc as u32, b: emb_dim as u32, c: m_u32, pad: rms_eps.to_bits() }),
        );
        self.queue.write_buffer(
            &sc.silu_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims { a: m_u32, b: attn_low_rank as u32, c: attn_stride as u32, pad: inv_hc.to_bits() }),
        );
        self.queue.write_buffer(
            &sc.ffn_silu_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims { a: m_u32, b: ffn_low_rank as u32, c: ffn_stride as u32, pad: inv_hc.to_bits() }),
        );
        self.queue.write_buffer(
            &sc.head_silu_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims { a: m_u32, b: head_low_rank as u32, c: head_stride as u32, pad: inv_hc.to_bits() }),
        );
        self.queue.write_buffer(
            &sc.mix_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims { a: hc as u32, b: emb_dim as u32, c: m_u32, pad: inv_hc.to_bits() }),
        );
        self.queue.write_buffer(
            &sc.combine_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims { a: hc as u32, b: emb_dim as u32, c: 0, pad: 0 }),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn write_gdn_uniforms(
        &self,
        gdn_scratch: &mut GdnGpuScratch,
        h_k: usize,
        h_v: usize,
        s_k: usize,
        s_v: usize,
        d_conv: usize,
        eps: f32,
        m: usize,
    ) {
        let sig = [h_k as u32, h_v as u32, s_k as u32, s_v as u32, d_conv as u32, eps.to_bits(), m as u32, 0];
        if gdn_scratch.last_dims_sig == Some(sig) {
            return;
        }
        gdn_scratch.last_dims_sig = Some(sig);
        self.queue.write_buffer(
            &gdn_scratch.conv_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims {
                a: gdn_scratch.n_qkv as u32,
                b: d_conv as u32,
                c: d_conv.saturating_sub(1) as u32,
                pad: 0,
            }),
        );
        self.queue.write_buffer(
            &gdn_scratch.gdn_dims_buf,
            0,
            bytemuck::bytes_of(&GdnUniformDims {
                h_k: h_k as u32,
                h_v: h_v as u32,
                s_k: s_k as u32,
                s_v: s_v as u32,
                n_qkv: gdn_scratch.n_qkv as u32,
                eps_bits: eps.to_bits(),
                _p0: m as u32,
                _p1: d_conv as u32,
            }),
        );
        if m > 1 {
            self.queue.write_buffer(
                &gdn_scratch.batch_m_buf,
                0,
                bytemuck::bytes_of(&UniformDims { a: m as u32, b: 0, c: 0, pad: 0 }),
            );
        }
    }

    /// Execute `hc_attn -> GDN -> hc_combine -> hc_ffn + router` in ONE single Vulkan pass & submit (m=1).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_linear_hc_fused_step(
        &self,
        x_hc: &[f32],
        attn_hc: &HcMixGpuJob<'_>,
        gdn_scratch: &mut GdnGpuScratch,
        gdn_st: &GdnGpuLayerState,
        gdn_w: &GdnGpuLayerWeights<'_>,
        h_k: usize,
        h_v: usize,
        s_k: usize,
        s_v: usize,
        d_conv: usize,
        ffn_hc: &HcMixGpuJob<'_>,
    ) -> Result<LinearHcFusedOut> {
        self.compute_linear_hc_fused_step_ex(
            Some(x_hc),
            true,
            attn_hc,
            gdn_scratch,
            gdn_st,
            gdn_w,
            h_k,
            h_v,
            s_k,
            s_v,
            d_conv,
            ffn_hc,
        )
    }

    /// Chained variant allowing `x_hc: None` (resident in `hc_scratch.x_buf`) & skipping `res_hc`/`ffn_inject` readback.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_linear_hc_fused_step_ex(
        &self,
        x_hc: Option<&[f32]>,
        readback_res_inj: bool,
        attn_hc: &HcMixGpuJob<'_>,
        gdn_scratch: &mut GdnGpuScratch,
        gdn_st: &GdnGpuLayerState,
        gdn_w: &GdnGpuLayerWeights<'_>,
        h_k: usize,
        h_v: usize,
        s_k: usize,
        s_v: usize,
        d_conv: usize,
        ffn_hc: &HcMixGpuJob<'_>,
    ) -> Result<LinearHcFusedOut> {
        let hc = attn_hc.hc;
        let emb_dim = attn_hc.emb_dim;
        let hc_dim = hc * emb_dim;
        if x_hc.is_some_and(|x| x.len() != hc_dim) || ffn_hc.hc != hc || ffn_hc.emb_dim != emb_dim {
            bail!("linear_hc_fused dimension mismatch");
        }
        if !attn_hc.has_inject {
            bail!("linear_hc_fused requires attn inject gate");
        }
        if s_k > 128 || s_v > 128 || !s_v.is_multiple_of(64) || !gdn_scratch.qkvz_dim.is_multiple_of(64) || !gdn_scratch.v_dim.is_multiple_of(64) {
            bail!("gdn dims must be aligned and <= 128");
        }

        let low_rank = attn_hc.low_rank;
        let attn_stride = low_rank + hc;
        let ffn_stride = if ffn_hc.has_inject { ffn_hc.low_rank + hc } else { ffn_hc.low_rank };

        let x_bytes = (hc_dim * 4) as u64;
        let li_bytes = (attn_stride.max(ffn_stride) * 4) as u64;
        let lo_bytes = (low_rank.max(ffn_hc.low_rank) * 4) as u64;
        let inj_bytes = (hc * 4) as u64;
        let mixed_bytes = (emb_dim * 4) as u64;
        let router_bytes = ffn_hc.router.map(|(_, _, n_exp)| (n_exp * 4) as u64).unwrap_or(0);

        let off_x = 0u64;
        let x_copy = if readback_res_inj { x_bytes } else { 0 };
        let off_mixed = x_copy.next_multiple_of(256);
        let inj_copy = if readback_res_inj && ffn_hc.has_inject { inj_bytes } else { 0 };
        let off_inj = off_mixed + mixed_bytes.next_multiple_of(256);
        let off_router = off_inj + inj_copy.next_multiple_of(256);
        let total_stage = (off_router + router_bytes).max(64);

        let mut sc_guard = self.hc_scratch.lock().unwrap();
        let sc = &mut *sc_guard;
        sc.ensure_all(&self.device, x_bytes, li_bytes, lo_bytes, inj_bytes, mixed_bytes, router_bytes, total_stage);

        let a_d_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", attn_stride, hc_dim, attn_hc.down_ty, 1)?;
        let a_u_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", hc_dim, low_rank, attn_hc.up_ty, 1)?;
        let f_d_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", ffn_stride, hc_dim, ffn_hc.down_ty, 1)?;
        let f_u_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", hc_dim, ffn_hc.low_rank, ffn_hc.up_ty, 1)?;
        let r_blk = if let Some((_, rty, n_exp)) = ffn_hc.router {
            Some((self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", n_exp, emb_dim, rty, 1)?, rty, n_exp))
        } else {
            None
        };

        let qkv_blk = self.ensure_hc_dim(&mut gdn_scratch.qkv_dims_cache, "gdn_mat_dims", gdn_scratch.qkvz_dim, emb_dim, gdn_w.qkv_gate_ty, 1)?;
        let ba_blk = self.ensure_hc_dim(&mut gdn_scratch.qkv_dims_cache, "gdn_mat_dims", gdn_scratch.ba_dim, emb_dim, gdn_w.beta_alpha_ty, 1)?;
        let out_blk = self.ensure_hc_dim(&mut gdn_scratch.qkv_dims_cache, "gdn_mat_dims", emb_dim, gdn_scratch.v_dim, gdn_w.ssm_out_ty, 1)?;

        if let Some(x_slice) = x_hc {
            self.queue.write_buffer(&sc.x_buf, 0, bytemuck::cast_slice(x_slice));
        }
        self.write_hc_fused_uniforms(sc, 1, hc, emb_dim, low_rank, attn_stride, ffn_hc.low_rank, ffn_stride, low_rank, low_rank, attn_hc.rms_eps);
        self.write_gdn_uniforms(gdn_scratch, h_k, h_v, s_k, s_v, d_conv, attn_hc.rms_eps, 1);

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            self.record_linear_hc_step_body(
                &mut pass,
                sc,
                gdn_scratch,
                gdn_st,
                gdn_w,
                attn_hc,
                ffn_hc,
                h_v,
                (a_d_blk, a_u_blk, f_d_blk, f_u_blk, r_blk, qkv_blk, ba_blk, out_blk),
            )?;
        }

        if x_copy > 0 {
            enc.copy_buffer_to_buffer(&sc.x_buf, 0, &sc.staging_buf, off_x, x_copy);
        }
        enc.copy_buffer_to_buffer(&sc.mixed_buf, 0, &sc.staging_buf, off_mixed, mixed_bytes);
        if inj_copy > 0 {
            enc.copy_buffer_to_buffer(&sc.inj_buf, 0, &sc.staging_buf, off_inj, inj_copy);
        }
        if router_bytes > 0 {
            enc.copy_buffer_to_buffer(&sc.router_buf, 0, &sc.staging_buf, off_router, router_bytes);
        }
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        sc.staging_buf.slice(..total_stage).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()??;
        let view = sc.staging_buf.slice(..total_stage).get_mapped_range();
        let all_bytes: &[u8] = &view;
        let res_hc = if x_copy > 0 {
            bytemuck::cast_slice(&all_bytes[off_x as usize..(off_x + x_copy) as usize]).to_vec()
        } else {
            Vec::new()
        };
        let ffn_in = bytemuck::cast_slice(&all_bytes[off_mixed as usize..(off_mixed + mixed_bytes) as usize]).to_vec();
        let ffn_inject = if inj_copy > 0 {
            bytemuck::cast_slice(&all_bytes[off_inj as usize..(off_inj + inj_copy) as usize]).to_vec()
        } else {
            Vec::new()
        };
        let router_logits = if router_bytes > 0 {
            bytemuck::cast_slice(&all_bytes[off_router as usize..(off_router + router_bytes) as usize]).to_vec()
        } else {
            Vec::new()
        };
        drop(view);
        sc.staging_buf.unmap();
        Ok(LinearHcFusedOut { res_hc, ffn_in, ffn_inject, router_logits })
    }

    pub fn new_full_attn_gpu_state(&self, initial_cap: usize, kv_stride_f32: usize) -> FullAttnGpuState {
        let cap = initial_cap.max(256);
        let bytes = (cap * kv_stride_f32 * 4) as u64;
        let mk = |label: &str| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(256),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        FullAttnGpuState {
            k_buf: mk("full_k_cache"),
            v_buf: mk("full_v_cache"),
            cap_tokens: cap,
            len_tokens: 0,
            kv_stride_f32,
            kv_epoch: 0,
        }
    }

    pub fn ensure_full_attn_kv_cap(&self, st: &mut FullAttnGpuState, needed_tokens: usize) {
        if needed_tokens <= st.cap_tokens {
            return;
        }
        let new_cap = needed_tokens.next_power_of_two().max(512);
        let new_bytes = (new_cap * st.kv_stride_f32 * 4) as u64;
        let mk = |label: &str| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: new_bytes.max(256),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let nk = mk("full_k_cache");
        let nv = mk("full_v_cache");
        let copy_bytes = (st.len_tokens * st.kv_stride_f32 * 4) as u64;
        if copy_bytes > 0 {
            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            enc.copy_buffer_to_buffer(&st.k_buf, 0, &nk, 0, copy_bytes);
            enc.copy_buffer_to_buffer(&st.v_buf, 0, &nv, 0, copy_bytes);
            self.queue.submit(Some(enc.finish()));
        }
        st.k_buf = nk;
        st.v_buf = nv;
        st.cap_tokens = new_cap;
        st.kv_epoch = st.kv_epoch.wrapping_add(1);
    }

    pub fn copy_full_attn_kv_states(&self, pairs: &mut [(&FullAttnGpuState, &mut FullAttnGpuState)]) {
        if pairs.is_empty() {
            return;
        }
        for (src, dst) in pairs.iter_mut() {
            self.ensure_full_attn_kv_cap(dst, src.len_tokens);
        }
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for (src, dst) in pairs.iter_mut() {
            let copy_bytes = (src.len_tokens * src.kv_stride_f32 * 4) as u64;
            if copy_bytes > 0 {
                enc.copy_buffer_to_buffer(&src.k_buf, 0, &dst.k_buf, 0, copy_bytes);
                enc.copy_buffer_to_buffer(&src.v_buf, 0, &dst.v_buf, 0, copy_bytes);
            }
            dst.len_tokens = src.len_tokens;
        }
        self.queue.submit(Some(enc.finish()));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_full_attn_scratch(
        &self,
        max_tokens: usize,
        emb_dim: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_dim: usize,
    ) -> FullAttnGpuScratch {
        let min_align_f = (self.device.limits().min_storage_buffer_offset_alignment as usize / 4).max(64);
        let q_stride_f = (n_heads * 2 * head_dim).next_multiple_of(min_align_f);
        let kv_stride_f = (n_kv_heads * head_dim).next_multiple_of(min_align_f);
        let ctx_stride_f = (n_heads * head_dim).next_multiple_of(min_align_f);
        let mk_rw = |label: &str, bytes: u64| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(256),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        FullAttnGpuScratch {
            max_tokens,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            q_full_buf: mk_rw("fa_q_full", (max_tokens * q_stride_f * 4) as u64),
            k_in_buf: mk_rw("fa_k_in", (max_tokens * kv_stride_f * 4) as u64),
            v_in_buf: mk_rw("fa_v_in", (max_tokens * kv_stride_f * 4) as u64),
            q_work_buf: mk_rw("fa_q_work", (max_tokens * 2 * n_heads * head_dim * 4) as u64),
            ctx_out_buf: mk_rw("fa_ctx_out", (max_tokens * ctx_stride_f * 4) as u64),
            splitk_buf: mk_rw("fa_splitk", (32 * n_heads * (2 + head_dim) * 4) as u64),
            o_out_buf: mk_rw("fa_o_out", (max_tokens * emb_dim * 4) as u64),
            staging_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fa_staging"),
                size: (max_tokens * n_heads * head_dim * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            dims_ring_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fa_dims_ring"),
                size: ((max_tokens * 256) as u64).max(256),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            mat_dims_cache: HashMap::new(),
            bg_cache: HashMap::new(),
        }
    }

    /// Execute `hc_attn -> QKV -> RoPE+QKnorm+KVwrite -> FlashGQA -> O_proj -> hc_combine -> hc_ffn+router`
    /// in ONE single Vulkan pass & submit (m=1).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_full_hc_fused_step(
        &self,
        x_hc: &[f32],
        attn_hc: &HcMixGpuJob<'_>,
        fsc: &mut FullAttnGpuScratch,
        kv_st: &mut FullAttnGpuState,
        fw: &FullAttnGpuWeights<'_>,
        pos: usize,
        kv_write_len: usize,
        freq_base: f32,
        ffn_hc: &HcMixGpuJob<'_>,
    ) -> Result<LinearHcFusedOut> {
        self.compute_full_hc_fused_step_ex(
            Some(x_hc),
            true,
            attn_hc,
            fsc,
            kv_st,
            fw,
            pos,
            kv_write_len,
            freq_base,
            ffn_hc,
        )
    }

    /// Chained variant allowing `x_hc: None` (resident in `hc_scratch.x_buf`) & skipping `res_hc`/`ffn_inject` readback.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_full_hc_fused_step_ex(
        &self,
        x_hc: Option<&[f32]>,
        readback_res_inj: bool,
        attn_hc: &HcMixGpuJob<'_>,
        fsc: &mut FullAttnGpuScratch,
        kv_st: &mut FullAttnGpuState,
        fw: &FullAttnGpuWeights<'_>,
        pos: usize,
        kv_write_len: usize,
        freq_base: f32,
        ffn_hc: &HcMixGpuJob<'_>,
    ) -> Result<LinearHcFusedOut> {
        let hc = attn_hc.hc;
        let emb_dim = attn_hc.emb_dim;
        let hc_dim = hc * emb_dim;
        if x_hc.is_some_and(|x| x.len() != hc_dim) || ffn_hc.hc != hc || ffn_hc.emb_dim != emb_dim || fsc.head_dim > 256 {
            bail!("full_hc_fused dimension mismatch");
        }
        if !attn_hc.has_inject {
            bail!("full_hc_fused requires attn inject gate");
        }
        self.ensure_full_attn_kv_cap(kv_st, kv_write_len);

        let low_rank = attn_hc.low_rank;
        let attn_stride = low_rank + hc;
        let ffn_stride = if ffn_hc.has_inject { ffn_hc.low_rank + hc } else { ffn_hc.low_rank };
        let ctx_dim = fsc.n_heads * fsc.head_dim;
        let kv_dim = fsc.n_kv_heads * fsc.head_dim;

        let x_bytes = (hc_dim * 4) as u64;
        let li_bytes = (attn_stride.max(ffn_stride) * 4) as u64;
        let lo_bytes = (low_rank.max(ffn_hc.low_rank) * 4) as u64;
        let inj_bytes = (hc * 4) as u64;
        let mixed_bytes = (emb_dim * 4) as u64;
        let router_bytes = ffn_hc.router.map(|(_, _, n_exp)| (n_exp * 4) as u64).unwrap_or(0);

        let off_x = 0u64;
        let x_copy = if readback_res_inj { x_bytes } else { 0 };
        let off_mixed = x_copy.next_multiple_of(256);
        let inj_copy = if readback_res_inj && ffn_hc.has_inject { inj_bytes } else { 0 };
        let off_inj = off_mixed + mixed_bytes.next_multiple_of(256);
        let off_router = off_inj + inj_copy.next_multiple_of(256);
        let total_stage = (off_router + router_bytes).max(64);

        let mut sc_guard = self.hc_scratch.lock().unwrap();
        let sc = &mut *sc_guard;
        sc.ensure_all(&self.device, x_bytes, li_bytes, lo_bytes, inj_bytes, mixed_bytes, router_bytes, total_stage);

        let a_d_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", attn_stride, hc_dim, attn_hc.down_ty, 1)?;
        let a_u_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", hc_dim, low_rank, attn_hc.up_ty, 1)?;
        let f_d_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", ffn_stride, hc_dim, ffn_hc.down_ty, 1)?;
        let f_u_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", hc_dim, ffn_hc.low_rank, ffn_hc.up_ty, 1)?;
        let r_blk = if let Some((_, rty, n_exp)) = ffn_hc.router {
            Some((self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", n_exp, emb_dim, rty, 1)?, rty, n_exp))
        } else {
            None
        };

        let q_blk = self.ensure_hc_dim(&mut fsc.mat_dims_cache, "fa_mat_dims", fw.q_rows, emb_dim, fw.q_ty, 1)?;
        let k_blk = self.ensure_hc_dim(&mut fsc.mat_dims_cache, "fa_mat_dims", kv_dim, emb_dim, fw.k_ty, 1)?;
        let v_blk = self.ensure_hc_dim(&mut fsc.mat_dims_cache, "fa_mat_dims", kv_dim, emb_dim, fw.v_ty, 1)?;
        let o_blk = self.ensure_hc_dim(&mut fsc.mat_dims_cache, "fa_mat_dims", emb_dim, ctx_dim, fw.o_ty, 1)?;

        if let Some(x_slice) = x_hc {
            self.queue.write_buffer(&sc.x_buf, 0, bytemuck::cast_slice(x_slice));
        }
        self.write_hc_fused_uniforms(sc, 1, hc, emb_dim, low_rank, attn_stride, ffn_hc.low_rank, ffn_stride, low_rank, low_rank, attn_hc.rms_eps);

        let flags = (u32::from(fw.has_q_norm)) | (u32::from(fw.has_k_norm) << 1);
        self.queue.write_buffer(
            &fsc.dims_ring_buf,
            0,
            bytemuck::bytes_of(&FullAttnUniformDims {
                n_heads: fsc.n_heads as u32,
                n_kv_heads: fsc.n_kv_heads as u32,
                head_dim: fsc.head_dim as u32,
                rope_dim: fsc.rope_dim as u32,
                pos: pos as u32,
                kv_seq_len: kv_write_len as u32,
                gated_q: u32::from(fw.gated_q),
                flags,
                eps_bits: attn_hc.rms_eps.to_bits(),
                freq_base_bits: freq_base.to_bits(),
                _p0: 0, _p1: 0, _p2: 0, _p3: 0, _p4: 0, _p5: 0,
            }),
        );

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            self.record_full_hc_step_body(
                &mut pass,
                sc,
                fsc,
                kv_st,
                fw,
                attn_hc,
                ffn_hc,
                1,
                kv_write_len,
                (a_d_blk, a_u_blk, f_d_blk, f_u_blk, r_blk, q_blk, k_blk, v_blk, o_blk),
            )?;
        }

        if x_copy > 0 {
            enc.copy_buffer_to_buffer(&sc.x_buf, 0, &sc.staging_buf, off_x, x_copy);
        }
        enc.copy_buffer_to_buffer(&sc.mixed_buf, 0, &sc.staging_buf, off_mixed, mixed_bytes);
        if inj_copy > 0 {
            enc.copy_buffer_to_buffer(&sc.inj_buf, 0, &sc.staging_buf, off_inj, inj_copy);
        }
        if router_bytes > 0 {
            enc.copy_buffer_to_buffer(&sc.router_buf, 0, &sc.staging_buf, off_router, router_bytes);
        }
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        sc.staging_buf.slice(..total_stage).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()??;
        let view = sc.staging_buf.slice(..total_stage).get_mapped_range();
        let all_bytes: &[u8] = &view;
        let res_hc = if x_copy > 0 {
            bytemuck::cast_slice(&all_bytes[off_x as usize..(off_x + x_copy) as usize]).to_vec()
        } else {
            Vec::new()
        };
        let ffn_in = bytemuck::cast_slice(&all_bytes[off_mixed as usize..(off_mixed + mixed_bytes) as usize]).to_vec();
        let ffn_inject = if inj_copy > 0 {
            bytemuck::cast_slice(&all_bytes[off_inj as usize..(off_inj + inj_copy) as usize]).to_vec()
        } else {
            Vec::new()
        };
        let router_logits = if router_bytes > 0 {
            bytemuck::cast_slice(&all_bytes[off_router as usize..(off_router + router_bytes) as usize]).to_vec()
        } else {
            Vec::new()
        };
        drop(view);
        sc.staging_buf.unmap();
        kv_st.len_tokens = kv_write_len;
        Ok(LinearHcFusedOut { res_hc, ffn_in, ffn_inject, router_logits })
    }

    /// Execute batched Full-Attention (`qk_rope -> gqa`) for `m` tokens directly against GPU KV cache.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_full_attn_batch_gpu(
        &self,
        fsc: &mut FullAttnGpuScratch,
        kv_st: &mut FullAttnGpuState,
        qk_norm_buf: &wgpu::Buffer,
        has_q_norm: bool,
        has_k_norm: bool,
        gated_q: bool,
        q_all: &[f32],
        k_all: &[f32],
        v_all: &[f32],
        m: usize,
        start_pos: usize,
        rms_eps: f32,
        freq_base: f32,
    ) -> Result<Vec<f32>> {
        self.compute_full_attn_batch_gpu_ex(
            fsc, kv_st, qk_norm_buf, has_q_norm, has_k_norm, gated_q,
            q_all, k_all, v_all, m, start_pos, rms_eps, freq_base, None,
        )
    }

    /// Execute batched Full-Attention with optional per-token 3D IMROPE coordinates `(t, h, w)` + `sections`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_full_attn_batch_gpu_ex(
        &self,
        fsc: &mut FullAttnGpuScratch,
        kv_st: &mut FullAttnGpuState,
        qk_norm_buf: &wgpu::Buffer,
        has_q_norm: bool,
        has_k_norm: bool,
        gated_q: bool,
        q_all: &[f32],
        k_all: &[f32],
        v_all: &[f32],
        m: usize,
        start_pos: usize,
        rms_eps: f32,
        freq_base: f32,
        pos_3d: Option<(&[[usize; 3]], [usize; 4])>,
    ) -> Result<Vec<f32>> {
        if m == 0 || m > fsc.max_tokens || fsc.head_dim > 256 {
            bail!("full_attn_batch_gpu invalid m={m}");
        }
        let q_row = fsc.n_heads * if gated_q { 2 * fsc.head_dim } else { fsc.head_dim };
        let kv_dim = fsc.n_kv_heads * fsc.head_dim;
        let ctx_dim = fsc.n_heads * fsc.head_dim;
        if q_all.len() != m * q_row || k_all.len() != m * kv_dim || v_all.len() != m * kv_dim {
            bail!("full_attn_batch_gpu input length mismatch");
        }
        let needed_kv = kv_st.len_tokens + m;
        self.ensure_full_attn_kv_cap(kv_st, needed_kv);

        let flags = (u32::from(has_q_norm)) | (u32::from(has_k_norm) << 1);
        self.queue.write_buffer(&fsc.q_full_buf, 0, bytemuck::cast_slice(q_all));
        self.queue.write_buffer(&fsc.k_in_buf, 0, bytemuck::cast_slice(k_all));
        self.queue.write_buffer(&fsc.v_in_buf, 0, bytemuck::cast_slice(v_all));
        let mut dims_vec = Vec::with_capacity(m);
        for t in 0..m {
            let (pos_t, pos_h, pos_w, imrope_word) = if let Some((coords, secs)) = pos_3d {
                let c = coords[t];
                let w = 0x8000_0000u32
                    | ((secs[0] as u32) & 0xFF)
                    | (((secs[1] as u32) & 0xFF) << 8)
                    | (((secs[2] as u32) & 0xFF) << 16);
                (c[0] as u32, c[1] as u32, c[2] as u32, w)
            } else {
                ((start_pos + t) as u32, 0, 0, 0)
            };
            dims_vec.push(FullAttnUniformDims {
                n_heads: fsc.n_heads as u32,
                n_kv_heads: fsc.n_kv_heads as u32,
                head_dim: fsc.head_dim as u32,
                rope_dim: fsc.rope_dim as u32,
                pos: pos_t,
                kv_seq_len: (kv_st.len_tokens + t + 1) as u32,
                gated_q: u32::from(gated_q),
                flags,
                eps_bits: rms_eps.to_bits(),
                freq_base_bits: freq_base.to_bits(),
                _p0: pos_h,
                _p1: pos_w,
                _p2: imrope_word,
                _p3: q_row as u32,
                _p4: kv_dim as u32,
                _p5: ctx_dim as u32,
            });
        }
        self.queue.write_buffer(&fsc.dims_ring_buf, 0, bytemuck::cast_slice(&dims_vec));

        let kv_ptr = &kv_st.k_buf as *const wgpu::Buffer as usize;
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            let r_key = (11u8, qk_norm_buf as *const wgpu::Buffer as usize, kv_ptr, kv_st.kv_epoch);
            if !fsc.bg_cache.contains_key(&r_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.full_attn_qk_rope_batch_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: fsc.dims_ring_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: fsc.q_full_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: fsc.k_in_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: fsc.v_in_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: qk_norm_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: fsc.q_work_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: kv_st.k_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 7, resource: kv_st.v_buf.as_entire_binding() },
                    ],
                });
                fsc.bg_cache.insert(r_key, bg);
            }
            pass.set_pipeline(&self.full_attn_qk_rope_batch_pipe);
            pass.set_bind_group(0, &fsc.bg_cache[&r_key], &[]);
            pass.dispatch_workgroups((fsc.n_heads + fsc.n_kv_heads) as u32, m as u32, 1);

            let g_key = (12u8, kv_ptr, 0usize, kv_st.kv_epoch);
            if !fsc.bg_cache.contains_key(&g_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.full_attn_gqa_batch_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: fsc.dims_ring_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: fsc.q_work_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: kv_st.k_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: kv_st.v_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: fsc.ctx_out_buf.as_entire_binding() },
                    ],
                });
                fsc.bg_cache.insert(g_key, bg);
            }
            pass.set_pipeline(&self.full_attn_gqa_batch_pipe);
            pass.set_bind_group(0, &fsc.bg_cache[&g_key], &[]);
            pass.dispatch_workgroups(fsc.n_heads as u32, m as u32, 1);
        }
        let total_b = (m * ctx_dim * 4) as u64;
        enc.copy_buffer_to_buffer(&fsc.ctx_out_buf, 0, &fsc.staging_buf, 0, total_b);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        fsc.staging_buf.slice(..total_b).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()??;
        let view = fsc.staging_buf.slice(..total_b).get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        fsc.staging_buf.unmap();
        kv_st.len_tokens += m;
        Ok(out)
    }

    /// Execute `hc_head -> output logits` in ONE single Vulkan pass & submit (m=1).
    pub fn compute_hc_head_and_logits_gpu(
        &self,
        x_hc: &[f32],
        hc_head: &HcMixGpuJob<'_>,
        out_buf: &wgpu::Buffer,
        out_ty: GgmlType,
        vocab_size: usize,
    ) -> Result<Vec<f32>> {
        self.compute_hc_head_and_logits_ex_gpu(Some(x_hc), hc_head, out_buf, out_ty, vocab_size, false)
            .map(|(l, _)| l)
    }

    /// Chained `hc_head -> output logits` supporting `x_hc: None` (resident in `hc_scratch.x_buf`) and optional `x_hc` readback.
    pub fn compute_hc_head_and_logits_ex_gpu(
        &self,
        x_hc: Option<&[f32]>,
        hc_head: &HcMixGpuJob<'_>,
        out_buf: &wgpu::Buffer,
        out_ty: GgmlType,
        vocab_size: usize,
        readback_x_hc: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let hc = hc_head.hc;
        let emb_dim = hc_head.emb_dim;
        let hc_dim = hc * emb_dim;
        if x_hc.is_some_and(|x| x.len() != hc_dim) {
            bail!("hc_head_logits x len mismatch");
        }
        let low_rank = hc_head.low_rank;
        let stride = if hc_head.has_inject { low_rank + hc } else { low_rank };

        let x_bytes = (hc_dim * 4) as u64;
        let li_bytes = (stride * 4) as u64;
        let lo_bytes = (low_rank * 4) as u64;
        let inj_bytes = if hc_head.has_inject { (hc * 4) as u64 } else { 64 };
        let mixed_bytes = (emb_dim * 4) as u64;
        let logits_bytes = (vocab_size * 4) as u64;
        let x_copy = if readback_x_hc { x_bytes } else { 0 };
        let off_logits = 0u64;
        let off_x = logits_bytes.next_multiple_of(256);
        let total_stage = (off_x + x_copy).max(64);

        let mut sc_guard = self.hc_scratch.lock().unwrap();
        let sc = &mut *sc_guard;
        sc.ensure_all(&self.device, x_bytes, li_bytes, lo_bytes, inj_bytes, mixed_bytes, logits_bytes, total_stage);

        let d_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", stride, hc_dim, hc_head.down_ty, 1)?;
        let u_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", hc_dim, low_rank, hc_head.up_ty, 1)?;
        let o_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", vocab_size, emb_dim, out_ty, 1)?;

        if let Some(xs) = x_hc {
            self.queue.write_buffer(&sc.x_buf, 0, bytemuck::cast_slice(xs));
        }
        self.write_hc_fused_uniforms(sc, 1, hc, emb_dim, low_rank, stride, low_rank, stride, low_rank, stride, hc_head.rms_eps);

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            self.record_hc_head_logits_body(&mut pass, sc, hc_head, out_buf, out_ty, vocab_size, 1, (d_blk, u_blk, o_blk))?;
        }

        enc.copy_buffer_to_buffer(&sc.router_buf, 0, &sc.staging_buf, off_logits, logits_bytes);
        if x_copy > 0 {
            enc.copy_buffer_to_buffer(&sc.x_buf, 0, &sc.staging_buf, off_x, x_copy);
        }
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        sc.staging_buf.slice(..total_stage).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()??;
        let view = sc.staging_buf.slice(..total_stage).get_mapped_range();
        let all_bytes: &[u8] = &view;
        let logits = bytemuck::cast_slice(&all_bytes[off_logits as usize..(off_logits + logits_bytes) as usize]).to_vec();
        let res_x = if x_copy > 0 {
            bytemuck::cast_slice(&all_bytes[off_x as usize..(off_x + x_copy) as usize]).to_vec()
        } else {
            Vec::new()
        };
        drop(view);
        sc.staging_buf.unmap();
        Ok((logits, res_x))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn record_linear_hc_step_body(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        sc: &mut HcGpuScratch,
        gdn_scratch: &mut GdnGpuScratch,
        gdn_st: &GdnGpuLayerState,
        gdn_w: &GdnGpuLayerWeights<'_>,
        attn_hc: &HcMixGpuJob<'_>,
        ffn_hc: &HcMixGpuJob<'_>,
        h_v: usize,
        blks: (usize, usize, usize, usize, Option<(usize, GgmlType, usize)>, usize, usize, usize),
    ) -> Result<()> {
        let (a_d_blk, a_u_blk, f_d_blk, f_u_blk, r_blk, qkv_blk, ba_blk, out_blk) = blks;
        let hc_mixed_buf = sc.mixed_buf.clone();
        let emb_dim = attn_hc.emb_dim;
        let hc = attn_hc.hc;

        self.record_hc_mix_dispatches(pass, sc, 0, attn_hc, 1, a_d_blk, a_u_blk, None)?;
        self.record_gdn_dispatches(
            pass,
            gdn_scratch,
            gdn_st,
            gdn_w,
            &hc_mixed_buf,
            1,
            h_v,
            qkv_blk,
            ba_blk,
            out_blk,
            sc.alloc_epoch,
        )?;
        self.record_linear_hc_tail(pass, sc, gdn_scratch, ffn_hc, 1, emb_dim, hc, f_d_blk, f_u_blk, r_blk)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_linear_hc_tail(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        sc: &mut HcGpuScratch,
        gdn_scratch: &GdnGpuScratch,
        ffn_hc: &HcMixGpuJob<'_>,
        m: usize,
        emb_dim: usize,
        hc: usize,
        f_d_blk: usize,
        f_u_blk: usize,
        r_blk: Option<(usize, GgmlType, usize)>,
    ) -> Result<()> {
        let gdn_out_ptr = &gdn_scratch.out_buf as *const wgpu::Buffer as usize;
        let c_key = (7u8, gdn_out_ptr, 0usize, sc.alloc_epoch);
        if !sc.bg_cache.contains_key(&c_key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.hc_combine_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: sc.combine_dims_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sc.x_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: gdn_scratch.out_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: sc.inj_buf.as_entire_binding() },
                ],
            });
            sc.bg_cache.insert(c_key, bg);
        }
        pass.set_pipeline(&self.hc_combine_pipe);
        pass.set_bind_group(0, &sc.bg_cache[&c_key], &[]);
        pass.dispatch_workgroups((emb_dim as u32).div_ceil(64), hc as u32, m as u32);

        self.record_hc_mix_dispatches(pass, sc, 1, ffn_hc, m, f_d_blk, f_u_blk, r_blk)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn record_full_hc_step_body(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        sc: &mut HcGpuScratch,
        fsc: &mut FullAttnGpuScratch,
        kv_st: &FullAttnGpuState,
        fw: &FullAttnGpuWeights<'_>,
        attn_hc: &HcMixGpuJob<'_>,
        ffn_hc: &HcMixGpuJob<'_>,
        m: usize,
        kv_seq_len: usize,
        blks: (usize, usize, usize, usize, Option<(usize, GgmlType, usize)>, usize, usize, usize, usize),
    ) -> Result<()> {
        let (a_d_blk, a_u_blk, f_d_blk, f_u_blk, r_blk, q_blk, k_blk, v_blk, o_blk) = blks;
        let emb_dim = attn_hc.emb_dim;
        let hc = attn_hc.hc;
        let mixed_bytes = (m * emb_dim * 4) as u64;
        let ctx_dim = fsc.n_heads * fsc.head_dim;
        let kv_dim = fsc.n_kv_heads * fsc.head_dim;
        let hc_mixed_buf = sc.mixed_buf.clone();
        let hc_epoch = sc.alloc_epoch;

        self.record_hc_mix_dispatches(pass, sc, 0, attn_hc, m, a_d_blk, a_u_blk, None)?;

        for (tag, w_buf, ty, blk, rows, cols, out_b, out_sz) in [
            (1u8, fw.q_buf, fw.q_ty, q_blk, fw.q_rows, emb_dim, &fsc.q_full_buf, m * fw.q_rows * 4),
            (2u8, fw.k_buf, fw.k_ty, k_blk, kv_dim, emb_dim, &fsc.k_in_buf, m * kv_dim * 4),
            (3u8, fw.v_buf, fw.v_ty, v_blk, kv_dim, emb_dim, &fsc.v_in_buf, m * kv_dim * 4),
        ] {
            let r_u32 = rows as u32;
            if m == 1 {
                let (pipe, _) = self.pipe_and_block(ty)?;
                let qkv_key = (tag, w_buf as *const wgpu::Buffer as usize, out_sz, hc_epoch);
                if !fsc.bg_cache.contains_key(&qkv_key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: fsc.mat_dims_cache[&(rows, cols, blk)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: w_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &hc_mixed_buf,
                                    offset: 0,
                                    size: NonZeroU64::new(mixed_bytes),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: out_b,
                                    offset: 0,
                                    size: NonZeroU64::new(out_sz as u64),
                                }),
                            },
                        ],
                    });
                    fsc.bg_cache.insert(qkv_key, bg);
                }
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &fsc.bg_cache[&qkv_key], &[]);
                pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);
            } else {
                let (pipe, _) = self.gemm_pipe_and_block(ty)?;
                let qkv_key = (tag | 0x80, w_buf as *const wgpu::Buffer as usize, (m << 20) ^ rows, hc_epoch);
                if !fsc.bg_cache.contains_key(&qkv_key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: fsc.mat_dims_cache[&(rows, cols, blk)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: w_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &hc_mixed_buf,
                                    offset: 0,
                                    size: NonZeroU64::new(mixed_bytes),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: out_b,
                                    offset: 0,
                                    size: NonZeroU64::new(out_sz as u64),
                                }),
                            },
                            wgpu::BindGroupEntry { binding: 4, resource: sc.batch_cache[&m].as_entire_binding() },
                        ],
                    });
                    fsc.bg_cache.insert(qkv_key, bg);
                }
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &fsc.bg_cache[&qkv_key], &[]);
                pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), (m as u32).div_ceil(16));
            }
        }

        let kv_ptr = &kv_st.k_buf as *const wgpu::Buffer as usize;
        if m == 1 {
            let dims_slice = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &fsc.dims_ring_buf,
                offset: 0,
                size: NonZeroU64::new(std::mem::size_of::<FullAttnUniformDims>() as u64),
            });
            let r_key = (4u8, fw.qk_norm_buf as *const wgpu::Buffer as usize, kv_ptr, kv_st.kv_epoch);
            if !fsc.bg_cache.contains_key(&r_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.full_attn_qk_rope_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: dims_slice.clone() },
                        wgpu::BindGroupEntry { binding: 1, resource: fsc.q_full_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: fsc.k_in_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: fsc.v_in_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: fw.qk_norm_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: fsc.q_work_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: kv_st.k_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 7, resource: kv_st.v_buf.as_entire_binding() },
                    ],
                });
                fsc.bg_cache.insert(r_key, bg);
            }
            pass.set_pipeline(&self.full_attn_qk_rope_pipe);
            pass.set_bind_group(0, &fsc.bg_cache[&r_key], &[]);
            pass.dispatch_workgroups((fsc.n_heads + fsc.n_kv_heads) as u32, 1, 1);

            if kv_seq_len >= 16 {
                let n_splits = (kv_seq_len / 8).clamp(1, 32) as u32;
                let p1_key = (7u8, kv_ptr, 0usize, kv_st.kv_epoch);
                if !fsc.bg_cache.contains_key(&p1_key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.full_attn_gqa_splitk_p1_pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: dims_slice.clone() },
                            wgpu::BindGroupEntry { binding: 1, resource: fsc.q_work_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: kv_st.k_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: kv_st.v_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: fsc.splitk_buf.as_entire_binding() },
                        ],
                    });
                    fsc.bg_cache.insert(p1_key, bg);
                }
                pass.set_pipeline(&self.full_attn_gqa_splitk_p1_pipe);
                pass.set_bind_group(0, &fsc.bg_cache[&p1_key], &[]);
                pass.dispatch_workgroups(fsc.n_heads as u32, n_splits, 1);

                let p2_key = (8u8, 0usize, 0usize, 0u64);
                if !fsc.bg_cache.contains_key(&p2_key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.full_attn_gqa_splitk_p2_pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: dims_slice },
                            wgpu::BindGroupEntry { binding: 1, resource: fsc.q_work_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: fsc.splitk_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: fsc.ctx_out_buf.as_entire_binding() },
                        ],
                    });
                    fsc.bg_cache.insert(p2_key, bg);
                }
                pass.set_pipeline(&self.full_attn_gqa_splitk_p2_pipe);
                pass.set_bind_group(0, &fsc.bg_cache[&p2_key], &[]);
                pass.dispatch_workgroups(fsc.n_heads as u32, 1, 1);
            } else {
                let g_key = (5u8, kv_ptr, 0usize, kv_st.kv_epoch);
                if !fsc.bg_cache.contains_key(&g_key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.full_attn_gqa_pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: dims_slice },
                            wgpu::BindGroupEntry { binding: 1, resource: fsc.q_work_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: kv_st.k_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: kv_st.v_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: fsc.ctx_out_buf.as_entire_binding() },
                        ],
                    });
                    fsc.bg_cache.insert(g_key, bg);
                }
                pass.set_pipeline(&self.full_attn_gqa_pipe);
                pass.set_bind_group(0, &fsc.bg_cache[&g_key], &[]);
                pass.dispatch_workgroups(fsc.n_heads as u32, 1, 1);
            }
        } else {
            let r_key = (14u8, fw.qk_norm_buf as *const wgpu::Buffer as usize, kv_ptr, kv_st.kv_epoch);
            if !fsc.bg_cache.contains_key(&r_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.full_attn_qk_rope_batch_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: fsc.dims_ring_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: fsc.q_full_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: fsc.k_in_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: fsc.v_in_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: fw.qk_norm_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: fsc.q_work_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: kv_st.k_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 7, resource: kv_st.v_buf.as_entire_binding() },
                    ],
                });
                fsc.bg_cache.insert(r_key, bg);
            }
            pass.set_pipeline(&self.full_attn_qk_rope_batch_pipe);
            pass.set_bind_group(0, &fsc.bg_cache[&r_key], &[]);
            pass.dispatch_workgroups((fsc.n_heads + fsc.n_kv_heads) as u32, m as u32, 1);

            let g_key = (15u8, kv_ptr, 0usize, kv_st.kv_epoch);
            if !fsc.bg_cache.contains_key(&g_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.full_attn_gqa_batch_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: fsc.dims_ring_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: fsc.q_work_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: kv_st.k_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: kv_st.v_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: fsc.ctx_out_buf.as_entire_binding() },
                    ],
                });
                fsc.bg_cache.insert(g_key, bg);
            }
            pass.set_pipeline(&self.full_attn_gqa_batch_pipe);
            pass.set_bind_group(0, &fsc.bg_cache[&g_key], &[]);
            pass.dispatch_workgroups(fsc.n_heads as u32, m as u32, 1);
        }

        let r_u32 = emb_dim as u32;
        if m == 1 {
            let (op, _) = self.pipe_and_block(fw.o_ty)?;
            let o_key = (6u8, fw.o_buf as *const wgpu::Buffer as usize, emb_dim, ctx_dim as u64);
            if !fsc.bg_cache.contains_key(&o_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &op.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: fsc.mat_dims_cache[&(emb_dim, ctx_dim, o_blk)].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: fw.o_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &fsc.ctx_out_buf,
                                offset: 0,
                                size: NonZeroU64::new((ctx_dim * 4) as u64),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &fsc.o_out_buf,
                                offset: 0,
                                size: NonZeroU64::new((emb_dim * 4) as u64),
                            }),
                        },
                    ],
                });
                fsc.bg_cache.insert(o_key, bg);
            }
            pass.set_pipeline(op);
            pass.set_bind_group(0, &fsc.bg_cache[&o_key], &[]);
            pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);
        } else {
            let (op, _) = self.gemm_pipe_and_block(fw.o_ty)?;
            let o_key = (0x86u8, fw.o_buf as *const wgpu::Buffer as usize, m, ctx_dim as u64);
            if !fsc.bg_cache.contains_key(&o_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &op.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: fsc.mat_dims_cache[&(emb_dim, ctx_dim, o_blk)].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: fw.o_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &fsc.ctx_out_buf,
                                offset: 0,
                                size: NonZeroU64::new((m * ctx_dim * 4) as u64),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &fsc.o_out_buf,
                                offset: 0,
                                size: NonZeroU64::new((m * emb_dim * 4) as u64),
                            }),
                        },
                        wgpu::BindGroupEntry { binding: 4, resource: sc.batch_cache[&m].as_entire_binding() },
                    ],
                });
                fsc.bg_cache.insert(o_key, bg);
            }
            pass.set_pipeline(op);
            pass.set_bind_group(0, &fsc.bg_cache[&o_key], &[]);
            pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), (m as u32).div_ceil(16));
        }

        let c_key = (8u8, &fsc.o_out_buf as *const wgpu::Buffer as usize, 0usize, hc_epoch);
        if !sc.bg_cache.contains_key(&c_key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.hc_combine_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: sc.combine_dims_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sc.x_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: fsc.o_out_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: sc.inj_buf.as_entire_binding() },
                ],
            });
            sc.bg_cache.insert(c_key, bg);
        }
        pass.set_pipeline(&self.hc_combine_pipe);
        pass.set_bind_group(0, &sc.bg_cache[&c_key], &[]);
        pass.dispatch_workgroups(r_u32.div_ceil(64), hc as u32, m as u32);

        self.record_hc_mix_dispatches(pass, sc, 1, ffn_hc, m, f_d_blk, f_u_blk, r_blk)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_hc_head_logits_body(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        sc: &mut HcGpuScratch,
        hc_head: &HcMixGpuJob<'_>,
        out_buf: &wgpu::Buffer,
        out_ty: GgmlType,
        vocab_size: usize,
        m: usize,
        blks: (usize, usize, usize),
    ) -> Result<()> {
        let (d_blk, u_blk, o_blk) = blks;
        let emb_dim = hc_head.emb_dim;
        let mixed_bytes = (m * emb_dim * 4) as u64;
        let logits_bytes = (m * vocab_size * 4) as u64;
        self.record_hc_mix_dispatches(pass, sc, 2, hc_head, m, d_blk, u_blk, None)?;
        let r_u32 = vocab_size as u32;
        if m == 1 {
            let (op, _) = self.pipe_and_block(out_ty)?;
            let o_key = (9u8, out_buf as *const wgpu::Buffer as usize, vocab_size, sc.alloc_epoch);
            if !sc.bg_cache.contains_key(&o_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &op.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: sc.dims_cache[&(vocab_size, emb_dim, o_blk)].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: out_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &sc.mixed_buf,
                                offset: 0,
                                size: NonZeroU64::new(mixed_bytes),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &sc.router_buf,
                                offset: 0,
                                size: NonZeroU64::new(logits_bytes),
                            }),
                        },
                    ],
                });
                sc.bg_cache.insert(o_key, bg);
            }
            pass.set_pipeline(op);
            pass.set_bind_group(0, &sc.bg_cache[&o_key], &[]);
            pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);
        } else {
            let (op, _) = self.gemm_pipe_and_block(out_ty)?;
            let o_key = (0x89u8, out_buf as *const wgpu::Buffer as usize, m ^ (vocab_size << 8), sc.alloc_epoch);
            if !sc.bg_cache.contains_key(&o_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &op.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: sc.dims_cache[&(vocab_size, emb_dim, o_blk)].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: out_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &sc.mixed_buf,
                                offset: 0,
                                size: NonZeroU64::new(mixed_bytes),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &sc.router_buf,
                                offset: 0,
                                size: NonZeroU64::new(logits_bytes),
                            }),
                        },
                        wgpu::BindGroupEntry { binding: 4, resource: sc.batch_cache[&m].as_entire_binding() },
                    ],
                });
                sc.bg_cache.insert(o_key, bg);
            }
            pass.set_pipeline(op);
            pass.set_bind_group(0, &sc.bg_cache[&o_key], &[]);
            pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), (m as u32).div_ceil(16));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_moe_resident3_body(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        sc: &HcGpuScratch,
        moe_sc: &mut MoeGpuScratch,
        slab: &ResidentSlab3<'_>,
        spec: &ResidentLayerSpec<'_>,
        cfg: &ResidentTokenConfig,
        gu_blk: usize,
        d_blk: usize,
    ) -> Result<()> {
        let emb_dim = moe_sc.emb_dim;
        let ffn_dim = moe_sc.ffn_dim;
        let top_k = cfg.top_k;
        let m = cfg.batch_m;
        let has_shexp = spec.shexp_gu.is_some() && spec.shexp_down.is_some();
        let n_slots = top_k + usize::from(has_shexp);
        let total_routed = m * top_k;
        let emb_slice_sz = NonZeroU64::new((emb_dim * 4) as u64);
        let ffn_slice_sz = NonZeroU64::new((ffn_dim * 4) as u64);
        let ffn_stride_b = (moe_sc.ffn_stride_f * 4) as u64;
        let emb_stride_b = (moe_sc.emb_stride_f * 4) as u64;
        let hc_epoch = sc.alloc_epoch;

        let rp_key = (spec.layer_idx, slab.slots_per_bank, top_k);
        let rp_buf_ptr = &moe_sc.route_params_cache[&rp_key] as *const wgpu::Buffer as usize;
        let route_key = (20u8, rp_buf_ptr, spec.shexp_gate_inp.map(|b| b as *const wgpu::Buffer as usize).unwrap_or(0), hc_epoch);
        if !moe_sc.bg_cache.contains_key(&route_key) {
            let shexp_inp_buf = spec.shexp_gate_inp.unwrap_or(&moe_sc.dummy_shexp_inp);
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.moe_gpu_route_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: moe_sc.route_params_cache[&rp_key].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sc.router_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: sc.mixed_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: shexp_inp_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: slab.dir_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: moe_sc.gu_slot_offs_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: moe_sc.down_slot_offs_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: moe_sc.weights_buf.as_entire_binding() },
                ],
            });
            moe_sc.bg_cache.insert(route_key, bg);
        }
        pass.set_pipeline(&self.moe_gpu_route_pipe);
        pass.set_bind_group(0, &moe_sc.bg_cache[&route_key], &[]);
        pass.dispatch_workgroups(m as u32, 1, 1);

        let (gu_pipe, _) = self.slab3_gu_pipe_and_block(spec.gate_ty, spec.up_ty).unwrap();
        let gu_k0 = (21u8, usize::from(matches!(spec.gate_ty, GgmlType::IQ4XS)), 0usize, hc_epoch);
        if !moe_sc.bg_cache.contains_key(&gu_k0) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &gu_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: moe_sc.slab_gu_dims_cache[&(ffn_dim, emb_dim, gu_blk, moe_sc.ffn_stride_f)].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sc.mixed_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: moe_sc.swiglu_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: moe_sc.gu_slot_offs_buf.as_entire_binding() },
                ],
            });
            moe_sc.bg_cache.insert(gu_k0, bg);
        }
        let gu_k1 = (
            22u8,
            (slab.g_banks[0] as *const wgpu::Buffer as usize) ^ (slab.u_banks[0] as *const wgpu::Buffer as usize),
            usize::from(matches!(spec.gate_ty, GgmlType::IQ4XS)),
            0u64,
        );
        moe_sc.bg_cache.entry(gu_k1).or_insert_with(|| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &gu_pipe.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: slab.g_banks[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: slab.g_banks[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: slab.g_banks[2].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: slab.u_banks[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: slab.u_banks[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: slab.u_banks[2].as_entire_binding() },
                ],
            })
        });
        pass.set_pipeline(gu_pipe);
        pass.set_bind_group(0, &moe_sc.bg_cache[&gu_k0], &[]);
        pass.set_bind_group(1, &moe_sc.bg_cache[&gu_k1], &[]);
        let r_ffn = ffn_dim as u32;
        pass.dispatch_workgroups(r_ffn.min(65535), r_ffn.div_ceil(65535), total_routed as u32);

        if let Some((sg_buf, sg_ty, su_buf, su_ty)) = spec.shexp_gu {
            let (sh_gu_pipe, sh_gu_blk) = self.fused_gu_pipe_and_block(sg_ty, su_ty).unwrap();
            for t in 0..m {
                let slot_i = total_routed + t;
                let sh_key = (
                    23u8,
                    sg_buf as *const wgpu::Buffer as usize,
                    (t << 16) | slot_i,
                    hc_epoch ^ ((su_buf as *const wgpu::Buffer as usize) as u64),
                );
                if !moe_sc.bg_cache.contains_key(&sh_key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &sh_gu_pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: moe_sc.gemv_dims_cache[&(ffn_dim, emb_dim, sh_gu_blk)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: sg_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: su_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &sc.mixed_buf,
                                    offset: (t * emb_dim * 4) as u64,
                                    size: emb_slice_sz,
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &moe_sc.swiglu_buf,
                                    offset: (slot_i as u64) * ffn_stride_b,
                                    size: ffn_slice_sz,
                                }),
                            },
                        ],
                    });
                    moe_sc.bg_cache.insert(sh_key, bg);
                }
                pass.set_pipeline(sh_gu_pipe);
                pass.set_bind_group(0, &moe_sc.bg_cache[&sh_key], &[]);
                pass.dispatch_workgroups(r_ffn.min(65535), r_ffn.div_ceil(65535), 1);
            }
        }

        let (d_pipe, _) = self.slab3_down_pipe_and_block(spec.down_ty).unwrap();
        let d_k0 = (24u8, usize::from(matches!(spec.down_ty, GgmlType::IQ4XS)), 0usize, 0u64);
        if !moe_sc.bg_cache.contains_key(&d_k0) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &d_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: moe_sc.slab_down_dims_cache[&(emb_dim, ffn_dim, d_blk, moe_sc.emb_stride_f)].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: moe_sc.swiglu_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: moe_sc.down_out_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: moe_sc.down_slot_offs_buf.as_entire_binding() },
                ],
            });
            moe_sc.bg_cache.insert(d_k0, bg);
        }
        let d_k1 = (
            25u8,
            slab.d_banks[0] as *const wgpu::Buffer as usize,
            usize::from(matches!(spec.down_ty, GgmlType::IQ4XS)),
            0u64,
        );
        moe_sc.bg_cache.entry(d_k1).or_insert_with(|| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &d_pipe.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: slab.d_banks[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: slab.d_banks[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: slab.d_banks[2].as_entire_binding() },
                ],
            })
        });
        pass.set_pipeline(d_pipe);
        pass.set_bind_group(0, &moe_sc.bg_cache[&d_k0], &[]);
        pass.set_bind_group(1, &moe_sc.bg_cache[&d_k1], &[]);
        let r_emb = emb_dim as u32;
        pass.dispatch_workgroups(r_emb.min(65535), r_emb.div_ceil(65535), total_routed as u32);

        if let Some((sd_buf, sd_ty)) = spec.shexp_down {
            let (sh_d_pipe, sh_d_blk) = self.pipe_and_block(sd_ty)?;
            for t in 0..m {
                let slot_i = total_routed + t;
                let sh_d_key = (26u8, sd_buf as *const wgpu::Buffer as usize, slot_i, 0u64);
                if !moe_sc.bg_cache.contains_key(&sh_d_key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &sh_d_pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: moe_sc.gemv_dims_cache[&(emb_dim, ffn_dim, sh_d_blk)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: sd_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &moe_sc.swiglu_buf,
                                    offset: (slot_i as u64) * ffn_stride_b,
                                    size: ffn_slice_sz,
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &moe_sc.down_out_buf,
                                    offset: (slot_i as u64) * emb_stride_b,
                                    size: emb_slice_sz,
                                }),
                            },
                        ],
                    });
                    moe_sc.bg_cache.insert(sh_d_key, bg);
                }
                pass.set_pipeline(sh_d_pipe);
                pass.set_bind_group(0, &moe_sc.bg_cache[&sh_d_key], &[]);
                pass.dispatch_workgroups(r_emb.min(65535), r_emb.div_ceil(65535), 1);
            }
        }

        let sc_key = (7u8, &sc.x_buf as *const wgpu::Buffer as usize, (m << 16) | n_slots, hc_epoch ^ ((cfg.hc as u64) << 40));
        if !moe_sc.bg_cache.contains_key(&sc_key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.moe_sum_hc_combine_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: moe_sc.slab_gu_dims_cache[&(n_slots, cfg.hc, (m << 17) | top_k, 9)].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: moe_sc.down_out_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: moe_sc.weights_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: sc.x_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: sc.inj_buf.as_entire_binding() },
                ],
            });
            moe_sc.bg_cache.insert(sc_key, bg);
        }
        pass.set_pipeline(&self.moe_sum_hc_combine_pipe);
        pass.set_bind_group(0, &moe_sc.bg_cache[&sc_key], &[]);
        pass.dispatch_workgroups(r_emb.div_ceil(64), m as u32, 1);
        Ok(())
    }

    fn record_argmax_body(&self, pass: &mut wgpu::ComputePass<'_>, sc: &mut HcGpuScratch, vocab_size: usize) {
        let p1_key = (0xA1u8, vocab_size, 0usize, sc.alloc_epoch);
        if !sc.bg_cache.contains_key(&p1_key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.argmax_p1_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: sc.argmax_dims_buf.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &sc.router_buf,
                            offset: 0,
                            size: NonZeroU64::new((vocab_size * 4) as u64),
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 2, resource: sc.argmax_val_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: sc.argmax_idx_buf.as_entire_binding() },
                ],
            });
            sc.bg_cache.insert(p1_key, bg);
        }
        pass.set_pipeline(&self.argmax_p1_pipe);
        pass.set_bind_group(0, &sc.bg_cache[&p1_key], &[]);
        pass.dispatch_workgroups(256, 1, 1);

        let p2_key = (0xA2u8, 0usize, 0usize, sc.alloc_epoch);
        if !sc.bg_cache.contains_key(&p2_key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.argmax_p2_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: sc.argmax_val_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sc.argmax_idx_buf.as_entire_binding() },
                ],
            });
            sc.bg_cache.insert(p2_key, bg);
        }
        pass.set_pipeline(&self.argmax_p2_pipe);
        pass.set_bind_group(0, &sc.bg_cache[&p2_key], &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Execute a contiguous range of layers `[..]` for `batch_m` tokens + optional `hc_head -> logits` in ONE single Vulkan `queue.submit()`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_resident_token_pass(
        &self,
        tok_hc_x: Option<&[f32]>,
        cfg: &ResidentTokenConfig,
        slab: &ResidentSlab3<'_>,
        layers: &mut [ResidentLayerSpec<'_>],
        gdn_scratch: &mut GdnGpuScratch,
        fsc: &mut FullAttnGpuScratch,
        moe_sc: &mut MoeGpuScratch,
        head_opt: Option<(&HcMixGpuJob<'_>, &wgpu::Buffer)>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let (lg, hx, _) = self.execute_resident_token_pass_ex(
            tok_hc_x,
            cfg,
            slab,
            layers,
            gdn_scratch,
            fsc,
            moe_sc,
            head_opt,
            false,
        )?;
        Ok((lg, hx))
    }

    /// Like `execute_resident_token_pass`, optionally reducing head logits on GPU and reading back only `4` bytes (`argmax_only`).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_resident_token_pass_ex(
        &self,
        tok_hc_x: Option<&[f32]>,
        cfg: &ResidentTokenConfig,
        slab: &ResidentSlab3<'_>,
        layers: &mut [ResidentLayerSpec<'_>],
        gdn_scratch: &mut GdnGpuScratch,
        fsc: &mut FullAttnGpuScratch,
        moe_sc: &mut MoeGpuScratch,
        head_opt: Option<(&HcMixGpuJob<'_>, &wgpu::Buffer)>,
        argmax_only: bool,
    ) -> Result<(Vec<f32>, Vec<f32>, Option<u32>)> {
        let m = cfg.batch_m;
        let hc = cfg.hc;
        let emb_dim = cfg.emb_dim;
        let hc_dim = hc * emb_dim;
        if m == 0
            || m > fsc.max_tokens
            || m > gdn_scratch.max_tokens
            || m > moe_sc.max_tokens
            || tok_hc_x.is_some_and(|x| x.len() != m * hc_dim)
            || layers.is_empty()
        {
            bail!("resident_token_pass dimension/layer/batch mismatch m={m}");
        }
        let min_align = (self.device.limits().min_storage_buffer_offset_alignment as usize).max(256);
        if m > 1 && !(emb_dim * 4).is_multiple_of(min_align) && layers.iter().any(|l| l.shexp_gu.is_some()) {
            bail!("resident_token_pass m>1 requires emb_dim*4 aligned to {min_align} when shexp present");
        }
        let low_rank = layers[0].attn_hc.low_rank;
        let attn_stride = low_rank + hc;
        let ffn_low_rank = layers[0].ffn_hc.low_rank;
        let ffn_stride = if layers[0].ffn_hc.has_inject { ffn_low_rank + hc } else { ffn_low_rank };
        let (head_low_rank, head_stride) = if let Some((hc_head, _)) = head_opt {
            (
                hc_head.low_rank,
                if hc_head.has_inject { hc_head.low_rank + hc } else { hc_head.low_rank },
            )
        } else {
            (low_rank, low_rank)
        };
        let rms_eps = layers[0].attn_hc.rms_eps;
        let ffn_dim = moe_sc.ffn_dim;

        let x_bytes = (m * hc_dim * 4) as u64;
        let li_bytes = (m * attn_stride.max(ffn_stride).max(head_stride) * 4) as u64;
        let lo_bytes = (m * low_rank.max(ffn_low_rank).max(head_low_rank) * 4) as u64;
        let inj_bytes = (m * hc * 4) as u64;
        let mixed_bytes = (m * emb_dim * 4) as u64;
        let use_gpu_argmax = argmax_only && m == 1 && head_opt.is_some();
        let logits_bytes = if head_opt.is_some() { (m * cfg.vocab_size * 4) as u64 } else { 0 };
        let copy_logits_bytes = if use_gpu_argmax {
            0
        } else {
            logits_bytes
        };
        let copy_argmax_bytes = if use_gpu_argmax { 4u64 } else { 0u64 };
        let router_bytes = logits_bytes.max((m * cfg.n_experts * 4) as u64);
        let x_copy = if cfg.readback_x_hc { x_bytes } else { 0 };
        let off_logits = 0u64;
        let off_x = (copy_logits_bytes.max(copy_argmax_bytes)).next_multiple_of(256);
        let total_stage = (off_x + x_copy).max(64);

        let mut sc_guard = self.hc_scratch.lock().unwrap();
        let sc = &mut *sc_guard;
        sc.ensure_all(&self.device, x_bytes, li_bytes, lo_bytes, inj_bytes, mixed_bytes, router_bytes, total_stage);
        if use_gpu_argmax && sc.last_argmax_n != cfg.vocab_size {
            self.queue.write_buffer(
                &sc.argmax_dims_buf,
                0,
                bytemuck::bytes_of(&UniformDims { a: cfg.vocab_size as u32, b: 0, c: 0, pad: 0 }),
            );
            sc.last_argmax_n = cfg.vocab_size;
        }
        if m > 1 {
            sc.batch_cache.entry(m).or_insert_with(|| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("hc_batch_m"),
                    contents: bytemuck::bytes_of(&UniformDims { a: m as u32, b: 0, c: 0, pad: 0 }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            });
        }

        let mut full_flags_opt: Option<(u32, bool, usize)> = None;
        let mut layer_plans = Vec::with_capacity(layers.len());
        let mut has_gdn = false;

        let head_blks = if let Some((hc_head, _)) = head_opt {
            Some((
                self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", head_stride, hc_dim, hc_head.down_ty, m)?,
                self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", hc_dim, hc_head.low_rank, hc_head.up_ty, m)?,
                self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", cfg.vocab_size, emb_dim, cfg.head_out_ty, m)?,
            ))
        } else {
            None
        };

        for l in layers.iter_mut() {
            let a_d_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", attn_stride, hc_dim, l.attn_hc.down_ty, m)?;
            let a_u_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", hc_dim, low_rank, l.attn_hc.up_ty, m)?;
            let f_d_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", ffn_stride, hc_dim, l.ffn_hc.down_ty, m)?;
            let f_u_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", hc_dim, ffn_low_rank, l.ffn_hc.up_ty, m)?;
            let r_blk = l.ffn_hc.router.map(|(_, rty, n_exp)| {
                self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", n_exp, emb_dim, rty, m)
                    .map(|b| (b, rty, n_exp))
            }).transpose()?;

            let (_, gu_blk) = self.slab3_gu_pipe_and_block(l.gate_ty, l.up_ty)
                .with_context(|| format!("resident_token_pass unsupported MoE GU ({:?}/{:?})", l.gate_ty, l.up_ty))?;
            let (_, d_blk) = self.slab3_down_pipe_and_block(l.down_ty)
                .with_context(|| format!("resident_token_pass unsupported MoE down ({:?})", l.down_ty))?;

            let has_shexp = l.shexp_gu.is_some() && l.shexp_down.is_some();
            let n_slots = cfg.top_k + usize::from(has_shexp);
            if m * n_slots > moe_sc.max_slots || n_slots > moe_sc.w_stride_f {
                bail!("resident_token_pass m*n_slots={} exceeds moe_sc cap", m * n_slots);
            }
            moe_sc.slab_gu_dims_cache.entry((n_slots, hc, (m << 17) | cfg.top_k, 9)).or_insert_with(|| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("moe_sum_combine_dims"),
                    contents: bytemuck::bytes_of(&MoeCombineUniform {
                        n_slots: n_slots as u32,
                        dim: emb_dim as u32,
                        stride: moe_sc.emb_stride_f as u32,
                        hc: hc as u32,
                        m: m as u32,
                        top_k: cfg.top_k as u32,
                        sh_base_f: (m * cfg.top_k * moe_sc.emb_stride_f) as u32,
                        has_shexp: u32::from(has_shexp),
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            });
            moe_sc.slab_gu_dims_cache.entry((ffn_dim, emb_dim, gu_blk, moe_sc.ffn_stride_f)).or_insert_with(|| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("moe_slab_gu_dims"),
                    contents: bytemuck::bytes_of(&UniformDims {
                        a: ffn_dim as u32,
                        b: emb_dim as u32,
                        c: (emb_dim / gu_blk) as u32,
                        pad: moe_sc.ffn_stride_f as u32,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            });
            moe_sc.slab_down_dims_cache.entry((emb_dim, ffn_dim, d_blk, moe_sc.emb_stride_f)).or_insert_with(|| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("moe_slab_down_dims"),
                    contents: bytemuck::bytes_of(&UniformDims {
                        a: emb_dim as u32,
                        b: ffn_dim as u32,
                        c: (ffn_dim / d_blk) as u32,
                        pad: moe_sc.emb_stride_f as u32,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            });
            if let Some((_, sg_ty, _, su_ty)) = l.shexp_gu {
                let (_, sh_gu_blk) = self.fused_gu_pipe_and_block(sg_ty, su_ty)
                    .context("resident_token_pass unsupported shexp GU quant")?;
                moe_sc.gemv_dims_cache.entry((ffn_dim, emb_dim, sh_gu_blk)).or_insert_with(|| {
                    self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("moe_gemv_dims"),
                        contents: bytemuck::bytes_of(&UniformDims {
                            a: ffn_dim as u32,
                            b: emb_dim as u32,
                            c: (emb_dim / sh_gu_blk) as u32,
                            pad: 0,
                        }),
                        usage: wgpu::BufferUsages::UNIFORM,
                    })
                });
            }
            if let Some((_, sd_ty)) = l.shexp_down {
                let (_, sh_d_blk) = self.pipe_and_block(sd_ty)?;
                moe_sc.gemv_dims_cache.entry((emb_dim, ffn_dim, sh_d_blk)).or_insert_with(|| {
                    self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("moe_gemv_dims"),
                        contents: bytemuck::bytes_of(&UniformDims {
                            a: emb_dim as u32,
                            b: ffn_dim as u32,
                            c: (ffn_dim / sh_d_blk) as u32,
                            pad: 0,
                        }),
                        usage: wgpu::BufferUsages::UNIFORM,
                    })
                });
            }
            moe_sc.route_params_cache.entry((l.layer_idx, slab.slots_per_bank, cfg.top_k)).or_insert_with(|| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("moe_route_params"),
                    contents: bytemuck::bytes_of(&RouteParamsUniform {
                        layer_idx: l.layer_idx as u32,
                        n_experts: cfg.n_experts as u32,
                        top_k: cfg.top_k as u32,
                        slots_per_bank: slab.slots_per_bank as u32,
                        g_words: slab.g_words as u32,
                        u_words: slab.u_words as u32,
                        d_words: slab.d_words as u32,
                        emb_dim: emb_dim as u32,
                        ffn_stride_f: moe_sc.ffn_stride_f as u32,
                        emb_stride_f: moe_sc.emb_stride_f as u32,
                        has_shexp: u32::from(has_shexp && l.shexp_gate_inp.is_some()),
                        _p0: 0,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            });

            match &mut l.attn {
                ResidentAttnSpec::Linear { w, .. } => {
                    has_gdn = true;
                    let qkv_blk = self.ensure_hc_dim(&mut gdn_scratch.qkv_dims_cache, "gdn_mat_dims", gdn_scratch.qkvz_dim, emb_dim, w.qkv_gate_ty, m)?;
                    let ba_blk = self.ensure_hc_dim(&mut gdn_scratch.qkv_dims_cache, "gdn_mat_dims", gdn_scratch.ba_dim, emb_dim, w.beta_alpha_ty, m)?;
                    let out_blk = self.ensure_hc_dim(&mut gdn_scratch.qkv_dims_cache, "gdn_mat_dims", emb_dim, gdn_scratch.v_dim, w.ssm_out_ty, m)?;
                    layer_plans.push((a_d_blk, a_u_blk, f_d_blk, f_u_blk, r_blk, qkv_blk, ba_blk, out_blk, 0usize, gu_blk, d_blk));
                }
                ResidentAttnSpec::Full { kv_st, w } => {
                    self.ensure_full_attn_kv_cap(kv_st, cfg.kv_write_len);
                    let fl = (u32::from(w.has_q_norm)) | (u32::from(w.has_k_norm) << 1);
                    if let Some(prev) = full_flags_opt {
                        if prev != (fl, w.gated_q, w.q_rows) {
                            bail!("resident_token_pass heterogeneous full_attn flags unsupported");
                        }
                    } else {
                        full_flags_opt = Some((fl, w.gated_q, w.q_rows));
                    }
                    let ctx_dim = fsc.n_heads * fsc.head_dim;
                    let kv_dim = fsc.n_kv_heads * fsc.head_dim;
                    let q_blk = self.ensure_hc_dim(&mut fsc.mat_dims_cache, "fa_mat_dims", w.q_rows, emb_dim, w.q_ty, m)?;
                    let k_blk = self.ensure_hc_dim(&mut fsc.mat_dims_cache, "fa_mat_dims", kv_dim, emb_dim, w.k_ty, m)?;
                    let v_blk = self.ensure_hc_dim(&mut fsc.mat_dims_cache, "fa_mat_dims", kv_dim, emb_dim, w.v_ty, m)?;
                    let o_blk = self.ensure_hc_dim(&mut fsc.mat_dims_cache, "fa_mat_dims", emb_dim, ctx_dim, w.o_ty, m)?;
                    layer_plans.push((a_d_blk, a_u_blk, f_d_blk, f_u_blk, r_blk, q_blk, k_blk, v_blk, o_blk, gu_blk, d_blk));
                }
            }
        }

        if let Some(xs) = tok_hc_x {
            self.queue.write_buffer(&sc.x_buf, 0, bytemuck::cast_slice(xs));
        }
        self.write_hc_fused_uniforms(
            sc,
            m,
            hc,
            emb_dim,
            low_rank,
            attn_stride,
            ffn_low_rank,
            ffn_stride,
            head_low_rank,
            head_stride,
            rms_eps,
        );
        if has_gdn {
            if m > 1 && !(gdn_scratch.ba_dim * 4).is_multiple_of(min_align) {
                bail!("resident_token_pass ba_dim not aligned for batched GDN");
            }
            self.write_gdn_uniforms(gdn_scratch, cfg.h_k, cfg.h_v, cfg.s_k, cfg.s_v, cfg.d_conv, rms_eps, m);
        }
        if let Some((flags, gated_q, q_row)) = full_flags_opt {
            let kv_dim = fsc.n_kv_heads * fsc.head_dim;
            let ctx_dim = fsc.n_heads * fsc.head_dim;
            let kv_base = cfg.kv_write_len.saturating_sub(m);
            let mut dims_vec = Vec::with_capacity(m);
            for t in 0..m {
                dims_vec.push(FullAttnUniformDims {
                    n_heads: fsc.n_heads as u32,
                    n_kv_heads: fsc.n_kv_heads as u32,
                    head_dim: fsc.head_dim as u32,
                    rope_dim: fsc.rope_dim as u32,
                    pos: (cfg.pos + t) as u32,
                    kv_seq_len: (kv_base + t + 1) as u32,
                    gated_q: u32::from(gated_q),
                    flags,
                    eps_bits: rms_eps.to_bits(),
                    freq_base_bits: cfg.freq_base.to_bits(),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: q_row as u32,
                    _p4: kv_dim as u32,
                    _p5: ctx_dim as u32,
                });
            }
            self.queue.write_buffer(&fsc.dims_ring_buf, 0, bytemuck::cast_slice(&dims_vec));
        }

        let has_any_snaps = m > 1 && layers.iter().any(|l| !l.gdn_snaps.is_empty());
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        if !has_any_snaps {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            for (l, plan) in layers.iter().zip(layer_plans.iter()) {
                let (a_d_blk, a_u_blk, f_d_blk, f_u_blk, r_blk, b0, b1, b2, b3, gu_blk, d_blk) = *plan;
                match &l.attn {
                    ResidentAttnSpec::Linear { st, w } => {
                        let hc_mixed_buf = sc.mixed_buf.clone();
                        self.record_hc_mix_dispatches(&mut pass, sc, 0, &l.attn_hc, m, a_d_blk, a_u_blk, None)?;
                        self.record_gdn_dispatches(&mut pass, gdn_scratch, st, w, &hc_mixed_buf, m, cfg.h_v, b0, b1, b2, sc.alloc_epoch)?;
                        self.record_linear_hc_tail(&mut pass, sc, gdn_scratch, &l.ffn_hc, m, emb_dim, hc, f_d_blk, f_u_blk, r_blk)?;
                    }
                    ResidentAttnSpec::Full { kv_st, w } => {
                        self.record_full_hc_step_body(
                            &mut pass,
                            sc,
                            fsc,
                            kv_st,
                            w,
                            &l.attn_hc,
                            &l.ffn_hc,
                            m,
                            cfg.kv_write_len,
                            (a_d_blk, a_u_blk, f_d_blk, f_u_blk, r_blk, b0, b1, b2, b3),
                        )?;
                    }
                }
                self.record_moe_resident3_body(&mut pass, sc, moe_sc, slab, l, cfg, gu_blk, d_blk)?;
            }
            if let (Some((hc_head, head_out_buf)), Some(hblks)) = (head_opt, head_blks) {
                self.record_hc_head_logits_body(
                    &mut pass,
                    sc,
                    hc_head,
                    head_out_buf,
                    cfg.head_out_ty,
                    cfg.vocab_size,
                    m,
                    hblks,
                )?;
                if use_gpu_argmax {
                    self.record_argmax_body(&mut pass, sc, cfg.vocab_size);
                }
            }
        } else {
            for (l, plan) in layers.iter().zip(layer_plans.iter()) {
                let (a_d_blk, a_u_blk, f_d_blk, f_u_blk, r_blk, b0, b1, b2, b3, gu_blk, d_blk) = *plan;
                match &l.attn {
                    ResidentAttnSpec::Linear { st, w } if !l.gdn_snaps.is_empty() => {
                        {
                            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                            let hc_mixed_buf = sc.mixed_buf.clone();
                            self.record_hc_mix_dispatches(&mut pass, sc, 0, &l.attn_hc, m, a_d_blk, a_u_blk, None)?;
                            self.record_gdn_proj_dispatches(&mut pass, gdn_scratch, w, &hc_mixed_buf, m, b0, b1, sc.alloc_epoch)?;
                            self.record_gdn_step_dispatch(&mut pass, gdn_scratch, st, w, 0, cfg.h_v);
                        }
                        for t in 0..m {
                            if t > 0 {
                                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                                self.record_gdn_step_dispatch(&mut pass, gdn_scratch, st, w, t, cfg.h_v);
                            }
                            if let Some(snap) = l.gdn_snaps.get(t) {
                                enc.copy_buffer_to_buffer(&st.conv_hist_buf, 0, &snap.conv_hist_buf, 0, snap.conv_hist_bytes.min(st.conv_hist_bytes));
                                enc.copy_buffer_to_buffer(&st.ssm_state_buf, 0, &snap.ssm_state_buf, 0, snap.ssm_state_bytes.min(st.ssm_state_bytes));
                            }
                        }
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                        self.record_gdn_out_dispatch(&mut pass, gdn_scratch, w, m, b2)?;
                        self.record_linear_hc_tail(&mut pass, sc, gdn_scratch, &l.ffn_hc, m, emb_dim, hc, f_d_blk, f_u_blk, r_blk)?;
                        self.record_moe_resident3_body(&mut pass, sc, moe_sc, slab, l, cfg, gu_blk, d_blk)?;
                    }
                    ResidentAttnSpec::Linear { st, w } => {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                        let hc_mixed_buf = sc.mixed_buf.clone();
                        self.record_hc_mix_dispatches(&mut pass, sc, 0, &l.attn_hc, m, a_d_blk, a_u_blk, None)?;
                        self.record_gdn_dispatches(&mut pass, gdn_scratch, st, w, &hc_mixed_buf, m, cfg.h_v, b0, b1, b2, sc.alloc_epoch)?;
                        self.record_linear_hc_tail(&mut pass, sc, gdn_scratch, &l.ffn_hc, m, emb_dim, hc, f_d_blk, f_u_blk, r_blk)?;
                        self.record_moe_resident3_body(&mut pass, sc, moe_sc, slab, l, cfg, gu_blk, d_blk)?;
                    }
                    ResidentAttnSpec::Full { kv_st, w } => {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                        self.record_full_hc_step_body(
                            &mut pass,
                            sc,
                            fsc,
                            kv_st,
                            w,
                            &l.attn_hc,
                            &l.ffn_hc,
                            m,
                            cfg.kv_write_len,
                            (a_d_blk, a_u_blk, f_d_blk, f_u_blk, r_blk, b0, b1, b2, b3),
                        )?;
                        self.record_moe_resident3_body(&mut pass, sc, moe_sc, slab, l, cfg, gu_blk, d_blk)?;
                    }
                }
            }
            if let (Some((hc_head, head_out_buf)), Some(hblks)) = (head_opt, head_blks) {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                self.record_hc_head_logits_body(
                    &mut pass,
                    sc,
                    hc_head,
                    head_out_buf,
                    cfg.head_out_ty,
                    cfg.vocab_size,
                    m,
                    hblks,
                )?;
                if use_gpu_argmax {
                    self.record_argmax_body(&mut pass, sc, cfg.vocab_size);
                }
            }
        }

        if copy_argmax_bytes > 0 {
            enc.copy_buffer_to_buffer(&sc.argmax_idx_buf, 0, &sc.staging_buf, 0, copy_argmax_bytes);
        } else if copy_logits_bytes > 0 {
            enc.copy_buffer_to_buffer(&sc.router_buf, 0, &sc.staging_buf, off_logits, copy_logits_bytes);
        }
        if x_copy > 0 {
            enc.copy_buffer_to_buffer(&sc.x_buf, 0, &sc.staging_buf, off_x, x_copy);
        }
        self.queue.submit(Some(enc.finish()));
        if copy_argmax_bytes > 0 || copy_logits_bytes > 0 || x_copy > 0 {
            let (tx, rx) = std::sync::mpsc::channel();
            sc.staging_buf.slice(..total_stage).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()??;
            let view = sc.staging_buf.slice(..total_stage).get_mapped_range();
            let all_bytes: &[u8] = &view;
            let argmax_tok = if copy_argmax_bytes > 0 {
                Some(u32::from_le_bytes(all_bytes[0..4].try_into().unwrap()))
            } else {
                None
            };
            let lg = if copy_logits_bytes > 0 {
                bytemuck::cast_slice(&all_bytes[off_logits as usize..(off_logits + copy_logits_bytes) as usize]).to_vec()
            } else {
                Vec::new()
            };
            let rx_x = if x_copy > 0 {
                bytemuck::cast_slice(&all_bytes[off_x as usize..(off_x + x_copy) as usize]).to_vec()
            } else {
                Vec::new()
            };
            drop(view);
            sc.staging_buf.unmap();
            return Ok((lg, rx_x, argmax_tok));
        }
        Ok((Vec::new(), Vec::new(), None))
    }

    /// Read current `hc_scratch.x_buf` back to CPU (`hc * emb_dim` floats) when leaving chained GPU path.
    pub fn read_hc_x_from_gpu(&self, hc: usize, emb_dim: usize) -> Result<Vec<f32>> {
        let x_bytes = (hc * emb_dim * 4) as u64;
        let mut sc_guard = self.hc_scratch.lock().unwrap();
        let sc = &mut *sc_guard;
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(&sc.x_buf, 0, &sc.staging_buf, 0, x_bytes);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        sc.staging_buf.slice(..x_bytes).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()??;
        let view = sc.staging_buf.slice(..x_bytes).get_mapped_range();
        let out = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        sc.staging_buf.unmap();
        Ok(out)
    }

    /// Apply `hc_combine` directly on GPU (`hc_sc.x_buf += ffn_out * gate(hc_sc.inj_buf)`), submitting non-blocking.
    pub fn apply_hc_combine_on_gpu(&self, ffn_out: &[f32], hc: usize, emb_dim: usize) -> Result<()> {
        if ffn_out.len() != emb_dim {
            bail!("apply_hc_combine_on_gpu len mismatch");
        }
        let mut sc_guard = self.hc_scratch.lock().unwrap();
        let sc = &mut *sc_guard;
        self.queue.write_buffer(&sc.gate_buf, 0, bytemuck::cast_slice(ffn_out));
        self.queue.write_buffer(
            &sc.combine_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims { a: hc as u32, b: emb_dim as u32, c: 0, pad: 0 }),
        );
        sc.last_dims_sig = None;
        let c_key = (10u8, &sc.gate_buf as *const wgpu::Buffer as usize, 0usize, sc.alloc_epoch);
        if !sc.bg_cache.contains_key(&c_key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.hc_combine_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: sc.combine_dims_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sc.x_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: sc.gate_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: sc.inj_buf.as_entire_binding() },
                ],
            });
            sc.bg_cache.insert(c_key, bg);
        }
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.hc_combine_pipe);
            pass.set_bind_group(0, &sc.bg_cache[&c_key], &[]);
            pass.dispatch_workgroups((emb_dim as u32).div_ceil(64), hc as u32, 1);
        }
        self.queue.submit(Some(enc.finish()));
        Ok(())
    }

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

    pub fn new_moe_scratch(&self, max_slots_per_tok: usize, emb_dim: usize, ffn_dim: usize) -> MoeGpuScratch {
        self.new_moe_scratch_batched(max_slots_per_tok, 1, emb_dim, ffn_dim)
    }

    pub fn new_moe_scratch_batched(
        &self,
        max_slots_per_tok: usize,
        max_tokens: usize,
        emb_dim: usize,
        ffn_dim: usize,
    ) -> MoeGpuScratch {
        let min_align_floats = (self.device.limits().min_storage_buffer_offset_alignment as usize / 4).max(64);
        let ffn_stride_f = ffn_dim.next_multiple_of(min_align_floats);
        let emb_stride_f = emb_dim.next_multiple_of(min_align_floats);
        let w_stride_f = max_slots_per_tok.next_multiple_of(min_align_floats);
        let max_slots = max_slots_per_tok * max_tokens;
        let mk_rw = |label: &str, bytes: u64| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(64),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let mk_uni = |label: &str| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<UniformDims>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        MoeGpuScratch {
            max_slots,
            max_tokens,
            emb_dim,
            ffn_dim,
            ffn_stride_f,
            emb_stride_f,
            w_stride_f,
            x_buf: mk_rw("moe_x", (max_tokens * emb_stride_f * 4) as u64),
            slot_x_buf: mk_rw("moe_slot_x", (max_slots * emb_stride_f * 4) as u64),
            gate_act_buf: mk_rw("moe_gate", (max_slots * ffn_stride_f * 4) as u64),
            up_act_buf: mk_rw("moe_up", (max_slots * ffn_stride_f * 4) as u64),
            swiglu_buf: mk_rw("moe_swiglu", (max_slots * ffn_stride_f * 4) as u64),
            down_out_buf: mk_rw("moe_down", (max_slots * emb_stride_f * 4) as u64),
            weights_buf: mk_rw("moe_weights", (max_tokens * w_stride_f * 4) as u64),
            slot_idx_buf: mk_rw("moe_slot_idx", (max_tokens * w_stride_f * 4) as u64),
            gu_slot_offs_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("moe_gu_slot_offs"),
                size: ((max_slots * 16).max(256)) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            down_slot_offs_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("moe_down_slot_offs"),
                size: ((max_slots * 16).max(256)) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            dummy_shexp_inp: mk_rw("moe_dummy_sh_inp", 64),
            sum_out_buf: mk_rw("moe_sum", (max_tokens * emb_stride_f * 4) as u64),
            staging_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("moe_staging"),
                size: (max_tokens * emb_stride_f * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            swiglu_dims_buf: mk_uni("moe_swiglu_dims"),
            gather_dims_buf: mk_uni("moe_gather_dims"),
            sum_dims_cache: HashMap::new(),
            slab_gu_dims_cache: HashMap::new(),
            slab_down_dims_cache: HashMap::new(),
            gemv_dims_cache: HashMap::new(),
            route_params_cache: HashMap::new(),
            batch_dims_cache: HashMap::new(),
            bg_cache: HashMap::new(),
        }
    }

    /// Execute Top-K MoE experts (+ optional shared expert) in a single GPU submission with 0 intermediate readbacks.
    pub fn compute_moe_ffn_gpu(
        &self,
        scratch: &mut MoeGpuScratch,
        x: &[f32],
        slots: &[GpuMoeExpert<'_>],
    ) -> Result<Vec<f32>> {
        self.compute_moe_batch_gpu(scratch, &[x], &[slots])
    }

    /// Execute batched Top-K MoE across `m` tokens in ONE GPU submission with 0 intermediate readbacks (`[m * emb_dim]`).
    pub fn compute_moe_batch_gpu(
        &self,
        scratch: &mut MoeGpuScratch,
        xs: &[&[f32]],
        token_slots: &[&[GpuMoeExpert<'_>]],
    ) -> Result<Vec<f32>> {
        let m = xs.len();
        if m == 0 || m != token_slots.len() || m > scratch.max_tokens {
            bail!("moe batch size {m} invalid for max_tokens {}", scratch.max_tokens);
        }
        let emb_dim = scratch.emb_dim;
        let ffn_dim = scratch.ffn_dim;
        let total_slots: usize = token_slots.iter().map(|s| s.len()).sum();
        if total_slots == 0 || total_slots > scratch.max_slots {
            bail!("moe total_slots {total_slots} exceeds max {}", scratch.max_slots);
        }

        let ffn_stride_b = (scratch.ffn_stride_f * 4) as u64;
        let emb_stride_b = (scratch.emb_stride_f * 4) as u64;
        let w_stride_b = (scratch.w_stride_f * 4) as u64;
        let ffn_slice_sz = NonZeroU64::new((ffn_dim * 4) as u64);
        let emb_slice_sz = NonZeroU64::new((emb_dim * 4) as u64);

        let can_group_gemm = m >= 2
            && ffn_dim == scratch.ffn_stride_f
            && emb_dim == scratch.emb_stride_f
            && token_slots.iter().all(|slots| {
                slots.iter().all(|s| {
                    matches!(
                        (self.gemm_pipe_and_block(s.gate_ty), self.gemm_pipe_and_block(s.up_ty), self.gemm_pipe_and_block(s.down_ty)),
                        (Ok((_, gb)), Ok((_, ub)), Ok((_, db))) if emb_dim.is_multiple_of(gb) && emb_dim.is_multiple_of(ub) && ffn_dim.is_multiple_of(db)
                    )
                })
            });

        if can_group_gemm {
            struct ExpGroup<'a> {
                exp: GpuMoeExpert<'a>,
                g_start: usize,
                items: Vec<(usize, usize)>,
            }
            let mut groups: Vec<ExpGroup<'_>> = Vec::new();
            let mut key_map: HashMap<(usize, u64, usize, u64, usize, u64), usize> = HashMap::new();
            for (t, &slots) in token_slots.iter().enumerate() {
                if xs[t].len() != emb_dim || slots.is_empty() || slots.len() > scratch.w_stride_f {
                    bail!("moe batch token {t} invalid dims");
                }
                for (si, s) in slots.iter().enumerate() {
                    let key = (
                        s.gate_buf as *const wgpu::Buffer as usize,
                        s.gate_off,
                        s.up_buf as *const wgpu::Buffer as usize,
                        s.up_off,
                        s.down_buf as *const wgpu::Buffer as usize,
                        s.down_off,
                    );
                    if let Some(&gidx) = key_map.get(&key) {
                        groups[gidx].items.push((t, si));
                    } else {
                        let gidx = groups.len();
                        key_map.insert(key, gidx);
                        groups.push(ExpGroup {
                            exp: GpuMoeExpert {
                                weight: s.weight,
                                gate_buf: s.gate_buf,
                                gate_ty: s.gate_ty,
                                gate_off: s.gate_off,
                                gate_sz: s.gate_sz,
                                up_buf: s.up_buf,
                                up_ty: s.up_ty,
                                up_off: s.up_off,
                                up_sz: s.up_sz,
                                down_buf: s.down_buf,
                                down_ty: s.down_ty,
                                down_off: s.down_off,
                                down_sz: s.down_sz,
                            },
                            g_start: 0,
                            items: vec![(t, si)],
                        });
                    }
                }
            }

            let mut slot_x_host = vec![0.0f32; total_slots * emb_dim];
            let mut slot_idx_host = vec![0xFFFF_FFFFu32; m * scratch.w_stride_f];
            let mut weights_host = vec![0.0f32; m * scratch.w_stride_f];
            let mut cur_slot = 0usize;
            for grp in &mut groups {
                grp.g_start = cur_slot;
                for &(t, si) in &grp.items {
                    slot_x_host[cur_slot * emb_dim..(cur_slot + 1) * emb_dim].copy_from_slice(xs[t]);
                    slot_idx_host[t * scratch.w_stride_f + si] = cur_slot as u32;
                    weights_host[t * scratch.w_stride_f + si] = token_slots[t][si].weight;
                    cur_slot += 1;
                }
                let k = grp.items.len();
                if k >= 2 {
                    scratch.batch_dims_cache.entry(k).or_insert_with(|| {
                        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("moe_batch_k"),
                            contents: bytemuck::bytes_of(&UniformDims { a: k as u32, b: 0, c: 0, pad: 0 }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        })
                    });
                }
                for (rows, cols, blk) in [
                    (ffn_dim, emb_dim, self.pipe_and_block(grp.exp.gate_ty)?.1),
                    (ffn_dim, emb_dim, self.pipe_and_block(grp.exp.up_ty)?.1),
                    (emb_dim, ffn_dim, self.pipe_and_block(grp.exp.down_ty)?.1),
                ] {
                    scratch.gemv_dims_cache.entry((rows, cols, blk)).or_insert_with(|| {
                        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("moe_gemv_dims"),
                            contents: bytemuck::bytes_of(&UniformDims {
                                a: rows as u32,
                                b: cols as u32,
                                c: (cols / blk) as u32,
                                pad: 0,
                            }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        })
                    });
                }
            }

            self.queue.write_buffer(&scratch.slot_x_buf, 0, bytemuck::cast_slice(&slot_x_host));
            self.queue.write_buffer(&scratch.slot_idx_buf, 0, bytemuck::cast_slice(&slot_idx_host));
            self.queue.write_buffer(&scratch.weights_buf, 0, bytemuck::cast_slice(&weights_host));
            self.queue.write_buffer(
                &scratch.swiglu_dims_buf,
                0,
                bytemuck::bytes_of(&UniformDims {
                    a: total_slots as u32,
                    b: ffn_dim as u32,
                    c: scratch.ffn_stride_f as u32,
                    pad: 0,
                }),
            );
            self.queue.write_buffer(
                &scratch.gather_dims_buf,
                0,
                bytemuck::bytes_of(&UniformDims {
                    a: m as u32,
                    b: emb_dim as u32,
                    c: scratch.emb_stride_f as u32,
                    pad: scratch.w_stride_f as u32,
                }),
            );

            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                let ffn_u32 = ffn_dim as u32;
                let emb_u32 = emb_dim as u32;

                for grp in &groups {
                    let k = grp.items.len();
                    let x_off = (grp.g_start as u64) * emb_stride_b;
                    let out_off = (grp.g_start as u64) * ffn_stride_b;
                    let x_sz = NonZeroU64::new((k as u64) * emb_stride_b);
                    let ffn_sz = NonZeroU64::new((k as u64) * ffn_stride_b);

                    if k == 1 {
                        let (g_pipe, g_blk) = self.pipe_and_block(grp.exp.gate_ty)?;
                        let g_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &g_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: scratch.gemv_dims_cache[&(ffn_dim, emb_dim, g_blk)].as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(grp.exp.gate_buf, grp.exp.gate_off, grp.exp.gate_sz) },
                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.slot_x_buf, offset: x_off, size: x_sz }) },
                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.gate_act_buf, offset: out_off, size: ffn_sz }) },
                            ],
                        });
                        pass.set_pipeline(g_pipe);
                        pass.set_bind_group(0, &g_bg, &[]);
                        pass.dispatch_workgroups(ffn_u32.min(65535), ffn_u32.div_ceil(65535), 1);

                        let (u_pipe, u_blk) = self.pipe_and_block(grp.exp.up_ty)?;
                        let u_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &u_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: scratch.gemv_dims_cache[&(ffn_dim, emb_dim, u_blk)].as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(grp.exp.up_buf, grp.exp.up_off, grp.exp.up_sz) },
                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.slot_x_buf, offset: x_off, size: x_sz }) },
                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.up_act_buf, offset: out_off, size: ffn_sz }) },
                            ],
                        });
                        pass.set_pipeline(u_pipe);
                        pass.set_bind_group(0, &u_bg, &[]);
                        pass.dispatch_workgroups(ffn_u32.min(65535), ffn_u32.div_ceil(65535), 1);
                    } else {
                        let k_uni = &scratch.batch_dims_cache[&k];
                        let z = (k as u32).div_ceil(16);
                        let (g_pipe, g_blk) = self.gemm_pipe_and_block(grp.exp.gate_ty)?;
                        let g_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &g_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: scratch.gemv_dims_cache[&(ffn_dim, emb_dim, g_blk)].as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(grp.exp.gate_buf, grp.exp.gate_off, grp.exp.gate_sz) },
                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.slot_x_buf, offset: x_off, size: x_sz }) },
                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.gate_act_buf, offset: out_off, size: ffn_sz }) },
                                wgpu::BindGroupEntry { binding: 4, resource: k_uni.as_entire_binding() },
                            ],
                        });
                        pass.set_pipeline(g_pipe);
                        pass.set_bind_group(0, &g_bg, &[]);
                        pass.dispatch_workgroups(ffn_u32.min(65535), ffn_u32.div_ceil(65535), z);

                        let (u_pipe, u_blk) = self.gemm_pipe_and_block(grp.exp.up_ty)?;
                        let u_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &u_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: scratch.gemv_dims_cache[&(ffn_dim, emb_dim, u_blk)].as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(grp.exp.up_buf, grp.exp.up_off, grp.exp.up_sz) },
                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.slot_x_buf, offset: x_off, size: x_sz }) },
                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.up_act_buf, offset: out_off, size: ffn_sz }) },
                                wgpu::BindGroupEntry { binding: 4, resource: k_uni.as_entire_binding() },
                            ],
                        });
                        pass.set_pipeline(u_pipe);
                        pass.set_bind_group(0, &u_bg, &[]);
                        pass.dispatch_workgroups(ffn_u32.min(65535), ffn_u32.div_ceil(65535), z);
                    }
                }

                let sg_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.moe_swiglu_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: scratch.swiglu_dims_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: scratch.gate_act_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: scratch.up_act_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: scratch.swiglu_buf.as_entire_binding() },
                    ],
                });
                pass.set_pipeline(&self.moe_swiglu_pipe);
                pass.set_bind_group(0, &sg_bg, &[]);
                pass.dispatch_workgroups(((total_slots * ffn_dim) as u32).div_ceil(64), 1, 1);

                for grp in &groups {
                    let k = grp.items.len();
                    let act_off = (grp.g_start as u64) * ffn_stride_b;
                    let down_off = (grp.g_start as u64) * emb_stride_b;
                    let act_sz = NonZeroU64::new((k as u64) * ffn_stride_b);
                    let down_sz = NonZeroU64::new((k as u64) * emb_stride_b);

                    if k == 1 {
                        let (d_pipe, d_blk) = self.pipe_and_block(grp.exp.down_ty)?;
                        let d_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &d_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: scratch.gemv_dims_cache[&(emb_dim, ffn_dim, d_blk)].as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(grp.exp.down_buf, grp.exp.down_off, grp.exp.down_sz) },
                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.swiglu_buf, offset: act_off, size: act_sz }) },
                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.down_out_buf, offset: down_off, size: down_sz }) },
                            ],
                        });
                        pass.set_pipeline(d_pipe);
                        pass.set_bind_group(0, &d_bg, &[]);
                        pass.dispatch_workgroups(emb_u32.min(65535), emb_u32.div_ceil(65535), 1);
                    } else {
                        let k_uni = &scratch.batch_dims_cache[&k];
                        let z = (k as u32).div_ceil(16);
                        let (d_pipe, d_blk) = self.gemm_pipe_and_block(grp.exp.down_ty)?;
                        let d_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &d_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: scratch.gemv_dims_cache[&(emb_dim, ffn_dim, d_blk)].as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(grp.exp.down_buf, grp.exp.down_off, grp.exp.down_sz) },
                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.swiglu_buf, offset: act_off, size: act_sz }) },
                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.down_out_buf, offset: down_off, size: down_sz }) },
                                wgpu::BindGroupEntry { binding: 4, resource: k_uni.as_entire_binding() },
                            ],
                        });
                        pass.set_pipeline(d_pipe);
                        pass.set_bind_group(0, &d_bg, &[]);
                        pass.dispatch_workgroups(emb_u32.min(65535), emb_u32.div_ceil(65535), z);
                    }
                }

                let gs_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.moe_gather_sum_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: scratch.gather_dims_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: scratch.down_out_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: scratch.weights_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: scratch.slot_idx_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: scratch.sum_out_buf.as_entire_binding() },
                    ],
                });
                pass.set_pipeline(&self.moe_gather_sum_pipe);
                pass.set_bind_group(0, &gs_bg, &[]);
                pass.dispatch_workgroups(emb_u32.div_ceil(64), m as u32, 1);
            }

            let copy_bytes = (m as u64) * emb_stride_b;
            enc.copy_buffer_to_buffer(&scratch.sum_out_buf, 0, &scratch.staging_buf, 0, copy_bytes);
            self.queue.submit(Some(enc.finish()));
            let (tx, rx) = std::sync::mpsc::channel();
            scratch.staging_buf.slice(..copy_bytes).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()??;
            let view = scratch.staging_buf.slice(..copy_bytes).get_mapped_range();
            let raw: &[f32] = bytemuck::cast_slice(&view);
            let mut out = Vec::with_capacity(m * emb_dim);
            for t in 0..m {
                let base = t * scratch.emb_stride_f;
                out.extend_from_slice(&raw[base..base + emb_dim]);
            }
            drop(view);
            scratch.staging_buf.unmap();
            return Ok(out);
        }

        for (t, (&x, &slots)) in xs.iter().zip(token_slots.iter()).enumerate() {
            if x.len() != emb_dim || slots.is_empty() || slots.len() > scratch.w_stride_f {
                bail!("moe batch token {t} invalid dims");
            }
            self.queue.write_buffer(&scratch.x_buf, (t as u64) * emb_stride_b, bytemuck::cast_slice(x));
            let weights: Vec<f32> = slots.iter().map(|s| s.weight).collect();
            self.queue.write_buffer(&scratch.weights_buf, (t as u64) * w_stride_b, bytemuck::cast_slice(&weights));
        }

        self.queue.write_buffer(
            &scratch.swiglu_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims {
                a: total_slots as u32,
                b: ffn_dim as u32,
                c: scratch.ffn_stride_f as u32,
                pad: 0,
            }),
        );

        let mut required_dims = Vec::with_capacity(total_slots * 3);
        for &slots in token_slots {
            scratch.sum_dims_cache.entry(slots.len()).or_insert_with(|| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("moe_sum_dims"),
                    contents: bytemuck::bytes_of(&UniformDims {
                        a: slots.len() as u32,
                        b: emb_dim as u32,
                        c: scratch.emb_stride_f as u32,
                        pad: 0,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            });
            for s in slots {
                let (_, gb) = self.pipe_and_block(s.gate_ty)?;
                let (_, ub) = self.pipe_and_block(s.up_ty)?;
                let (_, db) = self.pipe_and_block(s.down_ty)?;
                required_dims.push((ffn_dim, emb_dim, gb));
                required_dims.push((ffn_dim, emb_dim, ub));
                required_dims.push((emb_dim, ffn_dim, db));
            }
        }
        for key in required_dims {
            scratch.gemv_dims_cache.entry(key).or_insert_with(|| {
                let (rows, cols, blk_elems) = key;
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("moe_gemv_dims"),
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

        let all_fused = token_slots
            .iter()
            .all(|slots| slots.iter().all(|s| self.fused_gu_pipe_and_block(s.gate_ty, s.up_ty).is_some()));

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            let mut g_slot = 0usize;
            for (t, &slots) in token_slots.iter().enumerate() {
                let x_off = (t as u64) * emb_stride_b;
                for s in slots {
                    let out_off = (g_slot as u64) * ffn_stride_b;
                    let r_u32 = ffn_dim as u32;
                    if all_fused {
                        let (gu_pipe, gu_blk) = self.fused_gu_pipe_and_block(s.gate_ty, s.up_ty).unwrap();
                        let gu_dims = &scratch.gemv_dims_cache[&(ffn_dim, emb_dim, gu_blk)];
                        let gu_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &gu_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: gu_dims.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(s.gate_buf, s.gate_off, s.gate_sz) },
                                wgpu::BindGroupEntry { binding: 2, resource: buf_slice_res(s.up_buf, s.up_off, s.up_sz) },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &scratch.x_buf,
                                        offset: x_off,
                                        size: emb_slice_sz,
                                    }),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &scratch.swiglu_buf,
                                        offset: out_off,
                                        size: ffn_slice_sz,
                                    }),
                                },
                            ],
                        });
                        pass.set_pipeline(gu_pipe);
                        pass.set_bind_group(0, &gu_bg, &[]);
                        pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);
                    } else {
                        let (g_pipe, g_blk) = self.pipe_and_block(s.gate_ty)?;
                        let g_dims = &scratch.gemv_dims_cache[&(ffn_dim, emb_dim, g_blk)];
                        let g_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &g_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: g_dims.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(s.gate_buf, s.gate_off, s.gate_sz) },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &scratch.x_buf,
                                        offset: x_off,
                                        size: emb_slice_sz,
                                    }),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &scratch.gate_act_buf,
                                        offset: out_off,
                                        size: ffn_slice_sz,
                                    }),
                                },
                            ],
                        });
                        pass.set_pipeline(g_pipe);
                        pass.set_bind_group(0, &g_bg, &[]);
                        pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);

                        let (u_pipe, u_blk) = self.pipe_and_block(s.up_ty)?;
                        let u_dims = &scratch.gemv_dims_cache[&(ffn_dim, emb_dim, u_blk)];
                        let u_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &u_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: u_dims.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(s.up_buf, s.up_off, s.up_sz) },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &scratch.x_buf,
                                        offset: x_off,
                                        size: emb_slice_sz,
                                    }),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &scratch.up_act_buf,
                                        offset: out_off,
                                        size: ffn_slice_sz,
                                    }),
                                },
                            ],
                        });
                        pass.set_pipeline(u_pipe);
                        pass.set_bind_group(0, &u_bg, &[]);
                        pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);
                    }
                    g_slot += 1;
                }
            }

            if !all_fused {
                let sg_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.moe_swiglu_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: scratch.swiglu_dims_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: scratch.gate_act_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: scratch.up_act_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: scratch.swiglu_buf.as_entire_binding() },
                    ],
                });
                pass.set_pipeline(&self.moe_swiglu_pipe);
                pass.set_bind_group(0, &sg_bg, &[]);
                pass.dispatch_workgroups(((total_slots * ffn_dim) as u32).div_ceil(64), 1, 1);
            }

            let mut d_slot = 0usize;
            for &slots in token_slots {
                for s in slots {
                    let act_off = (d_slot as u64) * ffn_stride_b;
                    let down_off = (d_slot as u64) * emb_stride_b;
                    let (d_pipe, d_blk) = self.pipe_and_block(s.down_ty)?;
                    let d_dims = &scratch.gemv_dims_cache[&(emb_dim, ffn_dim, d_blk)];
                    let d_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &d_pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: d_dims.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(s.down_buf, s.down_off, s.down_sz) },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &scratch.swiglu_buf,
                                    offset: act_off,
                                    size: ffn_slice_sz,
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &scratch.down_out_buf,
                                    offset: down_off,
                                    size: emb_slice_sz,
                                }),
                            },
                        ],
                    });
                    pass.set_pipeline(d_pipe);
                    pass.set_bind_group(0, &d_bg, &[]);
                    let r_u32 = emb_dim as u32;
                    pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);
                    d_slot += 1;
                }
            }

            let mut sum_slot_start = 0usize;
            for (t, &slots) in token_slots.iter().enumerate() {
                let s_dims = &scratch.sum_dims_cache[&slots.len()];
                let down_off = (sum_slot_start as u64) * emb_stride_b;
                let w_off = (t as u64) * w_stride_b;
                let out_off = (t as u64) * emb_stride_b;
                let down_sz = NonZeroU64::new((slots.len() as u64) * emb_stride_b);
                let w_sz = NonZeroU64::new((slots.len() * 4) as u64);
                let sum_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.moe_weighted_sum_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: s_dims.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &scratch.down_out_buf,
                                offset: down_off,
                                size: down_sz,
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &scratch.weights_buf,
                                offset: w_off,
                                size: w_sz,
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &scratch.sum_out_buf,
                                offset: out_off,
                                size: emb_slice_sz,
                            }),
                        },
                    ],
                });
                pass.set_pipeline(&self.moe_weighted_sum_pipe);
                pass.set_bind_group(0, &sum_bg, &[]);
                pass.dispatch_workgroups((emb_dim as u32).div_ceil(64), 1, 1);
                sum_slot_start += slots.len();
            }
        }

        let copy_bytes = (m as u64) * emb_stride_b;
        enc.copy_buffer_to_buffer(&scratch.sum_out_buf, 0, &scratch.staging_buf, 0, copy_bytes);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        scratch.staging_buf.slice(..copy_bytes).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()??;
        let view = scratch.staging_buf.slice(..copy_bytes).get_mapped_range();
        let raw: &[f32] = bytemuck::cast_slice(&view);
        let mut out = Vec::with_capacity(m * emb_dim);
        for t in 0..m {
            let base = t * scratch.emb_stride_f;
            out.extend_from_slice(&raw[base..base + emb_dim]);
        }
        drop(view);
        scratch.staging_buf.unmap();
        Ok(out)
    }

    fn slab_gu_pipe_and_block(&self, gate_ty: GgmlType, up_ty: GgmlType) -> Option<(&wgpu::ComputePipeline, usize)> {
        if gate_ty != up_ty {
            return None;
        }
        match gate_ty {
            GgmlType::Q4K => Some((&self.moe_slab_gu_q4k_pipe, 256)),
            GgmlType::IQ4XS => Some((&self.moe_slab_gu_iq4xs_pipe, 256)),
            _ => None,
        }
    }

    fn slab_down_pipe_and_block(&self, down_ty: GgmlType) -> Option<(&wgpu::ComputePipeline, usize)> {
        match down_ty {
            GgmlType::Q4K => Some((&self.moe_slab_down_q4k_pipe, 256)),
            GgmlType::IQ4XS => Some((&self.moe_slab_down_iq4xs_pipe, 256)),
            _ => None,
        }
    }

    /// Execute `m=1` fused-Gate+Up+SwiGLU MoE directly from `hc_scratch.mixed_buf`, apply `hc_combine`
    /// in-place on `hc_scratch.x_buf`, and submit NON-BLOCKING with 0 CPU readbacks or stalls.
    pub fn compute_moe_fused_chained_hc_gpu(
        &self,
        scratch: &mut MoeGpuScratch,
        slots: &[GpuMoeExpert<'_>],
        hc: usize,
    ) -> Result<()> {
        let n_slots = slots.len();
        let emb_dim = scratch.emb_dim;
        let ffn_dim = scratch.ffn_dim;
        if n_slots == 0 || n_slots > scratch.max_slots || n_slots > scratch.w_stride_f {
            bail!("moe_chained invalid n_slots={n_slots}");
        }
        let ffn_stride_b = (scratch.ffn_stride_f * 4) as u64;
        let emb_stride_b = (scratch.emb_stride_f * 4) as u64;
        let ffn_slice_sz = NonZeroU64::new((ffn_dim * 4) as u64);
        let emb_slice_sz = NonZeroU64::new((emb_dim * 4) as u64);

        let weights: Vec<f32> = slots.iter().map(|s| s.weight).collect();
        self.queue.write_buffer(&scratch.weights_buf, 0, bytemuck::cast_slice(&weights));

        scratch.slab_gu_dims_cache.entry((n_slots, hc, (1 << 17) | n_slots, 9)).or_insert_with(|| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("moe_sum_combine_dims"),
                contents: bytemuck::bytes_of(&MoeCombineUniform {
                    n_slots: n_slots as u32,
                    dim: emb_dim as u32,
                    stride: scratch.emb_stride_f as u32,
                    hc: hc as u32,
                    m: 1,
                    top_k: n_slots as u32,
                    sh_base_f: 0,
                    has_shexp: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        });
        for s in slots {
            let (_, gu_blk) = self
                .fused_gu_pipe_and_block(s.gate_ty, s.up_ty)
                .with_context(|| format!("moe_chained requires fused GU ({:?}/{:?})", s.gate_ty, s.up_ty))?;
            let (_, db) = self.pipe_and_block(s.down_ty)?;
            for (rows, cols, blk) in [(ffn_dim, emb_dim, gu_blk), (emb_dim, ffn_dim, db)] {
                scratch.gemv_dims_cache.entry((rows, cols, blk)).or_insert_with(|| {
                    self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("moe_gemv_dims"),
                        contents: bytemuck::bytes_of(&UniformDims {
                            a: rows as u32,
                            b: cols as u32,
                            c: (cols / blk) as u32,
                            pad: 0,
                        }),
                        usage: wgpu::BufferUsages::UNIFORM,
                    })
                });
            }
        }

        // Group dominant >=2 same-(buf, ty) slots into 1 multi-slot slab dispatch (`wid.z = k`)
        let pick_gu_batch = || -> Option<(Vec<usize>, &wgpu::Buffer, &wgpu::Buffer, GgmlType, usize)> {
            let mut best: Option<(Vec<usize>, &wgpu::Buffer, &wgpu::Buffer, GgmlType, usize)> = None;
            for (i, s) in slots.iter().enumerate() {
                let Some((_, blk)) = self.slab_gu_pipe_and_block(s.gate_ty, s.up_ty) else { continue };
                if !s.gate_off.is_multiple_of(4) || !s.up_off.is_multiple_of(4) {
                    continue;
                }
                let gp = s.gate_buf as *const wgpu::Buffer as usize;
                let up = s.up_buf as *const wgpu::Buffer as usize;
                let group: Vec<usize> = slots
                    .iter()
                    .enumerate()
                    .filter(|&(_, x)| {
                        x.gate_buf as *const wgpu::Buffer as usize == gp
                            && x.up_buf as *const wgpu::Buffer as usize == up
                            && x.gate_ty == s.gate_ty
                            && x.up_ty == s.up_ty
                            && x.gate_off.is_multiple_of(4)
                            && x.up_off.is_multiple_of(4)
                    })
                    .map(|(j, _)| j)
                    .take(16)
                    .collect();
                if group.len() >= 2 && best.as_ref().is_none_or(|b| group.len() > b.0.len()) {
                    best = Some((group, s.gate_buf, s.up_buf, s.gate_ty, blk));
                }
                let _ = i;
            }
            best
        };
        let pick_down_batch = || -> Option<(Vec<usize>, &wgpu::Buffer, GgmlType, usize)> {
            let mut best: Option<(Vec<usize>, &wgpu::Buffer, GgmlType, usize)> = None;
            for s in slots {
                let Some((_, blk)) = self.slab_down_pipe_and_block(s.down_ty) else { continue };
                if !s.down_off.is_multiple_of(4) {
                    continue;
                }
                let dp = s.down_buf as *const wgpu::Buffer as usize;
                let group: Vec<usize> = slots
                    .iter()
                    .enumerate()
                    .filter(|&(_, x)| {
                        x.down_buf as *const wgpu::Buffer as usize == dp
                            && x.down_ty == s.down_ty
                            && x.down_off.is_multiple_of(4)
                    })
                    .map(|(j, _)| j)
                    .take(16)
                    .collect();
                if group.len() >= 2 && best.as_ref().is_none_or(|b| group.len() > b.0.len()) {
                    best = Some((group, s.down_buf, s.down_ty, blk));
                }
            }
            best
        };

        let gu_batch = pick_gu_batch();
        let down_batch = pick_down_batch();

        if let Some((ref idxs, _, _, _, gu_blk)) = gu_batch {
            scratch.slab_gu_dims_cache.entry((ffn_dim, emb_dim, gu_blk, scratch.ffn_stride_f)).or_insert_with(|| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("moe_slab_gu_dims"),
                    contents: bytemuck::bytes_of(&UniformDims {
                        a: ffn_dim as u32,
                        b: emb_dim as u32,
                        c: (emb_dim / gu_blk) as u32,
                        pad: scratch.ffn_stride_f as u32,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            });
            let mut offs = [[0u32; 4]; 16];
            for (k, &si) in idxs.iter().enumerate() {
                offs[k] = [(slots[si].gate_off / 4) as u32, (slots[si].up_off / 4) as u32, si as u32, 0];
            }
            self.queue.write_buffer(&scratch.gu_slot_offs_buf, 0, bytemuck::cast_slice(&offs[..idxs.len()]));
        }
        if let Some((ref idxs, _, d_ty, d_blk)) = down_batch {
            let _ = d_ty;
            scratch.slab_down_dims_cache.entry((emb_dim, ffn_dim, d_blk, scratch.emb_stride_f)).or_insert_with(|| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("moe_slab_down_dims"),
                    contents: bytemuck::bytes_of(&UniformDims {
                        a: emb_dim as u32,
                        b: ffn_dim as u32,
                        c: (ffn_dim / d_blk) as u32,
                        pad: scratch.emb_stride_f as u32,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            });
            let mut offs = [[0u32; 4]; 16];
            for (k, &si) in idxs.iter().enumerate() {
                offs[k] = [
                    (slots[si].down_off / 4) as u32,
                    (si * scratch.ffn_stride_f) as u32,
                    (si * scratch.emb_stride_f) as u32,
                    0,
                ];
            }
            self.queue.write_buffer(&scratch.down_slot_offs_buf, 0, bytemuck::cast_slice(&offs[..idxs.len()]));
        }

        let sc_guard = self.hc_scratch.lock().unwrap();
        let hc_epoch = sc_guard.alloc_epoch;
        let hc_mixed_buf = &sc_guard.mixed_buf;
        let hc_x_buf = &sc_guard.x_buf;
        let hc_inj_buf = &sc_guard.inj_buf;

        if scratch.bg_cache.len() > 24_000 {
            scratch.bg_cache.clear();
        }

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            let r_ffn = ffn_dim as u32;
            let r_emb = emb_dim as u32;

            if let Some((ref idxs, g_buf, u_buf, gu_ty, gu_blk)) = gu_batch {
                let (pipe, _) = self.slab_gu_pipe_and_block(gu_ty, gu_ty).unwrap();
                let key = (
                    5u8,
                    (g_buf as *const wgpu::Buffer as usize) ^ ((u_buf as *const wgpu::Buffer as usize) << 1),
                    usize::from(matches!(gu_ty, GgmlType::IQ4XS)),
                    hc_epoch,
                );
                if !scratch.bg_cache.contains_key(&key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: scratch.slab_gu_dims_cache[&(ffn_dim, emb_dim, gu_blk, scratch.ffn_stride_f)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: g_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: u_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: hc_mixed_buf,
                                    offset: 0,
                                    size: emb_slice_sz,
                                }),
                            },
                            wgpu::BindGroupEntry { binding: 4, resource: scratch.swiglu_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &scratch.gu_slot_offs_buf,
                                    offset: 0,
                                    size: NonZeroU64::new(256),
                                }),
                            },
                        ],
                    });
                    scratch.bg_cache.insert(key, bg);
                }
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &scratch.bg_cache[&key], &[]);
                pass.dispatch_workgroups(r_ffn.min(65535), r_ffn.div_ceil(65535), idxs.len() as u32);
            }

            for (g_slot, s) in slots.iter().enumerate() {
                if gu_batch.as_ref().is_some_and(|b| b.0.contains(&g_slot)) {
                    continue;
                }
                let out_off = (g_slot as u64) * ffn_stride_b;
                let (gu_pipe, gu_blk) = self.fused_gu_pipe_and_block(s.gate_ty, s.up_ty).unwrap();
                let gu_key = (
                    1u8,
                    (s.gate_buf as *const wgpu::Buffer as usize) ^ (s.gate_off as usize),
                    g_slot,
                    hc_epoch ^ (s.up_off << 8),
                );
                if !scratch.bg_cache.contains_key(&gu_key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &gu_pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: scratch.gemv_dims_cache[&(ffn_dim, emb_dim, gu_blk)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(s.gate_buf, s.gate_off, s.gate_sz) },
                            wgpu::BindGroupEntry { binding: 2, resource: buf_slice_res(s.up_buf, s.up_off, s.up_sz) },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: hc_mixed_buf,
                                    offset: 0,
                                    size: emb_slice_sz,
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &scratch.swiglu_buf,
                                    offset: out_off,
                                    size: ffn_slice_sz,
                                }),
                            },
                        ],
                    });
                    scratch.bg_cache.insert(gu_key, bg);
                }
                pass.set_pipeline(gu_pipe);
                pass.set_bind_group(0, &scratch.bg_cache[&gu_key], &[]);
                pass.dispatch_workgroups(r_ffn.min(65535), r_ffn.div_ceil(65535), 1);
            }

            if let Some((ref idxs, d_buf, d_ty, d_blk)) = down_batch {
                let (pipe, _) = self.slab_down_pipe_and_block(d_ty).unwrap();
                let key = (6u8, d_buf as *const wgpu::Buffer as usize, usize::from(matches!(d_ty, GgmlType::IQ4XS)), 0u64);
                if !scratch.bg_cache.contains_key(&key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: scratch.slab_down_dims_cache[&(emb_dim, ffn_dim, d_blk, scratch.emb_stride_f)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: d_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: scratch.swiglu_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: scratch.down_out_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &scratch.down_slot_offs_buf,
                                    offset: 0,
                                    size: NonZeroU64::new(256),
                                }),
                            },
                        ],
                    });
                    scratch.bg_cache.insert(key, bg);
                }
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &scratch.bg_cache[&key], &[]);
                pass.dispatch_workgroups(r_emb.min(65535), r_emb.div_ceil(65535), idxs.len() as u32);
            }

            for (d_slot, s) in slots.iter().enumerate() {
                if down_batch.as_ref().is_some_and(|b| b.0.contains(&d_slot)) {
                    continue;
                }
                let act_off = (d_slot as u64) * ffn_stride_b;
                let down_off = (d_slot as u64) * emb_stride_b;
                let (d_pipe, d_blk) = self.pipe_and_block(s.down_ty)?;
                let d_key = (
                    2u8,
                    (s.down_buf as *const wgpu::Buffer as usize) ^ (s.down_off as usize),
                    d_slot,
                    s.down_off,
                );
                if !scratch.bg_cache.contains_key(&d_key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &d_pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: scratch.gemv_dims_cache[&(emb_dim, ffn_dim, d_blk)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(s.down_buf, s.down_off, s.down_sz) },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &scratch.swiglu_buf,
                                    offset: act_off,
                                    size: ffn_slice_sz,
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &scratch.down_out_buf,
                                    offset: down_off,
                                    size: emb_slice_sz,
                                }),
                            },
                        ],
                    });
                    scratch.bg_cache.insert(d_key, bg);
                }
                pass.set_pipeline(d_pipe);
                pass.set_bind_group(0, &scratch.bg_cache[&d_key], &[]);
                pass.dispatch_workgroups(r_emb.min(65535), r_emb.div_ceil(65535), 1);
            }

            let sc_key = (7u8, hc_x_buf as *const wgpu::Buffer as usize, n_slots, hc_epoch ^ ((hc as u64) << 40));
            if !scratch.bg_cache.contains_key(&sc_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.moe_sum_hc_combine_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: scratch.slab_gu_dims_cache[&(n_slots, hc, (1 << 17) | n_slots, 9)].as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &scratch.down_out_buf,
                                offset: 0,
                                size: NonZeroU64::new((n_slots as u64) * emb_stride_b),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &scratch.weights_buf,
                                offset: 0,
                                size: NonZeroU64::new((n_slots * 4) as u64),
                            }),
                        },
                        wgpu::BindGroupEntry { binding: 3, resource: hc_x_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: hc_inj_buf.as_entire_binding() },
                    ],
                });
                scratch.bg_cache.insert(sc_key, bg);
            }
            pass.set_pipeline(&self.moe_sum_hc_combine_pipe);
            pass.set_bind_group(0, &scratch.bg_cache[&sc_key], &[]);
            pass.dispatch_workgroups(r_emb.div_ceil(64), 1, 1);
        }

        self.queue.submit(Some(enc.finish()));
        Ok(())
    }

    pub fn new_gdn_layer_state(&self, conv_hist_floats: usize, ssm_state_floats: usize) -> GdnGpuLayerState {
        let conv_hist_bytes = (conv_hist_floats.max(1) * 4) as u64;
        let ssm_state_bytes = (ssm_state_floats.max(1) * 4) as u64;
        let mk_zero = |label: &str, size: u64| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        GdnGpuLayerState {
            conv_hist_buf: mk_zero("gdn_conv_hist", conv_hist_bytes),
            conv_hist_bytes,
            ssm_state_buf: mk_zero("gdn_ssm_state", ssm_state_bytes),
            ssm_state_bytes,
        }
    }

    pub fn zero_gdn_layer_state(&self, st: &GdnGpuLayerState) {
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.clear_buffer(&st.conv_hist_buf, 0, None);
        enc.clear_buffer(&st.ssm_state_buf, 0, None);
        self.queue.submit(Some(enc.finish()));
    }

    pub fn copy_gdn_states(&self, pairs: &[(&GdnGpuLayerState, &GdnGpuLayerState)]) {
        if pairs.is_empty() {
            return;
        }
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for &(src, dst) in pairs {
            enc.copy_buffer_to_buffer(&src.conv_hist_buf, 0, &dst.conv_hist_buf, 0, src.conv_hist_bytes);
            enc.copy_buffer_to_buffer(&src.ssm_state_buf, 0, &dst.ssm_state_buf, 0, src.ssm_state_bytes);
        }
        self.queue.submit(Some(enc.finish()));
    }

    pub fn new_gdn_scratch(
        &self,
        max_tokens: usize,
        emb_dim: usize,
        n_qkv: usize,
        v_dim: usize,
        ba_dim: usize,
    ) -> GdnGpuScratch {
        let min_align_floats = (self.device.limits().min_storage_buffer_offset_alignment as usize / 4).max(64);
        let qkvz_dim = n_qkv + v_dim;
        let ba_stride_f = ba_dim.next_multiple_of(min_align_floats);
        let mk_rw = |label: &str, bytes: u64| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(64),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        GdnGpuScratch {
            max_tokens,
            emb_dim,
            n_qkv,
            v_dim,
            qkvz_dim,
            ba_dim,
            x_buf: mk_rw("gdn_x", (max_tokens * emb_dim * 4) as u64),
            qkvz_buf: mk_rw("gdn_qkvz", (max_tokens * qkvz_dim * 4) as u64),
            ba_buf: mk_rw("gdn_ba", (max_tokens * ba_stride_f * 4) as u64),
            qkv_silu_buf: mk_rw("gdn_qkv_silu", (max_tokens * n_qkv * 4) as u64),
            o_raw_buf: mk_rw("gdn_o_raw", (max_tokens * v_dim * 4) as u64),
            normed_z_buf: mk_rw("gdn_normed_z", (max_tokens * v_dim * 4) as u64),
            out_buf: mk_rw("gdn_out", (max_tokens * emb_dim * 4) as u64),
            staging_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gdn_staging"),
                size: (max_tokens * emb_dim * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            conv_dims_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gdn_conv_dims"),
                size: std::mem::size_of::<UniformDims>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            gdn_dims_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gdn_dims"),
                size: std::mem::size_of::<GdnUniformDims>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            batch_m_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gdn_batch_m"),
                size: std::mem::size_of::<UniformDims>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            qkv_dims_cache: HashMap::new(),
            bg_cache: HashMap::new(),
            last_dims_sig: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_gdn_proj_dispatches(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        scratch: &mut GdnGpuScratch,
        w: &GdnGpuLayerWeights<'_>,
        x_in_buf: &wgpu::Buffer,
        m: usize,
        qkv_blk: usize,
        ba_blk: usize,
        x_epoch: u64,
    ) -> Result<()> {
        let emb_dim = scratch.emb_dim;
        let qkvz_dim = scratch.qkvz_dim;
        let ba_dim = scratch.ba_dim;
        let x_res = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: x_in_buf,
            offset: 0,
            size: NonZeroU64::new((m * emb_dim * 4) as u64),
        });
        let x_src_id = usize::from(x_epoch != 0);

        if m == 1 {
            let (qp, _) = self.pipe_and_block(w.qkv_gate_ty)?;
            let q_key = (1u8, w.qkv_gate_buf as *const wgpu::Buffer as usize, x_src_id, x_epoch);
            if !scratch.bg_cache.contains_key(&q_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &qp.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: scratch.qkv_dims_cache[&(qkvz_dim, emb_dim, qkv_blk)].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: w.qkv_gate_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: x_res.clone() },
                        wgpu::BindGroupEntry { binding: 3, resource: scratch.qkvz_buf.as_entire_binding() },
                    ],
                });
                scratch.bg_cache.insert(q_key, bg);
            }
            pass.set_pipeline(qp);
            pass.set_bind_group(0, &scratch.bg_cache[&q_key], &[]);
            let r_u32 = qkvz_dim as u32;
            pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);

            let (bp, _) = self.pipe_and_block(w.beta_alpha_ty)?;
            let b_key = (2u8, w.beta_alpha_buf as *const wgpu::Buffer as usize, x_src_id, x_epoch);
            if !scratch.bg_cache.contains_key(&b_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &bp.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: scratch.qkv_dims_cache[&(ba_dim, emb_dim, ba_blk)].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: w.beta_alpha_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: x_res },
                        wgpu::BindGroupEntry { binding: 3, resource: scratch.ba_buf.as_entire_binding() },
                    ],
                });
                scratch.bg_cache.insert(b_key, bg);
            }
            pass.set_pipeline(bp);
            pass.set_bind_group(0, &scratch.bg_cache[&b_key], &[]);
            pass.dispatch_workgroups((ba_dim as u32).min(65535), 1, 1);
        } else {
            let (qp, _) = self.gemm_pipe_and_block(w.qkv_gate_ty)?;
            let qbg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &qp.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: scratch.qkv_dims_cache[&(qkvz_dim, emb_dim, qkv_blk)].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: w.qkv_gate_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: x_res.clone() },
                    wgpu::BindGroupEntry { binding: 3, resource: scratch.qkvz_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: scratch.batch_m_buf.as_entire_binding() },
                ],
            });
            pass.set_pipeline(qp);
            pass.set_bind_group(0, &qbg, &[]);
            let r_u32 = qkvz_dim as u32;
            pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), (m as u32).div_ceil(16));

            let (bp, _) = self.gemm_pipe_and_block(w.beta_alpha_ty)?;
            let bbg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bp.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: scratch.qkv_dims_cache[&(ba_dim, emb_dim, ba_blk)].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: w.beta_alpha_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: x_res },
                    wgpu::BindGroupEntry { binding: 3, resource: scratch.ba_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: scratch.batch_m_buf.as_entire_binding() },
                ],
            });
            pass.set_pipeline(bp);
            pass.set_bind_group(0, &bbg, &[]);
            pass.dispatch_workgroups((ba_dim as u32).min(65535), 1, (m as u32).div_ceil(16));
        }
        Ok(())
    }

    fn record_gdn_step_dispatch(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        scratch: &mut GdnGpuScratch,
        st: &GdnGpuLayerState,
        w: &GdnGpuLayerWeights<'_>,
        t: usize,
        h_v: usize,
    ) {
        let qkvz_dim = scratch.qkvz_dim;
        let ba_dim = scratch.ba_dim;
        let v_dim = scratch.v_dim;
        let qkvz_slice_sz = NonZeroU64::new((qkvz_dim * 4) as u64);
        let ba_slice_sz = NonZeroU64::new((ba_dim * 4) as u64);
        let v_slice_sz = NonZeroU64::new((v_dim * 4) as u64);

        let qkvz_off = (t * qkvz_dim * 4) as u64;
        let ba_off = (t * ba_dim * 4) as u64;
        let v_off = (t * v_dim * 4) as u64;
        let st_ptr = st as *const GdnGpuLayerState as usize;
        let c_key = (3u8, w.conv1d_w_buf as *const wgpu::Buffer as usize, st_ptr, t as u64);
        if !scratch.bg_cache.contains_key(&c_key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.gdn_conv_silu_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: scratch.conv_dims_buf.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &scratch.qkvz_buf,
                            offset: qkvz_off,
                            size: qkvz_slice_sz,
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 2, resource: w.conv1d_w_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: st.conv_hist_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: scratch.qkv_silu_buf.as_entire_binding() },
                ],
            });
            scratch.bg_cache.insert(c_key, bg);
        }
        pass.set_pipeline(&self.gdn_conv_silu_pipe);
        pass.set_bind_group(0, &scratch.bg_cache[&c_key], &[]);
        pass.dispatch_workgroups((scratch.n_qkv as u32).div_ceil(64), 1, 1);

        let s_v = v_dim / h_v.max(1);
        if s_v.is_multiple_of(4) && v_dim <= h_v * 128 {
            let d_key = (10u8, w.meta_buf as *const wgpu::Buffer as usize, st_ptr, t as u64);
            if !scratch.bg_cache.contains_key(&d_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.gdn_delta_split_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: scratch.gdn_dims_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: scratch.qkv_silu_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &scratch.ba_buf,
                                offset: ba_off,
                                size: ba_slice_sz,
                            }),
                        },
                        wgpu::BindGroupEntry { binding: 3, resource: w.meta_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: st.ssm_state_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &scratch.o_raw_buf,
                                offset: v_off,
                                size: v_slice_sz,
                            }),
                        },
                    ],
                });
                scratch.bg_cache.insert(d_key, bg);
            }
            pass.set_pipeline(&self.gdn_delta_split_pipe);
            pass.set_bind_group(0, &scratch.bg_cache[&d_key], &[]);
            pass.dispatch_workgroups(h_v as u32, (s_v / 4) as u32, 1);

            let n_key = (11u8, w.meta_buf as *const wgpu::Buffer as usize, st_ptr, t as u64);
            if !scratch.bg_cache.contains_key(&n_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.gdn_norm_gate_batch_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: scratch.gdn_dims_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &scratch.o_raw_buf,
                                offset: v_off,
                                size: v_slice_sz,
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &scratch.qkvz_buf,
                                offset: qkvz_off,
                                size: qkvz_slice_sz,
                            }),
                        },
                        wgpu::BindGroupEntry { binding: 3, resource: w.meta_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &scratch.normed_z_buf,
                                offset: v_off,
                                size: v_slice_sz,
                            }),
                        },
                    ],
                });
                scratch.bg_cache.insert(n_key, bg);
            }
            pass.set_pipeline(&self.gdn_norm_gate_batch_pipe);
            pass.set_bind_group(0, &scratch.bg_cache[&n_key], &[]);
            pass.dispatch_workgroups(h_v as u32, 1, 1);
            return;
        }

        let d_key = (4u8, w.meta_buf as *const wgpu::Buffer as usize, st_ptr, t as u64);
        if !scratch.bg_cache.contains_key(&d_key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.gdn_delta_norm_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: scratch.gdn_dims_buf.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &scratch.qkvz_buf,
                            offset: qkvz_off,
                            size: qkvz_slice_sz,
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 2, resource: scratch.qkv_silu_buf.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &scratch.ba_buf,
                            offset: ba_off,
                            size: ba_slice_sz,
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 4, resource: w.meta_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: st.ssm_state_buf.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &scratch.normed_z_buf,
                            offset: v_off,
                            size: v_slice_sz,
                        }),
                    },
                ],
            });
            scratch.bg_cache.insert(d_key, bg);
        }
        pass.set_pipeline(&self.gdn_delta_norm_pipe);
        pass.set_bind_group(0, &scratch.bg_cache[&d_key], &[]);
        pass.dispatch_workgroups(h_v as u32, 1, 1);
    }

    fn record_gdn_out_dispatch(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        scratch: &mut GdnGpuScratch,
        w: &GdnGpuLayerWeights<'_>,
        m: usize,
        out_blk: usize,
    ) -> Result<()> {
        let emb_dim = scratch.emb_dim;
        let v_dim = scratch.v_dim;
        if m == 1 {
            let (op, _) = self.pipe_and_block(w.ssm_out_ty)?;
            let o_key = (5u8, w.ssm_out_buf as *const wgpu::Buffer as usize, 0usize, 1u64);
            if !scratch.bg_cache.contains_key(&o_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &op.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: scratch.qkv_dims_cache[&(emb_dim, v_dim, out_blk)].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: w.ssm_out_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: scratch.normed_z_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: scratch.out_buf.as_entire_binding() },
                    ],
                });
                scratch.bg_cache.insert(o_key, bg);
            }
            pass.set_pipeline(op);
            pass.set_bind_group(0, &scratch.bg_cache[&o_key], &[]);
            let r_u32 = emb_dim as u32;
            pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);
        } else {
            let (op, _) = self.gemm_pipe_and_block(w.ssm_out_ty)?;
            let obg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &op.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: scratch.qkv_dims_cache[&(emb_dim, v_dim, out_blk)].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: w.ssm_out_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: scratch.normed_z_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: scratch.out_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: scratch.batch_m_buf.as_entire_binding() },
                ],
            });
            pass.set_pipeline(op);
            pass.set_bind_group(0, &obg, &[]);
            let r_u32 = emb_dim as u32;
            pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), (m as u32).div_ceil(16));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_gdn_dispatches(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        scratch: &mut GdnGpuScratch,
        st: &GdnGpuLayerState,
        w: &GdnGpuLayerWeights<'_>,
        x_in_buf: &wgpu::Buffer,
        m: usize,
        h_v: usize,
        qkv_blk: usize,
        ba_blk: usize,
        out_blk: usize,
        x_epoch: u64,
    ) -> Result<()> {
        self.record_gdn_proj_dispatches(pass, scratch, w, x_in_buf, m, qkv_blk, ba_blk, x_epoch)?;
        let s_v = scratch.v_dim / h_v.max(1);
        if m > 1 && s_v.is_multiple_of(16) {
            let st_ptr = st as *const GdnGpuLayerState as usize;
            let cb_key = (6u8, w.conv1d_w_buf as *const wgpu::Buffer as usize, st_ptr, 0u64);
            if !scratch.bg_cache.contains_key(&cb_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.gdn_conv_batch_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: scratch.gdn_dims_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: scratch.qkvz_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: w.conv1d_w_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: st.conv_hist_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: scratch.qkv_silu_buf.as_entire_binding() },
                    ],
                });
                scratch.bg_cache.insert(cb_key, bg);
            }
            pass.set_pipeline(&self.gdn_conv_batch_pipe);
            pass.set_bind_group(0, &scratch.bg_cache[&cb_key], &[]);
            pass.dispatch_workgroups((scratch.n_qkv as u32).div_ceil(64), 1, 1);

            let db_key = (7u8, w.meta_buf as *const wgpu::Buffer as usize, st_ptr, 0u64);
            if !scratch.bg_cache.contains_key(&db_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.gdn_delta_batch_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: scratch.gdn_dims_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: scratch.qkv_silu_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: scratch.ba_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: w.meta_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: st.ssm_state_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: scratch.o_raw_buf.as_entire_binding() },
                    ],
                });
                scratch.bg_cache.insert(db_key, bg);
            }
            pass.set_pipeline(&self.gdn_delta_batch_pipe);
            pass.set_bind_group(0, &scratch.bg_cache[&db_key], &[]);
            pass.dispatch_workgroups(h_v as u32, (s_v / 16) as u32, 1);

            let nb_key = (8u8, w.meta_buf as *const wgpu::Buffer as usize, st_ptr, 0u64);
            if !scratch.bg_cache.contains_key(&nb_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.gdn_norm_gate_batch_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: scratch.gdn_dims_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: scratch.o_raw_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: scratch.qkvz_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: w.meta_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: scratch.normed_z_buf.as_entire_binding() },
                    ],
                });
                scratch.bg_cache.insert(nb_key, bg);
            }
            pass.set_pipeline(&self.gdn_norm_gate_batch_pipe);
            pass.set_bind_group(0, &scratch.bg_cache[&nb_key], &[]);
            pass.dispatch_workgroups(h_v as u32, m as u32, 1);
        } else {
            for t in 0..m {
                self.record_gdn_step_dispatch(pass, scratch, st, w, t, h_v);
            }
        }
        self.record_gdn_out_dispatch(pass, scratch, w, m, out_blk)
    }

    /// Execute Gated DeltaNet linear attention kernel on GPU (`m` consecutive tokens in one submit).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_linear_attn_gpu(
        &self,
        scratch: &mut GdnGpuScratch,
        st: &GdnGpuLayerState,
        w: &GdnGpuLayerWeights<'_>,
        xs: &[f32],
        m: usize,
        h_k: usize,
        h_v: usize,
        s_k: usize,
        s_v: usize,
        d_conv: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        self.compute_linear_attn_gpu_with_snaps(scratch, st, w, xs, m, h_k, h_v, s_k, s_v, d_conv, eps, &[])
    }

    /// Execute Gated DeltaNet on GPU with optional post-token state snapshots (`snaps[t]` captured after token `t`) in the same submit.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_linear_attn_gpu_with_snaps(
        &self,
        scratch: &mut GdnGpuScratch,
        st: &GdnGpuLayerState,
        w: &GdnGpuLayerWeights<'_>,
        xs: &[f32],
        m: usize,
        h_k: usize,
        h_v: usize,
        s_k: usize,
        s_v: usize,
        d_conv: usize,
        eps: f32,
        snaps: &[&GdnGpuLayerState],
    ) -> Result<Vec<f32>> {
        let min_align = (self.device.limits().min_storage_buffer_offset_alignment as usize).max(256);
        if m == 0 || m > scratch.max_tokens || xs.len() != m * scratch.emb_dim {
            bail!("gdn batch mismatch: m={m} xs={}", xs.len());
        }
        if s_k > 128 || s_v > 128 || !s_v.is_multiple_of(64) || !scratch.qkvz_dim.is_multiple_of(64) || !scratch.v_dim.is_multiple_of(64) {
            bail!("gdn dims must be aligned and <= 128");
        }
        if m > 1 && !(scratch.ba_dim * 4).is_multiple_of(min_align) {
            bail!("ba_dim={} not aligned to {} bytes for batched GDN", scratch.ba_dim, min_align);
        }

        let emb_dim = scratch.emb_dim;
        let qkvz_dim = scratch.qkvz_dim;
        let ba_dim = scratch.ba_dim;
        let v_dim = scratch.v_dim;

        let qkv_blk = self.ensure_hc_dim(&mut scratch.qkv_dims_cache, "gdn_mat_dims", qkvz_dim, emb_dim, w.qkv_gate_ty, m)?;
        let ba_blk = self.ensure_hc_dim(&mut scratch.qkv_dims_cache, "gdn_mat_dims", ba_dim, emb_dim, w.beta_alpha_ty, m)?;
        let out_blk = self.ensure_hc_dim(&mut scratch.qkv_dims_cache, "gdn_mat_dims", emb_dim, v_dim, w.ssm_out_ty, m)?;

        self.queue.write_buffer(&scratch.x_buf, 0, bytemuck::cast_slice(xs));
        self.write_gdn_uniforms(scratch, h_k, h_v, s_k, s_v, d_conv, eps, m);

        let gdn_x_buf = scratch.x_buf.clone();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        if snaps.is_empty() || m == 1 {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            self.record_gdn_dispatches(
                &mut pass,
                scratch,
                st,
                w,
                &gdn_x_buf,
                m,
                h_v,
                qkv_blk,
                ba_blk,
                out_blk,
                0,
            )?;
        } else {
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                self.record_gdn_proj_dispatches(&mut pass, scratch, w, &gdn_x_buf, m, qkv_blk, ba_blk, 0)?;
                self.record_gdn_step_dispatch(&mut pass, scratch, st, w, 0, h_v);
            }
            for t in 0..m {
                if t > 0 {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    self.record_gdn_step_dispatch(&mut pass, scratch, st, w, t, h_v);
                }
                if let Some(snap) = snaps.get(t) {
                    enc.copy_buffer_to_buffer(&st.conv_hist_buf, 0, &snap.conv_hist_buf, 0, snap.conv_hist_bytes.min(st.conv_hist_bytes));
                    enc.copy_buffer_to_buffer(&st.ssm_state_buf, 0, &snap.ssm_state_buf, 0, snap.ssm_state_bytes.min(st.ssm_state_bytes));
                }
            }
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            self.record_gdn_out_dispatch(&mut pass, scratch, w, m, out_blk)?;
        }

        let copy_bytes = (m * emb_dim * 4) as u64;
        enc.copy_buffer_to_buffer(&scratch.out_buf, 0, &scratch.staging_buf, 0, copy_bytes);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        scratch.staging_buf.slice(..copy_bytes).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()??;
        let view = scratch.staging_buf.slice(..copy_bytes).get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        scratch.staging_buf.unmap();
        Ok(out)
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
