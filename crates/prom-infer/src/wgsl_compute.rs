//! Headless `wgpu 27` Vulkan/WGSL compute backend (`AMD RADV` Wave32 collaborative kernels).
//!
//! Uses 32-thread workgroup cooperative reductions per output row across packed `Q8_0`, `Q4_K`,
//! and `Q6_K` GGML blocks, batched multi-GEMV encoder submissions, and bit-exact WGSL `f16` decode.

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

fn iq4nl_val(idx: u32) -> f32 {
    var lut = array<f32, 16>(
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
        1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0
    );
    return lut[idx & 15u];
}
"#;

fn wgsl_common_helpers(has_subgroups: bool) -> &'static str {
    if has_subgroups {
        r#"
fn finish_row_reduce(row: u32, tid: u32, partial: f32) {
    let s = subgroupAdd(partial);
    if (tid == 0u && row < dims.rows) {
        y_out[row] = s;
    }
}
"#
    } else {
        r#"
var<workgroup> wg_sum: array<f32, 32>;

fn finish_row_reduce(row: u32, tid: u32, partial: f32) {
    wg_sum[tid] = partial;
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
        }
        workgroupBarrier();
    }
    if (tid == 0u && row < dims.rows) {
        y_out[row] = wg_sum[0];
    }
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
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let blk_off = row_byte_base + b * 34u;
            let scale = half_to_f32(read_u8(blk_off) | (read_u8(blk_off + 1u) << 8u));
            acc = acc + scale * read_i8_f32(blk_off + 2u + tid) * x_vec[b * 32u + tid];
        }
    }
    finish_row_reduce(row, tid, acc);
}
"#
    )
}

fn build_gemv_q4k_wgsl(has_sg: bool) -> String {
    let hdr = sg_header(has_sg);
    let common = wgsl_common_helpers(has_sg);
    format!(
        "{hdr}{WGSL_BIT_HELPERS}\n{common}\n{}",
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let l = lid.x;
    let c = l >> 3u;
    let l8 = l & 7u;
    let is = c * 2u;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let bw = row * dims.blocks_per_row * 36u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let bo = bw + b * 36u;
            let dm = q_words[bo];
            let d = half_to_f32(dm & 0xFFFFu);
            let dmin = half_to_f32(dm >> 16u);
            let w0s = q_words[bo + 1u];
            let w1s = q_words[bo + 2u];
            let w2s = q_words[bo + 3u];
            let sm0 = get_scale_min_k4_w(w0s, w1s, w2s, is);
            let sm1 = get_scale_min_k4_w(w0s, w1s, w2s, is + 1u);
            let qv = q_words[bo + 4u + l];
            let d0 = d * sm0.x; let m0 = dmin * sm0.y;
            let d1 = d * sm1.x; let m1 = dmin * sm1.y;
            let xb = b * 256u + c * 64u + (l8 << 2u);
            let wv0 = vec4<f32>(
                d0 * f32(qv & 0x0Fu) - m0,
                d0 * f32((qv >> 8u) & 0x0Fu) - m0,
                d0 * f32((qv >> 16u) & 0x0Fu) - m0,
                d0 * f32((qv >> 24u) & 0x0Fu) - m0
            );
            let wv1 = vec4<f32>(
                d1 * f32((qv >> 4u) & 0x0Fu) - m1,
                d1 * f32((qv >> 12u) & 0x0Fu) - m1,
                d1 * f32((qv >> 20u) & 0x0Fu) - m1,
                d1 * f32((qv >> 28u) & 0x0Fu) - m1
            );
            let xv0 = vec4<f32>(x_vec[xb], x_vec[xb + 1u], x_vec[xb + 2u], x_vec[xb + 3u]);
            let xv1 = vec4<f32>(x_vec[xb + 32u], x_vec[xb + 33u], x_vec[xb + 34u], x_vec[xb + 35u]);
            acc = acc + dot(wv0, xv0) + dot(wv1, xv1);
        }
    }
    finish_row_reduce(row, l, acc);
}
"#
    )
}

fn build_gemv_q6k_wgsl(has_sg: bool) -> String {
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
                let q1 = f32(i32((ql0 & 0x0Fu) | ((qh_v & 0x03u) << 4u)) - 32);
                let q2 = f32(i32((ql1 & 0x0Fu) | (((qh_v >> 2u) & 0x03u) << 4u)) - 32);
                let q3 = f32(i32((ql0 >> 4u) | (((qh_v >> 4u) & 0x03u) << 4u)) - 32);
                let q4 = f32(i32((ql1 >> 4u) | (((qh_v >> 6u) & 0x03u) << 4u)) - 32);
                let x_h = x_base + n * 128u + l;
                acc = acc + d * (
                      read_i8_f32(sc_base) * q1 * x_vec[x_h]
                    + read_i8_f32(sc_base + 2u) * q2 * x_vec[x_h + 32u]
                    + read_i8_f32(sc_base + 4u) * q3 * x_vec[x_h + 64u]
                    + read_i8_f32(sc_base + 6u) * q4 * x_vec[x_h + 96u]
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
    var acc: f32 = 0.0;
    if (row < dims.rows) {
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

fn build_gemv_iq4xs_wgsl(has_sg: bool) -> String {
    let hdr = sg_header(has_sg);
    let common = wgsl_common_helpers(has_sg);
    format!(
        "{hdr}{WGSL_BIT_HELPERS}\n{common}\n{}",
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let l = lid.x;
    let sub_id = l >> 4u;
    let j = l & 15u;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let row_byte_base = row * dims.blocks_per_row * 136u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let blk_off = row_byte_base + b * 136u;
            let d = half_to_f32(read_u8(blk_off) | (read_u8(blk_off + 1u) << 8u));
            let scales_h = read_u8(blk_off + 2u) | (read_u8(blk_off + 3u) << 8u);
            let x_base = b * 256u;
            for (var p: u32 = 0u; p < 4u; p = p + 1u) {
                let ib = p * 2u + sub_id;
                let sl = read_u8(blk_off + 4u + (ib >> 1u));
                let ls = ((sl >> (4u * (ib & 1u))) & 0x0Fu) | (((scales_h >> (2u * ib)) & 3u) << 4u);
                let dl = d * f32(i32(ls) - 32);
                let qv = read_u8(blk_off + 8u + ib * 16u + j);
                let w0 = dl * iq4nl_val(qv & 0x0Fu);
                let w1 = dl * iq4nl_val(qv >> 4u);
                let x0 = x_base + ib * 32u + j;
                acc = acc + w0 * x_vec[x0] + w1 * x_vec[x0 + 16u];
            }
        }
    }
    finish_row_reduce(row, l, acc);
}
"#
    )
}

fn build_fused_gu_q4k_gemv_wgsl(has_sg: bool) -> String {
    let hdr = sg_header(has_sg);
    let body = if has_sg {
        r#"
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let l = lid.x;
    let c = l >> 3u;
    let l8 = l & 7u;
    let is = c * 2u;
    var ag: f32 = 0.0;
    var au: f32 = 0.0;
    if (row < dims.rows) {
        let bw = row * dims.blocks_per_row * 36u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let bo = bw + b * 36u;
            let xb = b * 256u + c * 64u + (l8 << 2u);
            let xv0 = vec4<f32>(x_vec[xb], x_vec[xb + 1u], x_vec[xb + 2u], x_vec[xb + 3u]);
            let xv1 = vec4<f32>(x_vec[xb + 32u], x_vec[xb + 33u], x_vec[xb + 34u], x_vec[xb + 35u]);

            let dmg = q_gate[bo];
            let dg = half_to_f32(dmg & 0xFFFFu); let dming = half_to_f32(dmg >> 16u);
            let w0g = q_gate[bo + 1u]; let w1g = q_gate[bo + 2u]; let w2g = q_gate[bo + 3u];
            let sm0g = get_scale_min_k4_w(w0g, w1g, w2g, is); let sm1g = get_scale_min_k4_w(w0g, w1g, w2g, is + 1u);
            let qvg = q_gate[bo + 4u + l];
            let dg0 = dg * sm0g.x; let mg0 = dming * sm0g.y; let dg1 = dg * sm1g.x; let mg1 = dming * sm1g.y;
            let wg0 = vec4<f32>(dg0 * f32(qvg & 0x0Fu) - mg0, dg0 * f32((qvg >> 8u) & 0x0Fu) - mg0, dg0 * f32((qvg >> 16u) & 0x0Fu) - mg0, dg0 * f32((qvg >> 24u) & 0x0Fu) - mg0);
            let wg1 = vec4<f32>(dg1 * f32((qvg >> 4u) & 0x0Fu) - mg1, dg1 * f32((qvg >> 12u) & 0x0Fu) - mg1, dg1 * f32((qvg >> 20u) & 0x0Fu) - mg1, dg1 * f32((qvg >> 28u) & 0x0Fu) - mg1);
            ag = ag + dot(wg0, xv0) + dot(wg1, xv1);

            let dmu = q_up[bo];
            let du = half_to_f32(dmu & 0xFFFFu); let dminu = half_to_f32(dmu >> 16u);
            let w0u = q_up[bo + 1u]; let w1u = q_up[bo + 2u]; let w2u = q_up[bo + 3u];
            let sm0u = get_scale_min_k4_w(w0u, w1u, w2u, is); let sm1u = get_scale_min_k4_w(w0u, w1u, w2u, is + 1u);
            let qvu = q_up[bo + 4u + l];
            let du0 = du * sm0u.x; let mu0 = dminu * sm0u.y; let du1 = du * sm1u.x; let mu1 = dminu * sm1u.y;
            let wu0 = vec4<f32>(du0 * f32(qvu & 0x0Fu) - mu0, du0 * f32((qvu >> 8u) & 0x0Fu) - mu0, du0 * f32((qvu >> 16u) & 0x0Fu) - mu0, du0 * f32((qvu >> 24u) & 0x0Fu) - mu0);
            let wu1 = vec4<f32>(du1 * f32((qvu >> 4u) & 0x0Fu) - mu1, du1 * f32((qvu >> 12u) & 0x0Fu) - mu1, du1 * f32((qvu >> 20u) & 0x0Fu) - mu1, du1 * f32((qvu >> 28u) & 0x0Fu) - mu1);
            au = au + dot(wu0, xv0) + dot(wu1, xv1);
        }
    }
    let sg_g = subgroupAdd(ag);
    let sg_u = subgroupAdd(au);
    if (l == 0u && row < dims.rows) {
        act_out[row] = (sg_g / (1.0 + exp(-sg_g))) * sg_u;
    }
}
"#
    } else {
        r#"
var<workgroup> wg_g: array<f32, 32>;
var<workgroup> wg_u: array<f32, 32>;
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * 65535u;
    let l = lid.x;
    let c = l >> 3u; let l8 = l & 7u; let is = c * 2u;
    var ag: f32 = 0.0; var au: f32 = 0.0;
    if (row < dims.rows) {
        let bw = row * dims.blocks_per_row * 36u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let bo = bw + b * 36u;
            let xb = b * 256u + c * 64u + (l8 << 2u);
            let xv0 = vec4<f32>(x_vec[xb], x_vec[xb + 1u], x_vec[xb + 2u], x_vec[xb + 3u]);
            let xv1 = vec4<f32>(x_vec[xb + 32u], x_vec[xb + 33u], x_vec[xb + 34u], x_vec[xb + 35u]);
            let dmg = q_gate[bo];
            let dg = half_to_f32(dmg & 0xFFFFu); let dming = half_to_f32(dmg >> 16u);
            let w0g = q_gate[bo + 1u]; let w1g = q_gate[bo + 2u]; let w2g = q_gate[bo + 3u];
            let sm0g = get_scale_min_k4_w(w0g, w1g, w2g, is); let sm1g = get_scale_min_k4_w(w0g, w1g, w2g, is + 1u);
            let qvg = q_gate[bo + 4u + l];
            let dg0 = dg * sm0g.x; let mg0 = dming * sm0g.y; let dg1 = dg * sm1g.x; let mg1 = dming * sm1g.y;
            ag = ag + dot(vec4<f32>(dg0 * f32(qvg & 0x0Fu) - mg0, dg0 * f32((qvg >> 8u) & 0x0Fu) - mg0, dg0 * f32((qvg >> 16u) & 0x0Fu) - mg0, dg0 * f32((qvg >> 24u) & 0x0Fu) - mg0), xv0)
                    + dot(vec4<f32>(dg1 * f32((qvg >> 4u) & 0x0Fu) - mg1, dg1 * f32((qvg >> 12u) & 0x0Fu) - mg1, dg1 * f32((qvg >> 20u) & 0x0Fu) - mg1, dg1 * f32((qvg >> 28u) & 0x0Fu) - mg1), xv1);
            let dmu = q_up[bo];
            let du = half_to_f32(dmu & 0xFFFFu); let dminu = half_to_f32(dmu >> 16u);
            let w0u = q_up[bo + 1u]; let w1u = q_up[bo + 2u]; let w2u = q_up[bo + 3u];
            let sm0u = get_scale_min_k4_w(w0u, w1u, w2u, is); let sm1u = get_scale_min_k4_w(w0u, w1u, w2u, is + 1u);
            let qvu = q_up[bo + 4u + l];
            let du0 = du * sm0u.x; let mu0 = dminu * sm0u.y; let du1 = du * sm1u.x; let mu1 = dminu * sm1u.y;
            au = au + dot(vec4<f32>(du0 * f32(qvu & 0x0Fu) - mu0, du0 * f32((qvu >> 8u) & 0x0Fu) - mu0, du0 * f32((qvu >> 16u) & 0x0Fu) - mu0, du0 * f32((qvu >> 24u) & 0x0Fu) - mu0), xv0)
                    + dot(vec4<f32>(du1 * f32((qvu >> 4u) & 0x0Fu) - mu1, du1 * f32((qvu >> 12u) & 0x0Fu) - mu1, du1 * f32((qvu >> 20u) & 0x0Fu) - mu1, du1 * f32((qvu >> 28u) & 0x0Fu) - mu1), xv1);
        }
    }
    wg_g[l] = ag; wg_u[l] = au; workgroupBarrier();
    for (var s: u32 = 16u; s > 0u; s = s >> 1u) {
        if (l < s) { wg_g[l] += wg_g[l + s]; wg_u[l] += wg_u[l + s]; }
        workgroupBarrier();
    }
    if (l == 0u && row < dims.rows) { act_out[row] = (wg_g[0] / (1.0 + exp(-wg_g[0]))) * wg_u[0]; }
}
"#
    };
    format!(
        "{hdr}{}",
        r#"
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
"#
    ) + body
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
        let row_byte_base = row * dims.blocks_per_row * 136u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let blk_off = row_byte_base + b * 136u;
            let d = half_to_f32(read_u8(blk_off) | (read_u8(blk_off + 1u) << 8u));
            let scales_h = read_u8(blk_off + 2u) | (read_u8(blk_off + 3u) << 8u);
            let x_base = b * 256u;
            for (var p: u32 = 0u; p < 4u; p = p + 1u) {
                let ib = p * 2u + sub_id;
                let sl = read_u8(blk_off + 4u + (ib >> 1u));
                let ls = ((sl >> (4u * (ib & 1u))) & 0x0Fu) | (((scales_h >> (2u * ib)) & 3u) << 4u);
                let dl = d * f32(i32(ls) - 32);
                let qv = read_u8(blk_off + 8u + ib * 16u + j);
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
    gemv_q8_pipe: wgpu::ComputePipeline,
    gemv_q4k_pipe: wgpu::ComputePipeline,
    gemv_q5k_pipe: wgpu::ComputePipeline,
    gemv_q6k_pipe: wgpu::ComputePipeline,
    gemv_iq4xs_pipe: wgpu::ComputePipeline,
    gemm_q8_pipe: wgpu::ComputePipeline,
    gemm_q4k_pipe: wgpu::ComputePipeline,
    gemm_q5k_pipe: wgpu::ComputePipeline,
    gemm_q6k_pipe: wgpu::ComputePipeline,
    gemm_iq4xs_pipe: wgpu::ComputePipeline,
    pub(crate) fused_gu_q4k_gemv_pipe: wgpu::ComputePipeline,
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
        let gemv_q8_pipe = validate_and_create_pipeline_caps(&device, "gemv_q8_0", &build_gemv_q8_wgsl(has_subgroups), has_subgroups)?;
        let gemv_q4k_pipe = validate_and_create_pipeline_caps(&device, "gemv_q4_k", &build_gemv_q4k_wgsl(has_subgroups), has_subgroups)?;
        let gemv_q5k_pipe = validate_and_create_pipeline_caps(&device, "gemv_q5_k", &build_gemv_q5k_wgsl(has_subgroups), has_subgroups)?;
        let gemv_q6k_pipe = validate_and_create_pipeline_caps(&device, "gemv_q6_k", &build_gemv_q6k_wgsl(has_subgroups), has_subgroups)?;
        let gemv_iq4xs_pipe = validate_and_create_pipeline_caps(&device, "gemv_iq4_xs", &build_gemv_iq4xs_wgsl(has_subgroups), has_subgroups)?;
        let gemm_q8_pipe = validate_and_create_pipeline(&device, "gemm_q8_0", &build_gemm_q8_wgsl())?;
        let gemm_q4k_pipe = validate_and_create_pipeline_caps(&device, "gemm_q4_k", &build_gemm_q4k_wgsl(has_subgroups), has_subgroups)?;
        let gemm_q5k_pipe = validate_and_create_pipeline(&device, "gemm_q5_k", &build_gemm_q5k_wgsl())?;
        let gemm_q6k_pipe = validate_and_create_pipeline(&device, "gemm_q6_k", &build_gemm_q6k_wgsl())?;
        let gemm_iq4xs_pipe = validate_and_create_pipeline(&device, "gemm_iq4_xs", &build_gemm_iq4xs_wgsl())?;
        let fused_gu_q4k_gemv_pipe = validate_and_create_pipeline_caps(&device, "fused_gu_q4k_gemv", &build_fused_gu_q4k_gemv_wgsl(has_subgroups), has_subgroups)?;

        Ok(Self {
            device,
            queue,
            backend_name,
            adapter_name,
            has_subgroups,
            matmul_pipe,
            gemv_q8_pipe,
            gemv_q4k_pipe,
            gemv_q5k_pipe,
            gemv_q6k_pipe,
            gemv_iq4xs_pipe,
            gemm_q8_pipe,
            gemm_q4k_pipe,
            gemm_q5k_pipe,
            gemm_q6k_pipe,
            gemm_iq4xs_pipe,
            fused_gu_q4k_gemv_pipe,
        })
    }

    pub fn max_storage_buffer_binding_size(&self) -> u32 {
        self.device.limits().max_storage_buffer_binding_size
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
            GgmlType::Q4K => Ok((&self.gemv_q4k_pipe, 256)),
            GgmlType::Q5K => Ok((&self.gemv_q5k_pipe, 256)),
            GgmlType::Q6K => Ok((&self.gemv_q6k_pipe, 256)),
            GgmlType::Q8_0 => Ok((&self.gemv_q8_pipe, 32)),
            GgmlType::IQ4XS => Ok((&self.gemv_iq4xs_pipe, 256)),
            other => bail!("unsupported GPU gemv quant type {other:?}"),
        }
    }

    pub(crate) fn gemm_pipe_and_block(&self, ty: GgmlType) -> Result<(&wgpu::ComputePipeline, usize)> {
        match ty {
            GgmlType::Q4K => Ok((&self.gemm_q4k_pipe, 256)),
            GgmlType::Q5K => Ok((&self.gemm_q5k_pipe, 256)),
            GgmlType::Q6K => Ok((&self.gemm_q6k_pipe, 256)),
            GgmlType::Q8_0 => Ok((&self.gemm_q8_pipe, 32)),
            GgmlType::IQ4XS => Ok((&self.gemm_iq4xs_pipe, 256)),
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
        let x_buf = self.upload_storage_bytes("gemm_x", bytemuck::cast_slice(x_mat));
        let u_dims = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gemm_dims"),
            contents: bytemuck::bytes_of(&UniformDims {
                a: rows as u32,
                b: k as u32,
                c: (k / blk_elems) as u32,
                pad: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let u_batch = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gemm_batch"),
            contents: bytemuck::bytes_of(&UniformDims { a: m as u32, b: 0, c: 0, pad: 0 }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let out_size = (m * rows * 4) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gemm_out"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gemm_staging"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gemm-bg"),
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_dims.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: w_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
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
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_size);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("wgpu poll failed: {e:?}"))?;
        rx.recv().context("gemm staging closed")?.map_err(|e| anyhow::anyhow!("gemm map err: {e:?}"))?;
        let view = staging.slice(..).get_mapped_range();
        let res = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        staging.unmap();
        Ok(res)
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
