//! Pure-Rust CPU reference kernels (F32/Q8_0/Q4_0 math & activations) acting as the parity oracle.

use anyhow::{Result, bail};
use rayon::prelude::*;

use crate::gguf_tensors::GgmlType;

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

const KVALUES_MXFP4: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
];

/// Decode GGML E8M0 half-scaled exponent for OCP `MXFP4` blocks (`0.5 * 2^(e - 127)`).
#[inline]
pub fn e8m0_to_fp32_half(e: u8) -> f32 {
    if e < 2 {
        f32::from_bits(0x0020_0000u32 << (e as u32))
    } else {
        f32::from_bits(((e as u32) - 1) << 23)
    }
}

/// Dequantize one 17-byte `MXFP4` block (`[e8m0; 16 packed fp4 nibbles -> 32 weights]`) into `out[32]`.
#[inline]
pub fn dequant_mxfp4_block(block: &[u8], out: &mut [f32; 32]) {
    let d = e8m0_to_fp32_half(block[0]);
    for j in 0..16 {
        let b = block[1 + j];
        out[j] = d * KVALUES_MXFP4[(b & 0x0F) as usize];
        out[16 + j] = d * KVALUES_MXFP4[(b >> 4) as usize];
    }
}

/// Decode IEEE-754 bfloat16 bit pattern into `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Decode IEEE-754 binary16 bit pattern into `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits as u32) >> 10) & 0x1f;
    let mant = (bits as u32) & 0x03ff;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let inf_nan = if mant == 0 { 0x7f80_0000 } else { 0x7fc0_0000 };
        return f32::from_bits(sign | inf_nan | (mant << 13));
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Dequantize one 34-byte `Q8_0` block (`[f16 scale; 32 x i8]`) into `out[32]`.
#[inline]
pub fn dequant_q8_0_block(block: &[u8], out: &mut [f32; 32]) {
    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for i in 0..32 {
        out[i] = scale * (block[2 + i] as i8 as f32);
    }
}

/// Dequantize one 18-byte `Q4_0` block (`[f16 scale; 16 packed nibbles -> 32 weights]`) into `out[32]`.
#[inline]
pub fn dequant_q4_0_block(block: &[u8], out: &mut [f32; 32]) {
    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for i in 0..16 {
        let b = block[2 + i];
        let lo = ((b & 0x0F) as i32) - 8;
        let hi = (((b >> 4) & 0x0F) as i32) - 8;
        out[i] = scale * (lo as f32);
        out[16 + i] = scale * (hi as f32);
    }
}

#[inline]
fn decode_q4_k_scale_min(scales: &[u8], j: usize) -> (f32, f32) {
    if j < 4 {
        ((scales[j] & 63) as f32, (scales[j + 4] & 63) as f32)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc as f32, m as f32)
    }
}

/// Dequantize one 144-byte `Q4_K` block (`256` weights) into `out[256]`.
pub fn dequant_q4_k_block(block: &[u8], out: &mut [f32; 256]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qs = &block[16..144];
    for c in 0..4 {
        let is = c * 2;
        let (sc0, m0) = decode_q4_k_scale_min(scales, is);
        let (sc1, m1) = decode_q4_k_scale_min(scales, is + 1);
        let d0 = d * sc0;
        let min0 = dmin * m0;
        let d1 = d * sc1;
        let min1 = dmin * m1;
        let qb = &qs[c * 32..(c + 1) * 32];
        let base = c * 64;
        for l in 0..32 {
            out[base + l] = d0 * ((qb[l] & 0x0F) as f32) - min0;
            out[base + 32 + l] = d1 * ((qb[l] >> 4) as f32) - min1;
        }
    }
}

/// Dequantize one 210-byte `Q6_K` block (`256` weights) into `out[256]`.
pub fn dequant_q6_k_block(block: &[u8], out: &mut [f32; 256]) {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
    for n in 0..2 {
        let ql_n = &ql[n * 64..];
        let qh_n = &qh[n * 32..];
        let sc_n = &scales[n * 8..];
        let y = &mut out[n * 128..(n + 1) * 128];
        for l in 0..32 {
            let is = l / 16;
            let q1 = (((ql_n[l] & 0x0F) | ((qh_n[l] & 0x03) << 4)) as i32) - 32;
            let q2 = (((ql_n[l + 32] & 0x0F) | (((qh_n[l] >> 2) & 0x03) << 4)) as i32) - 32;
            let q3 = (((ql_n[l] >> 4) | (((qh_n[l] >> 4) & 0x03) << 4)) as i32) - 32;
            let q4 = (((ql_n[l + 32] >> 4) | (((qh_n[l] >> 6) & 0x03) << 4)) as i32) - 32;
            y[l] = d * (sc_n[is] as i8 as f32) * (q1 as f32);
            y[l + 32] = d * (sc_n[is + 2] as i8 as f32) * (q2 as f32);
            y[l + 64] = d * (sc_n[is + 4] as i8 as f32) * (q3 as f32);
            y[l + 96] = d * (sc_n[is + 6] as i8 as f32) * (q4 as f32);
        }
    }
}

/// Dequantize one 176-byte `Q5_K` block (`256` weights) into `out[256]`.
pub fn dequant_q5_k_block(block: &[u8], out: &mut [f32; 256]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..176];
    for c in 0..4 {
        let is = c * 2;
        let (sc0, m0) = decode_q4_k_scale_min(scales, is);
        let (sc1, m1) = decode_q4_k_scale_min(scales, is + 1);
        let d0 = d * sc0;
        let min0 = dmin * m0;
        let d1 = d * sc1;
        let min1 = dmin * m1;
        let u1 = 1u8 << (c * 2);
        let u2 = 2u8 << (c * 2);
        let qb = &qs[c * 32..(c + 1) * 32];
        let base = c * 64;
        for l in 0..32 {
            let h0 = if (qh[l] & u1) != 0 { 16 } else { 0 };
            let h1 = if (qh[l] & u2) != 0 { 16 } else { 0 };
            out[base + l] = d0 * (((qb[l] & 0x0F) + h0) as f32) - min0;
            out[base + 32 + l] = d1 * (((qb[l] >> 4) + h1) as f32) - min1;
        }
    }
}

/// Dequantize one 18-byte `IQ4_NL` block (`32` weights) into `out[32]`.
pub fn dequant_iq4_nl_block(block: &[u8], out: &mut [f32; 32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let qs = &block[2..18];
    for j in 0..16 {
        out[j] = d * (KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32);
        out[16 + j] = d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
    }
}

/// Dequantize one 136-byte `IQ4_XS` block (`256` weights) into `out[256]`.
pub fn dequant_iq4_xs_block(block: &[u8], out: &mut [f32; 256]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let qs = &block[8..136];
    for ib in 0..8 {
        let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
            | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
        let dl = d * ((ls - 32) as f32);
        let q_sub = &qs[ib * 16..(ib + 1) * 16];
        let base = ib * 32;
        for j in 0..16 {
            out[base + j] = dl * (KVALUES_IQ4NL[(q_sub[j] & 0x0F) as usize] as f32);
            out[base + 16 + j] = dl * (KVALUES_IQ4NL[(q_sub[j] >> 4) as usize] as f32);
        }
    }
}

/// Generic parallel super-block GEMV `y[rows] = KQuant[rows, k] * x[k]` (`256`-elem blocks).
fn gemv_k256_cpu(
    bytes: &[u8],
    x: &[f32],
    rows: usize,
    k: usize,
    blk_bytes: usize,
    dequant: fn(&[u8], &mut [f32; 256]),
) -> Vec<f32> {
    let blocks_per_row = k / 256;
    let row_bytes = blocks_per_row * blk_bytes;
    let mut out = vec![0.0f32; rows];
    out.par_iter_mut().enumerate().for_each(|(r, slot)| {
        let base = r * row_bytes;
        let mut tmp = [0.0f32; 256];
        let mut sum = 0.0f32;
        for b in 0..blocks_per_row {
            dequant(&bytes[base + b * blk_bytes..base + (b + 1) * blk_bytes], &mut tmp);
            let xb = &x[b * 256..(b + 1) * 256];
            for i in 0..256 {
                sum += tmp[i] * xb[i];
            }
        }
        *slot = sum;
    });
    out
}

pub fn gemv_q4_k_cpu(q4_bytes: &[u8], x: &[f32], rows: usize, k: usize) -> Vec<f32> {
    gemv_k256_cpu(q4_bytes, x, rows, k, 144, dequant_q4_k_block)
}

pub fn gemv_q5_k_cpu(q5_bytes: &[u8], x: &[f32], rows: usize, k: usize) -> Vec<f32> {
    gemv_k256_cpu(q5_bytes, x, rows, k, 176, dequant_q5_k_block)
}

pub fn gemv_q6_k_cpu(q6_bytes: &[u8], x: &[f32], rows: usize, k: usize) -> Vec<f32> {
    gemv_k256_cpu(q6_bytes, x, rows, k, 210, dequant_q6_k_block)
}

pub fn gemv_iq4_xs_cpu(iq4xs_bytes: &[u8], x: &[f32], rows: usize, k: usize) -> Vec<f32> {
    gemv_k256_cpu(iq4xs_bytes, x, rows, k, 136, dequant_iq4_xs_block)
}

pub fn gemv_iq4_nl_cpu(iq4nl_bytes: &[u8], x: &[f32], rows: usize, k: usize) -> Vec<f32> {
    let blocks_per_row = k / 32;
    let row_bytes = blocks_per_row * 18;
    let mut out = vec![0.0f32; rows];
    out.par_iter_mut().enumerate().for_each(|(r, slot)| {
        let base = r * row_bytes;
        let mut tmp = [0.0f32; 32];
        let mut sum = 0.0f32;
        for b in 0..blocks_per_row {
            dequant_iq4_nl_block(&iq4nl_bytes[base + b * 18..base + (b + 1) * 18], &mut tmp);
            let xb = &x[b * 32..(b + 1) * 32];
            for i in 0..32 {
                sum += tmp[i] * xb[i];
            }
        }
        *slot = sum;
    });
    out
}

pub fn gemv_mxfp4_cpu(mxfp4_bytes: &[u8], x: &[f32], rows: usize, k: usize) -> Vec<f32> {
    let blocks_per_row = k / 32;
    let row_bytes = blocks_per_row * 17;
    let mut out = vec![0.0f32; rows];
    out.par_iter_mut().enumerate().for_each(|(r, slot)| {
        let base = r * row_bytes;
        let mut tmp = [0.0f32; 32];
        let mut sum = 0.0f32;
        for b in 0..blocks_per_row {
            dequant_mxfp4_block(&mxfp4_bytes[base + b * 17..base + (b + 1) * 17], &mut tmp);
            let xb = &x[b * 32..(b + 1) * 32];
            for i in 0..32 {
                sum += tmp[i] * xb[i];
            }
        }
        *slot = sum;
    });
    out
}

pub fn gemv_bf16_cpu(bytes: &[u8], x: &[f32], rows: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    out.par_iter_mut().enumerate().for_each(|(r, slot)| {
        let row = &bytes[r * k * 2..(r + 1) * k * 2];
        let mut sum = 0.0f32;
        for (i, ch) in row.as_chunks::<2>().0.iter().enumerate() {
            sum += bf16_to_f32(u16::from_le_bytes(*ch)) * x[i];
        }
        *slot = sum;
    });
    out
}

pub fn gemv_f16_cpu(bytes: &[u8], x: &[f32], rows: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    out.par_iter_mut().enumerate().for_each(|(r, slot)| {
        let row = &bytes[r * k * 2..(r + 1) * k * 2];
        let mut sum = 0.0f32;
        for (i, ch) in row.as_chunks::<2>().0.iter().enumerate() {
            sum += f16_to_f32(u16::from_le_bytes(*ch)) * x[i];
        }
        *slot = sum;
    });
    out
}

pub fn gemv_f32_cpu(bytes: &[u8], x: &[f32], rows: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    out.par_iter_mut().enumerate().for_each(|(r, slot)| {
        let row = &bytes[r * k * 4..(r + 1) * k * 4];
        let mut sum = 0.0f32;
        for (i, ch) in row.as_chunks::<4>().0.iter().enumerate() {
            sum += f32::from_le_bytes(*ch) * x[i];
        }
        *slot = sum;
    });
    out
}

/// Dispatch any supported GGML quantized or dense weight matrix on Rayon CPU threads.
pub fn gemv_any_cpu(ty: GgmlType, bytes: &[u8], x: &[f32], rows: usize, k: usize) -> Result<Vec<f32>> {
    match ty {
        GgmlType::F32 => Ok(gemv_f32_cpu(bytes, x, rows, k)),
        GgmlType::F16 => Ok(gemv_f16_cpu(bytes, x, rows, k)),
        GgmlType::BF16 => Ok(gemv_bf16_cpu(bytes, x, rows, k)),
        GgmlType::Q8_0 => Ok(gemv_q8_0_cpu(bytes, x, rows, k)),
        GgmlType::Q4K => Ok(gemv_q4_k_cpu(bytes, x, rows, k)),
        GgmlType::Q5K => Ok(gemv_q5_k_cpu(bytes, x, rows, k)),
        GgmlType::Q6K => Ok(gemv_q6_k_cpu(bytes, x, rows, k)),
        GgmlType::IQ4NL => Ok(gemv_iq4_nl_cpu(bytes, x, rows, k)),
        GgmlType::IQ4XS => Ok(gemv_iq4_xs_cpu(bytes, x, rows, k)),
        GgmlType::MXFP4 => Ok(gemv_mxfp4_cpu(bytes, x, rows, k)),
        other => bail!("unsupported CPU GEMV quant type {other:?}"),
    }
}

/// Softmax + Top-K MoE router returning `(expert_idx, normalized_weight)` pairs sorted descending.
pub fn moe_topk_route(router_logits: &[f32], top_k: usize) -> Vec<(usize, f32)> {
    if router_logits.is_empty() || top_k == 0 {
        return Vec::new();
    }
    let mut probs = router_logits.to_vec();
    softmax_inplace(&mut probs);
    let mut indexed: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    indexed.truncate(top_k.min(indexed.len()));
    let wsum: f32 = indexed.iter().map(|&(_, w)| w).sum();
    if wsum > 0.0 {
        for (_, w) in &mut indexed {
            *w /= wsum;
        }
    }
    indexed
}

/// Qwen2/Qwen3 NeoX-style half-split RoPE in-place for a head vector of even `head_dim`.
pub fn rope_neox_inplace(head: &mut [f32], pos: usize, freq_base: f32) {
    let half = head.len() / 2;
    let dim_f = head.len() as f32;
    let pos_f = pos as f32;
    for i in 0..half {
        let freq = 1.0 / freq_base.powf((2 * i) as f32 / dim_f);
        let angle = pos_f * freq;
        let (sin_v, cos_v) = angle.sin_cos();
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * cos_v - x1 * sin_v;
        head[i + half] = x1 * cos_v + x0 * sin_v;
    }
}

/// Qwen3VL/Qwen4 interleaved 3D M-RoPE (`sections = [t_sec, h_sec, w_sec, 0]`) in-place.
pub fn rope_imrope_inplace(
    head: &mut [f32],
    pos_3d: [usize; 3],
    freq_base: f32,
    sections: [usize; 4],
) {
    let half = head.len() / 2;
    let dim_f = head.len() as f32;
    for i in 0..half {
        let p = match i % 3 {
            1 if i < 3 * sections[1] => pos_3d[1],
            2 if i < 3 * sections[2] => pos_3d[2],
            _ => pos_3d[0],
        } as f32;
        let freq = 1.0 / freq_base.powf((2 * i) as f32 / dim_f);
        let (sin_v, cos_v) = (p * freq).sin_cos();
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * cos_v - x1 * sin_v;
        head[i + half] = x1 * cos_v + x0 * sin_v;
    }
}

/// Reference matrix multiply `C[m, n] = A[m, k] * B^T[n, k]` (`A` row-major, `B` row-major `[n, k]`).
pub fn matmul_f32_cpu(a: &[f32], b_t: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    c.par_chunks_mut(n).enumerate().for_each(|(row, out_row)| {
        let a_row = &a[row * k..(row + 1) * k];
        for col in 0..n {
            let b_row = &b_t[col * k..(col + 1) * k];
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a_row[p] * b_row[p];
            }
            out_row[col] = acc;
        }
    });
    c
}

/// Quantized matrix-vector dot `y[rows] = Q8_0[rows, k] * x[k]` (`k` multiple of 32).
pub fn gemv_q8_0_cpu(q8_bytes: &[u8], x: &[f32], rows: usize, k: usize) -> Vec<f32> {
    let blocks_per_row = k / 32;
    let row_bytes = blocks_per_row * 34;
    let mut out = vec![0.0f32; rows];
    out.par_iter_mut().enumerate().for_each(|(r, slot)| {
        let base = r * row_bytes;
        let mut sum = 0.0f32;
        for b in 0..blocks_per_row {
            let blk = &q8_bytes[base + b * 34..base + (b + 1) * 34];
            let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let x_blk = &x[b * 32..(b + 1) * 32];
            let mut dot_i = 0i32;
            for i in 0..32 {
                // Keep exact float dot semantics matching WGSL kernel
                dot_i += blk[2 + i] as i8 as i32;
                let _ = dot_i;
            }
            let mut blk_acc = 0.0f32;
            for i in 0..32 {
                blk_acc += (blk[2 + i] as i8 as f32) * x_blk[i];
            }
            sum += scale * blk_acc;
        }
        *slot = sum;
    });
    out
}

pub fn rmsnorm_cpu(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len().max(1);
    let sq: f32 = x.iter().map(|v| v * v).sum::<f32>() / (n as f32);
    let inv = 1.0 / (sq + eps).sqrt();
    x.iter().zip(weight.iter()).map(|(v, w)| v * inv * w).collect()
}

pub fn silu_swiglu_cpu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect()
}

pub fn softmax_inplace(logits: &mut [f32]) {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in logits.iter_mut() {
            *v *= inv;
        }
    }
}
