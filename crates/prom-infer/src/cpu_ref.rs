//! Pure-Rust CPU reference kernels (F32/Q8_0/Q4_0 math & activations) acting as the parity oracle.

use rayon::prelude::*;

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
