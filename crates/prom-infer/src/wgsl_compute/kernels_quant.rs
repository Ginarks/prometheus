//! Quantized & F32/BF16 GEMV/GEMM and fused Gate+Up WGSL kernel generators.

pub(super) fn sg_header(_has_subgroups: bool) -> &'static str {
    ""
}

pub(super) const WGSL_BIT_HELPERS: &str = r#"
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

pub(super) const WGSL_IQ4NL_HELPERS: &str = r#"
const IQ4NL_LUT: array<f32, 16> = array<f32, 16>(
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
    1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0
);

fn iq4nl_val(idx: u32) -> f32 {
    return IQ4NL_LUT[idx & 15u];
}
"#;


pub(super) fn wgsl_common_helpers(has_subgroups: bool) -> &'static str {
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

pub(super) const WGSL_GEMM_HELPERS: &str = r#"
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

pub(super) const WGSL_MXFP4_HELPERS: &str = r#"
const MXFP4_LUT: array<f32, 16> = array<f32, 16>(
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
    0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0
);

fn e8m0_to_fp32_half(e: u32) -> f32 {
    let bits = select((e - 1u) << 23u, 0x00200000u << e, e < 2u);
    return bitcast<f32>(bits);
}
"#;

pub(super) fn build_gemv_q8_wgsl(has_sg: bool) -> String {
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

pub(super) fn build_gemv_mxfp4_wgsl(has_sg: bool) -> String {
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

pub(super) const WGSL_GEMV_PREFIX_3BANK: &str = r#"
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


pub(super) fn build_gemv_q4k_ex(has_sg: bool, slab_mode: u8) -> String {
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

pub(super) fn build_gemv_q4k_wgsl(has_sg: bool) -> String {
    build_gemv_q4k_ex(has_sg, 0)
}

pub(super) fn build_slab_down_q4k_wgsl(has_sg: bool) -> String {
    build_gemv_q4k_ex(has_sg, 1)
}

pub(super) fn build_slab3_down_q4k_wgsl(has_sg: bool) -> String {
    build_gemv_q4k_ex(has_sg, 2)
}


pub(super) fn build_gemv_q6k_wgsl(has_sg: bool) -> String {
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

fn build_tiled_16x16_gemm_body(weight_body: &str) -> String {
    let mut token_acc = String::new();
    for t in 0..16usize {
        if t % 4 == 0 && t > 0 {
            token_acc.push_str(&format!("            if (m_eff > {t}u) {{\n"));
        }
        let indent = if t >= 4 { "                " } else { "            " };
        token_acc.push_str(&format!(
            "{indent}a{t} = a{t} + dot(w4, vec4<f32>(x_tile[{t}u * 32u + kx], x_tile[{t}u * 32u + kx + 1u], x_tile[{t}u * 32u + kx + 2u], x_tile[{t}u * 32u + kx + 3u]));\n"
        ));
        if t % 4 == 3 && t >= 4 {
            token_acc.push_str("            }\n");
        }
    }
    let mut a_decls = String::new();
    let mut red_stores = String::new();
    for t in 0..16usize {
        a_decls.push_str(&format!("    var a{t}: f32 = 0.0;\n"));
        red_stores.push_str(&format!("    wg_red[{t}u * 128u + tid] = a{t};\n"));
    }
    let body = weight_body.replace("__TOKEN_ACC__", &token_acc);
    format!(
        r#"
var<workgroup> x_tile: array<f32, 512>;
var<workgroup> wg_red: array<f32, 2048>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let row_base = (wid.x + wid.y * 65535u) * 16u;
    let tid = lid.x;
    let r = tid >> 3u;
    let kc = tid & 7u;
    let kx = kc * 4u;
    let row = row_base + r;
    let t_base = wid.z * 16u;
    let m_eff = select(0u, min(16u, batch.m - t_base), batch.m > t_base);
    if (m_eff == 0u) {{
        return;
    }}
    let k = dims.k;
{a_decls}
{body}
{red_stores}    workgroupBarrier();
    for (var p: u32 = 0u; p < 2u; p = p + 1u) {{
        let oi = tid + p * 128u;
        let ot = oi >> 4u;
        let or_loc = oi & 15u;
        let orow = row_base + or_loc;
        if (ot < m_eff && orow < dims.rows) {{
            let br = ot * 128u + or_loc * 8u;
            let tot = wg_red[br] + wg_red[br + 1u] + wg_red[br + 2u] + wg_red[br + 3u]
                    + wg_red[br + 4u] + wg_red[br + 5u] + wg_red[br + 6u] + wg_red[br + 7u];
            y_out[(t_base + ot) * dims.rows + orow] = tot;
        }}
    }}
}}
"#
    )
}

pub(super) fn build_gemm_q8_wgsl() -> String {
    let body = build_tiled_16x16_gemm_body(
        r#"    let row_byte_base = row * dims.blocks_per_row * 34u;
    for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
        if (r < m_eff) {
            let gx = (t_base + r) * k + b * 32u + kx;
            x_tile[tid * 4u] = x_vec[gx];
            x_tile[tid * 4u + 1u] = x_vec[gx + 1u];
            x_tile[tid * 4u + 2u] = x_vec[gx + 2u];
            x_tile[tid * 4u + 3u] = x_vec[gx + 3u];
        } else {
            x_tile[tid * 4u] = 0.0;
            x_tile[tid * 4u + 1u] = 0.0;
            x_tile[tid * 4u + 2u] = 0.0;
            x_tile[tid * 4u + 3u] = 0.0;
        }
        workgroupBarrier();
        if (row < dims.rows) {
            let blk_off = row_byte_base + b * 34u;
            let scale = half_to_f32(read_u16_at(blk_off));
            let qw = read_u32_at2(blk_off + 2u + kx);
            let w4 = scale * unpack4_i8_f32(qw);
__TOKEN_ACC__        }
        workgroupBarrier();
    }"#,
    );
    format!("{WGSL_BIT_HELPERS}\n{WGSL_GEMM_HELPERS}\n{body}")
}

pub(super) fn build_gemm_mxfp4_wgsl() -> String {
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

pub(super) fn build_gemm_q4k_wgsl(has_sg: bool) -> String {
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

pub(super) fn build_gemm_q6k_wgsl() -> String {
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

pub(super) fn build_gemv_q5k_wgsl(has_sg: bool) -> String {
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

pub(super) fn build_gemv_iq4xs_ex(has_sg: bool, slab_mode: u8) -> String {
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

pub(super) fn build_gemv_iq4xs_wgsl(has_sg: bool) -> String {
    build_gemv_iq4xs_ex(has_sg, 0)
}

pub(super) fn build_slab_down_iq4xs_wgsl(has_sg: bool) -> String {
    build_gemv_iq4xs_ex(has_sg, 1)
}

pub(super) fn build_slab3_down_iq4xs_wgsl(has_sg: bool) -> String {
    build_gemv_iq4xs_ex(has_sg, 2)
}

pub(super) fn build_gemv_f32_wgsl(has_sg: bool) -> String {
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

pub(super) fn build_gemm_f32_wgsl() -> String {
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

pub(super) fn build_gemv_bf16_wgsl(has_sg: bool) -> String {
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

pub(super) fn build_gemm_bf16_wgsl() -> String {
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


pub(super) fn wrap_fused_gu_wgsl(has_sg: bool, slab_mode: u8, extra_helpers: &str, init_vars: &str, blk_accum: &str) -> String {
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

pub(super) fn build_fused_gu_q4k_gemv_ex(has_sg: bool, slab_mode: u8) -> String {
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

pub(super) fn build_fused_gu_q4k_gemv_wgsl(has_sg: bool) -> String {
    build_fused_gu_q4k_gemv_ex(has_sg, 0)
}

pub(super) fn build_slab_gu_q4k_gemv_wgsl(has_sg: bool) -> String {
    build_fused_gu_q4k_gemv_ex(has_sg, 1)
}

pub(super) fn build_slab3_gu_q4k_gemv_wgsl(has_sg: bool) -> String {
    build_fused_gu_q4k_gemv_ex(has_sg, 2)
}

pub(super) fn build_fused_gu_iq4xs_gemv_ex(has_sg: bool, slab_mode: u8) -> String {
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

pub(super) fn build_fused_gu_iq4xs_gemv_wgsl(has_sg: bool) -> String {
    build_fused_gu_iq4xs_gemv_ex(has_sg, 0)
}

pub(super) fn build_slab_gu_iq4xs_gemv_wgsl(has_sg: bool) -> String {
    build_fused_gu_iq4xs_gemv_ex(has_sg, 1)
}

pub(super) fn build_slab3_gu_iq4xs_gemv_wgsl(has_sg: bool) -> String {
    build_fused_gu_iq4xs_gemv_ex(has_sg, 2)
}

pub(super) fn build_fused_gu_q8_gemv_wgsl(has_sg: bool) -> String {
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

pub(super) fn build_gemm_q5k_wgsl() -> String {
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

pub(super) fn build_gemm_iq4xs_wgsl() -> String {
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

fn gen_item_offsets_wgsl(ox_expr: &str) -> (String, String) {
    let mut decls = String::from(
        "    let item_v0 = grp_meta[base + 2u]; let item_v1 = grp_meta[base + 3u];\n    let item_v2 = grp_meta[base + 4u]; let item_v3 = grp_meta[base + 5u];\n",
    );
    let mut acc_init = String::new();
    for i in 0..16 {
        let v = i / 4;
        let c = ["x", "y", "z", "w"][i % 4];
        let it = format!("item_v{v}.{c}");
        decls.push_str(&format!(
            "    let os{i} = ({it} & 0xFFFFu) * dims._pad;\n    let ox{i} = select(0u, {ox}, {i}u < m_eff);\n",
            ox = ox_expr.replace("{IT}", &it)
        ));
        acc_init.push_str(&format!("    var a{i}: f32 = 0.0;\n"));
    }
    (decls, acc_init)
}

fn gen_gu_gemm_reduce_wgsl(has_sg: bool) -> (&'static str, String) {
    let sg_decls = if has_sg {
        ""
    } else {
        "var<workgroup> wg_g: array<f32, 528>;\nvar<workgroup> wg_u: array<f32, 528>;\n"
    };
    let mut red = String::new();
    if has_sg {
        for i in 0..16 {
            red.push_str(&format!("    let sg{i} = subgroupAdd(ag{i}); let su{i} = subgroupAdd(au{i});\n"));
        }
        red.push_str("    if (l == 0u && row < dims.rows && c < n_chunks) {\n");
        for i in 0..16 {
            red.push_str(&format!("        if ({i}u < m_eff) {{ act_out[os{i} + row] = (sg{i} / (1.0 + exp(-sg{i}))) * su{i}; }}\n"));
        }
        red.push_str("    }\n");
    } else {
        for i in 0..16 {
            red.push_str(&format!("    wg_g[{i}u * 33u + l] = ag{i}; wg_u[{i}u * 33u + l] = au{i};\n"));
        }
        red.push_str(
            "    workgroupBarrier();\n    for (var s: u32 = 16u; s > 0u; s = s >> 1u) {\n        if (l < s) {\n            for (var i: u32 = 0u; i < 16u; i = i + 1u) {\n                let idx = i * 33u + l;\n                wg_g[idx] += wg_g[idx + s]; wg_u[idx] += wg_u[idx + s];\n            }\n        }\n        workgroupBarrier();\n    }\n    if (l == 0u && row < dims.rows && c < n_chunks) {\n",
        );
        for i in 0..16 {
            red.push_str(&format!(
                "        if ({i}u < m_eff) {{ let gv = wg_g[{i}u * 33u]; act_out[os{i} + row] = (gv / (1.0 + exp(-gv))) * wg_u[{i}u * 33u]; }}\n"
            ));
        }
        red.push_str("    }\n");
    }
    (sg_decls, red)
}

fn gen_down_gemm_reduce_wgsl(has_sg: bool) -> (&'static str, String) {
    let sg_decls = if has_sg { "" } else { "var<workgroup> wg_d: array<f32, 528>;\n" };
    let mut red = String::new();
    if has_sg {
        for i in 0..16 {
            red.push_str(&format!("    let sd{i} = subgroupAdd(a{i});\n"));
        }
        red.push_str("    if (l == 0u && row < dims.rows && c < n_chunks) {\n");
        for i in 0..16 {
            red.push_str(&format!("        if ({i}u < m_eff) {{ y_out[os{i} + row] = sd{i}; }}\n"));
        }
        red.push_str("    }\n");
    } else {
        for i in 0..16 {
            red.push_str(&format!("    wg_d[{i}u * 33u + l] = a{i};\n"));
        }
        red.push_str(
            "    workgroupBarrier();\n    for (var s: u32 = 16u; s > 0u; s = s >> 1u) {\n        if (l < s) {\n            for (var i: u32 = 0u; i < 16u; i = i + 1u) {\n                let idx = i * 33u + l;\n                wg_d[idx] += wg_d[idx + s];\n            }\n        }\n        workgroupBarrier();\n    }\n    if (l == 0u && row < dims.rows && c < n_chunks) {\n",
        );
        for i in 0..16 {
            red.push_str(&format!("        if ({i}u < m_eff) {{ y_out[os{i} + row] = wg_d[{i}u * 33u]; }}\n"));
        }
        red.push_str("    }\n");
    }
    (sg_decls, red)
}

fn tiered_accum_wgsl(ranges: &[(usize, usize)], expr_fn: impl Fn(usize) -> String) -> String {
    let mut out = String::new();
    for &(lo, hi) in ranges {
        if lo > 0 {
            out.push_str(&format!("            if (m_eff > {lo}u) {{\n"));
        }
        for i in lo..hi {
            out.push_str(&format!("                {}\n", expr_fn(i)));
        }
        if lo > 0 {
            out.push_str("            }\n");
        }
    }
    out
}

pub(super) fn build_slab3_gemm_gu_wgsl(has_sg: bool, is_iq4xs: bool) -> String {
    let hdr = sg_header(has_sg);
    let prefix = r#"
struct GemvDims {
    rows: u32,
    k: u32,
    blocks_per_row: u32,
    _pad: u32,
};
@group(0) @binding(0) var<uniform> dims: GemvDims;
@group(0) @binding(1) var<storage, read> x_vec: array<f32>;
@group(0) @binding(2) var<storage, read_write> act_out: array<f32>;
@group(0) @binding(3) var<storage, read> grp_meta: array<vec4<u32>>;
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
"#;
    let (item_decls, _) = gen_item_offsets_wgsl("({IT} >> 16u) * dims.k");
    let mut ag_au_init = String::new();
    for i in 0..16 {
        ag_au_init.push_str(&format!("    var ag{i}: f32 = 0.0; var au{i}: f32 = 0.0;\n"));
    }
    let (sg_decls, red) = gen_gu_gemm_reduce_wgsl(has_sg);
    let tiers = &[(0, 1), (1, 4), (4, 8), (8, 16)];
    let (extra_helpers, loop_body) = if is_iq4xs {
        let acc = tiered_accum_wgsl(tiers, |i| {
            format!("let x{i}a = x_vec[ox{i} + x_off]; let x{i}b = x_vec[ox{i} + x_off + 16u]; ag{i} += wg0 * x{i}a + wg1 * x{i}b; au{i} += wu0 * x{i}a + wu1 * x{i}b;")
        });
        let body = format!(
            r#"
        let sub_id = l >> 4u; let j = l & 15u;
        let row_w = row * dims.blocks_per_row * 34u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {{
            let b_rel = row_w + b * 34u;
            let bg_w = g_off + b_rel; let bu_w = u_off + b_rel;
            let hg = rg_w(bank, bg_w); let dg = half_to_f32(hg & 0xFFFFu); let shg = hg >> 16u; let sc_lg = rg_w(bank, bg_w + 1u);
            let hu = ru_w(bank, bu_w); let du = half_to_f32(hu & 0xFFFFu); let shu = hu >> 16u; let sc_lu = ru_w(bank, bu_w + 1u);
            let x_base = b * 256u;
            for (var p: u32 = 0u; p < 4u; p = p + 1u) {{
                let ib = p * 2u + sub_id;
                let x_off = x_base + ib * 32u + j;
                let slg = (sc_lg >> ((ib >> 1u) * 8u)) & 0xFFu;
                let lsg = ((slg >> (4u * (ib & 1u))) & 0x0Fu) | (((shg >> (2u * ib)) & 3u) << 4u);
                let dlg = dg * f32(i32(lsg) - 32);
                let qvg = (rg_w(bank, bg_w + 2u + ib * 4u + (j >> 2u)) >> ((j & 3u) * 8u)) & 0xFFu;
                let wg0 = dlg * iq4nl_val(qvg & 0x0Fu); let wg1 = dlg * iq4nl_val(qvg >> 4u);
                let slu = (sc_lu >> ((ib >> 1u) * 8u)) & 0xFFu;
                let lsu = ((slu >> (4u * (ib & 1u))) & 0x0Fu) | (((shu >> (2u * ib)) & 3u) << 4u);
                let dlu = du * f32(i32(lsu) - 32);
                let qvu = (ru_w(bank, bu_w + 2u + ib * 4u + (j >> 2u)) >> ((j & 3u) * 8u)) & 0xFFu;
                let wu0 = dlu * iq4nl_val(qvu & 0x0Fu); let wu1 = dlu * iq4nl_val(qvu >> 4u);
{acc}
            }}
        }}"#
        );
        (WGSL_IQ4NL_HELPERS, body)
    } else {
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
        let acc = tiered_accum_wgsl(tiers, |i| {
            format!(
                "let xv0_{i} = vec4<f32>(x_vec[ox{i} + xb], x_vec[ox{i} + xb + 1u], x_vec[ox{i} + xb + 2u], x_vec[ox{i} + xb + 3u]); let xv1_{i} = vec4<f32>(x_vec[ox{i} + xb1], x_vec[ox{i} + xb1 + 1u], x_vec[ox{i} + xb1 + 2u], x_vec[ox{i} + xb1 + 3u]); ag{i} += dot(wg0, xv0_{i}) + dot(wg1, xv1_{i}); au{i} += dot(wu0, xv0_{i}) + dot(wu1, xv1_{i});"
            )
        });
        let body = format!(
            r#"
        let c4 = l >> 3u; let l8 = l & 7u; let is = c4 * 2u;
        let row_w = row * dims.blocks_per_row * 36u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {{
            let b_rel = row_w + b * 36u;
            let bog = g_off + b_rel; let bou = u_off + b_rel;
            let dmg = rg_w(bank, bog); let dg = half_to_f32(dmg & 0xFFFFu); let dming = half_to_f32(dmg >> 16u);
            let w0g = rg_w(bank, bog + 1u); let w1g = rg_w(bank, bog + 2u); let w2g = rg_w(bank, bog + 3u);
            let sm0g = get_scale_min_k4_w(w0g, w1g, w2g, is); let sm1g = get_scale_min_k4_w(w0g, w1g, w2g, is + 1u);
            let qvg = rg_w(bank, bog + 4u + l);
            let dg0 = dg * sm0g.x; let mg0 = dming * sm0g.y; let dg1 = dg * sm1g.x; let mg1 = dming * sm1g.y;
            let wg0 = vec4<f32>(dg0 * f32(qvg & 0x0Fu) - mg0, dg0 * f32((qvg >> 8u) & 0x0Fu) - mg0, dg0 * f32((qvg >> 16u) & 0x0Fu) - mg0, dg0 * f32((qvg >> 24u) & 0x0Fu) - mg0);
            let wg1 = vec4<f32>(dg1 * f32((qvg >> 4u) & 0x0Fu) - mg1, dg1 * f32((qvg >> 12u) & 0x0Fu) - mg1, dg1 * f32((qvg >> 20u) & 0x0Fu) - mg1, dg1 * f32((qvg >> 28u) & 0x0Fu) - mg1);
            let dmu = ru_w(bank, bou); let du = half_to_f32(dmu & 0xFFFFu); let dminu = half_to_f32(dmu >> 16u);
            let w0u = ru_w(bank, bou + 1u); let w1u = ru_w(bank, bou + 2u); let w2u = ru_w(bank, bou + 3u);
            let sm0u = get_scale_min_k4_w(w0u, w1u, w2u, is); let sm1u = get_scale_min_k4_w(w0u, w1u, w2u, is + 1u);
            let qvu = ru_w(bank, bou + 4u + l);
            let du0 = du * sm0u.x; let mu0 = dminu * sm0u.y; let du1 = du * sm1u.x; let mu1 = dminu * sm1u.y;
            let wu0 = vec4<f32>(du0 * f32(qvu & 0x0Fu) - mu0, du0 * f32((qvu >> 8u) & 0x0Fu) - mu0, du0 * f32((qvu >> 16u) & 0x0Fu) - mu0, du0 * f32((qvu >> 24u) & 0x0Fu) - mu0);
            let wu1 = vec4<f32>(du1 * f32((qvu >> 4u) & 0x0Fu) - mu1, du1 * f32((qvu >> 12u) & 0x0Fu) - mu1, du1 * f32((qvu >> 20u) & 0x0Fu) - mu1, du1 * f32((qvu >> 28u) & 0x0Fu) - mu1);
            let xb = b * 256u + c4 * 64u + (l8 << 2u);
            let xb1 = xb + 32u;
{acc}
        }}"#
        );
        (helpers, body)
    };
    format!(
        "{hdr}{prefix}{extra_helpers}\n{sg_decls}@compute @workgroup_size(32, 1, 1)\nfn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n    let row = wid.x + wid.y * 65535u;\n    let c = wid.z;\n    let l = lid.x;\n    let n_chunks = grp_meta[0].x;\n    let base = 1u + min(c, max(n_chunks, 1u) - 1u) * 6u;\n    let hdr = grp_meta[base];\n    let bank = hdr.x; let g_off = hdr.y; let u_off = hdr.z;\n    let m_eff = select(0u, grp_meta[base + 1u].x, c < n_chunks);\n{item_decls}{ag_au_init}    if (row < dims.rows && m_eff > 0u) {{\n{loop_body}\n    }}\n{red}}}\n"
    )
}

pub(super) fn build_slab3_gemm_down_wgsl(has_sg: bool, is_iq4xs: bool) -> String {
    let hdr = sg_header(has_sg);
    let prefix = r#"
struct GemvDims {
    rows: u32,
    k: u32,
    blocks_per_row: u32,
    _pad: u32,
};
@group(0) @binding(0) var<uniform> dims: GemvDims;
@group(0) @binding(1) var<storage, read> x_vec: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(3) var<storage, read> grp_meta: array<vec4<u32>>;
@group(1) @binding(0) var<storage, read> sb0: array<u32>;
@group(1) @binding(1) var<storage, read> sb1: array<u32>;
@group(1) @binding(2) var<storage, read> sb2: array<u32>;

fn rd_w(bank: u32, idx: u32) -> u32 {
    if (bank == 0u) { return sb0[idx]; }
    if (bank == 1u) { return sb1[idx]; }
    return sb2[idx];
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
"#;
    let (item_decls, acc_init) = gen_item_offsets_wgsl("({IT} & 0xFFFFu) * dims.k");
    let (sg_decls, red) = gen_down_gemm_reduce_wgsl(has_sg);
    let tiers = &[(0, 1), (1, 4), (4, 8), (8, 16)];
    let (extra_helpers, loop_body) = if is_iq4xs {
        let acc = tiered_accum_wgsl(tiers, |i| {
            format!("a{i} += w0 * x_vec[ox{i} + x_off] + w1 * x_vec[ox{i} + x_off + 16u];")
        });
        let body = format!(
            r#"
        let sub_id = l >> 4u; let j = l & 15u;
        let row_w = d_off + row * dims.blocks_per_row * 34u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {{
            let blk_w = row_w + b * 34u;
            let w0_hdr = rd_w(bank, blk_w);
            let d = half_to_f32(w0_hdr & 0xFFFFu);
            let scales_h = w0_hdr >> 16u;
            let sc_lo_w = rd_w(bank, blk_w + 1u);
            let x_base = b * 256u;
            for (var p: u32 = 0u; p < 4u; p = p + 1u) {{
                let ib = p * 2u + sub_id;
                let sl_sc = (sc_lo_w >> ((ib >> 1u) * 8u)) & 0xFFu;
                let ls = ((sl_sc >> (4u * (ib & 1u))) & 0x0Fu) | (((scales_h >> (2u * ib)) & 3u) << 4u);
                let dl = d * f32(i32(ls) - 32);
                let qw = rd_w(bank, blk_w + 2u + ib * 4u + (j >> 2u));
                let qv = (qw >> ((j & 3u) * 8u)) & 0xFFu;
                let w0 = dl * iq4nl_val(qv & 0x0Fu);
                let w1 = dl * iq4nl_val(qv >> 4u);
                let x_off = x_base + ib * 32u + j;
{acc}
            }}
        }}"#
        );
        (WGSL_IQ4NL_HELPERS, body)
    } else {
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
        let acc = tiered_accum_wgsl(tiers, |i| {
            format!(
                "let xv0_{i} = vec4<f32>(x_vec[ox{i} + xb], x_vec[ox{i} + xb + 1u], x_vec[ox{i} + xb + 2u], x_vec[ox{i} + xb + 3u]); let xv1_{i} = vec4<f32>(x_vec[ox{i} + xb1], x_vec[ox{i} + xb1 + 1u], x_vec[ox{i} + xb1 + 2u], x_vec[ox{i} + xb1 + 3u]); a{i} += dot(wv0, xv0_{i}) + dot(wv1, xv1_{i});"
            )
        });
        let body = format!(
            r#"
        let c4 = l >> 3u; let l8 = l & 7u; let is = c4 * 2u;
        let bw = d_off + row * dims.blocks_per_row * 36u;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {{
            let bo = bw + b * 36u;
            let dm = rd_w(bank, bo);
            let d = half_to_f32(dm & 0xFFFFu); let dmin = half_to_f32(dm >> 16u);
            let w0s = rd_w(bank, bo + 1u); let w1s = rd_w(bank, bo + 2u); let w2s = rd_w(bank, bo + 3u);
            let sm0 = get_scale_min_k4_w(w0s, w1s, w2s, is); let sm1 = get_scale_min_k4_w(w0s, w1s, w2s, is + 1u);
            let qv = rd_w(bank, bo + 4u + l);
            let d0 = d * sm0.x; let m0 = dmin * sm0.y; let d1 = d * sm1.x; let m1 = dmin * sm1.y;
            let wv0 = vec4<f32>(d0 * f32(qv & 0x0Fu) - m0, d0 * f32((qv >> 8u) & 0x0Fu) - m0, d0 * f32((qv >> 16u) & 0x0Fu) - m0, d0 * f32((qv >> 24u) & 0x0Fu) - m0);
            let wv1 = vec4<f32>(d1 * f32((qv >> 4u) & 0x0Fu) - m1, d1 * f32((qv >> 12u) & 0x0Fu) - m1, d1 * f32((qv >> 20u) & 0x0Fu) - m1, d1 * f32((qv >> 28u) & 0x0Fu) - m1);
            let xb = b * 256u + c4 * 64u + (l8 << 2u);
            let xb1 = xb + 32u;
{acc}
        }}"#
        );
        (helpers, body)
    };
    format!(
        "{hdr}{prefix}{extra_helpers}\n{sg_decls}@compute @workgroup_size(32, 1, 1)\nfn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n    let row = wid.x + wid.y * 65535u;\n    let c = wid.z;\n    let l = lid.x;\n    let n_chunks = grp_meta[0].x;\n    let base = 1u + min(c, max(n_chunks, 1u) - 1u) * 6u;\n    let hdr = grp_meta[base];\n    let bank = hdr.x; let d_off = hdr.w;\n    let m_eff = select(0u, grp_meta[base + 1u].x, c < n_chunks);\n{item_decls}{acc_init}    if (row < dims.rows && m_eff > 0u) {{\n{loop_body}\n    }}\n{red}}}\n"
    )
}
