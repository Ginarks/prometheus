//! Model-specific WGSL kernel generators (HC, GDN, FullAttn Split-K, MoE route/combine, Argmax).

use super::kernels_quant::{WGSL_BIT_HELPERS, sg_header};

pub(super) fn build_moe_gpu_route_wgsl() -> &'static str {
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

pub(super) fn build_moe_gpu_group_wgsl() -> &'static str {
    r#"
struct GroupDims {
    total_routed: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> dims: GroupDims;
@group(0) @binding(1) var<storage, read> gu_slot_offs: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> down_slot_offs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> grp_meta: array<vec4<u32>>;

var<workgroup> ht: array<u32, 1024>;
var<workgroup> c_bank: array<u32, 512>;
var<workgroup> c_goff: array<u32, 512>;
var<workgroup> c_len: array<u32, 512>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    for (var i: u32 = tid; i < 1024u; i = i + 64u) {
        ht[i] = 0xFFFFFFFFu;
    }
    workgroupBarrier();

    if (tid == 0u) {
        let total = min(dims.total_routed, 512u);
        var n_c: u32 = 0u;
        for (var s: u32 = 0u; s < total; s = s + 1u) {
            let gu = gu_slot_offs[s];
            let dn = down_slot_offs[s];
            let bank = gu.x;
            let g_off = gu.y;
            let u_off = gu.z;
            let tok_sid = gu.w;
            let d_off = dn.y;
            var h: u32 = ((bank * 2654435761u) ^ g_off) & 1023u;
            for (var p: u32 = 0u; p < 1024u; p = p + 1u) {
                let idx = ht[h];
                if (idx == 0xFFFFFFFFu) {
                    let c = n_c;
                    n_c = n_c + 1u;
                    c_bank[c] = bank;
                    c_goff[c] = g_off;
                    c_len[c] = 1u;
                    ht[h] = c;
                    let b = 1u + c * 6u;
                    grp_meta[b] = vec4<u32>(bank, g_off, u_off, d_off);
                    grp_meta[b + 1u] = vec4<u32>(1u, 0u, 0u, 0u);
                    grp_meta[b + 2u] = vec4<u32>(tok_sid, 0u, 0u, 0u);
                    break;
                }
                if (c_bank[idx] == bank && c_goff[idx] == g_off && c_len[idx] < 16u) {
                    let pos = c_len[idx];
                    c_len[idx] = pos + 1u;
                    let b = 1u + idx * 6u;
                    grp_meta[b + 1u].x = pos + 1u;
                    grp_meta[b + 2u + (pos >> 2u)][pos & 3u] = tok_sid;
                    break;
                }
                h = (h + 1u) & 1023u;
            }
        }
        grp_meta[0] = vec4<u32>(n_c, 0u, 0u, 0u);
    }
}
"#
}


pub(super) fn build_argmax_p1_wgsl() -> &'static str {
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

pub(super) fn build_argmax_p2_wgsl() -> &'static str {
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


pub(super) fn build_moe_swiglu_wgsl() -> &'static str {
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

pub(super) fn build_moe_sum_hc_combine_wgsl() -> &'static str {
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

pub(super) fn build_moe_weighted_sum_wgsl() -> &'static str {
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

pub(super) fn build_moe_weighted_gather_sum_wgsl() -> &'static str {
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

pub(super) fn build_hc_rmsnorm_wgsl(has_sg: bool) -> String {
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

fn reduce_row_32_wgsl(has_sg: bool) -> &'static str {
    if has_sg {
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
    }
}

pub(super) fn build_hc_down_silu_q8_wgsl(has_sg: bool) -> String {
    let red_fn = reduce_row_32_wgsl(has_sg);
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

pub(super) fn build_hc_up_mix_q6k_wgsl(has_sg: bool) -> String {
    let red_fn = reduce_row_32_wgsl(has_sg);
    format!(
        "{WGSL_BIT_HELPERS}\n{red_fn}\n{}",
        r#"
struct HcMixDims {
    hc: u32,
    emb_dim: u32,
    m: u32,
    inv_hc_bits: u32,
};

@group(0) @binding(4) var<storage, read> xn_in: array<f32>;
@group(0) @binding(5) var<uniform> mix: HcMixDims;

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let d = wid.x;
    let l = lid.x;
    if (d >= mix.emb_dim) {
        return;
    }
    let is = l >> 4u;
    let sc_sh0 = is * 8u;
    let sc_sh1 = (is + 2u) * 8u;
    var mixed: f32 = 0.0;
    for (var c: u32 = 0u; c < mix.hc; c = c + 1u) {
        let row = c * mix.emb_dim + d;
        let row_byte_base = row * dims.blocks_per_row * 210u;
        var acc: f32 = 0.0;
        for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
            let blk_off = row_byte_base + b * 210u;
            let dm = half_to_f32(read_u16_at(blk_off + 208u));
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
                acc = acc + dm * (
                      sc0 * q1 * x_vec[x_h]
                    + sc2 * q2 * x_vec[x_h + 32u]
                    + sc4 * q3 * x_vec[x_h + 64u]
                    + sc6 * q4 * x_vec[x_h + 96u]
                );
            }
        }
        let g = reduce_row_32(acc, l);
        if (l == 0u) {
            mixed = mixed + xn_in[row] * (1.0 / (1.0 + exp(-g)));
        }
    }
    if (l == 0u) {
        y_out[d] = mixed * bitcast<f32>(mix.inv_hc_bits);
    }
}
"#
    )
}

pub(super) fn build_hc_scale_silu_wgsl() -> &'static str {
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

pub(super) fn build_hc_gate_mix_wgsl() -> &'static str {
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

pub(super) fn build_hc_combine_wgsl() -> &'static str {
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

pub(super) fn build_gdn_conv_silu_wgsl() -> &'static str {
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

pub(super) fn build_gdn_delta_norm_wgsl(has_sg: bool) -> String {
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

pub(super) fn build_gdn_delta_split_wgsl(has_sg: bool) -> String {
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

pub(super) fn build_gdn_conv_batch_wgsl() -> &'static str {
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

pub(super) fn build_gdn_delta_batch_wgsl(has_sg: bool) -> String {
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

pub(super) fn build_gdn_norm_gate_batch_wgsl(has_sg: bool) -> String {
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

pub(super) fn build_full_attn_qk_rope_wgsl_ex(has_sg: bool, is_batch: bool) -> String {
    let (_hdr, red_decl, main_sig) = full_attn_wg_reduce_32_decl(has_sg);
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
{red_decl}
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

@compute @workgroup_size(32, 1, 1)
{main_sig}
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
    for (var d: u32 = tid; d < hd; d = d + 32u) {{
        let v = select(k_in[ki_base + h * hd + d], q_full[qf_base + h * q_stride + d], is_q);
        wg_head[d] = v;
        ss = ss + v * v;
    }}
    let sq = wg_reduce_32(ss, tid, sg_id, sg_lane, n_sg);
    if (do_norm) {{
        let eps = bitcast<f32>(dims.eps_bits);
        let inv = inverseSqrt(sq / f32(hd) + eps);
        for (var d: u32 = tid; d < hd; d = d + 32u) {{
            wg_head[d] = wg_head[d] * inv * qk_norm_w[w_off + d];
        }}
    }}
    workgroupBarrier();

    let freq_base = bitcast<f32>(dims.freq_base_bits);
    let mrope_on = (dims._p2 & 0x80000000u) != 0u;
    let sec1 = (dims._p2 >> 8u) & 0xFFu;
    let sec2 = (dims._p2 >> 16u) & 0xFFu;
    let rdim_f = f32(dims.rope_dim);
    for (var i: u32 = tid; i < half; i = i + 32u) {{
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
        for (var d: u32 = tid; d < hd; d = d + 32u) {{
            q_work[qw_base + h * hd + d] = wg_head[d];
            if (dims.gated_q != 0u) {{
                q_work[qw_base + dims.n_heads * hd + h * hd + d] = q_full[qf_base + h * q_stride + hd + d];
            }}
        }}
    }} else {{
        let write_base = (dims.kv_seq_len - 1u) * (dims.n_kv_heads * hd) + h * hd;
        for (var d: u32 = tid; d < hd; d = d + 32u) {{
            k_cache[write_base + d] = wg_head[d];
            v_cache[write_base + d] = v_in[vi_base + h * hd + d];
        }}
    }}
}}
"#
    )
}

pub(super) fn build_full_attn_qk_rope_wgsl(has_sg: bool) -> String {
    build_full_attn_qk_rope_wgsl_ex(has_sg, false)
}

pub(super) fn full_attn_wg_reduce_32_decl(has_sg: bool) -> (&'static str, &'static str, &'static str) {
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

pub(super) fn build_full_attn_gqa_wgsl_ex(has_sg: bool, is_batch: bool) -> String {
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

pub(super) fn build_full_attn_gqa_splitk_p1_wgsl(has_sg: bool) -> String {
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

pub(super) fn build_full_attn_gqa_splitk_p2_wgsl() -> &'static str {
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

pub(super) fn build_full_attn_gqa_wgsl(has_sg: bool) -> String {
    build_full_attn_gqa_wgsl_ex(has_sg, false)
}

