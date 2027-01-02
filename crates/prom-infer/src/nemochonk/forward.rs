//! GPU-pipelined & CPU-fallback forward execution and generation for `nemochonk` (`Mistral-5-Nano`).

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use anyhow::{Context, Result};

use crate::cpu_ref::{gemv_any_cpu, rmsnorm_cpu};
use crate::qwen3::{Qwen3GenStats, SamplingConfig, sample_from_logits};
use crate::wgsl_compute::{
    InferGpuEngine, NemoFullAttnDims, NemoGdpDims, NemoHcDims, NemoIndexerScoreDims,
    NemoSparseAttnDims, UniformDims,
};

use super::*;

/// Draft up to `max_draft` continuation tokens by matching the longest trailing n-gram
/// (from `4` down to `min_gram`) against prior context, stopping before any EOS token.
pub fn draft_ngram_tokens(
    context: &[u32],
    min_gram: usize,
    max_draft: usize,
    eos_ids: &[u32],
) -> Vec<u32> {
    let min_n = min_gram.max(2);
    let max_n = (min_n + 1).min(4);
    let len = context.len();
    if max_draft == 0 || len <= min_n {
        return Vec::new();
    }
    let win_start = len.saturating_sub(4096);
    for n in (min_n..=max_n).rev() {
        if len <= n {
            continue;
        }
        let suffix = &context[len - n..];
        let last_start = len - n - 1;
        for pos in (win_start..=last_start).rev() {
            if &context[pos..pos + n] == suffix {
                let end = (pos + n + max_draft).min(len);
                let mut out = Vec::with_capacity(end - (pos + n));
                for &tok in &context[pos + n..end] {
                    if eos_ids.contains(&tok) {
                        break;
                    }
                    out.push(tok);
                }
                if !out.is_empty() {
                    return out;
                }
            }
        }
    }
    Vec::new()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NemoLogitMode {
    None,
    LastArgmax,
    AllArgmax,
    LastFull,
}

fn select_top_k_causal(
    scores: &[f32],
    kv_len: usize,
    pos_start: usize,
    m: usize,
    top_k: usize,
) -> Vec<u32> {
    let k_out = top_k.min(kv_len).max(1);
    let mut out = vec![u32::MAX; m * k_out];
    for t in 0..m {
        let q_pos = pos_start + t;
        let avail = (q_pos + 1).min(kv_len);
        let dst = &mut out[t * k_out..(t + 1) * k_out];
        if avail <= k_out {
            for (i, d) in dst.iter_mut().take(avail).enumerate() {
                *d = i as u32;
            }
            continue;
        }
        let row = &scores[t * kv_len..t * kv_len + avail];
        let mut pairs: Vec<(f32, u32)> = row.iter().enumerate().map(|(ik, &s)| (s, ik as u32)).collect();
        let nth = k_out - 1;
        pairs.select_nth_unstable_by(nth, |a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for j in 0..k_out {
            dst[j] = pairs[j].1;
        }
        dst.sort_unstable();
    }
    out
}

#[allow(clippy::type_complexity)]
fn pack_moe_mxfp4_groups(
    picked_all: &[Vec<(usize, f32)>],
    by_id: &HashMap<usize, NemoSlotLoc>,
    slab: &NemoExpertSlab,
    lat: usize,
    exp_ff: usize,
    top_k: usize,
) -> (Vec<[u32; 4]>, Vec<[u32; 2]>, Vec<[u32; 4]>, Vec<[u32; 2]>, Vec<f32>) {
    let mut weights_flat = Vec::with_capacity(picked_all.len() * top_k);
    let mut by_exp: Vec<(usize, Vec<(u32, u32)>)> = Vec::new();
    let mut eid_to_idx: HashMap<usize, usize> = HashMap::new();
    for (t, picked) in picked_all.iter().enumerate() {
        for (k_i, &(eid, w)) in picked.iter().enumerate() {
            weights_flat.push(w);
            let task_idx = (t * top_k + k_i) as u32;
            if let Some(&pos) = eid_to_idx.get(&eid) {
                by_exp[pos].1.push((t as u32, task_idx));
            } else {
                eid_to_idx.insert(eid, by_exp.len());
                by_exp.push((eid, vec![(t as u32, task_idx)]));
            }
        }
    }
    let mut hdr_up = Vec::with_capacity(by_exp.len());
    let mut tok_up = Vec::with_capacity(by_exp.len() * 8);
    let mut hdr_dn = Vec::with_capacity(by_exp.len());
    let mut tok_dn = Vec::with_capacity(by_exp.len() * 8);
    for (eid, tasks) in by_exp {
        let loc = by_id[&eid];
        let (ub, uo) = slab.loc(loc.slot_idx, slab.u_stride);
        let (db, doff) = slab.loc(loc.slot_idx, slab.d_stride);
        for chunk in tasks.chunks(8) {
            hdr_up.push([ub as u32, (uo / 4) as u32, chunk.len() as u32, 0]);
            hdr_dn.push([db as u32, (doff / 4) as u32, chunk.len() as u32, 0]);
            for i in 0..8 {
                if let Some(&(t, task_idx)) = chunk.get(i) {
                    tok_up.push([t * (lat as u32), task_idx * (exp_ff as u32)]);
                    tok_dn.push([task_idx * (exp_ff as u32), task_idx * (lat as u32)]);
                } else {
                    tok_up.push([0, 0]);
                    tok_dn.push([0, 0]);
                }
            }
        }
    }
    (hdr_up, tok_up, hdr_dn, tok_dn, weights_flat)
}

impl NemochonkModel {
    fn step_cpu_token(&self, token_id: u32, st: &mut NemochonkState) -> Result<Vec<f32>> {
        let emb = self.read_token_embd(token_id)?;
        let d = self.cfg.emb_dim;
        let hc = self.cfg.hc;
        let mut streams = vec![0.0f32; hc * d];
        for s in 0..hc {
            streams[s * d..(s + 1) * d].copy_from_slice(&emb);
        }

        for (il, lyr) in self.layers.iter().enumerate() {
            let cur = nemochonk_hc_read_cpu(
                &streams,
                &lyr.hc_attn_read.cpu.w_read,
                &lyr.hc_attn_read.cpu.norm_w,
                self.cfg.rms_eps,
            );
            let shortcut = if let NemoFfnWeights::Moe(m_w) = &lyr.ffn {
                Some(nemochonk_hc_read_cpu(
                    &streams,
                    &m_w.hc_moe_read.cpu.w_read,
                    &m_w.hc_moe_read.cpu.norm_w,
                    self.cfg.rms_eps,
                ))
            } else {
                None
            };

            let attn_out = match &lyr.attn {
                NemoAttnWeights::Recr {
                    qkvg, ab, conv1d, dt_bias, ssm_a, ssm_norm, wo, ..
                } => {
                    let h = self.cfg.ssm_n_group;
                    let s_d = self.cfg.ssm_d_state;
                    let s_v = self.cfg.ssm_d_inner / h;
                    let r = self.cfg.ssm_householder;
                    let n_qkv = h * (s_d + r * (s_d + s_v));
                    let qkvg_v = qkvg.matmul(None, &cur)?;
                    let ab_v = ab.matmul(None, &cur)?;
                    let qkv_cur = &qkvg_v[..n_qkv];
                    let gate_cur = &qkvg_v[n_qkv..];
                    let rs = st.recr[il].as_mut().unwrap();
                    let hist_slots = self.cfg.ssm_d_conv - 1;
                    let mut qkv_silu = vec![0.0f32; n_qkv];
                    for ch in 0..n_qkv {
                        let wb = ch * self.cfg.ssm_d_conv;
                        let mut acc = conv1d[wb + hist_slots] * qkv_cur[ch];
                        for t in 0..hist_slots {
                            acc += conv1d[wb + t] * rs.conv_hist_cpu[t * n_qkv + ch];
                        }
                        qkv_silu[ch] = acc / (1.0 + (-acc).exp());
                        for t in 0..hist_slots.saturating_sub(1) {
                            rs.conv_hist_cpu[t * n_qkv + ch] = rs.conv_hist_cpu[(t + 1) * n_qkv + ch];
                        }
                        if hist_slots > 0 {
                            rs.conv_hist_cpu[(hist_slots - 1) * n_qkv + ch] = qkv_cur[ch];
                        }
                    }
                    let normed = nemochonk_gdp_step_cpu(
                        &qkv_silu,
                        gate_cur,
                        &ab_v[..h],
                        &ab_v[h..],
                        dt_bias,
                        ssm_a,
                        ssm_norm,
                        &mut rs.ssm_state_cpu,
                        h,
                        s_d,
                        s_v,
                        r,
                        self.cfg.rms_eps,
                    );
                    wo.matmul(None, &normed)?
                }
                NemoAttnWeights::Mqa { wq, wk, wv, wo, indexer } => {
                    let q = wq.matmul(None, &cur)?;
                    let k = wk.matmul(None, &cur)?;
                    let v = wv.matmul(None, &cur)?;
                    let idx_k_raw = indexer.attn_k.matmul(None, &cur)?;
                    let idx_k = nemochonk_layernorm_cpu(
                        &idx_k_raw,
                        &indexer.k_norm_w,
                        &indexer.k_norm_b,
                        self.cfg.ln_eps,
                    );
                    let ms = st.mqa[il].as_mut().unwrap();
                    ms.k_cache_cpu.extend_from_slice(&k);
                    ms.v_cache_cpu.extend_from_slice(&v);
                    ms.idx_k_cache_cpu.extend_from_slice(&idx_k);
                    let hd = self.cfg.head_dim;
                    let kv_t = ms.k_cache_cpu.len() / hd;
                    let scale = 1.0 / (hd as f32).sqrt();
                    let active_keys: Vec<u32> = if kv_t > self.cfg.indexer_top_k {
                        let q_ln = nemochonk_layernorm_cpu(
                            &cur,
                            &indexer.q_norm_w,
                            &indexer.q_norm_b,
                            self.cfg.ln_eps,
                        );
                        let q_idx = indexer.attn_q_b.matmul(None, &q_ln)?;
                        let w_raw = indexer.proj.matmul(None, &cur)?;
                        let idx_nh = self.cfg.indexer_n_head;
                        let idx_hd = self.cfg.indexer_head_size;
                        let w_scale = 1.0 / ((idx_nh * idx_hd) as f32).sqrt();
                        let mut scores = vec![0.0f32; kv_t];
                        for (ik, sc_out) in scores.iter_mut().enumerate() {
                            let ik_v = &ms.idx_k_cache_cpu[ik * idx_hd..(ik + 1) * idx_hd];
                            let mut s = 0.0f32;
                            for (h, &wh) in w_raw.iter().take(idx_nh).enumerate() {
                                let qh = &q_idx[h * idx_hd..(h + 1) * idx_hd];
                                let dot: f32 = qh.iter().zip(ik_v).map(|(&a, &b)| a * b).sum();
                                s += dot.max(0.0) * wh * w_scale;
                            }
                            *sc_out = s;
                        }
                        select_top_k_causal(&scores, kv_t, kv_t - 1, 1, self.cfg.indexer_top_k)
                    } else {
                        (0..kv_t as u32).collect()
                    };
                    let mut ctx = vec![0.0f32; self.cfg.n_heads * hd];
                    for head in 0..self.cfg.n_heads {
                        let qh = &q[head * hd..(head + 1) * hd];
                        let mut scores = vec![0.0f32; active_keys.len()];
                        let mut mx = f32::NEG_INFINITY;
                        for (si, &ik_u) in active_keys.iter().enumerate() {
                            let ik = ik_u as usize;
                            let kt = &ms.k_cache_cpu[ik * hd..(ik + 1) * hd];
                            let s: f32 = qh.iter().zip(kt).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                            scores[si] = s;
                            mx = mx.max(s);
                        }
                        let mut sum = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - mx).exp();
                            sum += *s;
                        }
                        let out_h = &mut ctx[head * hd..(head + 1) * hd];
                        for (si, &ik_u) in active_keys.iter().enumerate() {
                            let ik = ik_u as usize;
                            let w = scores[si] / sum.max(1e-20);
                            let vt = &ms.v_cache_cpu[ik * hd..(ik + 1) * hd];
                            for (o, &vi) in out_h.iter_mut().zip(vt) {
                                *o += w * vi;
                            }
                        }
                    }
                    wo.matmul(None, &ctx)?
                }
            };
            nemochonk_hc_write_cpu(
                &mut streams,
                &lyr.hc_attn_write.mix,
                &lyr.hc_attn_write.w_write,
                &attn_out,
            );

            match &lyr.ffn {
                NemoFfnWeights::None => {}
                NemoFfnWeights::Dense(d_w) => {
                    let ffn_in = nemochonk_hc_read_cpu(
                        &streams,
                        &d_w.hc_read.cpu.w_read,
                        &d_w.hc_read.cpu.norm_w,
                        self.cfg.rms_eps,
                    );
                    let mut h_act = d_w.up.matmul(None, &ffn_in)?;
                    nemochonk_relu_clamp_sqr_cpu(&mut h_act, self.cfg.relu_clamp);
                    let ffn_out = d_w.down.matmul(None, &h_act)?;
                    nemochonk_hc_write_cpu(&mut streams, &d_w.hc_write.mix, &d_w.hc_write.w_write, &ffn_out);
                }
                NemoFfnWeights::Moe(m_w) => {
                    let sc = shortcut.as_ref().unwrap();
                    let ffn_in = nemochonk_hc_read_cpu(
                        &streams,
                        &m_w.hc_read.cpu.w_read,
                        &m_w.hc_read.cpu.norm_w,
                        self.cfg.rms_eps,
                    );
                    let router_logits = m_w.gate_inp.matmul(None, sc)?;
                    let picked = nemochonk_moe_route_cpu(
                        &router_logits,
                        Some(&m_w.exp_probs_b),
                        self.cfg.router_bias_on_logits,
                        self.cfg.n_expert_used,
                        self.cfg.expert_weights_norm,
                        self.cfg.expert_weights_scale,
                    );
                    let lat_x = m_w.latent_down.matmul(None, sc)?;
                    let unique_ids: Vec<usize> = picked.iter().map(|&(i, _)| i).collect();
                    let raws = self.fetch_experts_raw(il, &m_w.up_exps, &m_w.down_exps, &unique_ids)?;
                    let mut y_lat = vec![0.0f32; self.cfg.moe_latent_size];
                    for ((_, ew), (_, raw)) in picked.iter().zip(raws.iter()) {
                        let mut u = gemv_any_cpu(m_w.up_exps.ty, &raw.up, &lat_x, m_w.up_exps.rows, m_w.up_exps.cols)?;
                        nemochonk_relu_clamp_sqr_cpu(&mut u, self.cfg.relu_clamp);
                        let dn = gemv_any_cpu(m_w.down_exps.ty, &raw.down, &u, m_w.down_exps.rows, m_w.down_exps.cols)?;
                        for (acc, &v) in y_lat.iter_mut().zip(&dn) {
                            *acc += ew * v;
                        }
                    }
                    let y_lat_norm = rmsnorm_cpu(&y_lat, &m_w.routed_norm, self.cfg.rms_eps);
                    let routed_out = m_w.latent_up.matmul(None, &y_lat_norm)?;

                    let mut sh_h = m_w.up_shexp.matmul(None, &ffn_in)?;
                    nemochonk_relu_clamp_sqr_cpu(&mut sh_h, self.cfg.relu_clamp);
                    let mut sh_out = m_w.down_shexp.matmul(None, &sh_h)?;
                    for (s, &r) in sh_out.iter_mut().zip(&routed_out) {
                        *s += r;
                    }
                    nemochonk_hc_write_cpu(&mut streams, &m_w.hc_write.mix, &m_w.hc_write.w_write, &sh_out);
                }
            }
        }
        st.kv_len += 1;
        let head_in = nemochonk_hc_read_cpu(
            &streams,
            &self.hc_head_cpu.w_read,
            &self.hc_head_cpu.norm_w,
            self.cfg.rms_eps,
        );
        self.output.matmul(None, &head_in)
    }

    fn step_gpu_batch(
        &self,
        eng: &InferGpuEngine,
        token_ids: &[u32],
        st: &mut NemochonkState,
        need_logits: bool,
        want_full_logits: bool,
    ) -> Result<(Vec<f32>, Option<u32>)> {
        let mode = if !need_logits {
            NemoLogitMode::None
        } else if want_full_logits {
            NemoLogitMode::LastFull
        } else {
            NemoLogitMode::LastArgmax
        };
        let (logits, mut toks) = self.step_gpu_batch_inner(eng, token_ids, st, mode, false)?;
        Ok((logits, toks.pop()))
    }

    fn step_gpu_batch_inner(
        &self,
        eng: &InferGpuEngine,
        token_ids: &[u32],
        st: &mut NemochonkState,
        mode: NemoLogitMode,
        save_recr_snap: bool,
    ) -> Result<(Vec<f32>, Vec<u32>)> {
        let m = token_ids.len();
        let d = self.cfg.emb_dim;
        let hc = self.cfg.hc;
        let lat = self.cfg.moe_latent_size;
        let top_k = self.cfg.n_expert_used;
        let h_g = self.cfg.ssm_n_group;
        let d_g = self.cfg.ssm_d_state;
        let v_g = self.cfg.ssm_d_inner / h_g;
        let r_g = self.cfg.ssm_householder;
        let n_qkv = h_g * (d_g + r_g * (d_g + v_g));

        let mut streams_init = vec![0.0f32; m * hc * d];
        for (t, &tid) in token_ids.iter().enumerate() {
            let emb = self.read_token_embd(tid)?;
            for s in 0..hc {
                let off = (t * hc + s) * d;
                streams_init[off..off + d].copy_from_slice(&emb);
            }
        }
        let new_kv_len = st.kv_len + m;
        let idx_hd = self.cfg.indexer_head_size;
        let idx_nh = self.cfg.indexer_n_head;
        let use_sparse = new_kv_len > self.cfg.indexer_top_k;
        for ms in st.mqa.iter_mut().flatten() {
            ms.ensure_gpu_cap(eng, new_kv_len, idx_hd);
        }

        let mut rt = self.gpu_rt.as_ref().unwrap().lock().unwrap();
        let slab = self.slab.as_ref().context("nemochonk GPU slab required")?;
        if use_sparse {
            rt.ensure_scores_and_staging(eng, m * new_kv_len);
        }
        rt.ensure_bg_cache(eng, &self.cfg, &self.layers, st, slab, self.hc_head_gpu.as_ref().unwrap(), &self.output)?;
        eng.queue_write(&rt.streams_buf, 0, bytemuck::cast_slice(&streams_init));

        let m_u32 = m as u32;
        eng.queue_write(
            &rt.u_hc_read,
            0,
            bytemuck::bytes_of(&NemoHcDims { emb_dim: d as u32, hc: hc as u32, val_bits: self.cfg.rms_eps.to_bits(), m: m_u32 }),
        );
        eng.queue_write(
            &rt.u_hc_write_single,
            0,
            bytemuck::bytes_of(&NemoHcDims { emb_dim: d as u32, hc: hc as u32, val_bits: 0, m: m_u32 }),
        );
        eng.queue_write(
            &rt.u_hc_write_dual,
            0,
            bytemuck::bytes_of(&NemoHcDims { emb_dim: d as u32, hc: hc as u32, val_bits: 1, m: m_u32 }),
        );
        eng.queue_write(
            &rt.u_conv_dims,
            0,
            bytemuck::bytes_of(&NemoGdpDims {
                h: h_g as u32,
                d: h_g as u32,
                v: d_g as u32,
                r: v_g as u32,
                n_qkv: n_qkv as u32,
                ab_stride: 0,
                eps_bits: m_u32,
                m: self.cfg.ssm_d_conv as u32,
            }),
        );
        eng.queue_write(
            &rt.u_gdp_dims,
            0,
            bytemuck::bytes_of(&NemoGdpDims {
                h: h_g as u32,
                d: d_g as u32,
                v: v_g as u32,
                r: r_g as u32,
                n_qkv: n_qkv as u32,
                ab_stride: (h_g * (1 + r_g)) as u32,
                eps_bits: self.cfg.rms_eps.to_bits(),
                m: m_u32,
            }),
        );
        eng.queue_write(
            &rt.u_kv_append,
            0,
            bytemuck::bytes_of(&UniformDims { a: self.cfg.head_dim as u32, b: st.kv_len as u32, c: m_u32, pad: 0 }),
        );
        let dense_ff = self.cfg.n_ff_arr.iter().copied().max().unwrap_or(12288);
        let exp_ff = self.cfg.n_ff_exp_arr.iter().copied().max().unwrap_or(4096);
        eng.queue_write(
            &rt.u_relu_dense,
            0,
            bytemuck::bytes_of(&UniformDims { a: (m * dense_ff) as u32, b: self.cfg.relu_clamp.to_bits(), c: 0, pad: 0 }),
        );
        eng.queue_write(
            &rt.u_relu_shexp,
            0,
            bytemuck::bytes_of(&UniformDims { a: (m * exp_ff) as u32, b: self.cfg.relu_clamp.to_bits(), c: 0, pad: 0 }),
        );
        eng.queue_write(
            &rt.u_moe_sumnorm,
            0,
            bytemuck::bytes_of(&UniformDims { a: lat as u32, b: top_k as u32, c: self.cfg.rms_eps.to_bits(), pad: m_u32 }),
        );
        eng.queue_write(
            &rt.u_ln_idx_k,
            0,
            bytemuck::bytes_of(&UniformDims { a: idx_hd as u32, b: self.cfg.ln_eps.to_bits(), c: m_u32, pad: 0 }),
        );
        eng.queue_write(
            &rt.u_ln_idx_q,
            0,
            bytemuck::bytes_of(&UniformDims { a: d as u32, b: self.cfg.ln_eps.to_bits(), c: m_u32, pad: 0 }),
        );
        let sparse_top_k = self.cfg.indexer_top_k.min(new_kv_len) as u32;
        if use_sparse {
            eng.queue_write(
                &rt.u_idx_score,
                0,
                bytemuck::bytes_of(&NemoIndexerScoreDims {
                    kv_len: new_kv_len as u32,
                    n_heads: idx_nh as u32,
                    head_dim: idx_hd as u32,
                    m: m_u32,
                    pos_start: st.kv_len as u32,
                    w_scale_bits: (1.0f32 / ((idx_nh * idx_hd) as f32).sqrt()).to_bits(),
                    _p0: 0,
                    _p1: 0,
                }),
            );
            eng.queue_write(
                &rt.u_sparse_attn,
                0,
                bytemuck::bytes_of(&NemoSparseAttnDims {
                    n_heads: self.cfg.n_heads as u32,
                    n_kv_heads: 1,
                    head_dim: self.cfg.head_dim as u32,
                    top_k: sparse_top_k,
                    m: m_u32,
                    scale_bits: (1.0f32 / (self.cfg.head_dim as f32).sqrt()).to_bits(),
                    _p0: 0,
                    _p1: 0,
                }),
            );
        }
        if m == 1 {
            eng.queue_write(
                &rt.u_mqa_attn,
                0,
                bytemuck::bytes_of(&NemoFullAttnDims {
                    n_heads: self.cfg.n_heads as u32,
                    n_kv_heads: 1,
                    head_dim: self.cfg.head_dim as u32,
                    rope_dim: 0,
                    pos: st.kv_len as u32,
                    kv_seq_len: (st.kv_len + 1) as u32,
                    gated_q: 0,
                    flags: 0,
                    eps_bits: self.cfg.rms_eps.to_bits(),
                    freq_base_bits: 0,
                    _p0: 0, _p1: 0, _p2: 0, _p3: 0, _p4: 0, _p5: 0,
                }),
            );
        } else {
            let mut batch_dims = Vec::with_capacity(m);
            for t in 0..m {
                batch_dims.push(NemoFullAttnDims {
                    n_heads: self.cfg.n_heads as u32,
                    n_kv_heads: 1,
                    head_dim: self.cfg.head_dim as u32,
                    rope_dim: 0,
                    pos: (st.kv_len + t) as u32,
                    kv_seq_len: (st.kv_len + t + 1) as u32,
                    gated_q: 0,
                    flags: 0,
                    eps_bits: self.cfg.rms_eps.to_bits(),
                    freq_base_bits: 0,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: (self.cfg.n_heads * self.cfg.head_dim) as u32,
                    _p4: self.cfg.head_dim as u32,
                    _p5: (self.cfg.n_heads * self.cfg.head_dim) as u32,
                });
            }
            eng.queue_write(&rt.u_mqa_batch, 0, bytemuck::cast_slice(&batch_dims));
            eng.queue_write(&rt.u_batch_m, 0, bytemuck::bytes_of(&UniformDims { a: m_u32, b: 0, c: 0, pad: 0 }));
        }
        let mut picked_all_miss_ms = 0.0f64;
        let mut submit_ms = 0.0f64;
        let mut n_misses_tot = 0usize;
        let mut enc = eng.create_encoder();
        if save_recr_snap {
            for rs in st.recr.iter().flatten() {
                if let (Some(ch), Some(sch), Some(sst_src), Some(sst_dst)) = (
                    rs.conv_hist_gpu.as_ref(),
                    rs.snap_conv_hist.as_ref(),
                    rs.ssm_state_gpu.as_ref(),
                    rs.snap_ssm_state.as_ref(),
                ) {
                    enc.copy_buffer_to_buffer(ch, 0, sch, 0, ch.size());
                    enc.copy_buffer_to_buffer(sst_src, 0, sst_dst, 0, sst_src.size());
                }
            }
        }
        let bgs = rt.bg_cache.as_ref().unwrap();
        for (il, lyr) in self.layers.iter().enumerate() {
            let lbgs = &bgs.layers[il];
            match (&lyr.attn, &lbgs.attn) {
                (
                    NemoAttnWeights::Recr { qkvg, ab, wo, .. },
                    NemoAttnBgs::Recr { qkvg: b_qkvg, ab: b_ab, conv_silu, gdp_step, gdp_norm_gate, wo: b_wo },
                ) => {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    eng.record_nemo_hc_read(&mut pass, &lbgs.hc_attn_read, m_u32);
                    eng.record_nemo_gemv_or_gemm(&mut pass, qkvg.ty, b_qkvg.get(m), m_u32, qkvg.rows as u32)?;
                    eng.record_nemo_gemv_or_gemm(&mut pass, ab.ty, b_ab.get(m), m_u32, ab.rows as u32)?;
                    eng.record_nemo_conv_silu(&mut pass, conv_silu, n_qkv as u32);
                    eng.record_nemo_gdp_step(&mut pass, gdp_step, h_g as u32, v_g as u32);
                    eng.record_nemo_gdp_norm_gate(&mut pass, gdp_norm_gate, h_g as u32, m_u32);
                    eng.record_nemo_gemv_or_gemm(&mut pass, wo.ty, b_wo.get(m), m_u32, wo.rows as u32)?;
                    eng.record_nemo_hc_write(&mut pass, &lbgs.hc_attn_write, m_u32);
                }
                (
                    NemoAttnWeights::Mqa { wq, wk, wv, wo, indexer },
                    NemoAttnBgs::Mqa {
                        wq: b_wq,
                        wk: b_wk,
                        wv: b_wv,
                        kv_append,
                        idx_k_proj,
                        idx_k_ln,
                        idx_q_ln,
                        idx_qb,
                        idx_proj,
                        idx_score,
                        gqa_m1,
                        splitk1,
                        splitk2,
                        gqa_batch,
                        sparse_attn,
                        wo: b_wo,
                        ..
                    },
                ) => {
                    let ms = st.mqa[il].as_mut().unwrap();
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                        eng.record_nemo_hc_read(&mut pass, &lbgs.hc_attn_read, m_u32);
                        eng.record_nemo_gemv_or_gemm(&mut pass, wq.ty, b_wq.get(m), m_u32, wq.rows as u32)?;
                        eng.record_nemo_gemv_or_gemm(&mut pass, wk.ty, b_wk.get(m), m_u32, wk.rows as u32)?;
                        eng.record_nemo_gemv_or_gemm(&mut pass, wv.ty, b_wv.get(m), m_u32, wv.rows as u32)?;
                        eng.record_nemo_kv_append(&mut pass, kv_append, self.cfg.head_dim as u32, m_u32);
                        eng.record_nemo_gemv_or_gemm(&mut pass, indexer.attn_k.ty, idx_k_proj.get(m), m_u32, indexer.attn_k.rows as u32)?;
                        eng.record_nemo_layernorm(&mut pass, idx_k_ln, m_u32);
                        if use_sparse {
                            eng.record_nemo_layernorm(&mut pass, idx_q_ln, m_u32);
                            eng.record_nemo_gemv_or_gemm(&mut pass, indexer.attn_q_b.ty, idx_qb.get(m), m_u32, indexer.attn_q_b.rows as u32)?;
                            eng.record_nemo_gemv_or_gemm(&mut pass, indexer.proj.ty, idx_proj.get(m), m_u32, indexer.proj.rows as u32)?;
                        }
                    }
                    enc.copy_buffer_to_buffer(
                        &rt.idx_k_tmp_buf,
                        0,
                        ms.idx_k_gpu.as_ref().unwrap(),
                        (st.kv_len * idx_hd * 4) as u64,
                        (m * idx_hd * 4) as u64,
                    );
                    if use_sparse {
                        {
                            let mut pass2 = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                            eng.record_nemo_indexer_score(&mut pass2, idx_score, new_kv_len as u32, m_u32);
                        }
                        let sc_bytes = (m * new_kv_len * 4) as u64;
                        enc.copy_buffer_to_buffer(&rt.idx_scores_buf, 0, &rt.staging_buf, 0, sc_bytes);
                        let t_sub = Instant::now();
                        let raw_sc = eng.submit_and_read_staging(enc, &rt.staging_buf, sc_bytes)?;
                        submit_ms += t_sub.elapsed().as_secs_f64() * 1000.0;
                        let sc_f: &[f32] = bytemuck::cast_slice(&raw_sc);
                        let top_idx = select_top_k_causal(sc_f, new_kv_len, st.kv_len, m, sparse_top_k as usize);
                        eng.queue_write(&rt.idx_top_buf, 0, bytemuck::cast_slice(&top_idx));
                        enc = eng.create_encoder();
                        let mut pass3 = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                        eng.record_nemo_mqa_sparse_attn(&mut pass3, sparse_attn, self.cfg.n_heads as u32, m_u32);
                        eng.record_nemo_gemv_or_gemm(&mut pass3, wo.ty, b_wo.get(m), m_u32, wo.rows as u32)?;
                        eng.record_nemo_hc_write(&mut pass3, &lbgs.hc_attn_write, m_u32);
                    } else {
                        let mut pass2 = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                        if m == 1 {
                            eng.record_nemo_mqa_attn(&mut pass2, self.cfg.n_heads as u32, 1, new_kv_len as u32, gqa_m1, Some((splitk1, splitk2)));
                        } else {
                            eng.record_nemo_mqa_attn(&mut pass2, self.cfg.n_heads as u32, m_u32, new_kv_len as u32, gqa_batch, None);
                        }
                        eng.record_nemo_gemv_or_gemm(&mut pass2, wo.ty, b_wo.get(m), m_u32, wo.rows as u32)?;
                        eng.record_nemo_hc_write(&mut pass2, &lbgs.hc_attn_write, m_u32);
                    }
                    ms.gpu_kv.as_mut().unwrap().len_tokens = new_kv_len;
                }
                _ => unreachable!(),
            }

            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                match (&lyr.ffn, &lbgs.ffn) {
                    (NemoFfnWeights::None, NemoFfnBgs::None) => {}
                    (NemoFfnWeights::Dense(d_w), NemoFfnBgs::Dense { hc_read, up, up_fused, relu, down, hc_write }) => {
                        eng.record_nemo_hc_read(&mut pass, hc_read, m_u32);
                        if m == 1
                            && let Some(bg_f) = up_fused
                        {
                            eng.record_nemo_gemv_q8_relu_sqr(&mut pass, bg_f, d_w.up.rows as u32);
                        } else {
                            eng.record_nemo_gemv_or_gemm(&mut pass, d_w.up.ty, up.get(m), m_u32, d_w.up.rows as u32)?;
                            eng.record_nemo_relu_clamp_sqr(&mut pass, relu, (m * dense_ff) as u32);
                        }
                        eng.record_nemo_gemv_or_gemm(&mut pass, d_w.down.ty, down.get(m), m_u32, d_w.down.rows as u32)?;
                        eng.record_nemo_hc_write(&mut pass, hc_write, m_u32);
                    }
                    (NemoFfnWeights::Moe(m_w), NemoFfnBgs::Moe(mbgs)) => {
                        eng.record_nemo_hc_read(&mut pass, &mbgs.hc_moe_read, m_u32);
                        eng.record_nemo_gemv_or_gemm(&mut pass, m_w.gate_inp.ty, mbgs.gate.get(m), m_u32, m_w.gate_inp.rows as u32)?;
                        eng.record_nemo_gemv_or_gemm(&mut pass, m_w.latent_down.ty, mbgs.lat_down.get(m), m_u32, m_w.latent_down.rows as u32)?;

                        eng.record_nemo_hc_read(&mut pass, &mbgs.hc_read, m_u32);
                        if m == 1
                            && let Some(bg_f) = &mbgs.up_shexp_fused
                        {
                            eng.record_nemo_gemv_q8_relu_sqr(&mut pass, bg_f, m_w.up_shexp.rows as u32);
                        } else {
                            eng.record_nemo_gemv_or_gemm(&mut pass, m_w.up_shexp.ty, mbgs.up_shexp.get(m), m_u32, m_w.up_shexp.rows as u32)?;
                            eng.record_nemo_relu_clamp_sqr(&mut pass, &mbgs.sh_relu, (m * exp_ff) as u32);
                        }
                        eng.record_nemo_gemv_or_gemm(&mut pass, m_w.down_shexp.ty, mbgs.down_shexp.get(m), m_u32, m_w.down_shexp.rows as u32)?;
                    }
                    _ => unreachable!(),
                }
            }

            if let (NemoFfnWeights::Moe(m_w), NemoFfnBgs::Moe(mbgs)) = (&lyr.ffn, &lbgs.ffn) {
                let r_bytes = (m * self.cfg.n_experts * 4) as u64;
                enc.copy_buffer_to_buffer(&rt.router_buf, 0, &rt.staging_buf, 0, r_bytes);
                let t_sub = Instant::now();
                let raw_logits = eng.submit_and_read_staging(enc, &rt.staging_buf, r_bytes)?;
                submit_ms += t_sub.elapsed().as_secs_f64() * 1000.0;
                let logits_f: &[f32] = bytemuck::cast_slice(&raw_logits);

                let mut picked_all = Vec::with_capacity(m);
                let mut uniq_set = HashSet::new();
                for t in 0..m {
                    let row = &logits_f[t * self.cfg.n_experts..(t + 1) * self.cfg.n_experts];
                    let picked = nemochonk_moe_route_cpu(
                        row,
                        Some(&m_w.exp_probs_b),
                        self.cfg.router_bias_on_logits,
                        top_k,
                        self.cfg.expert_weights_norm,
                        self.cfg.expert_weights_scale,
                    );
                    for &(eid, _) in &picked {
                        uniq_set.insert(eid);
                    }
                    picked_all.push(picked);
                }
                let unique_ids: Vec<usize> = uniq_set.into_iter().collect();
                let miss_before = {
                    let c = self.experts_cache.lock().unwrap();
                    unique_ids.iter().filter(|&&eid| !c.vram_map.contains_key(&(il, eid))).count()
                };
                n_misses_tot += miss_before;
                let t_res = Instant::now();
                let (by_id, cpu_fallback) = self.resolve_experts_to_slab(il, &m_w.up_exps, &m_w.down_exps, &unique_ids)?;
                picked_all_miss_ms += t_res.elapsed().as_secs_f64() * 1000.0;
                if !cpu_fallback.is_empty() {
                    anyhow::bail!("nemochonk GPU slab too small to hold active experts (increase PROM_NEMO_SLAB_SLOTS)");
                }

                if m == 1 {
                    let mut slots_up: Vec<[u32; 4]> = Vec::with_capacity(top_k);
                    let mut slots_dn: Vec<[u32; 4]> = Vec::with_capacity(top_k);
                    let mut weights_flat: Vec<f32> = Vec::with_capacity(top_k);
                    for (k_i, &(eid, w)) in picked_all[0].iter().enumerate() {
                        let loc = by_id[&eid];
                        let (ub, uo) = slab.loc(loc.slot_idx, slab.u_stride);
                        let (db, doff) = slab.loc(loc.slot_idx, slab.d_stride);
                        slots_up.push([ub as u32, (uo / 4) as u32, 0, (k_i * exp_ff) as u32]);
                        slots_dn.push([db as u32, (doff / 4) as u32, (k_i * exp_ff) as u32, (k_i * lat) as u32]);
                        weights_flat.push(w);
                    }
                    eng.queue_write(&rt.moe_slot_up_buf, 0, bytemuck::cast_slice(&slots_up));
                    eng.queue_write(&rt.moe_slot_down_buf, 0, bytemuck::cast_slice(&slots_dn));
                    eng.queue_write(&rt.moe_w_buf, 0, bytemuck::cast_slice(&weights_flat));

                    enc = eng.create_encoder();
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    eng.record_nemo_moe_mxfp4(&mut pass, true, &bgs.moe_up_g0, &slab.bg_up_banks, exp_ff as u32, top_k as u32);
                    eng.record_nemo_moe_mxfp4(&mut pass, false, &bgs.moe_dn_g0, &slab.bg_down_banks, lat as u32, top_k as u32);
                    eng.record_nemo_moe_sum_norm(&mut pass, bgs.moe_sum_norm_bufs[il].as_ref().unwrap(), 1);
                    eng.record_nemo_gemv_or_gemm(&mut pass, m_w.latent_up.ty, mbgs.lat_up.get(1), 1, m_w.latent_up.rows as u32)?;
                    eng.record_nemo_hc_write(&mut pass, &mbgs.hc_write, 1);
                } else {
                    let (hdr_up, tok_up, hdr_dn, tok_dn, weights_flat) =
                        pack_moe_mxfp4_groups(&picked_all, &by_id, slab, lat, exp_ff, top_k);
                    let n_groups = hdr_up.len() as u32;
                    eng.queue_write(&rt.moe_grp_hdr_up_buf, 0, bytemuck::cast_slice(&hdr_up));
                    eng.queue_write(&rt.moe_grp_tok_up_buf, 0, bytemuck::cast_slice(&tok_up));
                    eng.queue_write(&rt.moe_grp_hdr_dn_buf, 0, bytemuck::cast_slice(&hdr_dn));
                    eng.queue_write(&rt.moe_grp_tok_dn_buf, 0, bytemuck::cast_slice(&tok_dn));
                    eng.queue_write(&rt.moe_w_buf, 0, bytemuck::cast_slice(&weights_flat));

                    enc = eng.create_encoder();
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    eng.record_nemo_moe_mxfp4_gemm(&mut pass, true, &bgs.moe_gemm_up_g0, &slab.bg_gemm_up_banks, exp_ff as u32, n_groups);
                    eng.record_nemo_moe_mxfp4_gemm(&mut pass, false, &bgs.moe_gemm_dn_g0, &slab.bg_gemm_down_banks, lat as u32, n_groups);
                    eng.record_nemo_moe_sum_norm(&mut pass, bgs.moe_sum_norm_bufs[il].as_ref().unwrap(), m_u32);
                    eng.record_nemo_gemv_or_gemm(&mut pass, m_w.latent_up.ty, mbgs.lat_up.get(m), m_u32, m_w.latent_up.rows as u32)?;
                    eng.record_nemo_hc_write(&mut pass, &mbgs.hc_write, m_u32);
                }
            }
        }
        st.kv_len = new_kv_len;
        let n_moe_layers = self
            .layers
            .iter()
            .filter(|l| matches!(l.ffn, NemoFfnWeights::Moe(_)))
            .count();
        let total_slots = m * n_moe_layers * self.cfg.n_expert_used;
        st.last_slab_misses = n_misses_tot;
        st.last_slab_hits = total_slots.saturating_sub(n_misses_tot);
        st.miss_cooldown = if n_misses_tot > 48 {
            st.miss_cooldown.max(16)
        } else if n_misses_tot > 16 {
            st.miss_cooldown.max(8)
        } else if n_misses_tot > 0 {
            st.miss_cooldown.max(4)
        } else {
            0
        };

        if mode == NemoLogitMode::None {
            eng.submit_only(enc);
            return Ok((Vec::new(), Vec::new()));
        }

        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            eng.record_nemo_hc_read(&mut pass, &bgs.head_hc_read, m_u32);
        }
        if mode == NemoLogitMode::AllArgmax && m <= SPEC_MAX_M {
            let row_bytes = (self.cfg.vocab_size * 4) as u64;
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                if m > 1 {
                    eng.record_nemo_gemv_or_gemm(
                        &mut pass,
                        self.output.ty,
                        &bgs.output_from_a_batch,
                        m_u32,
                        self.output.rows as u32,
                    )?;
                } else {
                    eng.record_nemo_gemv_or_gemm(
                        &mut pass,
                        self.output.ty,
                        &bgs.output_from_a,
                        1,
                        self.output.rows as u32,
                    )?;
                    eng.record_nemo_argmax(&mut pass, &bgs.argmax_p1, &bgs.argmax_p2);
                }
            }
            if m > 1 {
                for t in 0..m {
                    enc.copy_buffer_to_buffer(
                        &rt.logits_batch_buf,
                        (t as u64) * row_bytes,
                        &rt.logits_buf,
                        0,
                        row_bytes,
                    );
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                        eng.record_nemo_argmax(&mut pass, &bgs.argmax_p1, &bgs.argmax_p2);
                    }
                    enc.copy_buffer_to_buffer(&rt.argmax_i_buf, 0, &rt.staging_buf, (t * 4) as u64, 4);
                }
            } else {
                enc.copy_buffer_to_buffer(&rt.argmax_i_buf, 0, &rt.staging_buf, 0, 4);
            }
            let out_bytes = (m * 4) as u64;
            let t_sub = Instant::now();
            let raw = eng.submit_and_read_staging(enc, &rt.staging_buf, out_bytes)?;
            submit_ms += t_sub.elapsed().as_secs_f64() * 1000.0;
            if std::env::var("PROM_PROFILE").is_ok() {
                eprintln!("[nemo-step m={m} spec] submit+gpu={submit_ms:.1}ms resolve={picked_all_miss_ms:.1}ms misses={n_misses_tot}");
            }
            let toks: Vec<u32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            return Ok((Vec::new(), toks));
        }

        if m > 1 {
            enc.copy_buffer_to_buffer(
                &rt.norm_a_buf,
                ((m - 1) * d * 4) as u64,
                &rt.norm_b_buf,
                0,
                (d * 4) as u64,
            );
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            let out_bg = if m > 1 { &bgs.output_from_b } else { &bgs.output_from_a };
            eng.record_nemo_gemv_or_gemm(&mut pass, self.output.ty, out_bg, 1, self.output.rows as u32)?;
            if mode == NemoLogitMode::LastArgmax {
                eng.record_nemo_argmax(&mut pass, &bgs.argmax_p1, &bgs.argmax_p2);
            }
        }
        if mode == NemoLogitMode::LastFull {
            let l_bytes = (self.cfg.vocab_size * 4) as u64;
            enc.copy_buffer_to_buffer(&rt.logits_buf, 0, &rt.staging_buf, 0, l_bytes);
            let t_sub = Instant::now();
            let raw = eng.submit_and_read_staging(enc, &rt.staging_buf, l_bytes)?;
            submit_ms += t_sub.elapsed().as_secs_f64() * 1000.0;
            if std::env::var("PROM_PROFILE").is_ok() {
                eprintln!("[nemo-step m={m}] submit+gpu={submit_ms:.1}ms resolve={picked_all_miss_ms:.1}ms misses={n_misses_tot}");
            }
            let logits: Vec<f32> = bytemuck::cast_slice(&raw).to_vec();
            Ok((logits, Vec::new()))
        } else {
            enc.copy_buffer_to_buffer(&rt.argmax_i_buf, 0, &rt.staging_buf, 0, 4);
            let t_sub = Instant::now();
            let raw = eng.submit_and_read_staging(enc, &rt.staging_buf, 4)?;
            submit_ms += t_sub.elapsed().as_secs_f64() * 1000.0;
            if std::env::var("PROM_PROFILE").is_ok() {
                eprintln!("[nemo-step m={m}] submit+gpu={submit_ms:.1}ms resolve={picked_all_miss_ms:.1}ms misses={n_misses_tot}");
            }
            let tid = u32::from_le_bytes(raw[..4].try_into().unwrap());
            Ok((Vec::new(), vec![tid]))
        }
    }

    fn try_step_gpu_1sub(
        &self,
        eng: &InferGpuEngine,
        token_id: u32,
        st: &mut NemochonkState,
    ) -> Result<Option<u32>> {
        Ok(self
            .try_step_gpu_batch_1sub(eng, &[token_id], st, NemoLogitMode::LastArgmax)?
            .and_then(|mut v| v.pop()))
    }

    fn try_step_gpu_batch_1sub(
        &self,
        eng: &InferGpuEngine,
        token_ids: &[u32],
        st: &mut NemochonkState,
        mode: NemoLogitMode,
    ) -> Result<Option<Vec<u32>>> {
        let m = token_ids.len();
        let new_kv_len = st.kv_len + m;
        if m == 0 || m > SPEC_MAX_M || new_kv_len > self.cfg.indexer_top_k {
            return Ok(None);
        }
        if st.miss_cooldown > 0 {
            if m == 1 {
                st.miss_cooldown = st.miss_cooldown.saturating_sub(1);
            }
            return Ok(None);
        }
        let Some(slab) = self.slab.as_ref() else {
            return Ok(None);
        };
        let m_u32 = m as u32;
        let d = self.cfg.emb_dim;
        let hc = self.cfg.hc;
        let lat = self.cfg.moe_latent_size;
        let top_k = self.cfg.n_expert_used;
        let h_g = self.cfg.ssm_n_group;
        let d_g = self.cfg.ssm_d_state;
        let v_g = self.cfg.ssm_d_inner / h_g;
        let r_g = self.cfg.ssm_householder;
        let n_qkv = h_g * (d_g + r_g * (d_g + v_g));
        let idx_hd = self.cfg.indexer_head_size;
        let dense_ff = self.cfg.n_ff_arr.iter().copied().max().unwrap_or(12288);
        let exp_ff = self.cfg.n_ff_exp_arr.iter().copied().max().unwrap_or(4096);

        let mut streams_init = vec![0.0f32; m * hc * d];
        for (t, &tid) in token_ids.iter().enumerate() {
            let emb = self.read_token_embd(tid)?;
            for s in 0..hc {
                let off = (t * hc + s) * d;
                streams_init[off..off + d].copy_from_slice(&emb);
            }
        }
        for ms in st.mqa.iter_mut().flatten() {
            ms.ensure_gpu_cap(eng, new_kv_len, idx_hd);
        }

        let t0 = Instant::now();
        let mut rt = self.gpu_rt.as_ref().unwrap().lock().unwrap();
        rt.ensure_bg_cache(eng, &self.cfg, &self.layers, st, slab, self.hc_head_gpu.as_ref().unwrap(), &self.output)?;
        eng.queue_write(&rt.streams_buf, 0, bytemuck::cast_slice(&streams_init));

        eng.queue_write(&rt.u_hc_read, 0, bytemuck::bytes_of(&NemoHcDims { emb_dim: d as u32, hc: hc as u32, val_bits: self.cfg.rms_eps.to_bits(), m: m_u32 }));
        eng.queue_write(&rt.u_hc_write_single, 0, bytemuck::bytes_of(&NemoHcDims { emb_dim: d as u32, hc: hc as u32, val_bits: 0, m: m_u32 }));
        eng.queue_write(&rt.u_hc_write_dual, 0, bytemuck::bytes_of(&NemoHcDims { emb_dim: d as u32, hc: hc as u32, val_bits: 1, m: m_u32 }));
        eng.queue_write(
            &rt.u_conv_dims,
            0,
            bytemuck::bytes_of(&NemoGdpDims {
                h: h_g as u32,
                d: h_g as u32,
                v: d_g as u32,
                r: v_g as u32,
                n_qkv: n_qkv as u32,
                ab_stride: 0,
                eps_bits: m_u32,
                m: self.cfg.ssm_d_conv as u32,
            }),
        );
        eng.queue_write(
            &rt.u_gdp_dims,
            0,
            bytemuck::bytes_of(&NemoGdpDims {
                h: h_g as u32,
                d: d_g as u32,
                v: v_g as u32,
                r: r_g as u32,
                n_qkv: n_qkv as u32,
                ab_stride: (h_g * (1 + r_g)) as u32,
                eps_bits: self.cfg.rms_eps.to_bits(),
                m: m_u32,
            }),
        );
        eng.queue_write(&rt.u_kv_append, 0, bytemuck::bytes_of(&UniformDims { a: self.cfg.head_dim as u32, b: st.kv_len as u32, c: m_u32, pad: 0 }));
        eng.queue_write(&rt.u_relu_dense, 0, bytemuck::bytes_of(&UniformDims { a: (m * dense_ff) as u32, b: self.cfg.relu_clamp.to_bits(), c: 0, pad: 0 }));
        eng.queue_write(&rt.u_relu_shexp, 0, bytemuck::bytes_of(&UniformDims { a: (m * exp_ff) as u32, b: self.cfg.relu_clamp.to_bits(), c: 0, pad: 0 }));
        eng.queue_write(&rt.u_moe_sumnorm, 0, bytemuck::bytes_of(&UniformDims { a: lat as u32, b: top_k as u32, c: self.cfg.rms_eps.to_bits(), pad: m_u32 }));
        eng.queue_write(&rt.u_ln_idx_k, 0, bytemuck::bytes_of(&UniformDims { a: idx_hd as u32, b: self.cfg.ln_eps.to_bits(), c: m_u32, pad: 0 }));
        if m == 1 {
            eng.queue_write(
                &rt.u_mqa_attn,
                0,
                bytemuck::bytes_of(&NemoFullAttnDims {
                    n_heads: self.cfg.n_heads as u32,
                    n_kv_heads: 1,
                    head_dim: self.cfg.head_dim as u32,
                    rope_dim: 0,
                    pos: st.kv_len as u32,
                    kv_seq_len: new_kv_len as u32,
                    gated_q: 0,
                    flags: 0,
                    eps_bits: self.cfg.rms_eps.to_bits(),
                    freq_base_bits: 0,
                    _p0: 0, _p1: 0, _p2: 0, _p3: 0, _p4: 0, _p5: 0,
                }),
            );
        } else {
            let mut batch_dims = Vec::with_capacity(m);
            for t in 0..m {
                batch_dims.push(NemoFullAttnDims {
                    n_heads: self.cfg.n_heads as u32,
                    n_kv_heads: 1,
                    head_dim: self.cfg.head_dim as u32,
                    rope_dim: 0,
                    pos: (st.kv_len + t) as u32,
                    kv_seq_len: (st.kv_len + t + 1) as u32,
                    gated_q: 0,
                    flags: 0,
                    eps_bits: self.cfg.rms_eps.to_bits(),
                    freq_base_bits: 0,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: (self.cfg.n_heads * self.cfg.head_dim) as u32,
                    _p4: self.cfg.head_dim as u32,
                    _p5: (self.cfg.n_heads * self.cfg.head_dim) as u32,
                });
            }
            eng.queue_write(&rt.u_mqa_batch, 0, bytemuck::cast_slice(&batch_dims));
            eng.queue_write(&rt.u_batch_m, 0, bytemuck::bytes_of(&UniformDims { a: m_u32, b: 0, c: 0, pad: 0 }));
        }

        let mut enc = eng.create_encoder();
        enc.clear_buffer(&rt.miss_flag_buf, 0, Some(4));
        if mode != NemoLogitMode::None {
            for rs in st.recr.iter().flatten() {
                if let (Some(ch), Some(sch), Some(sst_src), Some(sst_dst)) = (
                    rs.conv_hist_gpu.as_ref(),
                    rs.snap_conv_hist.as_ref(),
                    rs.ssm_state_gpu.as_ref(),
                    rs.snap_ssm_state.as_ref(),
                ) {
                    enc.copy_buffer_to_buffer(ch, 0, sch, 0, ch.size());
                    enc.copy_buffer_to_buffer(sst_src, 0, sst_dst, 0, sst_src.size());
                }
            }
        }

        let bgs = rt.bg_cache.as_ref().unwrap();
        for (il, lyr) in self.layers.iter().enumerate() {
            let lbgs = &bgs.layers[il];
            match (&lyr.attn, &lbgs.attn) {
                (
                    NemoAttnWeights::Recr { qkvg, ab, wo, .. },
                    NemoAttnBgs::Recr { qkvg: b_qkvg, ab: b_ab, conv_silu, gdp_step, gdp_norm_gate, wo: b_wo },
                ) => {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    eng.record_nemo_hc_read(&mut pass, &lbgs.hc_attn_read, m_u32);
                    eng.record_nemo_gemv_or_gemm(&mut pass, qkvg.ty, b_qkvg.get(m), m_u32, qkvg.rows as u32)?;
                    eng.record_nemo_gemv_or_gemm(&mut pass, ab.ty, b_ab.get(m), m_u32, ab.rows as u32)?;
                    eng.record_nemo_conv_silu(&mut pass, conv_silu, n_qkv as u32);
                    eng.record_nemo_gdp_step(&mut pass, gdp_step, h_g as u32, v_g as u32);
                    eng.record_nemo_gdp_norm_gate(&mut pass, gdp_norm_gate, h_g as u32, m_u32);
                    eng.record_nemo_gemv_or_gemm(&mut pass, wo.ty, b_wo.get(m), m_u32, wo.rows as u32)?;
                    eng.record_nemo_hc_write(&mut pass, &lbgs.hc_attn_write, m_u32);
                }
                (
                    NemoAttnWeights::Mqa { wq, wk, wv, wo, indexer },
                    NemoAttnBgs::Mqa {
                        wq: b_wq,
                        wk: b_wk,
                        wv: b_wv,
                        kv_append,
                        idx_k_proj,
                        idx_k_ln,
                        gqa_m1,
                        splitk1,
                        splitk2,
                        gqa_batch,
                        wo: b_wo,
                        ..
                    },
                ) => {
                    let ms = st.mqa[il].as_ref().unwrap();
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                        eng.record_nemo_hc_read(&mut pass, &lbgs.hc_attn_read, m_u32);
                        eng.record_nemo_gemv_or_gemm(&mut pass, wq.ty, b_wq.get(m), m_u32, wq.rows as u32)?;
                        eng.record_nemo_gemv_or_gemm(&mut pass, wk.ty, b_wk.get(m), m_u32, wk.rows as u32)?;
                        eng.record_nemo_gemv_or_gemm(&mut pass, wv.ty, b_wv.get(m), m_u32, wv.rows as u32)?;
                        eng.record_nemo_kv_append(&mut pass, kv_append, self.cfg.head_dim as u32, m_u32);
                        eng.record_nemo_gemv_or_gemm(&mut pass, indexer.attn_k.ty, idx_k_proj.get(m), m_u32, indexer.attn_k.rows as u32)?;
                        eng.record_nemo_layernorm(&mut pass, idx_k_ln, m_u32);
                    }
                    enc.copy_buffer_to_buffer(
                        &rt.idx_k_tmp_buf,
                        0,
                        ms.idx_k_gpu.as_ref().unwrap(),
                        (st.kv_len * idx_hd * 4) as u64,
                        (m * idx_hd * 4) as u64,
                    );
                    let mut pass2 = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    if m == 1 {
                        eng.record_nemo_mqa_attn(&mut pass2, self.cfg.n_heads as u32, 1, new_kv_len as u32, gqa_m1, Some((splitk1, splitk2)));
                    } else {
                        eng.record_nemo_mqa_attn(&mut pass2, self.cfg.n_heads as u32, m_u32, new_kv_len as u32, gqa_batch, None);
                    }
                    eng.record_nemo_gemv_or_gemm(&mut pass2, wo.ty, b_wo.get(m), m_u32, wo.rows as u32)?;
                    eng.record_nemo_hc_write(&mut pass2, &lbgs.hc_attn_write, m_u32);
                }
                _ => unreachable!(),
            }

            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                match (&lyr.ffn, &lbgs.ffn) {
                    (NemoFfnWeights::None, NemoFfnBgs::None) => {}
                    (NemoFfnWeights::Dense(d_w), NemoFfnBgs::Dense { hc_read, up, up_fused, relu, down, hc_write }) => {
                        eng.record_nemo_hc_read(&mut pass, hc_read, m_u32);
                        if m == 1
                            && let Some(bg_f) = up_fused
                        {
                            eng.record_nemo_gemv_q8_relu_sqr(&mut pass, bg_f, d_w.up.rows as u32);
                        } else {
                            eng.record_nemo_gemv_or_gemm(&mut pass, d_w.up.ty, up.get(m), m_u32, d_w.up.rows as u32)?;
                            eng.record_nemo_relu_clamp_sqr(&mut pass, relu, (m * dense_ff) as u32);
                        }
                        eng.record_nemo_gemv_or_gemm(&mut pass, d_w.down.ty, down.get(m), m_u32, d_w.down.rows as u32)?;
                        eng.record_nemo_hc_write(&mut pass, hc_write, m_u32);
                    }
                    (NemoFfnWeights::Moe(m_w), NemoFfnBgs::Moe(mbgs)) => {
                        eng.record_nemo_hc_read(&mut pass, &mbgs.hc_moe_read, m_u32);
                        eng.record_nemo_gemv_or_gemm(&mut pass, m_w.gate_inp.ty, mbgs.gate.get(m), m_u32, m_w.gate_inp.rows as u32)?;
                        eng.record_nemo_gemv_or_gemm(&mut pass, m_w.latent_down.ty, mbgs.lat_down.get(m), m_u32, m_w.latent_down.rows as u32)?;
                        eng.record_nemo_hc_read(&mut pass, &mbgs.hc_read, m_u32);
                        if m == 1
                            && let Some(bg_f) = &mbgs.up_shexp_fused
                        {
                            eng.record_nemo_gemv_q8_relu_sqr(&mut pass, bg_f, m_w.up_shexp.rows as u32);
                        } else {
                            eng.record_nemo_gemv_or_gemm(&mut pass, m_w.up_shexp.ty, mbgs.up_shexp.get(m), m_u32, m_w.up_shexp.rows as u32)?;
                            eng.record_nemo_relu_clamp_sqr(&mut pass, &mbgs.sh_relu, (m * exp_ff) as u32);
                        }
                        eng.record_nemo_gemv_or_gemm(&mut pass, m_w.down_shexp.ty, mbgs.down_shexp.get(m), m_u32, m_w.down_shexp.rows as u32)?;
                        let route_bg = mbgs.route_lut.as_ref().context("route_lut bg required")?;
                        eng.record_nemo_moe_route_lut(&mut pass, route_bg, m_u32);
                        eng.record_nemo_moe_mxfp4(&mut pass, true, &bgs.moe_up_g0, &slab.bg_up_banks, exp_ff as u32, (m * top_k) as u32);
                        eng.record_nemo_moe_mxfp4(&mut pass, false, &bgs.moe_dn_g0, &slab.bg_down_banks, lat as u32, (m * top_k) as u32);
                        eng.record_nemo_moe_sum_norm(&mut pass, bgs.moe_sum_norm_bufs[il].as_ref().unwrap(), m_u32);
                        eng.record_nemo_gemv_or_gemm(&mut pass, m_w.latent_up.ty, mbgs.lat_up.get(m), m_u32, m_w.latent_up.rows as u32)?;
                        eng.record_nemo_hc_write(&mut pass, &mbgs.hc_write, m_u32);
                    }
                    _ => unreachable!(),
                }
            }
        }
        if mode == NemoLogitMode::None {
            eng.submit_only(enc);
            st.kv_len = new_kv_len;
            for ms in st.mqa.iter_mut().flatten() {
                if let Some(gk) = &mut ms.gpu_kv {
                    gk.len_tokens = new_kv_len;
                }
            }
            return Ok(Some(Vec::new()));
        }

        let row_bytes = (self.cfg.vocab_size * 4) as u64;
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            eng.record_nemo_hc_read(&mut pass, &bgs.head_hc_read, m_u32);
            if m > 1 {
                eng.record_nemo_gemv_or_gemm(&mut pass, self.output.ty, &bgs.output_from_a_batch, m_u32, self.output.rows as u32)?;
            } else {
                eng.record_nemo_gemv_or_gemm(&mut pass, self.output.ty, &bgs.output_from_a, 1, self.output.rows as u32)?;
                eng.record_nemo_argmax(&mut pass, &bgs.argmax_p1, &bgs.argmax_p2);
            }
        }
        if m > 1 {
            for t in 0..m {
                enc.copy_buffer_to_buffer(&rt.logits_batch_buf, (t as u64) * row_bytes, &rt.logits_buf, 0, row_bytes);
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    eng.record_nemo_argmax(&mut pass, &bgs.argmax_p1, &bgs.argmax_p2);
                }
                enc.copy_buffer_to_buffer(&rt.argmax_i_buf, 0, &rt.staging_buf, (t * 4) as u64, 4);
            }
        } else {
            enc.copy_buffer_to_buffer(&rt.argmax_i_buf, 0, &rt.staging_buf, 0, 4);
        }
        let miss_off = (m * 4) as u64;
        enc.copy_buffer_to_buffer(&rt.miss_flag_buf, 0, &rt.staging_buf, miss_off, 4);
        let raw = eng.submit_and_read_staging(enc, &rt.staging_buf, miss_off + 4)?;
        let miss = u32::from_le_bytes(raw[miss_off as usize..(miss_off as usize + 4)].try_into().unwrap());
        if miss != 0 {
            let mut enc_r = eng.create_encoder();
            for rs in st.recr.iter().flatten() {
                if let (Some(ch), Some(sch), Some(sst_dst), Some(sst_src)) = (
                    rs.conv_hist_gpu.as_ref(),
                    rs.snap_conv_hist.as_ref(),
                    rs.ssm_state_gpu.as_ref(),
                    rs.snap_ssm_state.as_ref(),
                ) {
                    enc_r.copy_buffer_to_buffer(sch, 0, ch, 0, ch.size());
                    enc_r.copy_buffer_to_buffer(sst_src, 0, sst_dst, 0, sst_dst.size());
                }
            }
            eng.submit_only(enc_r);
            if m == 1 {
                st.miss_cooldown = 4;
            }
            st.last_slab_hits = 0;
            st.last_slab_misses = 1;
            if std::env::var("PROM_PROFILE").is_ok() {
                eprintln!("[nemo-1sub m={m}] MISS rollback {:.1}ms", t0.elapsed().as_secs_f64() * 1000.0);
            }
            return Ok(None);
        }
        let tids: Vec<u32> = raw[..miss_off as usize]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        st.kv_len = new_kv_len;
        let n_moe_layers = self
            .layers
            .iter()
            .filter(|l| matches!(l.ffn, NemoFfnWeights::Moe(_)))
            .count();
        st.last_slab_hits = m * n_moe_layers * top_k;
        st.last_slab_misses = 0;
        for ms in st.mqa.iter_mut().flatten() {
            if let Some(gk) = &mut ms.gpu_kv {
                gk.len_tokens = new_kv_len;
            }
        }
        if std::env::var("PROM_PROFILE").is_ok() {
            eprintln!("[nemo-1sub m={m}] HIT total={:.1}ms", t0.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(Some(tids))
    }

    pub fn forward_tokens(&self, prompt_tokens: &[u32], want_full_logits: bool) -> Result<(Vec<f32>, Option<u32>, usize)> {
        self.forward_tokens_with_progress(prompt_tokens, want_full_logits, || true)
    }

    pub fn forward_tokens_with_progress<F>(
        &self,
        prompt_tokens: &[u32],
        want_full_logits: bool,
        mut on_progress: F,
    ) -> Result<(Vec<f32>, Option<u32>, usize)>
    where
        F: FnMut() -> bool,
    {
        let mut st = self.state.lock().unwrap();
        let common = st
            .tokens
            .iter()
            .zip(prompt_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        if common < st.tokens.len() || common == prompt_tokens.len() || prompt_tokens.is_empty() {
            let mut restored = false;
            if !prompt_tokens.is_empty() {
                let best_sys = st
                    .sys_ckpt
                    .as_ref()
                    .filter(|c| !c.tokens.is_empty() && c.tokens.len() < prompt_tokens.len() && prompt_tokens.starts_with(&c.tokens))
                    .map(|c| c.tokens.len());
                let best_turn = st
                    .turn_ckpt
                    .as_ref()
                    .filter(|c| !c.tokens.is_empty() && c.tokens.len() < prompt_tokens.len() && prompt_tokens.starts_with(&c.tokens))
                    .map(|c| c.tokens.len());
                match (best_turn, best_sys) {
                    (Some(tl), Some(sl)) => {
                        st.restore_checkpoint(self.gpu.as_ref(), sl > tl, self.cfg.head_dim, self.cfg.indexer_head_size);
                        restored = true;
                    }
                    (Some(_), None) => {
                        st.restore_checkpoint(self.gpu.as_ref(), false, self.cfg.head_dim, self.cfg.indexer_head_size);
                        restored = true;
                    }
                    (None, Some(_)) => {
                        st.restore_checkpoint(self.gpu.as_ref(), true, self.cfg.head_dim, self.cfg.indexer_head_size);
                        restored = true;
                    }
                    (None, None) => {}
                }
            }
            if !restored {
                st.reset(self.gpu.as_ref());
            }
        }
        let start = st.tokens.len();
        let to_run_len = prompt_tokens.len().saturating_sub(start);

        let mut run_prefill_slice = |st_arg: &mut NemochonkState, slice: &[u32], allow_logits: bool| -> Result<(Vec<f32>, Option<u32>)> {
            let mut out_logits = Vec::new();
            let mut out_tok = None;
            if slice.is_empty() {
                return Ok((out_logits, out_tok));
            }
            if let Some(eng) = &self.gpu {
                let chunk_sz = self.gpu_rt.as_ref().unwrap().lock().unwrap().max_m.max(1);
                for (ci, chunk) in slice.chunks(chunk_sz).enumerate() {
                    let is_last = allow_logits && (ci + 1) * chunk_sz >= slice.len();
                    let need_full = is_last && (want_full_logits || std::env::var("PROM_DUMP_LOGITS").is_ok());
                    if is_last && chunk.len() == 1 && !need_full
                        && let Some(tid) = self.try_step_gpu_1sub(eng, chunk[0], st_arg)?
                    {
                        out_logits = Vec::new();
                        out_tok = Some(tid);
                        continue;
                    }
                    let (l, tok) = self.step_gpu_batch(eng, chunk, st_arg, is_last, need_full)?;
                    if is_last {
                        out_logits = l;
                        out_tok = tok;
                    } else if !on_progress() {
                        anyhow::bail!("client disconnected during prefill");
                    }
                }
            } else {
                for (i, &tid) in slice.iter().enumerate() {
                    let logits = self.step_cpu_token(tid, st_arg)?;
                    if allow_logits && i + 1 == slice.len() {
                        out_logits = logits;
                    } else if (i + 1) % 16 == 0 && !on_progress() {
                        anyhow::bail!("client disconnected during prefill");
                    }
                }
            }
            Ok((out_logits, out_tok))
        };

        let sys_boundary = if start == 0 && st.sys_ckpt.is_none() && prompt_tokens.len() >= 80 {
            let inst_seq = self.tok.encode("[INST]");
            if !inst_seq.is_empty() {
                prompt_tokens
                    .windows(inst_seq.len())
                    .enumerate()
                    .find_map(|(pos, w)| {
                        (pos >= 32 && pos + inst_seq.len() < prompt_tokens.len() && w == inst_seq.as_slice())
                            .then_some(pos)
                    })
            } else {
                None
            }
        } else {
            None
        };
        if std::env::var("PROM_INFER_TRACE").is_ok() {
            eprintln!(
                "[nemo-ckpt] prompt={} start={} common={} sys={:?} turn={:?} sys_boundary={:?}",
                prompt_tokens.len(),
                start,
                common,
                st.sys_ckpt.as_ref().map(|c| c.tokens.len()),
                st.turn_ckpt.as_ref().map(|c| c.tokens.len()),
                sys_boundary,
            );
        }

        let (last_logits, last_tok) = if let Some(sys_end) = sys_boundary {
            let _ = run_prefill_slice(&mut st, &prompt_tokens[..sys_end], false)?;
            st.tokens = prompt_tokens[..sys_end].to_vec();
            st.save_checkpoint(self.gpu.as_ref(), true);
            run_prefill_slice(&mut st, &prompt_tokens[sys_end..], true)?
        } else {
            run_prefill_slice(&mut st, &prompt_tokens[start..], true)?
        };

        if std::env::var("PROM_DUMP_LOGITS").is_ok() && !last_logits.is_empty() {
            let mut indexed: Vec<(usize, f32)> = last_logits.iter().copied().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!("[nemo-logits] top5={:?}", &indexed[..5]);
        }
        st.tokens = prompt_tokens.to_vec();
        if to_run_len >= 4 {
            st.save_checkpoint(self.gpu.as_ref(), false);
        }
        Ok((last_logits, last_tok, to_run_len))
    }

    pub fn generate_greedy(&self, prompt: &str, max_tokens: usize) -> Result<Qwen3GenStats> {
        let mut cached = Vec::new();
        self.generate_stream_sampled(prompt, max_tokens, &SamplingConfig::default(), &mut cached, |_| true)
    }

    pub fn generate_stream_sampled<F>(
        &self,
        prompt: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        cached_prefix: &mut Vec<u32>,
        mut on_piece: F,
    ) -> Result<Qwen3GenStats>
    where
        F: FnMut(&str) -> bool,
    {
        let prompt_ids = self.tok.encode_with_bos(prompt);
        let t_pre = Instant::now();
        let want_full = sampling.temperature > 0.0;
        let (mut logits, mut argmax_tok, n_eval) =
            self.forward_tokens_with_progress(&prompt_ids, want_full, || on_piece(""))?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let t_dec = Instant::now();
        let mut generated = Vec::new();
        let mut prev_text = String::new();
        let eos_ids = [self.cfg.eos_token_id, self.tok.eos_token_id];
        let spec_off = std::env::var("PROM_NEMO_NO_SPEC").is_ok();
        let spec_k = std::env::var("PROM_NEMO_SPEC_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(5)
            .min(SPEC_MAX_M - 1);
        let spec_n = std::env::var("PROM_NEMO_SPEC_N")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(3)
            .max(2);
        let mut spec_cooldown = 0u32;
        let mut spec_draft_tot = 0usize;
        let mut spec_acc_tot = 0usize;
        let mut slab_hits_tot = 0usize;
        let mut slab_misses_tot = 0usize;
        let mut last_step_misses = 0usize;
        let mut think_tracker = crate::qwen3::ThinkingTracker::new(
            prompt,
            "[THINK]",
            "[/THINK]",
            crate::qwen3::resolve_think_budget(sampling),
        );
        let close_think_ids = if think_tracker.budget.is_some() {
            self.tok.encode("[/THINK]")
        } else {
            Vec::new()
        };
        let record_slab = |st: &NemochonkState, hits: &mut usize, misses: &mut usize, last_m: &mut usize| {
            *hits += st.last_slab_hits;
            *misses += st.last_slab_misses;
            *last_m = st.last_slab_misses;
        };

        while generated.len() < max_tokens {
            let step = generated.len();
            let next_id = if !want_full && let Some(t) = argmax_tok {
                t
            } else {
                sample_from_logits(&logits, &generated, step, sampling)
            };
            if next_id == self.cfg.eos_token_id || next_id == self.tok.eos_token_id {
                break;
            }
            generated.push(next_id);
            let cur_text = self.tok.decode_tokens(&generated);
            let hit_think_budget = think_tracker.observe(&cur_text);
            if cur_text.len() > prev_text.len() && cur_text.is_char_boundary(prev_text.len()) {
                let piece = &cur_text[prev_text.len()..];
                prev_text = cur_text.clone();
                if !on_piece(piece) {
                    break;
                }
            }
            let remain = max_tokens - generated.len();
            if remain == 0 {
                break;
            }
            let mut st = self.state.lock().unwrap();
            if hit_think_budget && !close_think_ids.is_empty() {
                let mut seq = Vec::with_capacity(1 + close_think_ids.len());
                seq.push(next_id);
                let mut aborted = false;
                for &cid in &close_think_ids {
                    if generated.len() >= max_tokens {
                        break;
                    }
                    generated.push(cid);
                    seq.push(cid);
                    let t_cur = self.tok.decode_tokens(&generated);
                    if t_cur.len() > prev_text.len() && t_cur.is_char_boundary(prev_text.len()) {
                        let piece = &t_cur[prev_text.len()..];
                        let ok = on_piece(piece);
                        prev_text = t_cur;
                        if !ok {
                            aborted = true;
                            break;
                        }
                    }
                }
                let want_more = !aborted && generated.len() < max_tokens;
                if let Some(eng) = &self.gpu {
                    let mode = if !want_more {
                        NemoLogitMode::None
                    } else if want_full {
                        NemoLogitMode::LastFull
                    } else {
                        NemoLogitMode::LastArgmax
                    };
                    let handled_1sub = if !want_full && want_more {
                        if let Some(mut toks) = self.try_step_gpu_batch_1sub(eng, &seq, &mut st, mode)? {
                            record_slab(&st, &mut slab_hits_tot, &mut slab_misses_tot, &mut last_step_misses);
                            logits = Vec::new();
                            argmax_tok = toks.pop();
                            true
                        } else {
                            record_slab(&st, &mut slab_hits_tot, &mut slab_misses_tot, &mut last_step_misses);
                            false
                        }
                    } else {
                        false
                    };
                    if !handled_1sub {
                        let (l, toks) = self.step_gpu_batch_inner(eng, &seq, &mut st, mode, false)?;
                        record_slab(&st, &mut slab_hits_tot, &mut slab_misses_tot, &mut last_step_misses);
                        logits = l;
                        argmax_tok = toks.into_iter().last();
                    }
                    st.tokens.extend_from_slice(&seq);
                } else {
                    for (idx, &tid) in seq.iter().enumerate() {
                        let l = self.step_cpu_token(tid, &mut st)?;
                        st.tokens.push(tid);
                        if idx + 1 == seq.len() {
                            logits = l;
                            argmax_tok = None;
                        }
                    }
                }
                if !want_more {
                    break;
                }
                continue;
            }
            if let Some(eng) = &self.gpu {
                let cold_slab_ok = last_step_misses <= 72;
                let k_cap = match think_tracker.budget.filter(|_| think_tracker.in_think && !think_tracker.closed) {
                    Some(lim) => {
                        let tr = lim.saturating_sub(think_tracker.think_tokens);
                        if tr <= 1 { 0 } else { spec_k.min(remain).min(tr - 1) }
                    }
                    None => spec_k.min(remain),
                };
                let draft = if !want_full && !spec_off && k_cap > 0 && spec_cooldown == 0 && cold_slab_ok {
                    let mut ctx = Vec::with_capacity(st.tokens.len() + 1);
                    ctx.extend_from_slice(&st.tokens);
                    ctx.push(next_id);
                    draft_ngram_tokens(&ctx, spec_n, k_cap, &eos_ids)
                } else {
                    Vec::new()
                };
                if !draft.is_empty() {
                    let old_kv_len = st.kv_len;
                    let old_tok_len = st.tokens.len();
                    let mut batch = Vec::with_capacity(1 + draft.len());
                    batch.push(next_id);
                    batch.extend_from_slice(&draft);
                    let (used_1sub, preds) = if let Some(p) =
                        self.try_step_gpu_batch_1sub(eng, &batch, &mut st, NemoLogitMode::AllArgmax)?
                    {
                        record_slab(&st, &mut slab_hits_tot, &mut slab_misses_tot, &mut last_step_misses);
                        (true, p)
                    } else {
                        record_slab(&st, &mut slab_hits_tot, &mut slab_misses_tot, &mut last_step_misses);
                        let inner = self.step_gpu_batch_inner(
                            eng,
                            &batch,
                            &mut st,
                            NemoLogitMode::AllArgmax,
                            true,
                        )?;
                        record_slab(&st, &mut slab_hits_tot, &mut slab_misses_tot, &mut last_step_misses);
                        (false, inner.1)
                    };
                    let mut acc = 0usize;
                    while acc < draft.len() && preds[acc] == draft[acc] {
                        acc += 1;
                    }
                    spec_draft_tot += draft.len();
                    spec_acc_tot += acc;
                    if std::env::var("PROM_PROFILE").is_ok() {
                        eprintln!(
                            "[nemo-spec 1sub={}] draft={} acc={} cum={}/{}",
                            used_1sub,
                            draft.len(),
                            acc,
                            spec_acc_tot,
                            spec_draft_tot
                        );
                    }
                    st.tokens.push(next_id);
                    let mut aborted = false;
                    for &dtok in &draft[..acc] {
                        st.tokens.push(dtok);
                        generated.push(dtok);
                        let t_cur = self.tok.decode_tokens(&generated);
                        let _ = think_tracker.observe(&t_cur);
                        if t_cur.len() > prev_text.len() && t_cur.is_char_boundary(prev_text.len()) {
                            let piece = &t_cur[prev_text.len()..];
                            let ok = on_piece(piece);
                            prev_text = t_cur;
                            if !ok {
                                aborted = true;
                            }
                        }
                    }
                    let bonus = preds[acc];
                    if acc < draft.len() {
                        spec_cooldown = if acc == 0 { 2 } else { 0 };
                        st.restore_recr_snap_and_kv(eng, old_kv_len, old_tok_len);
                        let accepted_batch = &batch[..1 + acc];
                        let replayed_1sub = if used_1sub {
                            let hit = self
                                .try_step_gpu_batch_1sub(
                                    eng,
                                    accepted_batch,
                                    &mut st,
                                    NemoLogitMode::None,
                                )?
                                .is_some();
                            record_slab(&st, &mut slab_hits_tot, &mut slab_misses_tot, &mut last_step_misses);
                            hit
                        } else {
                            false
                        };
                        if !replayed_1sub {
                            self.step_gpu_batch_inner(
                                eng,
                                accepted_batch,
                                &mut st,
                                NemoLogitMode::None,
                                false,
                            )?;
                            record_slab(&st, &mut slab_hits_tot, &mut slab_misses_tot, &mut last_step_misses);
                        }
                        st.tokens.extend_from_slice(accepted_batch);
                    } else {
                        spec_cooldown = 0;
                    }
                    logits = Vec::new();
                    argmax_tok = Some(bonus);
                    if aborted {
                        break;
                    }
                    continue;
                }
                spec_cooldown = spec_cooldown.saturating_sub(1);
                if !want_full && let Some(tok) = self.try_step_gpu_1sub(eng, next_id, &mut st)? {
                    record_slab(&st, &mut slab_hits_tot, &mut slab_misses_tot, &mut last_step_misses);
                    logits = Vec::new();
                    argmax_tok = Some(tok);
                } else {
                    record_slab(&st, &mut slab_hits_tot, &mut slab_misses_tot, &mut last_step_misses);
                    let (l, tok) = self.step_gpu_batch(eng, &[next_id], &mut st, true, want_full)?;
                    record_slab(&st, &mut slab_hits_tot, &mut slab_misses_tot, &mut last_step_misses);
                    logits = l;
                    argmax_tok = tok;
                }
            } else {
                logits = self.step_cpu_token(next_id, &mut st)?;
                argmax_tok = None;
            }
            st.tokens.push(next_id);
        }

        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let gen_n = generated.len();
        let (backend, adapter_name) = self.backend_label();
        *cached_prefix = self.state.lock().unwrap().tokens.clone();
        Ok(Qwen3GenStats {
            backend: backend.to_string(),
            adapter_name,
            prompt_tokens: prompt_ids.len(),
            generated_tokens: gen_n,
            prefill_ms,
            decode_ms,
            decode_tok_per_s: if decode_ms > 0.0 {
                (gen_n as f64) * 1000.0 / decode_ms
            } else {
                0.0
            },
            text: self.tok.decode_tokens(&generated),
            cached_tokens: prompt_ids.len().saturating_sub(n_eval),
            think_tokens: think_tracker.think_tokens,
            spec_drafted: spec_draft_tot,
            spec_accepted: spec_acc_tot,
            slab_hits: slab_hits_tot,
            slab_misses: slab_misses_tot,
        })
    }
}
