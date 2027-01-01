//! Recurrent GDP state, MQA KV cache, snapshots, and persistent GPU scratch runtime.

use crate::gguf_tensors::GgmlType;
use crate::qwen4_moe::config::MatWeight;
use crate::wgsl_compute::{
    FullAttnGpuState, InferGpuEngine, NemoFullAttnDims, NemoGdpDims, NemoGemvDims, NemoHcDims,
    NemoIndexerScoreDims, NemoMoeRouteDims, NemoSparseAttnDims,
};

use super::*;

pub(super) const SPEC_MAX_M: usize = 8;

pub(super) struct MatBgPair {
    pub(super) m1: wgpu::BindGroup,
    pub(super) batch: wgpu::BindGroup,
}

impl MatBgPair {
    pub(super) fn get(&self, m: usize) -> &wgpu::BindGroup {
        if m <= 1 { &self.m1 } else { &self.batch }
    }
}

pub(super) enum NemoAttnBgs {
    Recr {
        qkvg: MatBgPair,
        ab: MatBgPair,
        conv_silu: wgpu::BindGroup,
        gdp_step: wgpu::BindGroup,
        gdp_norm_gate: wgpu::BindGroup,
        wo: MatBgPair,
    },
    Mqa {
        kv_epoch: u64,
        scores_epoch: u64,
        wq: MatBgPair,
        wk: MatBgPair,
        wv: MatBgPair,
        kv_append: wgpu::BindGroup,
        idx_k_proj: MatBgPair,
        idx_k_ln: wgpu::BindGroup,
        idx_q_ln: wgpu::BindGroup,
        idx_qb: MatBgPair,
        idx_proj: MatBgPair,
        idx_score: wgpu::BindGroup,
        gqa_m1: wgpu::BindGroup,
        splitk1: wgpu::BindGroup,
        splitk2: wgpu::BindGroup,
        gqa_batch: wgpu::BindGroup,
        sparse_attn: wgpu::BindGroup,
        wo: MatBgPair,
    },
}

pub(super) struct NemoMoeBgs {
    pub(super) hc_moe_read: wgpu::BindGroup,
    pub(super) gate: MatBgPair,
    pub(super) lat_down: MatBgPair,
    pub(super) hc_read: wgpu::BindGroup,
    pub(super) up_shexp: MatBgPair,
    pub(super) up_shexp_fused: Option<wgpu::BindGroup>,
    pub(super) sh_relu: wgpu::BindGroup,
    pub(super) down_shexp: MatBgPair,
    pub(super) route_lut: Option<wgpu::BindGroup>,
    pub(super) lat_up: MatBgPair,
    pub(super) hc_write: wgpu::BindGroup,
}

pub(super) enum NemoFfnBgs {
    None,
    Dense {
        hc_read: wgpu::BindGroup,
        up: MatBgPair,
        up_fused: Option<wgpu::BindGroup>,
        relu: wgpu::BindGroup,
        down: MatBgPair,
        hc_write: wgpu::BindGroup,
    },
    Moe(Box<NemoMoeBgs>),
}

pub(super) struct NemoLayerBgs {
    pub(super) hc_attn_read: wgpu::BindGroup,
    pub(super) hc_attn_write: wgpu::BindGroup,
    pub(super) attn: NemoAttnBgs,
    pub(super) ffn: NemoFfnBgs,
}

pub(super) struct NemoBgsCache {
    pub(super) layers: Vec<NemoLayerBgs>,
    pub(super) moe_up_g0: wgpu::BindGroup,
    pub(super) moe_dn_g0: wgpu::BindGroup,
    pub(super) moe_gemm_up_g0: wgpu::BindGroup,
    pub(super) moe_gemm_dn_g0: wgpu::BindGroup,
    pub(super) moe_sum_norm_bufs: Vec<Option<wgpu::BindGroup>>,
    pub(super) head_hc_read: wgpu::BindGroup,
    pub(super) output_from_a: wgpu::BindGroup,
    pub(super) output_from_a_batch: wgpu::BindGroup,
    pub(super) output_from_b: wgpu::BindGroup,
    pub(super) argmax_p1: wgpu::BindGroup,
    pub(super) argmax_p2: wgpu::BindGroup,
}

pub(super) struct NemoRecrState {
    pub(super) conv_hist_cpu: Vec<f32>,
    pub(super) ssm_state_cpu: Vec<f32>,
    pub(super) conv_hist_gpu: Option<wgpu::Buffer>,
    pub(super) ssm_state_gpu: Option<wgpu::Buffer>,
    pub(super) snap_conv_hist: Option<wgpu::Buffer>,
    pub(super) snap_ssm_state: Option<wgpu::Buffer>,
}

pub(super) struct NemoMqaState {
    pub(super) k_cache_cpu: Vec<f32>,
    pub(super) v_cache_cpu: Vec<f32>,
    pub(super) idx_k_cache_cpu: Vec<f32>,
    pub(super) gpu_kv: Option<FullAttnGpuState>,
    pub(super) idx_k_gpu: Option<wgpu::Buffer>,
}

impl NemoMqaState {
    pub(super) fn ensure_gpu_cap(&mut self, eng: &InferGpuEngine, needed_tokens: usize, idx_dim: usize) {
        let Some(gk) = &mut self.gpu_kv else { return; };
        let old_cap = gk.cap_tokens;
        let old_len = gk.len_tokens;
        eng.ensure_full_attn_kv_cap(gk, needed_tokens);
        if gk.cap_tokens != old_cap {
            let new_buf = eng.create_rw_buffer("nemo_idx_k_cache", (gk.cap_tokens * idx_dim * 4) as u64);
            if let Some(old_buf) = &self.idx_k_gpu && old_len > 0 {
                let mut enc = eng.create_encoder();
                enc.copy_buffer_to_buffer(old_buf, 0, &new_buf, 0, (old_len * idx_dim * 4) as u64);
                eng.submit_only(enc);
            }
            self.idx_k_gpu = Some(new_buf);
        }
    }
}

pub(super) struct NemoStateSnapshot {
    pub(super) tokens: Vec<u32>,
    pub(super) kv_len: usize,
    pub(super) recr_cpu: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    pub(super) recr_gpu: Vec<Option<(wgpu::Buffer, wgpu::Buffer)>>,
}

pub(super) struct NemochonkState {
    pub(super) tokens: Vec<u32>,
    pub(super) kv_len: usize,
    pub(super) miss_cooldown: u32,
    pub(super) last_slab_hits: usize,
    pub(super) last_slab_misses: usize,
    pub(super) recr: Vec<Option<NemoRecrState>>,
    pub(super) mqa: Vec<Option<NemoMqaState>>,
    pub(super) sys_ckpt: Option<NemoStateSnapshot>,
    pub(super) turn_ckpt: Option<NemoStateSnapshot>,
}

impl NemochonkState {
    pub(super) fn new(cfg: &NemochonkConfig, gpu: Option<&InferGpuEngine>) -> Self {
        let conv_channels = cfg.ssm_n_group * (cfg.ssm_d_state + cfg.ssm_householder * (cfg.ssm_d_state + cfg.ssm_d_inner / cfg.ssm_n_group));
        let conv_hist_len = cfg.ssm_d_conv.saturating_sub(1) * conv_channels;
        let ssm_len = cfg.ssm_n_group * (cfg.ssm_d_inner / cfg.ssm_n_group) * cfg.ssm_d_state;
        let kv_stride = cfg.head_dim; // MQA: 1 KV head

        let mut recr = Vec::with_capacity(cfg.n_layers);
        let mut mqa = Vec::with_capacity(cfg.n_layers);
        for &is_r in &cfg.is_recr {
            if is_r {
                let (conv_hist_cpu, ssm_state_cpu, conv_hist_gpu, ssm_state_gpu, snap_conv_hist, snap_ssm_state) = if let Some(eng) = gpu {
                    let ch = eng.create_rw_buffer("nemo_conv_hist", (conv_hist_len * 4) as u64);
                    let st = eng.create_rw_buffer("nemo_ssm_st", (ssm_len * 4) as u64);
                    let sch = eng.create_rw_buffer("nemo_snap_ch", (conv_hist_len * 4) as u64);
                    let sst = eng.create_rw_buffer("nemo_snap_st", (ssm_len * 4) as u64);
                    (Vec::new(), Vec::new(), Some(ch), Some(st), Some(sch), Some(sst))
                } else {
                    (vec![0.0; conv_hist_len], vec![0.0; ssm_len], None, None, None, None)
                };
                recr.push(Some(NemoRecrState {
                    conv_hist_cpu,
                    ssm_state_cpu,
                    conv_hist_gpu,
                    ssm_state_gpu,
                    snap_conv_hist,
                    snap_ssm_state,
                }));
                mqa.push(None);
            } else {
                recr.push(None);
                mqa.push(Some(NemoMqaState {
                    k_cache_cpu: Vec::new(),
                    v_cache_cpu: Vec::new(),
                    idx_k_cache_cpu: Vec::new(),
                    gpu_kv: gpu.map(|eng| eng.new_full_attn_gpu_state(4096, kv_stride)),
                    idx_k_gpu: gpu.map(|eng| eng.create_rw_buffer("nemo_idx_k_cache", (4096 * cfg.indexer_head_size * 4) as u64)),
                }));
            }
        }
        Self {
            tokens: Vec::new(),
            kv_len: 0,
            miss_cooldown: 0,
            last_slab_hits: 0,
            last_slab_misses: 0,
            recr,
            mqa,
            sys_ckpt: None,
            turn_ckpt: None,
        }
    }

    pub(super) fn save_checkpoint(&mut self, gpu: Option<&InferGpuEngine>, is_sys: bool) {
        let slot = if is_sys { &mut self.sys_ckpt } else { &mut self.turn_ckpt };
        if slot.is_none() {
            let mut recr_gpu = Vec::with_capacity(self.recr.len());
            if let Some(eng) = gpu {
                for r_opt in &self.recr {
                    if let Some(r) = r_opt
                        && let (Some(ch), Some(ss)) = (&r.conv_hist_gpu, &r.ssm_state_gpu)
                    {
                        recr_gpu.push(Some((
                            eng.create_rw_buffer("nemo_ckpt_ch", ch.size()),
                            eng.create_rw_buffer("nemo_ckpt_ss", ss.size()),
                        )));
                    } else {
                        recr_gpu.push(None);
                    }
                }
            } else {
                recr_gpu.resize_with(self.recr.len(), || None);
            }
            *slot = Some(NemoStateSnapshot {
                tokens: Vec::new(),
                kv_len: 0,
                recr_cpu: vec![None; self.recr.len()],
                recr_gpu,
            });
        }
        let snap = slot.as_mut().unwrap();
        snap.tokens = self.tokens.clone();
        snap.kv_len = self.kv_len;
        if let Some(eng) = gpu {
            let mut enc = eng.create_encoder();
            for (r_opt, d_opt) in self.recr.iter().zip(&snap.recr_gpu) {
                if let (Some(r), Some((dch, dss))) = (r_opt.as_ref(), d_opt.as_ref())
                    && let (Some(sch), Some(sss)) = (&r.conv_hist_gpu, &r.ssm_state_gpu)
                {
                    enc.copy_buffer_to_buffer(sch, 0, dch, 0, sch.size());
                    enc.copy_buffer_to_buffer(sss, 0, dss, 0, sss.size());
                }
            }
            eng.submit_only(enc);
        } else {
            for (idx, r_opt) in self.recr.iter().enumerate() {
                snap.recr_cpu[idx] = r_opt
                    .as_ref()
                    .map(|r| (r.conv_hist_cpu.clone(), r.ssm_state_cpu.clone()));
            }
        }
    }

    pub(super) fn restore_checkpoint(&mut self, gpu: Option<&InferGpuEngine>, is_sys: bool, kv_stride: usize, idx_stride: usize) {
        let Some(snap) = (if is_sys { self.sys_ckpt.take() } else { self.turn_ckpt.take() }) else {
            return;
        };
        self.tokens = snap.tokens.clone();
        self.kv_len = snap.kv_len;
        self.miss_cooldown = 0;
        if let Some(eng) = gpu {
            let mut enc = eng.create_encoder();
            for (r_opt, s_opt) in self.recr.iter().zip(&snap.recr_gpu) {
                if let (Some(r), Some((sch, sss))) = (r_opt.as_ref(), s_opt.as_ref())
                    && let (Some(dch), Some(dss)) = (&r.conv_hist_gpu, &r.ssm_state_gpu)
                {
                    enc.copy_buffer_to_buffer(sch, 0, dch, 0, sch.size());
                    enc.copy_buffer_to_buffer(sss, 0, dss, 0, sss.size());
                }
            }
            eng.submit_only(enc);
        } else {
            for (r_opt, s_opt) in self.recr.iter_mut().zip(&snap.recr_cpu) {
                if let (Some(dst), Some((sch, sss))) = (r_opt.as_mut(), s_opt.as_ref()) {
                    dst.conv_hist_cpu.clone_from(sch);
                    dst.ssm_state_cpu.clone_from(sss);
                }
            }
        }
        for m in self.mqa.iter_mut().flatten() {
            if let Some(g) = &mut m.gpu_kv {
                g.len_tokens = snap.kv_len;
            }
            m.k_cache_cpu.truncate(snap.kv_len * kv_stride);
            m.v_cache_cpu.truncate(snap.kv_len * kv_stride);
            m.idx_k_cache_cpu.truncate(snap.kv_len * idx_stride);
        }
        if is_sys {
            self.sys_ckpt = Some(snap);
        } else {
            self.turn_ckpt = Some(snap);
        }
    }

    pub(super) fn restore_recr_snap_and_kv(
        &mut self,
        eng: &InferGpuEngine,
        kv_len: usize,
        tok_len: usize,
    ) {
        self.tokens.truncate(tok_len);
        self.kv_len = kv_len;
        let mut enc = eng.create_encoder();
        for rs in self.recr.iter().flatten() {
            if let (Some(sch), Some(dch), Some(sss), Some(dss)) = (
                rs.snap_conv_hist.as_ref(),
                rs.conv_hist_gpu.as_ref(),
                rs.snap_ssm_state.as_ref(),
                rs.ssm_state_gpu.as_ref(),
            ) {
                enc.copy_buffer_to_buffer(sch, 0, dch, 0, sch.size());
                enc.copy_buffer_to_buffer(sss, 0, dss, 0, sss.size());
            }
        }
        eng.submit_only(enc);
        for m in self.mqa.iter_mut().flatten() {
            if let Some(g) = &mut m.gpu_kv {
                g.len_tokens = kv_len;
            }
        }
    }

    pub(super) fn reset(&mut self, gpu: Option<&InferGpuEngine>) {
        self.tokens.clear();
        self.kv_len = 0;
        self.miss_cooldown = 0;
        if let Some(eng) = gpu {
            let mut enc = eng.create_encoder();
            for r in self.recr.iter_mut().flatten() {
                if let Some(b) = &r.conv_hist_gpu {
                    enc.clear_buffer(b, 0, None);
                }
                if let Some(b) = &r.ssm_state_gpu {
                    enc.clear_buffer(b, 0, None);
                }
            }
            eng.submit_only(enc);
        }
        for r in self.recr.iter_mut().flatten() {
            r.conv_hist_cpu.fill(0.0);
            r.ssm_state_cpu.fill(0.0);
        }
        for m in self.mqa.iter_mut().flatten() {
            m.k_cache_cpu.clear();
            m.v_cache_cpu.clear();
            m.idx_k_cache_cpu.clear();
            if let Some(g) = &mut m.gpu_kv {
                g.len_tokens = 0;
            }
        }
    }
}

/// Persistent GPU scratch buffers & uniform descriptors for `NemochonkModel`.
pub(super) struct NemoGpuRuntime {
    pub(super) max_m: usize,
    pub(super) streams_buf: wgpu::Buffer,
    pub(super) norm_a_buf: wgpu::Buffer,
    pub(super) norm_b_buf: wgpu::Buffer,
    pub(super) qkvg_buf: wgpu::Buffer,
    pub(super) qkv_silu_buf: wgpu::Buffer,
    pub(super) ab_buf: wgpu::Buffer,
    pub(super) o_raw_buf: wgpu::Buffer,
    pub(super) attn_out_buf: wgpu::Buffer,
    pub(super) q_mqa_buf: wgpu::Buffer,
    pub(super) k_mqa_buf: wgpu::Buffer,
    pub(super) v_mqa_buf: wgpu::Buffer,
    pub(super) splitk_buf: wgpu::Buffer,
    pub(super) ffn_h_buf: wgpu::Buffer,
    pub(super) ffn_act_buf: wgpu::Buffer,
    pub(super) router_buf: wgpu::Buffer,
    pub(super) latent_in_buf: wgpu::Buffer,
    pub(super) shexp_out_buf: wgpu::Buffer,
    pub(super) moe_slot_up_buf: wgpu::Buffer,
    pub(super) moe_slot_down_buf: wgpu::Buffer,
    pub(super) moe_grp_hdr_up_buf: wgpu::Buffer,
    pub(super) moe_grp_tok_up_buf: wgpu::Buffer,
    pub(super) moe_grp_hdr_dn_buf: wgpu::Buffer,
    pub(super) moe_grp_tok_dn_buf: wgpu::Buffer,
    pub(super) moe_w_buf: wgpu::Buffer,
    pub(super) miss_flag_buf: wgpu::Buffer,
    pub(super) moe_act_buf: wgpu::Buffer,
    pub(super) moe_down_buf: wgpu::Buffer,
    pub(super) moe_normed_buf: wgpu::Buffer,
    pub(super) latent_out_buf: wgpu::Buffer,
    pub(super) idx_k_raw_buf: wgpu::Buffer,
    pub(super) idx_k_tmp_buf: wgpu::Buffer,
    pub(super) idx_q_ln_buf: wgpu::Buffer,
    pub(super) idx_qb_buf: wgpu::Buffer,
    pub(super) idx_w_buf: wgpu::Buffer,
    pub(super) idx_scores_buf: wgpu::Buffer,
    pub(super) idx_scores_cap: usize,
    pub(super) idx_scores_epoch: u64,
    pub(super) idx_top_buf: wgpu::Buffer,
    pub(super) logits_buf: wgpu::Buffer,
    pub(super) logits_batch_buf: wgpu::Buffer,
    pub(super) argmax_v_buf: wgpu::Buffer,
    pub(super) argmax_i_buf: wgpu::Buffer,
    pub(super) staging_buf: wgpu::Buffer,
    pub(super) staging_bytes: u64,
    // Uniforms updated cleanly per chunk/step:
    pub(super) u_hc_read: wgpu::Buffer,
    pub(super) u_hc_write_single: wgpu::Buffer,
    pub(super) u_hc_write_dual: wgpu::Buffer,
    pub(super) u_conv_dims: wgpu::Buffer,
    pub(super) u_gdp_dims: wgpu::Buffer,
    pub(super) u_kv_append: wgpu::Buffer,
    pub(super) u_mqa_attn: wgpu::Buffer,
    pub(super) u_mqa_batch: wgpu::Buffer,
    pub(super) u_relu_dense: wgpu::Buffer,
    pub(super) u_relu_shexp: wgpu::Buffer,
    pub(super) u_moe_up: wgpu::Buffer,
    pub(super) u_moe_down: wgpu::Buffer,
    pub(super) u_moe_sumnorm: wgpu::Buffer,
    pub(super) u_ln_idx_k: wgpu::Buffer,
    pub(super) u_ln_idx_q: wgpu::Buffer,
    pub(super) u_idx_score: wgpu::Buffer,
    pub(super) u_sparse_attn: wgpu::Buffer,
    pub(super) u_batch_m: wgpu::Buffer,
    pub(super) u_argmax_p1: wgpu::Buffer,
    // Common GEMV/GEMM dim uniforms (all cols are multiples of 32 for Q8_0/F32):
    pub(super) ud_qkvg: wgpu::Buffer,
    pub(super) ud_ab: wgpu::Buffer,
    pub(super) ud_recr_o: wgpu::Buffer,
    pub(super) ud_mqa_q: wgpu::Buffer,
    pub(super) ud_mqa_kv: wgpu::Buffer,
    pub(super) ud_mqa_o: wgpu::Buffer,
    pub(super) ud_idx_k: wgpu::Buffer,
    pub(super) ud_idx_qb: wgpu::Buffer,
    pub(super) ud_idx_proj: wgpu::Buffer,
    pub(super) ud_dense_up: wgpu::Buffer,
    pub(super) ud_dense_down: wgpu::Buffer,
    pub(super) ud_router: wgpu::Buffer,
    pub(super) ud_lat_down: wgpu::Buffer,
    pub(super) ud_lat_up: wgpu::Buffer,
    pub(super) ud_sh_up: wgpu::Buffer,
    pub(super) ud_sh_down: wgpu::Buffer,
    pub(super) ud_output: wgpu::Buffer,
    pub(super) bg_cache: Option<NemoBgsCache>,
}

impl NemoGpuRuntime {
    pub(super) fn new(eng: &InferGpuEngine, cfg: &NemochonkConfig, max_m: usize) -> Self {
        let d = cfg.emb_dim;
        let hv = cfg.ssm_d_inner;
        let n_qkv = cfg.ssm_n_group * (cfg.ssm_d_state + cfg.ssm_householder * (cfg.ssm_d_state + hv / cfg.ssm_n_group));
        let qkvg_w = n_qkv + hv;
        let ab_w = cfg.ssm_n_group * (1 + cfg.ssm_householder);
        let dense_ff = cfg.n_ff_arr.iter().copied().max().unwrap_or(12288).max(1);
        let exp_ff = cfg.n_ff_exp_arr.iter().copied().max().unwrap_or(4096).max(1);
        let lat = cfg.moe_latent_size;
        let tk = cfg.n_expert_used;
        let max_tasks = max_m * tk;
        let mqa_q_w = cfg.n_heads * cfg.head_dim;

        let mk_rw = |label: &str, f_elems: usize| -> wgpu::Buffer {
            eng.create_rw_buffer(label, (f_elems * 4) as u64)
        };
        let mk_gemv_u_pad = |label: &str, rows: usize, k: usize, blk: usize, pad: u32| -> wgpu::Buffer {
            let u = crate::wgsl_compute::UniformDims {
                a: rows as u32,
                b: k as u32,
                c: (k / blk) as u32,
                pad,
            };
            eng.create_uniform_bytes(label, bytemuck::bytes_of(&u))
        };
        let mk_gemv_u = |label: &str, rows: usize, k: usize, blk: usize| -> wgpu::Buffer {
            mk_gemv_u_pad(label, rows, k, blk, 0)
        };

        let idx_hd = cfg.indexer_head_size;
        let idx_nh = cfg.indexer_n_head;
        let idx_qb_w = idx_nh * idx_hd;
        let idx_scores_cap = max_m * 8192;
        let stg_bytes = ((cfg.vocab_size * 4).max(max_m * cfg.n_experts * 4).max(4096)) as u64;

        Self {
            max_m,
            streams_buf: mk_rw("nemo_streams", max_m * cfg.hc * d),
            norm_a_buf: mk_rw("nemo_norm_a", max_m * d),
            norm_b_buf: mk_rw("nemo_norm_b", max_m * d),
            qkvg_buf: mk_rw("nemo_qkvg", max_m * qkvg_w),
            qkv_silu_buf: mk_rw("nemo_qkv_silu", max_m * n_qkv),
            ab_buf: mk_rw("nemo_ab", max_m * ab_w),
            o_raw_buf: mk_rw("nemo_oraw", max_m * hv),
            attn_out_buf: mk_rw("nemo_attn_out", max_m * d),
            q_mqa_buf: mk_rw("nemo_q_mqa", max_m * mqa_q_w),
            k_mqa_buf: mk_rw("nemo_k_mqa", max_m * cfg.head_dim),
            v_mqa_buf: mk_rw("nemo_v_mqa", max_m * cfg.head_dim),
            splitk_buf: mk_rw("nemo_splitk", 32 * cfg.n_heads * (2 + cfg.head_dim)),
            ffn_h_buf: mk_rw("nemo_ffn_h", max_m * dense_ff),
            ffn_act_buf: mk_rw("nemo_ffn_act", max_m * dense_ff),
            router_buf: mk_rw("nemo_router", max_m * cfg.n_experts),
            latent_in_buf: mk_rw("nemo_lat_in", max_m * lat),
            shexp_out_buf: mk_rw("nemo_sh_out", max_m * d),
            moe_slot_up_buf: mk_rw("nemo_moe_su", max_tasks * 4),
            moe_slot_down_buf: mk_rw("nemo_moe_sd", max_tasks * 4),
            moe_grp_hdr_up_buf: mk_rw("nemo_mgh_u", max_tasks * 4),
            moe_grp_tok_up_buf: mk_rw("nemo_mgt_u", max_tasks * 16),
            moe_grp_hdr_dn_buf: mk_rw("nemo_mgh_d", max_tasks * 4),
            moe_grp_tok_dn_buf: mk_rw("nemo_mgt_d", max_tasks * 16),
            moe_w_buf: mk_rw("nemo_moe_w", max_tasks),
            miss_flag_buf: mk_rw("nemo_miss_f", 16),
            moe_act_buf: mk_rw("nemo_moe_act", max_tasks * exp_ff),
            moe_down_buf: mk_rw("nemo_moe_down", max_tasks * lat),
            moe_normed_buf: mk_rw("nemo_moe_normed", max_m * lat),
            latent_out_buf: mk_rw("nemo_lat_out", max_m * d),
            idx_k_raw_buf: mk_rw("nemo_ik_raw", max_m * idx_hd),
            idx_k_tmp_buf: mk_rw("nemo_ik_tmp", max_m * idx_hd),
            idx_q_ln_buf: mk_rw("nemo_iq_ln", max_m * d),
            idx_qb_buf: mk_rw("nemo_iqb", max_m * idx_qb_w),
            idx_w_buf: mk_rw("nemo_iw", max_m * idx_nh),
            idx_scores_buf: mk_rw("nemo_iscores", idx_scores_cap),
            idx_scores_cap,
            idx_scores_epoch: 0,
            idx_top_buf: mk_rw("nemo_itop", max_m * cfg.indexer_top_k),
            logits_buf: mk_rw("nemo_logits", cfg.vocab_size),
            logits_batch_buf: mk_rw("nemo_logits_batch", SPEC_MAX_M * cfg.vocab_size),
            argmax_v_buf: mk_rw("nemo_am_v", 256),
            argmax_i_buf: mk_rw("nemo_am_i", 256),
            staging_buf: eng.create_staging_buffer("nemo_staging", stg_bytes),
            staging_bytes: stg_bytes,
            u_hc_read: eng.create_uniform_bytes("nemo_uhc_r", bytemuck::bytes_of(&NemoHcDims { emb_dim: d as u32, hc: cfg.hc as u32, val_bits: cfg.rms_eps.to_bits(), m: 1 })),
            u_hc_write_single: eng.create_uniform_bytes("nemo_uhc_ws", bytemuck::bytes_of(&NemoHcDims { emb_dim: d as u32, hc: cfg.hc as u32, val_bits: 0, m: 1 })),
            u_hc_write_dual: eng.create_uniform_bytes("nemo_uhc_wd", bytemuck::bytes_of(&NemoHcDims { emb_dim: d as u32, hc: cfg.hc as u32, val_bits: 1, m: 1 })),
            u_conv_dims: eng.create_uniform_bytes("nemo_uconv", bytemuck::bytes_of(&NemoGdpDims { h: cfg.ssm_n_group as u32, d: cfg.ssm_n_group as u32, v: cfg.ssm_d_state as u32, r: (hv / cfg.ssm_n_group) as u32, n_qkv: n_qkv as u32, ab_stride: 0, eps_bits: 1, m: cfg.ssm_d_conv as u32 })),
            u_gdp_dims: eng.create_uniform_bytes("nemo_ugdp", bytemuck::bytes_of(&NemoGdpDims { h: cfg.ssm_n_group as u32, d: cfg.ssm_d_state as u32, v: (hv / cfg.ssm_n_group) as u32, r: cfg.ssm_householder as u32, n_qkv: n_qkv as u32, ab_stride: ab_w as u32, eps_bits: cfg.rms_eps.to_bits(), m: 1 })),
            u_kv_append: eng.create_uniform_bytes("nemo_ukv", bytemuck::bytes_of(&crate::wgsl_compute::UniformDims { a: cfg.head_dim as u32, b: 0, c: 1, pad: 0 })),
            u_mqa_attn: eng.create_uniform_bytes("nemo_umqa", bytemuck::bytes_of(&NemoFullAttnDims { n_heads: cfg.n_heads as u32, n_kv_heads: 1, head_dim: cfg.head_dim as u32, rope_dim: 0, pos: 0, kv_seq_len: 1, gated_q: 0, flags: 0, eps_bits: cfg.rms_eps.to_bits(), freq_base_bits: 0, _p0: 0, _p1: 0, _p2: 0, _p3: 0, _p4: 0, _p5: 0 })),
            u_mqa_batch: mk_rw("nemo_umqa_batch", max_m * 16),
            u_relu_dense: eng.create_uniform_bytes("nemo_urel_d", bytemuck::bytes_of(&crate::wgsl_compute::UniformDims { a: dense_ff as u32, b: cfg.relu_clamp.to_bits(), c: 0, pad: 0 })),
            u_relu_shexp: eng.create_uniform_bytes("nemo_urel_s", bytemuck::bytes_of(&crate::wgsl_compute::UniformDims { a: exp_ff as u32, b: cfg.relu_clamp.to_bits(), c: 0, pad: 0 })),
            u_moe_up: eng.create_uniform_bytes("nemo_umoe_u", bytemuck::bytes_of(&NemoGemvDims { rows: exp_ff as u32, k: lat as u32, blocks_per_row: (lat / 32) as u32, limit_bits: cfg.relu_clamp.to_bits() })),
            u_moe_down: eng.create_uniform_bytes("nemo_umoe_d", bytemuck::bytes_of(&NemoGemvDims { rows: lat as u32, k: exp_ff as u32, blocks_per_row: (exp_ff / 32) as u32, limit_bits: 0 })),
            u_moe_sumnorm: eng.create_uniform_bytes("nemo_usn", bytemuck::bytes_of(&crate::wgsl_compute::UniformDims { a: lat as u32, b: tk as u32, c: cfg.rms_eps.to_bits(), pad: 1 })),
            u_ln_idx_k: eng.create_uniform_bytes("nemo_ulnik", bytemuck::bytes_of(&crate::wgsl_compute::UniformDims { a: idx_hd as u32, b: cfg.ln_eps.to_bits(), c: 1, pad: 0 })),
            u_ln_idx_q: eng.create_uniform_bytes("nemo_ulniq", bytemuck::bytes_of(&crate::wgsl_compute::UniformDims { a: d as u32, b: cfg.ln_eps.to_bits(), c: 1, pad: 0 })),
            u_idx_score: eng.create_uniform_bytes("nemo_uidxsc", bytemuck::bytes_of(&NemoIndexerScoreDims { kv_len: 1, n_heads: idx_nh as u32, head_dim: idx_hd as u32, m: 1, pos_start: 0, w_scale_bits: (1.0f32 / (idx_qb_w as f32).sqrt()).to_bits(), _p0: 0, _p1: 0 })),
            u_sparse_attn: eng.create_uniform_bytes("nemo_usparse", bytemuck::bytes_of(&NemoSparseAttnDims { n_heads: cfg.n_heads as u32, n_kv_heads: 1, head_dim: cfg.head_dim as u32, top_k: cfg.indexer_top_k as u32, m: 1, scale_bits: (1.0f32 / (cfg.head_dim as f32).sqrt()).to_bits(), _p0: 0, _p1: 0 })),
            u_batch_m: eng.create_uniform_bytes("nemo_ubm", bytemuck::bytes_of(&crate::wgsl_compute::UniformDims { a: 1, b: 0, c: 0, pad: 0 })),
            u_argmax_p1: eng.create_uniform_bytes("nemo_uam1", bytemuck::bytes_of(&crate::wgsl_compute::UniformDims { a: cfg.vocab_size as u32, b: 0, c: 0, pad: 0 })),
            ud_qkvg: mk_gemv_u("ud_qkvg", qkvg_w, d, 32),
            ud_ab: mk_gemv_u("ud_ab", ab_w, d, 32),
            ud_recr_o: mk_gemv_u("ud_recr_o", d, hv, 32),
            ud_mqa_q: mk_gemv_u("ud_mqa_q", mqa_q_w, d, 32),
            ud_mqa_kv: mk_gemv_u("ud_mqa_kv", cfg.head_dim, d, 32),
            ud_mqa_o: mk_gemv_u("ud_mqa_o", d, mqa_q_w, 32),
            ud_idx_k: mk_gemv_u("ud_ik", idx_hd, d, 32),
            ud_idx_qb: mk_gemv_u("ud_iqb", idx_qb_w, d, 32),
            ud_idx_proj: mk_gemv_u("ud_ipr", idx_nh, d, 4),
            ud_dense_up: mk_gemv_u_pad("ud_dup", dense_ff, d, 32, cfg.relu_clamp.to_bits()),
            ud_dense_down: mk_gemv_u("ud_ddown", d, dense_ff, 32),
            ud_router: mk_gemv_u("ud_router", cfg.n_experts, d, 4),
            ud_lat_down: mk_gemv_u("ud_ld", lat, d, 32),
            ud_lat_up: mk_gemv_u("ud_lu", d, lat, 32),
            ud_sh_up: mk_gemv_u_pad("ud_su", exp_ff, d, 32, cfg.relu_clamp.to_bits()),
            ud_sh_down: mk_gemv_u("ud_sd", d, exp_ff, 32),
            ud_output: mk_gemv_u("ud_out", cfg.vocab_size, d, 32),
            bg_cache: None,
        }
    }

    pub(super) fn ensure_scores_and_staging(&mut self, eng: &InferGpuEngine, needed_scores_f32: usize) {
        if needed_scores_f32 > self.idx_scores_cap {
            let new_cap = needed_scores_f32.next_power_of_two();
            self.idx_scores_buf = eng.create_rw_buffer("nemo_iscores", (new_cap * 4) as u64);
            self.idx_scores_cap = new_cap;
            self.idx_scores_epoch += 1;
        }
        let needed_bytes = (needed_scores_f32 * 4) as u64;
        if needed_bytes > self.staging_bytes {
            self.staging_buf = eng.create_staging_buffer("nemo_staging", needed_bytes);
            self.staging_bytes = needed_bytes;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn ensure_bg_cache(
        &mut self,
        eng: &InferGpuEngine,
        cfg: &NemochonkConfig,
        layers: &[NemochonkLayer],
        st: &NemochonkState,
        slab: &NemoExpertSlab,
        hc_head_gpu: &wgpu::Buffer,
        output: &MatWeight,
    ) -> anyhow::Result<()> {
        let mk_pair = |w: &MatWeight, dims: &wgpu::Buffer, x: &wgpu::Buffer, y: &wgpu::Buffer| -> anyhow::Result<MatBgPair> {
            let wb = w.gpu.as_ref().expect("gpu weight");
            Ok(MatBgPair {
                m1: eng.bind_nemo_gemv_or_gemm(w.ty, dims, wb, x, y, None)?,
                batch: eng.bind_nemo_gemv_or_gemm(w.ty, dims, wb, x, y, Some(&self.u_batch_m))?,
            })
        };

        if let Some(cache) = &mut self.bg_cache {
            for (il, b_lyr) in cache.layers.iter_mut().enumerate() {
                if let (
                    NemoAttnBgs::Mqa {
                        kv_epoch,
                        scores_epoch,
                        kv_append,
                        idx_score,
                        gqa_m1,
                        splitk1,
                        splitk2,
                        gqa_batch,
                        sparse_attn,
                        ..
                    },
                    Some(ms),
                ) = (&mut b_lyr.attn, st.mqa[il].as_ref())
                    && let Some(gk) = &ms.gpu_kv
                    && let Some(ik_buf) = &ms.idx_k_gpu
                {
                    if *kv_epoch != gk.kv_epoch {
                        *kv_append = eng.bind_nemo_kv_append(&self.u_kv_append, &self.k_mqa_buf, &self.v_mqa_buf, &gk.k_buf, &gk.v_buf);
                        *gqa_m1 = eng.bind_nemo_mqa_gqa(false, &self.u_mqa_attn, &self.q_mqa_buf, &gk.k_buf, &gk.v_buf, &self.ffn_h_buf);
                        let (s1, s2) = eng.bind_nemo_mqa_splitk(&self.u_mqa_attn, &self.q_mqa_buf, &gk.k_buf, &gk.v_buf, &self.splitk_buf, &self.ffn_h_buf);
                        *splitk1 = s1;
                        *splitk2 = s2;
                        *gqa_batch = eng.bind_nemo_mqa_gqa(true, &self.u_mqa_batch, &self.q_mqa_buf, &gk.k_buf, &gk.v_buf, &self.ffn_h_buf);
                        *sparse_attn = eng.bind_nemo_mqa_sparse_attn(&self.u_sparse_attn, &self.q_mqa_buf, &gk.k_buf, &gk.v_buf, &self.idx_top_buf, &self.ffn_h_buf);
                        *idx_score = eng.bind_nemo_indexer_score(&self.u_idx_score, &self.idx_qb_buf, ik_buf, &self.idx_w_buf, &self.idx_scores_buf);
                        *kv_epoch = gk.kv_epoch;
                        *scores_epoch = self.idx_scores_epoch;
                    } else if *scores_epoch != self.idx_scores_epoch {
                        *idx_score = eng.bind_nemo_indexer_score(&self.u_idx_score, &self.idx_qb_buf, ik_buf, &self.idx_w_buf, &self.idx_scores_buf);
                        *scores_epoch = self.idx_scores_epoch;
                    }
                }
            }
            return Ok(());
        }

        if let Some(NemoAttnWeights::Mqa { indexer, .. }) = layers.iter().find_map(|l| match &l.attn {
            m @ NemoAttnWeights::Mqa { .. } => Some(m),
            _ => None,
        }) {
            let sync_dim = |buf: &wgpu::Buffer, w: &MatWeight| -> anyhow::Result<()> {
                let blk = eng.pipe_and_block(w.ty)?.1;
                let u = crate::wgsl_compute::UniformDims {
                    a: w.rows as u32,
                    b: w.cols as u32,
                    c: (w.cols / blk) as u32,
                    pad: 0,
                };
                eng.queue_write(buf, 0, bytemuck::bytes_of(&u));
                Ok(())
            };
            sync_dim(&self.ud_idx_k, &indexer.attn_k)?;
            sync_dim(&self.ud_idx_qb, &indexer.attn_q_b)?;
            sync_dim(&self.ud_idx_proj, &indexer.proj)?;
        }

        let mut layer_bgs = Vec::with_capacity(layers.len());
        let mut moe_sum_norm_bufs = Vec::with_capacity(layers.len());
        for (il, lyr) in layers.iter().enumerate() {
            let hc_attn_read = eng.bind_nemo_hc_read(&self.u_hc_read, &self.streams_buf, lyr.hc_attn_read.gpu.as_ref().unwrap(), &self.norm_a_buf);
            let hc_attn_write = eng.bind_nemo_hc_write(&self.u_hc_write_single, &self.streams_buf, lyr.hc_attn_write.gpu.as_ref().unwrap(), &self.attn_out_buf, &self.attn_out_buf);
            let attn = match &lyr.attn {
                NemoAttnWeights::Recr { qkvg, ab, conv1d_gpu, gdp_meta_gpu, ssm_norm_gpu, wo, .. } => {
                    let rs = st.recr[il].as_ref().unwrap();
                    NemoAttnBgs::Recr {
                        qkvg: mk_pair(qkvg, &self.ud_qkvg, &self.norm_a_buf, &self.qkvg_buf)?,
                        ab: mk_pair(ab, &self.ud_ab, &self.norm_a_buf, &self.ab_buf)?,
                        conv_silu: eng.bind_nemo_conv_silu(&self.u_conv_dims, &self.qkvg_buf, conv1d_gpu.as_ref().unwrap(), rs.conv_hist_gpu.as_ref().unwrap(), &self.qkv_silu_buf),
                        gdp_step: eng.bind_nemo_gdp_step(&self.u_gdp_dims, &self.qkv_silu_buf, &self.ab_buf, gdp_meta_gpu.as_ref().unwrap(), rs.ssm_state_gpu.as_ref().unwrap(), &self.o_raw_buf),
                        gdp_norm_gate: eng.bind_nemo_gdp_norm_gate(&self.u_gdp_dims, &self.o_raw_buf, &self.qkvg_buf, ssm_norm_gpu.as_ref().unwrap(), &self.ffn_h_buf),
                        wo: mk_pair(wo, &self.ud_recr_o, &self.ffn_h_buf, &self.attn_out_buf)?,
                    }
                }
                NemoAttnWeights::Mqa { wq, wk, wv, wo, indexer } => {
                    let ms = st.mqa[il].as_ref().unwrap();
                    let gk = ms.gpu_kv.as_ref().unwrap();
                    let ik_buf = ms.idx_k_gpu.as_ref().unwrap();
                    let (splitk1, splitk2) = eng.bind_nemo_mqa_splitk(&self.u_mqa_attn, &self.q_mqa_buf, &gk.k_buf, &gk.v_buf, &self.splitk_buf, &self.ffn_h_buf);
                    NemoAttnBgs::Mqa {
                        kv_epoch: gk.kv_epoch,
                        scores_epoch: self.idx_scores_epoch,
                        wq: mk_pair(wq, &self.ud_mqa_q, &self.norm_a_buf, &self.q_mqa_buf)?,
                        wk: mk_pair(wk, &self.ud_mqa_kv, &self.norm_a_buf, &self.k_mqa_buf)?,
                        wv: mk_pair(wv, &self.ud_mqa_kv, &self.norm_a_buf, &self.v_mqa_buf)?,
                        kv_append: eng.bind_nemo_kv_append(&self.u_kv_append, &self.k_mqa_buf, &self.v_mqa_buf, &gk.k_buf, &gk.v_buf),
                        idx_k_proj: mk_pair(&indexer.attn_k, &self.ud_idx_k, &self.norm_a_buf, &self.idx_k_raw_buf)?,
                        idx_k_ln: eng.bind_nemo_layernorm(&self.u_ln_idx_k, &self.idx_k_raw_buf, indexer.k_norm_gpu.as_ref().unwrap(), &self.idx_k_tmp_buf),
                        idx_q_ln: eng.bind_nemo_layernorm(&self.u_ln_idx_q, &self.norm_a_buf, indexer.q_norm_gpu.as_ref().unwrap(), &self.idx_q_ln_buf),
                        idx_qb: mk_pair(&indexer.attn_q_b, &self.ud_idx_qb, &self.idx_q_ln_buf, &self.idx_qb_buf)?,
                        idx_proj: mk_pair(&indexer.proj, &self.ud_idx_proj, &self.norm_a_buf, &self.idx_w_buf)?,
                        idx_score: eng.bind_nemo_indexer_score(&self.u_idx_score, &self.idx_qb_buf, ik_buf, &self.idx_w_buf, &self.idx_scores_buf),
                        gqa_m1: eng.bind_nemo_mqa_gqa(false, &self.u_mqa_attn, &self.q_mqa_buf, &gk.k_buf, &gk.v_buf, &self.ffn_h_buf),
                        splitk1,
                        splitk2,
                        gqa_batch: eng.bind_nemo_mqa_gqa(true, &self.u_mqa_batch, &self.q_mqa_buf, &gk.k_buf, &gk.v_buf, &self.ffn_h_buf),
                        sparse_attn: eng.bind_nemo_mqa_sparse_attn(&self.u_sparse_attn, &self.q_mqa_buf, &gk.k_buf, &gk.v_buf, &self.idx_top_buf, &self.ffn_h_buf),
                        wo: mk_pair(wo, &self.ud_mqa_o, &self.ffn_h_buf, &self.attn_out_buf)?,
                    }
                }
            };
            let (ffn, sn_bg) = match &lyr.ffn {
                NemoFfnWeights::None => (NemoFfnBgs::None, None),
                NemoFfnWeights::Dense(d_w) => (
                    NemoFfnBgs::Dense {
                        hc_read: eng.bind_nemo_hc_read(&self.u_hc_read, &self.streams_buf, d_w.hc_read.gpu.as_ref().unwrap(), &self.norm_a_buf),
                        up: mk_pair(&d_w.up, &self.ud_dense_up, &self.norm_a_buf, &self.ffn_h_buf)?,
                        up_fused: (d_w.up.ty == GgmlType::Q8_0).then(|| {
                            eng.bind_nemo_gemv_q8_relu_sqr(&self.ud_dense_up, d_w.up.gpu.as_ref().unwrap(), &self.norm_a_buf, &self.ffn_act_buf)
                        }),
                        relu: eng.bind_nemo_relu_clamp_sqr(&self.u_relu_dense, &self.ffn_h_buf, &self.ffn_act_buf),
                        down: mk_pair(&d_w.down, &self.ud_dense_down, &self.ffn_act_buf, &self.norm_b_buf)?,
                        hc_write: eng.bind_nemo_hc_write(&self.u_hc_write_single, &self.streams_buf, d_w.hc_write.gpu.as_ref().unwrap(), &self.norm_b_buf, &self.norm_b_buf),
                    },
                    None,
                ),
                NemoFfnWeights::Moe(m_w) => (
                    NemoFfnBgs::Moe(Box::new(NemoMoeBgs {
                        hc_moe_read: eng.bind_nemo_hc_read(&self.u_hc_read, &self.streams_buf, m_w.hc_moe_read.gpu.as_ref().unwrap(), &self.norm_a_buf),
                        gate: mk_pair(&m_w.gate_inp, &self.ud_router, &self.norm_a_buf, &self.router_buf)?,
                        lat_down: mk_pair(&m_w.latent_down, &self.ud_lat_down, &self.norm_a_buf, &self.latent_in_buf)?,
                        hc_read: eng.bind_nemo_hc_read(&self.u_hc_read, &self.streams_buf, m_w.hc_read.gpu.as_ref().unwrap(), &self.norm_b_buf),
                        up_shexp: mk_pair(&m_w.up_shexp, &self.ud_sh_up, &self.norm_b_buf, &self.ffn_h_buf)?,
                        up_shexp_fused: (m_w.up_shexp.ty == GgmlType::Q8_0).then(|| {
                            eng.bind_nemo_gemv_q8_relu_sqr(&self.ud_sh_up, m_w.up_shexp.gpu.as_ref().unwrap(), &self.norm_b_buf, &self.ffn_act_buf)
                        }),
                        sh_relu: eng.bind_nemo_relu_clamp_sqr(&self.u_relu_shexp, &self.ffn_h_buf, &self.ffn_act_buf),
                        down_shexp: mk_pair(&m_w.down_shexp, &self.ud_sh_down, &self.ffn_act_buf, &self.shexp_out_buf)?,
                        route_lut: m_w.exp_probs_gpu.as_ref().map(|eb| {
                            let route_flags = (u32::from(cfg.router_bias_on_logits))
                                | (u32::from(cfg.expert_weights_norm) << 1);
                            let u_r = eng.create_uniform_bytes(
                                "nemo_umr",
                                bytemuck::bytes_of(&NemoMoeRouteDims {
                                    n_experts: cfg.n_experts as u32,
                                    top_k: cfg.n_expert_used as u32,
                                    exp_ff: cfg.n_ff_exp_arr[il] as u32,
                                    lat: cfg.moe_latent_size as u32,
                                    layer_idx: il as u32,
                                    flags: route_flags,
                                    scale_bits: cfg.expert_weights_scale.to_bits(),
                                    _pad: 0,
                                }),
                            );
                            eng.bind_nemo_moe_route_lut(
                                &u_r,
                                &self.router_buf,
                                eb,
                                &slab.slot_lut_buf,
                                &self.moe_slot_up_buf,
                                &self.moe_slot_down_buf,
                                &self.moe_w_buf,
                                &self.miss_flag_buf,
                            )
                        }),
                        lat_up: mk_pair(&m_w.latent_up, &self.ud_lat_up, &self.moe_normed_buf, &self.latent_out_buf)?,
                        hc_write: eng.bind_nemo_hc_write(&self.u_hc_write_dual, &self.streams_buf, m_w.hc_write.gpu.as_ref().unwrap(), &self.latent_out_buf, &self.shexp_out_buf),
                    })),
                    Some(eng.bind_nemo_moe_sum_norm(&self.u_moe_sumnorm, &self.moe_down_buf, &self.moe_w_buf, m_w.routed_norm_gpu.as_ref().unwrap(), &self.moe_normed_buf)),
                ),
            };
            layer_bgs.push(NemoLayerBgs { hc_attn_read, hc_attn_write, attn, ffn });
            moe_sum_norm_bufs.push(sn_bg);
        }

        let moe_up_g0 = eng.bind_nemo_moe_mxfp4_g0(true, &self.u_moe_up, &self.latent_in_buf, &self.moe_act_buf, &self.moe_slot_up_buf);
        let moe_dn_g0 = eng.bind_nemo_moe_mxfp4_g0(false, &self.u_moe_down, &self.moe_act_buf, &self.moe_down_buf, &self.moe_slot_down_buf);
        let moe_gemm_up_g0 = eng.bind_nemo_moe_mxfp4_gemm_g0(true, &self.u_moe_up, &self.latent_in_buf, &self.moe_act_buf, &self.moe_grp_hdr_up_buf, &self.moe_grp_tok_up_buf);
        let moe_gemm_dn_g0 = eng.bind_nemo_moe_mxfp4_gemm_g0(false, &self.u_moe_down, &self.moe_act_buf, &self.moe_down_buf, &self.moe_grp_hdr_dn_buf, &self.moe_grp_tok_dn_buf);
        let head_hc_read = eng.bind_nemo_hc_read(&self.u_hc_read, &self.streams_buf, hc_head_gpu, &self.norm_a_buf);
        let out_w = output.gpu.as_ref().expect("gpu output weight");
        let output_from_a = eng.bind_nemo_gemv_or_gemm(output.ty, &self.ud_output, out_w, &self.norm_a_buf, &self.logits_buf, None)?;
        let output_from_a_batch = eng.bind_nemo_gemv_or_gemm(output.ty, &self.ud_output, out_w, &self.norm_a_buf, &self.logits_batch_buf, Some(&self.u_batch_m))?;
        let output_from_b = eng.bind_nemo_gemv_or_gemm(output.ty, &self.ud_output, out_w, &self.norm_b_buf, &self.logits_buf, None)?;
        let (argmax_p1, argmax_p2) = eng.bind_nemo_argmax(&self.u_argmax_p1, &self.logits_buf, &self.argmax_v_buf, &self.argmax_i_buf);

        self.bg_cache = Some(NemoBgsCache {
            layers: layer_bgs,
            moe_up_g0,
            moe_dn_g0,
            moe_gemm_up_g0,
            moe_gemm_dn_g0,
            moe_sum_norm_bufs,
            head_hc_read,
            output_from_a,
            output_from_a_batch,
            output_from_b,
            argmax_p1,
            argmax_p2,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nemochonk_prefix_checkpoint_restores_recr_and_mqa_len() {
        let cfg = NemochonkConfig {
            arch: "nemochonk".into(),
            n_layers: 2,
            emb_dim: 64,
            vocab_size: 128,
            hc: 3,
            n_heads: 4,
            n_kv_heads_arr: vec![0, 1],
            head_dim: 16,
            rms_eps: 1e-5,
            ln_eps: 1e-6,
            is_recr: vec![true, false],
            n_ff_arr: vec![0, 0],
            n_ff_exp_arr: vec![0, 0],
            ssm_d_conv: 4,
            ssm_n_group: 2,
            ssm_d_state: 8,
            ssm_d_inner: 32,
            ssm_householder: 3,
            ssm_decay_min: None,
            n_experts: 4,
            n_expert_used: 2,
            moe_latent_size: 16,
            expert_weights_scale: 1.0,
            expert_weights_norm: true,
            router_bias_on_logits: false,
            relu_clamp: 16.0,
            indexer_n_head: 2,
            indexer_head_size: 8,
            indexer_top_k: 4,
            eos_token_id: 2,
            bos_token_id: 1,
        };
        let mut st = NemochonkState::new(&cfg, None);
        st.tokens = vec![1, 10, 20, 30];
        st.kv_len = 4;
        st.recr[0].as_mut().unwrap().ssm_state_cpu.fill(3.5);
        st.recr[0].as_mut().unwrap().conv_hist_cpu.fill(-1.25);
        st.mqa[1].as_mut().unwrap().k_cache_cpu.resize(4 * 16, 2.0);
        st.mqa[1].as_mut().unwrap().v_cache_cpu.resize(4 * 16, 4.0);
        st.mqa[1].as_mut().unwrap().idx_k_cache_cpu.resize(4 * 8, 5.0);
        st.save_checkpoint(None, true);

        st.tokens.extend_from_slice(&[40, 50]);
        st.kv_len = 6;
        st.recr[0].as_mut().unwrap().ssm_state_cpu.fill(99.0);
        st.mqa[1].as_mut().unwrap().k_cache_cpu.resize(6 * 16, 8.0);
        st.mqa[1].as_mut().unwrap().v_cache_cpu.resize(6 * 16, 9.0);
        st.mqa[1].as_mut().unwrap().idx_k_cache_cpu.resize(6 * 8, 7.0);

        st.restore_checkpoint(None, true, cfg.head_dim, cfg.indexer_head_size);
        assert_eq!(st.tokens, vec![1, 10, 20, 30]);
        assert_eq!(st.kv_len, 4);
        assert_eq!(st.recr[0].as_ref().unwrap().ssm_state_cpu[0], 3.5);
        assert_eq!(st.recr[0].as_ref().unwrap().conv_hist_cpu[0], -1.25);
        assert_eq!(st.mqa[1].as_ref().unwrap().k_cache_cpu.len(), 4 * 16);
        assert_eq!(st.mqa[1].as_ref().unwrap().idx_k_cache_cpu.len(), 4 * 8);
    }
}
