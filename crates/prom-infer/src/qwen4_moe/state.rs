//! Qwen4 MoE recurrent GDN & FullAttn KV state and checkpoint snapshots.



use crate::wgsl_compute::{
    FullAttnGpuState, GdnGpuLayerState, InferGpuEngine,
};

use super::*;

pub(super) struct LayerRecurrentState {
    pub(super) conv_hist: Vec<f32>, // [(d_conv - 1), conv_channels]
    pub(super) ssm_state: Vec<f32>, // [H_v, S_v, S_k] (row-major within each head)
    pub(super) gpu_st: Option<GdnGpuLayerState>,
}

pub(super) struct LayerKvState {
    pub(super) k_cache: Vec<f32>,
    pub(super) v_cache: Vec<f32>,
    pub(super) gpu_st: Option<FullAttnGpuState>,
}

impl LayerKvState {
    pub(super) fn new(kv_stride: usize, gpu: Option<&InferGpuEngine>) -> Self {
        Self::new_with_cap(512, kv_stride, gpu)
    }

    pub(super) fn new_with_cap(cap: usize, kv_stride: usize, gpu: Option<&InferGpuEngine>) -> Self {
        Self {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            gpu_st: gpu.map(|eng| eng.new_full_attn_gpu_state(cap, kv_stride)),
        }
    }

    pub(super) fn empty_cpu() -> Self {
        Self {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            gpu_st: None,
        }
    }

    pub(super) fn token_len(&self, kv_stride: usize) -> usize {
        if let Some(gk) = &self.gpu_st {
            gk.len_tokens
        } else {
            self.k_cache.len() / kv_stride.max(1)
        }
    }

    pub(super) fn truncate_tokens(&mut self, tokens: usize, kv_stride: usize) {
        if let Some(gk) = &mut self.gpu_st {
            gk.len_tokens = tokens;
        }
        let target = tokens * kv_stride;
        self.k_cache.truncate(target);
        self.v_cache.truncate(target);
    }

    pub(super) fn clear(&mut self) {
        self.k_cache.clear();
        self.v_cache.clear();
        if let Some(gk) = &mut self.gpu_st {
            gk.len_tokens = 0;
        }
    }
}

pub(super) struct Qwen4StateSnapshot {
    pub(super) tokens: Vec<u32>,
    pub(super) rope_pos: usize,
    pub(super) recr_cpu: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    pub(super) recr_gpu: Vec<Option<GdnGpuLayerState>>,
    pub(super) kv: Vec<Option<LayerKvState>>,
    pub(super) mtp_kv: LayerKvState,
    pub(super) ple_conv_hist: Vec<f32>,
    pub(super) last_res_hc: Vec<f32>,
}

pub(super) struct Qwen4MoeState {
    pub(super) tokens: Vec<u32>,
    pub(super) rope_pos: usize,
    pub(super) recr: Vec<Option<LayerRecurrentState>>,
    pub(super) kv: Vec<Option<LayerKvState>>,
    pub(super) mtp_kv: LayerKvState,
    pub(super) ple_conv_hist: Vec<f32>, // [(ple_conv_kernel - 1) * ple_ngram_size, hc * emb_dim]
    pub(super) last_res_hc: Vec<f32>,
    pub(super) sys_ckpt: Option<Qwen4StateSnapshot>,
    pub(super) turn_ckpt: Option<Qwen4StateSnapshot>,
    pub(super) spec_snaps: Vec<Qwen4StateSnapshot>,
}

impl Qwen4MoeState {
    pub(super) fn new(cfg: &Qwen4MoeConfig, gpu: Option<&InferGpuEngine>) -> Self {
        let conv_channels = 2 * cfg.ssm_n_group * cfg.ssm_d_state + cfg.ssm_d_inner;
        let conv_hist_len = cfg.ssm_d_conv.saturating_sub(1) * conv_channels;
        let ssm_len = cfg.ssm_dt_rank * cfg.ssm_d_state * cfg.ssm_d_state;
        let mut recr = Vec::with_capacity(cfg.n_layers);
        let mut kv = Vec::with_capacity(cfg.n_layers);
        let kv_stride = cfg.n_kv_heads * cfg.head_dim;
        for &r in &cfg.is_recr {
            if r {
                let gpu_st = gpu.map(|eng| eng.new_gdn_layer_state(conv_hist_len, ssm_len));
                let (conv_hist, ssm_state) = if gpu_st.is_some() {
                    (Vec::new(), Vec::new())
                } else {
                    (vec![0.0; conv_hist_len], vec![0.0; ssm_len])
                };
                recr.push(Some(LayerRecurrentState {
                    conv_hist,
                    ssm_state,
                    gpu_st,
                }));
                kv.push(None);
            } else {
                recr.push(None);
                kv.push(Some(LayerKvState::new_with_cap(4096, kv_stride, gpu)));
            }
        }
        let ple_hist_slots = cfg.ple_conv_kernel.saturating_sub(1) * cfg.ple_ngram_size;
        let ple_conv_hist = if cfg.has_ple {
            vec![0.0; ple_hist_slots * cfg.hc * cfg.emb_dim]
        } else {
            Vec::new()
        };
        Self {
            tokens: Vec::new(),
            rope_pos: 0,
            recr,
            kv,
            mtp_kv: LayerKvState::new_with_cap(256, kv_stride, gpu),
            ple_conv_hist,
            last_res_hc: Vec::new(),
            sys_ckpt: None,
            turn_ckpt: None,
            spec_snaps: Vec::new(),
        }
    }

    pub(super) fn reset(&mut self, gpu: Option<&InferGpuEngine>) {
        self.tokens.clear();
        self.rope_pos = 0;
        for r in self.recr.iter_mut().flatten() {
            r.conv_hist.fill(0.0);
            r.ssm_state.fill(0.0);
            if let (Some(eng), Some(gst)) = (gpu, r.gpu_st.as_ref()) {
                eng.zero_gdn_layer_state(gst);
            }
        }
        for k in self.kv.iter_mut().flatten() {
            k.clear();
        }
        self.mtp_kv.clear();
        self.ple_conv_hist.fill(0.0);
        self.last_res_hc.clear();
    }

    pub(super) fn alloc_snapshot_with_kv(&self, cfg: &Qwen4MoeConfig, gpu: Option<&InferGpuEngine>, with_kv: bool) -> Qwen4StateSnapshot {
        let conv_channels = 2 * cfg.ssm_n_group * cfg.ssm_d_state + cfg.ssm_d_inner;
        let conv_hist_len = cfg.ssm_d_conv.saturating_sub(1) * conv_channels;
        let ssm_len = cfg.ssm_dt_rank * cfg.ssm_d_state * cfg.ssm_d_state;
        let kv_stride = cfg.n_kv_heads * cfg.head_dim;
        let recr_gpu = self
            .recr
            .iter()
            .map(|opt| opt.as_ref().and_then(|_| gpu.map(|eng| eng.new_gdn_layer_state(conv_hist_len, ssm_len))))
            .collect();
        let kv = if with_kv {
            self.kv
                .iter()
                .map(|opt| opt.as_ref().map(|_| LayerKvState::new(kv_stride, gpu)))
                .collect()
        } else {
            (0..self.kv.len()).map(|_| None).collect()
        };
        let mtp_kv = if with_kv {
            LayerKvState::new(kv_stride, gpu)
        } else {
            LayerKvState::empty_cpu()
        };
        Qwen4StateSnapshot {
            tokens: Vec::new(),
            rope_pos: 0,
            recr_cpu: vec![None; self.recr.len()],
            recr_gpu,
            kv,
            mtp_kv,
            ple_conv_hist: Vec::new(),
            last_res_hc: Vec::new(),
        }
    }

    pub(super) fn alloc_snapshot(&self, cfg: &Qwen4MoeConfig, gpu: Option<&InferGpuEngine>) -> Qwen4StateSnapshot {
        self.alloc_snapshot_with_kv(cfg, gpu, false)
    }

    pub(super) fn save_checkpoint(&self, cfg: &Qwen4MoeConfig, gpu: Option<&InferGpuEngine>, dst: &mut Option<Qwen4StateSnapshot>) {
        let snap = dst.get_or_insert_with(|| self.alloc_snapshot_with_kv(cfg, gpu, true));

        snap.tokens = self.tokens.clone();
        snap.rope_pos = self.rope_pos;
        snap.ple_conv_hist = self.ple_conv_hist.clone();
        snap.last_res_hc = self.last_res_hc.clone();
        if let Some(eng) = gpu {
            let gdn_pairs: Vec<(&GdnGpuLayerState, &GdnGpuLayerState)> = self
                .recr
                .iter()
                .zip(&snap.recr_gpu)
                .filter_map(|(s, d)| match (s.as_ref().and_then(|r| r.gpu_st.as_ref()), d.as_ref()) {
                    (Some(sg), Some(dg)) => Some((sg, dg)),
                    _ => None,
                })
                .collect();
            eng.copy_gdn_states(&gdn_pairs);
            let mut kv_pairs: Vec<(&FullAttnGpuState, &mut FullAttnGpuState)> = self
                .kv
                .iter()
                .zip(&mut snap.kv)
                .filter_map(|(s, d)| match (s.as_ref().and_then(|r| r.gpu_st.as_ref()), d.as_mut().and_then(|r| r.gpu_st.as_mut())) {
                    (Some(sg), Some(dg)) => Some((sg, dg)),
                    _ => None,
                })
                .collect();
            if let (Some(sg), Some(dg)) = (self.mtp_kv.gpu_st.as_ref(), snap.mtp_kv.gpu_st.as_mut()) {
                kv_pairs.push((sg, dg));
            }
            eng.copy_full_attn_kv_states(&mut kv_pairs);
        } else {
            for (idx, r_opt) in self.recr.iter().enumerate() {
                snap.recr_cpu[idx] = r_opt
                    .as_ref()
                    .map(|r| (r.conv_hist.clone(), r.ssm_state.clone()));
            }
            for (d_opt, s_opt) in snap.kv.iter_mut().zip(&self.kv) {
                if let (Some(d), Some(s)) = (d_opt.as_mut(), s_opt.as_ref()) {
                    d.k_cache.clone_from(&s.k_cache);
                    d.v_cache.clone_from(&s.v_cache);
                }
            }
            snap.mtp_kv.k_cache.clone_from(&self.mtp_kv.k_cache);
            snap.mtp_kv.v_cache.clone_from(&self.mtp_kv.v_cache);
        }
    }

    pub(super) fn restore_checkpoint(&mut self, gpu: Option<&InferGpuEngine>, src: &Qwen4StateSnapshot) {
        self.tokens = src.tokens.clone();
        self.rope_pos = src.rope_pos;
        self.ple_conv_hist = src.ple_conv_hist.clone();
        self.last_res_hc = src.last_res_hc.clone();
        if let Some(eng) = gpu {
            let gdn_pairs: Vec<(&GdnGpuLayerState, &GdnGpuLayerState)> = src
                .recr_gpu
                .iter()
                .zip(&self.recr)
                .filter_map(|(s, d)| match (s.as_ref(), d.as_ref().and_then(|r| r.gpu_st.as_ref())) {
                    (Some(sg), Some(dg)) => Some((sg, dg)),
                    _ => None,
                })
                .collect();
            eng.copy_gdn_states(&gdn_pairs);
            let mut kv_pairs: Vec<(&FullAttnGpuState, &mut FullAttnGpuState)> = src
                .kv
                .iter()
                .zip(&mut self.kv)
                .filter_map(|(s, d)| match (s.as_ref().and_then(|r| r.gpu_st.as_ref()), d.as_mut().and_then(|r| r.gpu_st.as_mut())) {
                    (Some(sg), Some(dg)) => Some((sg, dg)),
                    _ => None,
                })
                .collect();
            if let (Some(sg), Some(dg)) = (src.mtp_kv.gpu_st.as_ref(), self.mtp_kv.gpu_st.as_mut()) {
                kv_pairs.push((sg, dg));
            }
            eng.copy_full_attn_kv_states(&mut kv_pairs);
        } else {
            for (dst_opt, src_opt) in self.recr.iter_mut().zip(&src.recr_cpu) {
                if let (Some(dst), Some((ch, ss))) = (dst_opt.as_mut(), src_opt.as_ref()) {
                    dst.conv_hist.clone_from(ch);
                    dst.ssm_state.clone_from(ss);
                }
            }
            for (d_opt, s_opt) in self.kv.iter_mut().zip(&src.kv) {
                if let (Some(d), Some(s)) = (d_opt.as_mut(), s_opt.as_ref()) {
                    d.k_cache.clone_from(&s.k_cache);
                    d.v_cache.clone_from(&s.v_cache);
                }
            }
            self.mtp_kv.k_cache.clone_from(&src.mtp_kv.k_cache);
            self.mtp_kv.v_cache.clone_from(&src.mtp_kv.v_cache);
        }
    }

    pub(super) fn restore_gdn_and_kv_to(&mut self, gpu: Option<&InferGpuEngine>, snap: &Qwen4StateSnapshot, target_tokens: usize, kv_stride: usize) {
        let dropped = self.tokens.len().saturating_sub(target_tokens);
        self.tokens.truncate(target_tokens);
        self.rope_pos = self.rope_pos.saturating_sub(dropped);
        if snap.ple_conv_hist.len() == self.ple_conv_hist.len() {
            self.ple_conv_hist.clone_from(&snap.ple_conv_hist);
        }
        for k in self.kv.iter_mut().flatten() {
            k.truncate_tokens(target_tokens, kv_stride);
        }
        if let Some(eng) = gpu {
            let pairs: Vec<(&GdnGpuLayerState, &GdnGpuLayerState)> = snap
                .recr_gpu
                .iter()
                .zip(&self.recr)
                .filter_map(|(s, d)| match (s.as_ref(), d.as_ref().and_then(|r| r.gpu_st.as_ref())) {
                    (Some(sg), Some(dg)) => Some((sg, dg)),
                    _ => None,
                })
                .collect();
            eng.copy_gdn_states(&pairs);
        } else {
            for (dst_opt, src_opt) in self.recr.iter_mut().zip(&snap.recr_cpu) {
                if let (Some(dst), Some((ch, ss))) = (dst_opt.as_mut(), src_opt.as_ref()) {
                    dst.conv_hist.clone_from(ch);
                    dst.ssm_state.clone_from(ss);
                }
            }
        }
    }
}

