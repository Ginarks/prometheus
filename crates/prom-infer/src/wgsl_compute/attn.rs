//! Gated Delta Net (GDN) & Full-Attention GQA GPU state/dispatch builders.

use std::collections::HashMap;
use std::num::NonZeroU64;

use anyhow::{Result, bail};

use super::*;

impl InferGpuEngine {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_gdn_uniforms(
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
    pub(super) fn record_gdn_proj_dispatches(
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
            let (qgx, qgy, qgz) = self.gemm_dispatch_xyz(w.qkv_gate_ty, qkvz_dim as u32, m as u32);
            pass.dispatch_workgroups(qgx, qgy, qgz);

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
            let (bgx, bgy, bgz) = self.gemm_dispatch_xyz(w.beta_alpha_ty, ba_dim as u32, m as u32);
            pass.dispatch_workgroups(bgx, bgy, bgz);
        }
        Ok(())
    }

    pub(super) fn record_gdn_step_dispatch(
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

    pub(super) fn record_gdn_out_dispatch(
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
            let (gx, gy, gz) = self.gemm_dispatch_xyz(w.ssm_out_ty, emb_dim as u32, m as u32);
            pass.dispatch_workgroups(gx, gy, gz);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_gdn_dispatches(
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


}
