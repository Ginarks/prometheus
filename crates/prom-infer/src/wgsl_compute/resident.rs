//! Resident 3-bank token pass, HC head logits, and 4-byte GPU argmax.

use std::num::NonZeroU64;

use anyhow::{Result, bail};
use wgpu::util::DeviceExt;

use super::*;

impl InferGpuEngine {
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
    pub(super) fn record_linear_hc_step_body(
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
    pub(super) fn record_linear_hc_tail(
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
    pub(super) fn record_full_hc_step_body(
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
                let (gx, gy, gz) = self.gemm_dispatch_xyz(ty, r_u32, m as u32);
                pass.dispatch_workgroups(gx, gy, gz);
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
            let (gx, gy, gz) = self.gemm_dispatch_xyz(fw.o_ty, r_u32, m as u32);
            pass.dispatch_workgroups(gx, gy, gz);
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
    pub(super) fn record_hc_head_logits_body(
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
            let (gx, gy, gz) = self.gemm_dispatch_xyz(out_ty, r_u32, m as u32);
            pass.dispatch_workgroups(gx, gy, gz);
        }
        Ok(())
    }

    pub(super) fn record_argmax_body_row(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        sc: &mut HcGpuScratch,
        vocab_size: usize,
        row_idx: usize,
    ) {
        let p1_key = (0xA1u8, vocab_size, row_idx, sc.alloc_epoch);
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
                            offset: (row_idx * vocab_size * 4) as u64,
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
        let (lg, hx, toks) = self.execute_resident_token_pass_argmaxes(
            tok_hc_x,
            cfg,
            slab,
            layers,
            gdn_scratch,
            fsc,
            moe_sc,
            head_opt,
            argmax_only,
        )?;
        Ok((lg, hx, toks.into_iter().next()))
    }

    /// Like `execute_resident_token_pass_ex`, returning one GPU argmax token per row when `argmax_only` is set (`m >= 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_resident_token_pass_argmaxes(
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
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<u32>)> {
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
        let use_gpu_argmax = argmax_only
            && head_opt.is_some()
            && (m == 1 || (cfg.vocab_size * 4).is_multiple_of(min_align));
        let logits_bytes = if head_opt.is_some() { (m * cfg.vocab_size * 4) as u64 } else { 0 };
        let copy_logits_bytes = if use_gpu_argmax {
            0
        } else {
            logits_bytes
        };
        let copy_argmax_bytes = if use_gpu_argmax { (m * 4) as u64 } else { 0u64 };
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
                if m > 1
                    && let (Ok((_, g_blk)), Ok((_, u_blk))) =
                        (self.gemm_pipe_and_block(sg_ty), self.gemm_pipe_and_block(su_ty))
                {
                    moe_sc.batch_dims_cache.entry(m).or_insert_with(|| {
                        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("moe_batch_m"),
                            contents: bytemuck::bytes_of(&UniformDims { a: m as u32, b: 0, c: 0, pad: 0 }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        })
                    });
                    for blk in [g_blk, u_blk] {
                        moe_sc.gemv_dims_cache.entry((ffn_dim, emb_dim, blk)).or_insert_with(|| {
                            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("moe_gemv_dims"),
                                contents: bytemuck::bytes_of(&UniformDims {
                                    a: ffn_dim as u32,
                                    b: emb_dim as u32,
                                    c: (emb_dim / blk) as u32,
                                    pad: 0,
                                }),
                                usage: wgpu::BufferUsages::UNIFORM,
                            })
                        });
                    }
                    moe_sc.slab_gu_dims_cache.entry((m, ffn_dim, moe_sc.ffn_stride_f, 77)).or_insert_with(|| {
                        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("moe_shexp_swiglu_dims"),
                            contents: bytemuck::bytes_of(&UniformDims {
                                a: m as u32,
                                b: ffn_dim as u32,
                                c: moe_sc.ffn_stride_f as u32,
                                pad: 0,
                            }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        })
                    });
                }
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
                if m > 1
                    && let Ok((_, sd_gemm_blk)) = self.gemm_pipe_and_block(sd_ty)
                {
                    moe_sc.batch_dims_cache.entry(m).or_insert_with(|| {
                        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("moe_batch_m"),
                            contents: bytemuck::bytes_of(&UniformDims { a: m as u32, b: 0, c: 0, pad: 0 }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        })
                    });
                    moe_sc.gemv_dims_cache.entry((emb_dim, ffn_dim, sd_gemm_blk)).or_insert_with(|| {
                        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("moe_gemv_dims"),
                            contents: bytemuck::bytes_of(&UniformDims {
                                a: emb_dim as u32,
                                b: ffn_dim as u32,
                                c: (ffn_dim / sd_gemm_blk) as u32,
                                pad: 0,
                            }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        })
                    });
                }
            }
            let total_routed = m * cfg.top_k;
            if m > 1 && ffn_dim == moe_sc.ffn_stride_f && total_routed <= 512 {
                moe_sc.slab_gu_dims_cache.entry((total_routed, 0, 0, 88)).or_insert_with(|| {
                    self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("moe_group_dims"),
                        contents: bytemuck::bytes_of(&UniformDims {
                            a: total_routed as u32,
                            b: 0,
                            c: 0,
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
            {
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
                    if use_gpu_argmax && m == 1 {
                        self.record_argmax_body_row(&mut pass, sc, cfg.vocab_size, 0);
                    }
                }
            }
            if use_gpu_argmax && m > 1 {
                for t in 0..m {
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                        self.record_argmax_body_row(&mut pass, sc, cfg.vocab_size, t);
                    }
                    enc.copy_buffer_to_buffer(&sc.argmax_idx_buf, 0, &sc.staging_buf, (t * 4) as u64, 4);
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
                if use_gpu_argmax && m == 1 {
                    self.record_argmax_body_row(&mut pass, sc, cfg.vocab_size, 0);
                }
            }
            if use_gpu_argmax && m > 1 {
                for t in 0..m {
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                        self.record_argmax_body_row(&mut pass, sc, cfg.vocab_size, t);
                    }
                    enc.copy_buffer_to_buffer(&sc.argmax_idx_buf, 0, &sc.staging_buf, (t * 4) as u64, 4);
                }
            }
        }

        if copy_argmax_bytes > 0 && m == 1 {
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
            let argmax_toks: Vec<u32> = if copy_argmax_bytes > 0 {
                all_bytes[..copy_argmax_bytes as usize]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect()
            } else {
                Vec::new()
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
            return Ok((lg, rx_x, argmax_toks));
        }
        Ok((Vec::new(), Vec::new(), Vec::new()))
    }
}
