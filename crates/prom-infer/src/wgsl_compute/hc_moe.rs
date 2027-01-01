//! Hyper-Connection (HC) mixer & MoE GPU dispatch/arena kernels.

use std::collections::HashMap;
use std::num::NonZeroU64;

use anyhow::{Result, bail};
use wgpu::util::DeviceExt;

use crate::gguf_tensors::GgmlType;

use super::*;

impl InferGpuEngine {
    pub fn new_moe_transient_arena(&self, init_bytes: u64) -> MoeTransientArena {
        let cap = init_bytes.max(1024 * 1024);
        let mk = |label: &str| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        MoeTransientArena {
            g_buf: mk("moe_arena_g"),
            g_cap: cap,
            u_buf: mk("moe_arena_u"),
            u_cap: cap,
            d_buf: mk("moe_arena_d"),
            d_cap: cap,
        }
    }

    pub fn write_moe_transient_arena(
        &self,
        arena: &mut MoeTransientArena,
        g_bytes: &[u8],
        u_bytes: &[u8],
        d_bytes: &[u8],
    ) {
        let ensure = |buf: &mut wgpu::Buffer, cap: &mut u64, needed: usize, label: &str| {
            let nb = needed as u64;
            if nb > *cap {
                let new_cap = nb.next_power_of_two().max(1024 * 1024);
                *buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: new_cap,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                *cap = new_cap;
            }
        };
        if !g_bytes.is_empty() {
            ensure(&mut arena.g_buf, &mut arena.g_cap, g_bytes.len(), "moe_arena_g");
            self.queue.write_buffer(&arena.g_buf, 0, g_bytes);
        }
        if !u_bytes.is_empty() {
            ensure(&mut arena.u_buf, &mut arena.u_cap, u_bytes.len(), "moe_arena_u");
            self.queue.write_buffer(&arena.u_buf, 0, u_bytes);
        }
        if !d_bytes.is_empty() {
            ensure(&mut arena.d_buf, &mut arena.d_cap, d_bytes.len(), "moe_arena_d");
            self.queue.write_buffer(&arena.d_buf, 0, d_bytes);
        }
    }

    pub(super) fn ensure_hc_dim(
        &self,
        cache: &mut HashMap<(usize, usize, usize), wgpu::Buffer>,
        label: &str,
        rows: usize,
        cols: usize,
        ty: GgmlType,
        m: usize,
    ) -> Result<usize> {
        let blk = if m == 1 {
            self.pipe_and_block(ty)?.1
        } else {
            self.gemm_pipe_and_block(ty)?.1
        };
        if !cols.is_multiple_of(blk) {
            bail!("{label} cols={cols} not divisible by block={blk}");
        }
        cache.entry((rows, cols, blk)).or_insert_with(|| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(&UniformDims {
                    a: rows as u32,
                    b: cols as u32,
                    c: (cols / blk) as u32,
                    pad: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        });
        Ok(blk)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_hc_mix_dispatches(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        sc: &mut HcGpuScratch,
        silu_kind: u8,
        job: &HcMixGpuJob<'_>,
        m: usize,
        d_blk: usize,
        u_blk: usize,
        r_blk: Option<(usize, GgmlType, usize)>,
    ) -> Result<()> {
        let hc_dim = job.hc * job.emb_dim;
        let stride = if job.has_inject { job.low_rank + job.hc } else { job.low_rank };
        let x_bytes = (m * hc_dim * 4) as u64;
        let li_bytes = (m * stride * 4) as u64;
        let lo_bytes = (m * job.low_rank * 4) as u64;
        let mixed_bytes = (m * job.emb_dim * 4) as u64;
        let router_bytes = job.router.map(|(_, _, n_exp)| (m * n_exp * 4) as u64).unwrap_or(0);
        let silu_id = silu_kind as usize;

        let n_key = (1u8, job.norm_buf as *const wgpu::Buffer as usize, x_bytes as usize, m as u64);
        if !sc.bg_cache.contains_key(&n_key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.hc_rmsnorm_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: sc.norm_dims_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sc.x_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: job.norm_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: sc.xn_buf.as_entire_binding() },
                ],
            });
            sc.bg_cache.insert(n_key, bg);
        }
        pass.set_pipeline(&self.hc_rmsnorm_pipe);
        pass.set_bind_group(0, &sc.bg_cache[&n_key], &[]);
        pass.dispatch_workgroups(job.hc as u32, m as u32, 1);

        let proj_dispatch = |pass: &mut wgpu::ComputePass<'_>,
                             cache: &mut HashMap<(u8, usize, usize, u64), wgpu::BindGroup>,
                             tag: u8,
                             dims_map: &HashMap<(usize, usize, usize), wgpu::Buffer>,
                             batch_map: &HashMap<usize, wgpu::Buffer>,
                             w_buf: &wgpu::Buffer,
                             ty: GgmlType,
                             blk: usize,
                             rows: usize,
                             cols: usize,
                             x_buf: &wgpu::Buffer,
                             x_sz_b: u64,
                             y_buf: &wgpu::Buffer,
                             y_sz_b: u64|
         -> Result<()> {
            let r_u32 = rows as u32;
            let key = (tag, w_buf as *const wgpu::Buffer as usize, (rows << 20) ^ cols, m as u64);
        let (pipe, _) = if m == 1 { self.pipe_and_block(ty)? } else { self.gemm_pipe_and_block(ty)? };
        let bg = match cache.entry(key) {
            std::collections::hash_map::Entry::Occupied(occ) => occ.into_mut(),
            std::collections::hash_map::Entry::Vacant(vac) => {
                let created = if m == 1 {
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: dims_map[&(rows, cols, blk)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: w_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: x_buf,
                                    offset: 0,
                                    size: NonZeroU64::new(x_sz_b),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: y_buf,
                                    offset: 0,
                                    size: NonZeroU64::new(y_sz_b),
                                }),
                            },
                        ],
                    })
                } else {
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: dims_map[&(rows, cols, blk)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: w_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: x_buf,
                                    offset: 0,
                                    size: NonZeroU64::new(x_sz_b),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: y_buf,
                                    offset: 0,
                                    size: NonZeroU64::new(y_sz_b),
                                }),
                            },
                            wgpu::BindGroupEntry { binding: 4, resource: batch_map[&m].as_entire_binding() },
                        ],
                    })
                };
                vac.insert(created)
            }
        };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &*bg, &[]);
        if m == 1 {
            pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);
        } else {
            let (gx, gy, gz) = self.gemm_dispatch_xyz(ty, r_u32, m as u32);
            pass.dispatch_workgroups(gx, gy, gz);
        }
            Ok(())
        };

        if m == 1 && job.down_ty == GgmlType::Q8_0 {
            let silu_buf_ref = match silu_kind {
                1 => &sc.ffn_silu_dims_buf,
                2 => &sc.head_silu_dims_buf,
                _ => &sc.silu_dims_buf,
            };
            let d_key = (
                11u8,
                job.down_buf as *const wgpu::Buffer as usize,
                (stride << 20) ^ hc_dim,
                (sc.alloc_epoch << 4) ^ (silu_id as u64),
            );
            if !sc.bg_cache.contains_key(&d_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.hc_down_silu_q8_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: sc.dims_cache[&(stride, hc_dim, d_blk)].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: job.down_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &sc.xn_buf,
                                offset: 0,
                                size: NonZeroU64::new(x_bytes),
                            }),
                        },
                        wgpu::BindGroupEntry { binding: 3, resource: sc.lo_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: sc.inj_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: silu_buf_ref.as_entire_binding() },
                    ],
                });
                sc.bg_cache.insert(d_key, bg);
            }
            let r_u32 = stride as u32;
            pass.set_pipeline(&self.hc_down_silu_q8_pipe);
            pass.set_bind_group(0, &sc.bg_cache[&d_key], &[]);
            pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);
        } else {
            proj_dispatch(pass, &mut sc.bg_cache, 2, &sc.dims_cache, &sc.batch_cache, job.down_buf, job.down_ty, d_blk, stride, hc_dim, &sc.xn_buf, x_bytes, &sc.li_buf, li_bytes)?;

            let s_key = (3u8, silu_id, li_bytes as usize, m as u64);
            if !sc.bg_cache.contains_key(&s_key) {
                let silu_buf_ref = match silu_kind {
                    1 => &sc.ffn_silu_dims_buf,
                    2 => &sc.head_silu_dims_buf,
                    _ => &sc.silu_dims_buf,
                };
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.hc_scale_silu_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: silu_buf_ref.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: sc.li_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: sc.lo_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: sc.inj_buf.as_entire_binding() },
                    ],
                });
                sc.bg_cache.insert(s_key, bg);
            }
            pass.set_pipeline(&self.hc_scale_silu_pipe);
            pass.set_bind_group(0, &sc.bg_cache[&s_key], &[]);
            pass.dispatch_workgroups(((m * stride) as u32).div_ceil(64), 1, 1);
        }

        if m == 1 && job.up_ty == GgmlType::Q6K {
            let u_key = (
                12u8,
                job.up_buf as *const wgpu::Buffer as usize,
                (hc_dim << 20) ^ job.low_rank,
                sc.alloc_epoch,
            );
            if !sc.bg_cache.contains_key(&u_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.hc_up_mix_q6k_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: sc.dims_cache[&(hc_dim, job.low_rank, u_blk)].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: job.up_buf.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &sc.lo_buf,
                                offset: 0,
                                size: NonZeroU64::new(lo_bytes),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &sc.mixed_buf,
                                offset: 0,
                                size: NonZeroU64::new(mixed_bytes),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &sc.xn_buf,
                                offset: 0,
                                size: NonZeroU64::new(x_bytes),
                            }),
                        },
                        wgpu::BindGroupEntry { binding: 5, resource: sc.mix_dims_buf.as_entire_binding() },
                    ],
                });
                sc.bg_cache.insert(u_key, bg);
            }
            pass.set_pipeline(&self.hc_up_mix_q6k_pipe);
            pass.set_bind_group(0, &sc.bg_cache[&u_key], &[]);
            pass.dispatch_workgroups(job.emb_dim as u32, 1, 1);
        } else {
            proj_dispatch(pass, &mut sc.bg_cache, 4, &sc.dims_cache, &sc.batch_cache, job.up_buf, job.up_ty, u_blk, hc_dim, job.low_rank, &sc.lo_buf, lo_bytes, &sc.gate_buf, x_bytes)?;

            let m_key = (5u8, mixed_bytes as usize, x_bytes as usize, m as u64);
            if !sc.bg_cache.contains_key(&m_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.hc_gate_mix_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: sc.mix_dims_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: sc.xn_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: sc.gate_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: sc.mixed_buf.as_entire_binding() },
                    ],
                });
                sc.bg_cache.insert(m_key, bg);
            }
            pass.set_pipeline(&self.hc_gate_mix_pipe);
            pass.set_bind_group(0, &sc.bg_cache[&m_key], &[]);
            pass.dispatch_workgroups((job.emb_dim as u32).div_ceil(64), m as u32, 1);
        }

        if let (Some((rbuf, _, _)), Some((rb, rty, n_exp))) = (job.router, r_blk) {
            proj_dispatch(pass, &mut sc.bg_cache, 6, &sc.dims_cache, &sc.batch_cache, rbuf, rty, rb, n_exp, job.emb_dim, &sc.mixed_buf, mixed_bytes, &sc.router_buf, router_bytes)?;
        }
        Ok(())
    }

    /// Execute fused Hyper-Connection mixer (+ optional MoE router) in ONE single GPU pass & submit.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_hc_mix_gpu(
        &self,
        x_hc: &[f32],
        m: usize,
        hc: usize,
        emb_dim: usize,
        low_rank: usize,
        rms_eps: f32,
        norm_buf: &wgpu::Buffer,
        down_buf: &wgpu::Buffer,
        down_ty: GgmlType,
        has_inject: bool,
        up_buf: &wgpu::Buffer,
        up_ty: GgmlType,
        router: Option<(&wgpu::Buffer, GgmlType, usize)>,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let hc_dim = hc * emb_dim;
        if m == 0 || x_hc.len() != m * hc_dim {
            bail!("hc_mix_gpu mismatch: m={m} hc_dim={hc_dim} x={}", x_hc.len());
        }
        let stride = if has_inject { low_rank + hc } else { low_rank };
        let inv_hc = 1.0f32 / (hc as f32);

        let x_bytes = (m * hc_dim * 4) as u64;
        let li_bytes = (m * stride * 4) as u64;
        let lo_bytes = (m * low_rank * 4) as u64;
        let inj_bytes = if has_inject { (m * hc * 4) as u64 } else { 64 };
        let mixed_bytes = (m * emb_dim * 4) as u64;
        let router_bytes = router.map(|(_, _, n_exp)| (m * n_exp * 4) as u64).unwrap_or(0);

        let off_mixed = 0u64;
        let inj_copy = if has_inject { (m * hc * 4) as u64 } else { 0 };
        let off_inj = mixed_bytes.next_multiple_of(256);
        let off_router = off_inj + inj_copy.next_multiple_of(256);
        let total_stage = (off_router + router_bytes).max(64);

        let mut sc_guard = self.hc_scratch.lock().unwrap();
        let sc = &mut *sc_guard;
        sc.ensure_all(&self.device, x_bytes, li_bytes, lo_bytes, inj_bytes, mixed_bytes, router_bytes, total_stage);
        sc.last_dims_sig = None;

        self.queue.write_buffer(&sc.x_buf, 0, bytemuck::cast_slice(x_hc));
        self.queue.write_buffer(
            &sc.norm_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims {
                a: hc as u32,
                b: emb_dim as u32,
                c: m as u32,
                pad: rms_eps.to_bits(),
            }),
        );
        self.queue.write_buffer(
            &sc.silu_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims {
                a: m as u32,
                b: low_rank as u32,
                c: stride as u32,
                pad: inv_hc.to_bits(),
            }),
        );
        self.queue.write_buffer(
            &sc.mix_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims {
                a: hc as u32,
                b: emb_dim as u32,
                c: m as u32,
                pad: inv_hc.to_bits(),
            }),
        );

        let d_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", stride, hc_dim, down_ty, m)?;
        let u_blk = self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", hc_dim, low_rank, up_ty, m)?;
        let r_blk = if let Some((_, rty, n_exp)) = router {
            Some((self.ensure_hc_dim(&mut sc.dims_cache, "hc_mat_dims", n_exp, emb_dim, rty, m)?, rty, n_exp))
        } else {
            None
        };
        if m > 1 {
            sc.batch_cache.entry(m).or_insert_with(|| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("hc_batch_m"),
                    contents: bytemuck::bytes_of(&UniformDims { a: m as u32, b: 0, c: 0, pad: 0 }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            });
        }

        let job = HcMixGpuJob {
            hc,
            emb_dim,
            low_rank,
            rms_eps,
            norm_buf,
            down_buf,
            down_ty,
            has_inject,
            up_buf,
            up_ty,
            router,
        };

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            self.record_hc_mix_dispatches(&mut pass, sc, 0, &job, m, d_blk, u_blk, r_blk)?;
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
        let mixed: Vec<f32> = bytemuck::cast_slice(&all_bytes[off_mixed as usize..(off_mixed + mixed_bytes) as usize]).to_vec();
        let inject: Vec<f32> = if inj_copy > 0 {
            bytemuck::cast_slice(&all_bytes[off_inj as usize..(off_inj + inj_copy) as usize]).to_vec()
        } else {
            Vec::new()
        };
        let router_out: Vec<f32> = if router_bytes > 0 {
            bytemuck::cast_slice(&all_bytes[off_router as usize..(off_router + router_bytes) as usize]).to_vec()
        } else {
            Vec::new()
        };
        drop(view);
        sc.staging_buf.unmap();
        Ok((mixed, inject, router_out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_hc_fused_uniforms(
        &self,
        sc: &mut HcGpuScratch,
        m: usize,
        hc: usize,
        emb_dim: usize,
        attn_low_rank: usize,
        attn_stride: usize,
        ffn_low_rank: usize,
        ffn_stride: usize,
        head_low_rank: usize,
        head_stride: usize,
        rms_eps: f32,
    ) {
        let sig = [
            ((m as u32) << 16) | (hc as u32 & 0xFFFF),
            emb_dim as u32,
            attn_low_rank as u32,
            attn_stride as u32,
            ffn_low_rank as u32,
            ffn_stride as u32,
            rms_eps.to_bits(),
            ((head_low_rank as u32) << 16) | (head_stride as u32 & 0xFFFF),
        ];
        if sc.last_dims_sig == Some(sig) {
            return;
        }
        sc.last_dims_sig = Some(sig);
        let inv_hc = 1.0f32 / (hc as f32);
        let m_u32 = m as u32;
        self.queue.write_buffer(
            &sc.norm_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims { a: hc as u32, b: emb_dim as u32, c: m_u32, pad: rms_eps.to_bits() }),
        );
        self.queue.write_buffer(
            &sc.silu_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims { a: m_u32, b: attn_low_rank as u32, c: attn_stride as u32, pad: inv_hc.to_bits() }),
        );
        self.queue.write_buffer(
            &sc.ffn_silu_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims { a: m_u32, b: ffn_low_rank as u32, c: ffn_stride as u32, pad: inv_hc.to_bits() }),
        );
        self.queue.write_buffer(
            &sc.head_silu_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims { a: m_u32, b: head_low_rank as u32, c: head_stride as u32, pad: inv_hc.to_bits() }),
        );
        self.queue.write_buffer(
            &sc.mix_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims { a: hc as u32, b: emb_dim as u32, c: m_u32, pad: inv_hc.to_bits() }),
        );
        self.queue.write_buffer(
            &sc.combine_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims { a: hc as u32, b: emb_dim as u32, c: 0, pad: 0 }),
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_moe_resident3_body(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        sc: &HcGpuScratch,
        moe_sc: &mut MoeGpuScratch,
        slab: &ResidentSlab3<'_>,
        spec: &ResidentLayerSpec<'_>,
        cfg: &ResidentTokenConfig,
        gu_blk: usize,
        d_blk: usize,
    ) -> Result<()> {
        let emb_dim = moe_sc.emb_dim;
        let ffn_dim = moe_sc.ffn_dim;
        let top_k = cfg.top_k;
        let m = cfg.batch_m;
        let has_shexp = spec.shexp_gu.is_some() && spec.shexp_down.is_some();
        let n_slots = top_k + usize::from(has_shexp);
        let total_routed = m * top_k;
        let emb_slice_sz = NonZeroU64::new((emb_dim * 4) as u64);
        let ffn_slice_sz = NonZeroU64::new((ffn_dim * 4) as u64);
        let ffn_stride_b = (moe_sc.ffn_stride_f * 4) as u64;
        let emb_stride_b = (moe_sc.emb_stride_f * 4) as u64;
        let hc_epoch = sc.alloc_epoch;

        let rp_key = (spec.layer_idx, slab.slots_per_bank, top_k);
        let rp_buf_ptr = &moe_sc.route_params_cache[&rp_key] as *const wgpu::Buffer as usize;
        let route_key = (20u8, rp_buf_ptr, spec.shexp_gate_inp.map(|b| b as *const wgpu::Buffer as usize).unwrap_or(0), hc_epoch);
        if !moe_sc.bg_cache.contains_key(&route_key) {
            let shexp_inp_buf = spec.shexp_gate_inp.unwrap_or(&moe_sc.dummy_shexp_inp);
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.moe_gpu_route_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: moe_sc.route_params_cache[&rp_key].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sc.router_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: sc.mixed_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: shexp_inp_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: slab.dir_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: moe_sc.gu_slot_offs_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: moe_sc.down_slot_offs_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: moe_sc.weights_buf.as_entire_binding() },
                ],
            });
            moe_sc.bg_cache.insert(route_key, bg);
        }
        pass.set_pipeline(&self.moe_gpu_route_pipe);
        pass.set_bind_group(0, &moe_sc.bg_cache[&route_key], &[]);
        pass.dispatch_workgroups(m as u32, 1, 1);

        let r_ffn = ffn_dim as u32;
        let r_emb = emb_dim as u32;
        let use_grouped_slab3 = m > 1
            && ffn_dim == moe_sc.ffn_stride_f
            && total_routed <= 512
            && self.slab3_gemm_gu_pipe(spec.gate_ty, spec.up_ty).is_some()
            && self.slab3_gemm_down_pipe(spec.down_ty).is_some();

        if use_grouped_slab3 {
            let grp_key = (31u8, total_routed, 0usize, 0u64);
            if !moe_sc.bg_cache.contains_key(&grp_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.moe_gpu_group_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: moe_sc.slab_gu_dims_cache[&(total_routed, 0, 0, 88)].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: moe_sc.gu_slot_offs_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: moe_sc.down_slot_offs_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: moe_sc.grp_meta_buf.as_entire_binding() },
                    ],
                });
                moe_sc.bg_cache.insert(grp_key, bg);
            }
            pass.set_pipeline(&self.moe_gpu_group_pipe);
            pass.set_bind_group(0, &moe_sc.bg_cache[&grp_key], &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        let (gu_pipe, gu_k0_tag, gu_k1_tag, gu_meta_buf) = if use_grouped_slab3 {
            (self.slab3_gemm_gu_pipe(spec.gate_ty, spec.up_ty).unwrap(), 32u8, 34u8, &moe_sc.grp_meta_buf)
        } else {
            (self.slab3_gu_pipe_and_block(spec.gate_ty, spec.up_ty).unwrap().0, 21u8, 22u8, &moe_sc.gu_slot_offs_buf)
        };
        let gu_k0 = (gu_k0_tag, usize::from(matches!(spec.gate_ty, GgmlType::IQ4XS)), 0usize, hc_epoch);
        if !moe_sc.bg_cache.contains_key(&gu_k0) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &gu_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: moe_sc.slab_gu_dims_cache[&(ffn_dim, emb_dim, gu_blk, moe_sc.ffn_stride_f)].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sc.mixed_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: moe_sc.swiglu_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: gu_meta_buf.as_entire_binding() },
                ],
            });
            moe_sc.bg_cache.insert(gu_k0, bg);
        }
        let gu_k1 = (
            gu_k1_tag,
            (slab.g_banks[0] as *const wgpu::Buffer as usize) ^ (slab.u_banks[0] as *const wgpu::Buffer as usize),
            usize::from(matches!(spec.gate_ty, GgmlType::IQ4XS)),
            0u64,
        );
        moe_sc.bg_cache.entry(gu_k1).or_insert_with(|| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &gu_pipe.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: slab.g_banks[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: slab.g_banks[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: slab.g_banks[2].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: slab.u_banks[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: slab.u_banks[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: slab.u_banks[2].as_entire_binding() },
                ],
            })
        });
        pass.set_pipeline(gu_pipe);
        pass.set_bind_group(0, &moe_sc.bg_cache[&gu_k0], &[]);
        pass.set_bind_group(1, &moe_sc.bg_cache[&gu_k1], &[]);
        pass.dispatch_workgroups(r_ffn.min(65535), r_ffn.div_ceil(65535), total_routed as u32);

        if let Some((sg_buf, sg_ty, su_buf, su_ty)) = spec.shexp_gu {
            if m > 1
                && ffn_dim == moe_sc.ffn_stride_f
                && emb_dim == moe_sc.emb_stride_f
                && let (Ok((sg_pipe, sg_blk)), Ok((su_pipe, su_blk))) =
                    (self.gemm_pipe_and_block(sg_ty), self.gemm_pipe_and_block(su_ty))
            {
                let z = (m as u32).div_ceil(16);
                let batch_in_sz = NonZeroU64::new((m * emb_dim * 4) as u64);
                let batch_act_sz = NonZeroU64::new((m * ffn_dim * 4) as u64);
                let batch_u = &moe_sc.batch_dims_cache[&m];

                for (tag, w_b, blk, pipe, dst_b) in [
                    (27u8, sg_buf, sg_blk, sg_pipe, &moe_sc.gate_act_buf),
                    (28u8, su_buf, su_blk, su_pipe, &moe_sc.up_act_buf),
                ] {
                    let sh_key = (tag, w_b as *const wgpu::Buffer as usize, m, hc_epoch);
                    if !moe_sc.bg_cache.contains_key(&sh_key) {
                        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: moe_sc.gemv_dims_cache[&(ffn_dim, emb_dim, blk)].as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: w_b.as_entire_binding() },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &sc.mixed_buf,
                                        offset: 0,
                                        size: batch_in_sz,
                                    }),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: dst_b,
                                        offset: 0,
                                        size: batch_act_sz,
                                    }),
                                },
                                wgpu::BindGroupEntry { binding: 4, resource: batch_u.as_entire_binding() },
                            ],
                        });
                        moe_sc.bg_cache.insert(sh_key, bg);
                    }
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &moe_sc.bg_cache[&sh_key], &[]);
                    pass.dispatch_workgroups(r_ffn.min(65535), r_ffn.div_ceil(65535), z);
                }

                let sw_key = (29u8, m, total_routed, ffn_dim as u64);
                if !moe_sc.bg_cache.contains_key(&sw_key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.moe_swiglu_pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: moe_sc.slab_gu_dims_cache[&(m, ffn_dim, moe_sc.ffn_stride_f, 77)].as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &moe_sc.gate_act_buf,
                                    offset: 0,
                                    size: batch_act_sz,
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &moe_sc.up_act_buf,
                                    offset: 0,
                                    size: batch_act_sz,
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &moe_sc.swiglu_buf,
                                    offset: (total_routed as u64) * ffn_stride_b,
                                    size: batch_act_sz,
                                }),
                            },
                        ],
                    });
                    moe_sc.bg_cache.insert(sw_key, bg);
                }
                pass.set_pipeline(&self.moe_swiglu_pipe);
                pass.set_bind_group(0, &moe_sc.bg_cache[&sw_key], &[]);
                pass.dispatch_workgroups(((m * ffn_dim) as u32).div_ceil(64), 1, 1);
            } else {
                let (sh_gu_pipe, sh_gu_blk) = self.fused_gu_pipe_and_block(sg_ty, su_ty).unwrap();
                for t in 0..m {
                    let slot_i = total_routed + t;
                    let sh_key = (
                        23u8,
                        sg_buf as *const wgpu::Buffer as usize,
                        (t << 16) | slot_i,
                        hc_epoch ^ ((su_buf as *const wgpu::Buffer as usize) as u64),
                    );
                    if !moe_sc.bg_cache.contains_key(&sh_key) {
                        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &sh_gu_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: moe_sc.gemv_dims_cache[&(ffn_dim, emb_dim, sh_gu_blk)].as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: sg_buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: su_buf.as_entire_binding() },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &sc.mixed_buf,
                                        offset: (t * emb_dim * 4) as u64,
                                        size: emb_slice_sz,
                                    }),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &moe_sc.swiglu_buf,
                                        offset: (slot_i as u64) * ffn_stride_b,
                                        size: ffn_slice_sz,
                                    }),
                                },
                            ],
                        });
                        moe_sc.bg_cache.insert(sh_key, bg);
                    }
                    pass.set_pipeline(sh_gu_pipe);
                    pass.set_bind_group(0, &moe_sc.bg_cache[&sh_key], &[]);
                    pass.dispatch_workgroups(r_ffn.min(65535), r_ffn.div_ceil(65535), 1);
                }
            }
        }

        let (d_pipe, d_k0_tag, d_k1_tag, d_meta_buf) = if use_grouped_slab3 {
            (self.slab3_gemm_down_pipe(spec.down_ty).unwrap(), 33u8, 35u8, &moe_sc.grp_meta_buf)
        } else {
            (self.slab3_down_pipe_and_block(spec.down_ty).unwrap().0, 24u8, 25u8, &moe_sc.down_slot_offs_buf)
        };
        let d_k0 = (d_k0_tag, usize::from(matches!(spec.down_ty, GgmlType::IQ4XS)), 0usize, 0u64);
        if !moe_sc.bg_cache.contains_key(&d_k0) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &d_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: moe_sc.slab_down_dims_cache[&(emb_dim, ffn_dim, d_blk, moe_sc.emb_stride_f)].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: moe_sc.swiglu_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: moe_sc.down_out_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: d_meta_buf.as_entire_binding() },
                ],
            });
            moe_sc.bg_cache.insert(d_k0, bg);
        }
        let d_k1 = (
            d_k1_tag,
            slab.d_banks[0] as *const wgpu::Buffer as usize,
            usize::from(matches!(spec.down_ty, GgmlType::IQ4XS)),
            0u64,
        );
        moe_sc.bg_cache.entry(d_k1).or_insert_with(|| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &d_pipe.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: slab.d_banks[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: slab.d_banks[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: slab.d_banks[2].as_entire_binding() },
                ],
            })
        });
        pass.set_pipeline(d_pipe);
        pass.set_bind_group(0, &moe_sc.bg_cache[&d_k0], &[]);
        pass.set_bind_group(1, &moe_sc.bg_cache[&d_k1], &[]);
        pass.dispatch_workgroups(r_emb.min(65535), r_emb.div_ceil(65535), total_routed as u32);

        if let Some((sd_buf, sd_ty)) = spec.shexp_down {
            if m > 1
                && ffn_dim == moe_sc.ffn_stride_f
                && emb_dim == moe_sc.emb_stride_f
                && let Ok((sd_pipe, sd_blk)) = self.gemm_pipe_and_block(sd_ty)
            {
                let z = (m as u32).div_ceil(16);
                let batch_in_sz = NonZeroU64::new((m * ffn_dim * 4) as u64);
                let batch_out_sz = NonZeroU64::new((m * emb_dim * 4) as u64);
                let sh_d_key = (30u8, sd_buf as *const wgpu::Buffer as usize, (m << 20) ^ total_routed, 0u64);
                if !moe_sc.bg_cache.contains_key(&sh_d_key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &sd_pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: moe_sc.gemv_dims_cache[&(emb_dim, ffn_dim, sd_blk)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: sd_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &moe_sc.swiglu_buf,
                                    offset: (total_routed as u64) * ffn_stride_b,
                                    size: batch_in_sz,
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &moe_sc.down_out_buf,
                                    offset: (total_routed as u64) * emb_stride_b,
                                    size: batch_out_sz,
                                }),
                            },
                            wgpu::BindGroupEntry { binding: 4, resource: moe_sc.batch_dims_cache[&m].as_entire_binding() },
                        ],
                    });
                    moe_sc.bg_cache.insert(sh_d_key, bg);
                }
                pass.set_pipeline(sd_pipe);
                pass.set_bind_group(0, &moe_sc.bg_cache[&sh_d_key], &[]);
                let (gx, gy, _) = self.gemm_dispatch_xyz(sd_ty, r_emb, m as u32);
                pass.dispatch_workgroups(gx, gy, z);
            } else {
                let (sh_d_pipe, sh_d_blk) = self.pipe_and_block(sd_ty)?;
                for t in 0..m {
                    let slot_i = total_routed + t;
                    let sh_d_key = (26u8, sd_buf as *const wgpu::Buffer as usize, slot_i, 0u64);
                    if !moe_sc.bg_cache.contains_key(&sh_d_key) {
                        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &sh_d_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: moe_sc.gemv_dims_cache[&(emb_dim, ffn_dim, sh_d_blk)].as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: sd_buf.as_entire_binding() },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &moe_sc.swiglu_buf,
                                        offset: (slot_i as u64) * ffn_stride_b,
                                        size: ffn_slice_sz,
                                    }),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &moe_sc.down_out_buf,
                                        offset: (slot_i as u64) * emb_stride_b,
                                        size: emb_slice_sz,
                                    }),
                                },
                            ],
                        });
                        moe_sc.bg_cache.insert(sh_d_key, bg);
                    }
                    pass.set_pipeline(sh_d_pipe);
                    pass.set_bind_group(0, &moe_sc.bg_cache[&sh_d_key], &[]);
                    pass.dispatch_workgroups(r_emb.min(65535), r_emb.div_ceil(65535), 1);
                }
            }
        }

        let sc_key = (7u8, &sc.x_buf as *const wgpu::Buffer as usize, (m << 16) | n_slots, hc_epoch ^ ((cfg.hc as u64) << 40));
        if !moe_sc.bg_cache.contains_key(&sc_key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.moe_sum_hc_combine_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: moe_sc.slab_gu_dims_cache[&(n_slots, cfg.hc, (m << 17) | top_k, 9)].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: moe_sc.down_out_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: moe_sc.weights_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: sc.x_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: sc.inj_buf.as_entire_binding() },
                ],
            });
            moe_sc.bg_cache.insert(sc_key, bg);
        }
        pass.set_pipeline(&self.moe_sum_hc_combine_pipe);
        pass.set_bind_group(0, &moe_sc.bg_cache[&sc_key], &[]);
        pass.dispatch_workgroups(r_emb.div_ceil(64), m as u32, 1);
        Ok(())
    }

    /// Read current `hc_scratch.x_buf` back to CPU (`hc * emb_dim` floats) when leaving chained GPU path.
    pub fn read_hc_x_from_gpu(&self, hc: usize, emb_dim: usize) -> Result<Vec<f32>> {
        let x_bytes = (hc * emb_dim * 4) as u64;
        let mut sc_guard = self.hc_scratch.lock().unwrap();
        let sc = &mut *sc_guard;
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(&sc.x_buf, 0, &sc.staging_buf, 0, x_bytes);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        sc.staging_buf.slice(..x_bytes).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()??;
        let view = sc.staging_buf.slice(..x_bytes).get_mapped_range();
        let out = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        sc.staging_buf.unmap();
        Ok(out)
    }

    /// Apply `hc_combine` directly on GPU (`hc_sc.x_buf += ffn_out * gate(hc_sc.inj_buf)`), submitting non-blocking.
    pub fn apply_hc_combine_on_gpu(&self, ffn_out: &[f32], hc: usize, emb_dim: usize) -> Result<()> {
        if ffn_out.len() != emb_dim {
            bail!("apply_hc_combine_on_gpu len mismatch");
        }
        let mut sc_guard = self.hc_scratch.lock().unwrap();
        let sc = &mut *sc_guard;
        self.queue.write_buffer(&sc.gate_buf, 0, bytemuck::cast_slice(ffn_out));
        self.queue.write_buffer(
            &sc.combine_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims { a: hc as u32, b: emb_dim as u32, c: 0, pad: 0 }),
        );
        sc.last_dims_sig = None;
        let c_key = (10u8, &sc.gate_buf as *const wgpu::Buffer as usize, 0usize, sc.alloc_epoch);
        if !sc.bg_cache.contains_key(&c_key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.hc_combine_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: sc.combine_dims_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sc.x_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: sc.gate_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: sc.inj_buf.as_entire_binding() },
                ],
            });
            sc.bg_cache.insert(c_key, bg);
        }
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.hc_combine_pipe);
            pass.set_bind_group(0, &sc.bg_cache[&c_key], &[]);
            pass.dispatch_workgroups((emb_dim as u32).div_ceil(64), hc as u32, 1);
        }
        self.queue.submit(Some(enc.finish()));
        Ok(())
    }


    pub fn new_moe_scratch(&self, max_slots_per_tok: usize, emb_dim: usize, ffn_dim: usize) -> MoeGpuScratch {
        self.new_moe_scratch_batched(max_slots_per_tok, 1, emb_dim, ffn_dim)
    }

    pub fn new_moe_scratch_batched(
        &self,
        max_slots_per_tok: usize,
        max_tokens: usize,
        emb_dim: usize,
        ffn_dim: usize,
    ) -> MoeGpuScratch {
        let min_align_floats = (self.device.limits().min_storage_buffer_offset_alignment as usize / 4).max(64);
        let ffn_stride_f = ffn_dim.next_multiple_of(min_align_floats);
        let emb_stride_f = emb_dim.next_multiple_of(min_align_floats);
        let w_stride_f = max_slots_per_tok.next_multiple_of(min_align_floats);
        let max_slots = max_slots_per_tok * max_tokens;
        let mk_rw = |label: &str, bytes: u64| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(64),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let mk_uni = |label: &str| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<UniformDims>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        MoeGpuScratch {
            max_slots,
            max_tokens,
            emb_dim,
            ffn_dim,
            ffn_stride_f,
            emb_stride_f,
            w_stride_f,
            x_buf: mk_rw("moe_x", (max_tokens * emb_stride_f * 4) as u64),
            slot_x_buf: mk_rw("moe_slot_x", (max_slots * emb_stride_f * 4) as u64),
            gate_act_buf: mk_rw("moe_gate", (max_slots * ffn_stride_f * 4) as u64),
            up_act_buf: mk_rw("moe_up", (max_slots * ffn_stride_f * 4) as u64),
            swiglu_buf: mk_rw("moe_swiglu", (max_slots * ffn_stride_f * 4) as u64),
            down_out_buf: mk_rw("moe_down", (max_slots * emb_stride_f * 4) as u64),
            weights_buf: mk_rw("moe_weights", (max_tokens * w_stride_f * 4) as u64),
            slot_idx_buf: mk_rw("moe_slot_idx", (max_tokens * w_stride_f * 4) as u64),
            gu_slot_offs_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("moe_gu_slot_offs"),
                size: ((max_slots * 16).max(256)) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            down_slot_offs_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("moe_down_slot_offs"),
                size: ((max_slots * 16).max(256)) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            grp_meta_buf: mk_rw("moe_grp_meta", (((1 + max_slots * 6) * 16).max(256)) as u64),
            dummy_shexp_inp: mk_rw("moe_dummy_sh_inp", 64),
            sum_out_buf: mk_rw("moe_sum", (max_tokens * emb_stride_f * 4) as u64),
            staging_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("moe_staging"),
                size: (max_tokens * emb_stride_f * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            swiglu_dims_buf: mk_uni("moe_swiglu_dims"),
            gather_dims_buf: mk_uni("moe_gather_dims"),
            sum_dims_cache: HashMap::new(),
            slab_gu_dims_cache: HashMap::new(),
            slab_down_dims_cache: HashMap::new(),
            gemv_dims_cache: HashMap::new(),
            route_params_cache: HashMap::new(),
            batch_dims_cache: HashMap::new(),
            bg_cache: HashMap::new(),
        }
    }

    /// Execute Top-K MoE experts (+ optional shared expert) in a single GPU submission with 0 intermediate readbacks.
    pub fn compute_moe_ffn_gpu(
        &self,
        scratch: &mut MoeGpuScratch,
        x: &[f32],
        slots: &[GpuMoeExpert<'_>],
    ) -> Result<Vec<f32>> {
        self.compute_moe_batch_gpu(scratch, &[x], &[slots])
    }

    /// Execute batched Top-K MoE across `m` tokens in ONE GPU submission with 0 intermediate readbacks (`[m * emb_dim]`).
    pub fn compute_moe_batch_gpu(
        &self,
        scratch: &mut MoeGpuScratch,
        xs: &[&[f32]],
        token_slots: &[&[GpuMoeExpert<'_>]],
    ) -> Result<Vec<f32>> {
        let m = xs.len();
        if m == 0 || m != token_slots.len() || m > scratch.max_tokens {
            bail!("moe batch size {m} invalid for max_tokens {}", scratch.max_tokens);
        }
        let emb_dim = scratch.emb_dim;
        let ffn_dim = scratch.ffn_dim;
        let total_slots: usize = token_slots.iter().map(|s| s.len()).sum();
        if total_slots == 0 || total_slots > scratch.max_slots {
            bail!("moe total_slots {total_slots} exceeds max {}", scratch.max_slots);
        }

        let ffn_stride_b = (scratch.ffn_stride_f * 4) as u64;
        let emb_stride_b = (scratch.emb_stride_f * 4) as u64;
        let w_stride_b = (scratch.w_stride_f * 4) as u64;
        let ffn_slice_sz = NonZeroU64::new((ffn_dim * 4) as u64);
        let emb_slice_sz = NonZeroU64::new((emb_dim * 4) as u64);

        let can_group_gemm = m >= 2
            && ffn_dim == scratch.ffn_stride_f
            && emb_dim == scratch.emb_stride_f
            && token_slots.iter().all(|slots| {
                slots.iter().all(|s| {
                    matches!(
                        (self.gemm_pipe_and_block(s.gate_ty), self.gemm_pipe_and_block(s.up_ty), self.gemm_pipe_and_block(s.down_ty)),
                        (Ok((_, gb)), Ok((_, ub)), Ok((_, db))) if emb_dim.is_multiple_of(gb) && emb_dim.is_multiple_of(ub) && ffn_dim.is_multiple_of(db)
                    )
                })
            });

        if can_group_gemm {
            struct ExpGroup<'a> {
                exp: GpuMoeExpert<'a>,
                g_start: usize,
                items: Vec<(usize, usize)>,
            }
            let mut groups: Vec<ExpGroup<'_>> = Vec::new();
            let mut key_map: HashMap<(usize, u64, usize, u64, usize, u64), usize> = HashMap::new();
            for (t, &slots) in token_slots.iter().enumerate() {
                if xs[t].len() != emb_dim || slots.is_empty() || slots.len() > scratch.w_stride_f {
                    bail!("moe batch token {t} invalid dims");
                }
                for (si, s) in slots.iter().enumerate() {
                    let key = (
                        s.gate_buf as *const wgpu::Buffer as usize,
                        s.gate_off,
                        s.up_buf as *const wgpu::Buffer as usize,
                        s.up_off,
                        s.down_buf as *const wgpu::Buffer as usize,
                        s.down_off,
                    );
                    if let Some(&gidx) = key_map.get(&key) {
                        groups[gidx].items.push((t, si));
                    } else {
                        let gidx = groups.len();
                        key_map.insert(key, gidx);
                        groups.push(ExpGroup {
                            exp: GpuMoeExpert {
                                weight: s.weight,
                                gate_buf: s.gate_buf,
                                gate_ty: s.gate_ty,
                                gate_off: s.gate_off,
                                gate_sz: s.gate_sz,
                                up_buf: s.up_buf,
                                up_ty: s.up_ty,
                                up_off: s.up_off,
                                up_sz: s.up_sz,
                                down_buf: s.down_buf,
                                down_ty: s.down_ty,
                                down_off: s.down_off,
                                down_sz: s.down_sz,
                            },
                            g_start: 0,
                            items: vec![(t, si)],
                        });
                    }
                }
            }

            let mut slot_x_host = vec![0.0f32; total_slots * emb_dim];
            let mut slot_idx_host = vec![0xFFFF_FFFFu32; m * scratch.w_stride_f];
            let mut weights_host = vec![0.0f32; m * scratch.w_stride_f];
            let mut cur_slot = 0usize;
            for grp in &mut groups {
                grp.g_start = cur_slot;
                for &(t, si) in &grp.items {
                    slot_x_host[cur_slot * emb_dim..(cur_slot + 1) * emb_dim].copy_from_slice(xs[t]);
                    slot_idx_host[t * scratch.w_stride_f + si] = cur_slot as u32;
                    weights_host[t * scratch.w_stride_f + si] = token_slots[t][si].weight;
                    cur_slot += 1;
                }
                let k = grp.items.len();
                if k >= 2 {
                    scratch.batch_dims_cache.entry(k).or_insert_with(|| {
                        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("moe_batch_k"),
                            contents: bytemuck::bytes_of(&UniformDims { a: k as u32, b: 0, c: 0, pad: 0 }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        })
                    });
                }
                for (rows, cols, blk) in [
                    (ffn_dim, emb_dim, self.pipe_and_block(grp.exp.gate_ty)?.1),
                    (ffn_dim, emb_dim, self.pipe_and_block(grp.exp.up_ty)?.1),
                    (emb_dim, ffn_dim, self.pipe_and_block(grp.exp.down_ty)?.1),
                ] {
                    scratch.gemv_dims_cache.entry((rows, cols, blk)).or_insert_with(|| {
                        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("moe_gemv_dims"),
                            contents: bytemuck::bytes_of(&UniformDims {
                                a: rows as u32,
                                b: cols as u32,
                                c: (cols / blk) as u32,
                                pad: 0,
                            }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        })
                    });
                }
            }

            self.queue.write_buffer(&scratch.slot_x_buf, 0, bytemuck::cast_slice(&slot_x_host));
            self.queue.write_buffer(&scratch.slot_idx_buf, 0, bytemuck::cast_slice(&slot_idx_host));
            self.queue.write_buffer(&scratch.weights_buf, 0, bytemuck::cast_slice(&weights_host));
            self.queue.write_buffer(
                &scratch.swiglu_dims_buf,
                0,
                bytemuck::bytes_of(&UniformDims {
                    a: total_slots as u32,
                    b: ffn_dim as u32,
                    c: scratch.ffn_stride_f as u32,
                    pad: 0,
                }),
            );
            self.queue.write_buffer(
                &scratch.gather_dims_buf,
                0,
                bytemuck::bytes_of(&UniformDims {
                    a: m as u32,
                    b: emb_dim as u32,
                    c: scratch.emb_stride_f as u32,
                    pad: scratch.w_stride_f as u32,
                }),
            );

            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                let ffn_u32 = ffn_dim as u32;
                let emb_u32 = emb_dim as u32;

                for grp in &groups {
                    let k = grp.items.len();
                    let x_off = (grp.g_start as u64) * emb_stride_b;
                    let out_off = (grp.g_start as u64) * ffn_stride_b;
                    let x_sz = NonZeroU64::new((k as u64) * emb_stride_b);
                    let ffn_sz = NonZeroU64::new((k as u64) * ffn_stride_b);

                    if k == 1 {
                        let (g_pipe, g_blk) = self.pipe_and_block(grp.exp.gate_ty)?;
                        let g_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &g_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: scratch.gemv_dims_cache[&(ffn_dim, emb_dim, g_blk)].as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(grp.exp.gate_buf, grp.exp.gate_off, grp.exp.gate_sz) },
                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.slot_x_buf, offset: x_off, size: x_sz }) },
                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.gate_act_buf, offset: out_off, size: ffn_sz }) },
                            ],
                        });
                        pass.set_pipeline(g_pipe);
                        pass.set_bind_group(0, &g_bg, &[]);
                        pass.dispatch_workgroups(ffn_u32.min(65535), ffn_u32.div_ceil(65535), 1);

                        let (u_pipe, u_blk) = self.pipe_and_block(grp.exp.up_ty)?;
                        let u_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &u_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: scratch.gemv_dims_cache[&(ffn_dim, emb_dim, u_blk)].as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(grp.exp.up_buf, grp.exp.up_off, grp.exp.up_sz) },
                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.slot_x_buf, offset: x_off, size: x_sz }) },
                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.up_act_buf, offset: out_off, size: ffn_sz }) },
                            ],
                        });
                        pass.set_pipeline(u_pipe);
                        pass.set_bind_group(0, &u_bg, &[]);
                        pass.dispatch_workgroups(ffn_u32.min(65535), ffn_u32.div_ceil(65535), 1);
                    } else {
                        let k_uni = &scratch.batch_dims_cache[&k];
                        let z = (k as u32).div_ceil(16);
                        let (g_pipe, g_blk) = self.gemm_pipe_and_block(grp.exp.gate_ty)?;
                        let g_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &g_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: scratch.gemv_dims_cache[&(ffn_dim, emb_dim, g_blk)].as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(grp.exp.gate_buf, grp.exp.gate_off, grp.exp.gate_sz) },
                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.slot_x_buf, offset: x_off, size: x_sz }) },
                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.gate_act_buf, offset: out_off, size: ffn_sz }) },
                                wgpu::BindGroupEntry { binding: 4, resource: k_uni.as_entire_binding() },
                            ],
                        });
                        pass.set_pipeline(g_pipe);
                        pass.set_bind_group(0, &g_bg, &[]);
                        let (ggx, ggy, _) = self.gemm_dispatch_xyz(grp.exp.gate_ty, ffn_u32, k as u32);
                        pass.dispatch_workgroups(ggx, ggy, z);

                        let (u_pipe, u_blk) = self.gemm_pipe_and_block(grp.exp.up_ty)?;
                        let u_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &u_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: scratch.gemv_dims_cache[&(ffn_dim, emb_dim, u_blk)].as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(grp.exp.up_buf, grp.exp.up_off, grp.exp.up_sz) },
                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.slot_x_buf, offset: x_off, size: x_sz }) },
                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.up_act_buf, offset: out_off, size: ffn_sz }) },
                                wgpu::BindGroupEntry { binding: 4, resource: k_uni.as_entire_binding() },
                            ],
                        });
                        pass.set_pipeline(u_pipe);
                        pass.set_bind_group(0, &u_bg, &[]);
                        let (ugx, ugy, _) = self.gemm_dispatch_xyz(grp.exp.up_ty, ffn_u32, k as u32);
                        pass.dispatch_workgroups(ugx, ugy, z);
                    }
                }

                let sg_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.moe_swiglu_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: scratch.swiglu_dims_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: scratch.gate_act_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: scratch.up_act_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: scratch.swiglu_buf.as_entire_binding() },
                    ],
                });
                pass.set_pipeline(&self.moe_swiglu_pipe);
                pass.set_bind_group(0, &sg_bg, &[]);
                pass.dispatch_workgroups(((total_slots * ffn_dim) as u32).div_ceil(64), 1, 1);

                for grp in &groups {
                    let k = grp.items.len();
                    let act_off = (grp.g_start as u64) * ffn_stride_b;
                    let down_off = (grp.g_start as u64) * emb_stride_b;
                    let act_sz = NonZeroU64::new((k as u64) * ffn_stride_b);
                    let down_sz = NonZeroU64::new((k as u64) * emb_stride_b);

                    if k == 1 {
                        let (d_pipe, d_blk) = self.pipe_and_block(grp.exp.down_ty)?;
                        let d_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &d_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: scratch.gemv_dims_cache[&(emb_dim, ffn_dim, d_blk)].as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(grp.exp.down_buf, grp.exp.down_off, grp.exp.down_sz) },
                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.swiglu_buf, offset: act_off, size: act_sz }) },
                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.down_out_buf, offset: down_off, size: down_sz }) },
                            ],
                        });
                        pass.set_pipeline(d_pipe);
                        pass.set_bind_group(0, &d_bg, &[]);
                        pass.dispatch_workgroups(emb_u32.min(65535), emb_u32.div_ceil(65535), 1);
                    } else {
                        let k_uni = &scratch.batch_dims_cache[&k];
                        let z = (k as u32).div_ceil(16);
                        let (d_pipe, d_blk) = self.gemm_pipe_and_block(grp.exp.down_ty)?;
                        let d_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &d_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: scratch.gemv_dims_cache[&(emb_dim, ffn_dim, d_blk)].as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(grp.exp.down_buf, grp.exp.down_off, grp.exp.down_sz) },
                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.swiglu_buf, offset: act_off, size: act_sz }) },
                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &scratch.down_out_buf, offset: down_off, size: down_sz }) },
                                wgpu::BindGroupEntry { binding: 4, resource: k_uni.as_entire_binding() },
                            ],
                        });
                        pass.set_pipeline(d_pipe);
                        pass.set_bind_group(0, &d_bg, &[]);
                        let (dgx, dgy, _) = self.gemm_dispatch_xyz(grp.exp.down_ty, emb_u32, k as u32);
                        pass.dispatch_workgroups(dgx, dgy, z);
                    }
                }

                let gs_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.moe_gather_sum_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: scratch.gather_dims_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: scratch.down_out_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: scratch.weights_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: scratch.slot_idx_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: scratch.sum_out_buf.as_entire_binding() },
                    ],
                });
                pass.set_pipeline(&self.moe_gather_sum_pipe);
                pass.set_bind_group(0, &gs_bg, &[]);
                pass.dispatch_workgroups(emb_u32.div_ceil(64), m as u32, 1);
            }

            let copy_bytes = (m as u64) * emb_stride_b;
            enc.copy_buffer_to_buffer(&scratch.sum_out_buf, 0, &scratch.staging_buf, 0, copy_bytes);
            self.queue.submit(Some(enc.finish()));
            let (tx, rx) = std::sync::mpsc::channel();
            scratch.staging_buf.slice(..copy_bytes).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()??;
            let view = scratch.staging_buf.slice(..copy_bytes).get_mapped_range();
            let raw: &[f32] = bytemuck::cast_slice(&view);
            let mut out = Vec::with_capacity(m * emb_dim);
            for t in 0..m {
                let base = t * scratch.emb_stride_f;
                out.extend_from_slice(&raw[base..base + emb_dim]);
            }
            drop(view);
            scratch.staging_buf.unmap();
            return Ok(out);
        }

        for (t, (&x, &slots)) in xs.iter().zip(token_slots.iter()).enumerate() {
            if x.len() != emb_dim || slots.is_empty() || slots.len() > scratch.w_stride_f {
                bail!("moe batch token {t} invalid dims");
            }
            self.queue.write_buffer(&scratch.x_buf, (t as u64) * emb_stride_b, bytemuck::cast_slice(x));
            let weights: Vec<f32> = slots.iter().map(|s| s.weight).collect();
            self.queue.write_buffer(&scratch.weights_buf, (t as u64) * w_stride_b, bytemuck::cast_slice(&weights));
        }

        self.queue.write_buffer(
            &scratch.swiglu_dims_buf,
            0,
            bytemuck::bytes_of(&UniformDims {
                a: total_slots as u32,
                b: ffn_dim as u32,
                c: scratch.ffn_stride_f as u32,
                pad: 0,
            }),
        );

        let mut required_dims = Vec::with_capacity(total_slots * 3);
        for &slots in token_slots {
            scratch.sum_dims_cache.entry(slots.len()).or_insert_with(|| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("moe_sum_dims"),
                    contents: bytemuck::bytes_of(&UniformDims {
                        a: slots.len() as u32,
                        b: emb_dim as u32,
                        c: scratch.emb_stride_f as u32,
                        pad: 0,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            });
            for s in slots {
                let (_, gb) = self.pipe_and_block(s.gate_ty)?;
                let (_, ub) = self.pipe_and_block(s.up_ty)?;
                let (_, db) = self.pipe_and_block(s.down_ty)?;
                required_dims.push((ffn_dim, emb_dim, gb));
                required_dims.push((ffn_dim, emb_dim, ub));
                required_dims.push((emb_dim, ffn_dim, db));
            }
        }
        for key in required_dims {
            scratch.gemv_dims_cache.entry(key).or_insert_with(|| {
                let (rows, cols, blk_elems) = key;
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("moe_gemv_dims"),
                    contents: bytemuck::bytes_of(&UniformDims {
                        a: rows as u32,
                        b: cols as u32,
                        c: (cols / blk_elems) as u32,
                        pad: 0,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            });
        }

        let all_fused = token_slots
            .iter()
            .all(|slots| slots.iter().all(|s| self.fused_gu_pipe_and_block(s.gate_ty, s.up_ty).is_some()));

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            let mut g_slot = 0usize;
            for (t, &slots) in token_slots.iter().enumerate() {
                let x_off = (t as u64) * emb_stride_b;
                for s in slots {
                    let out_off = (g_slot as u64) * ffn_stride_b;
                    let r_u32 = ffn_dim as u32;
                    if all_fused {
                        let (gu_pipe, gu_blk) = self.fused_gu_pipe_and_block(s.gate_ty, s.up_ty).unwrap();
                        let gu_dims = &scratch.gemv_dims_cache[&(ffn_dim, emb_dim, gu_blk)];
                        let gu_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &gu_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: gu_dims.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(s.gate_buf, s.gate_off, s.gate_sz) },
                                wgpu::BindGroupEntry { binding: 2, resource: buf_slice_res(s.up_buf, s.up_off, s.up_sz) },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &scratch.x_buf,
                                        offset: x_off,
                                        size: emb_slice_sz,
                                    }),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &scratch.swiglu_buf,
                                        offset: out_off,
                                        size: ffn_slice_sz,
                                    }),
                                },
                            ],
                        });
                        pass.set_pipeline(gu_pipe);
                        pass.set_bind_group(0, &gu_bg, &[]);
                        pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);
                    } else {
                        let (g_pipe, g_blk) = self.pipe_and_block(s.gate_ty)?;
                        let g_dims = &scratch.gemv_dims_cache[&(ffn_dim, emb_dim, g_blk)];
                        let g_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &g_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: g_dims.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(s.gate_buf, s.gate_off, s.gate_sz) },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &scratch.x_buf,
                                        offset: x_off,
                                        size: emb_slice_sz,
                                    }),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &scratch.gate_act_buf,
                                        offset: out_off,
                                        size: ffn_slice_sz,
                                    }),
                                },
                            ],
                        });
                        pass.set_pipeline(g_pipe);
                        pass.set_bind_group(0, &g_bg, &[]);
                        pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);

                        let (u_pipe, u_blk) = self.pipe_and_block(s.up_ty)?;
                        let u_dims = &scratch.gemv_dims_cache[&(ffn_dim, emb_dim, u_blk)];
                        let u_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &u_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: u_dims.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(s.up_buf, s.up_off, s.up_sz) },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &scratch.x_buf,
                                        offset: x_off,
                                        size: emb_slice_sz,
                                    }),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &scratch.up_act_buf,
                                        offset: out_off,
                                        size: ffn_slice_sz,
                                    }),
                                },
                            ],
                        });
                        pass.set_pipeline(u_pipe);
                        pass.set_bind_group(0, &u_bg, &[]);
                        pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);
                    }
                    g_slot += 1;
                }
            }

            if !all_fused {
                let sg_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.moe_swiglu_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: scratch.swiglu_dims_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: scratch.gate_act_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: scratch.up_act_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: scratch.swiglu_buf.as_entire_binding() },
                    ],
                });
                pass.set_pipeline(&self.moe_swiglu_pipe);
                pass.set_bind_group(0, &sg_bg, &[]);
                pass.dispatch_workgroups(((total_slots * ffn_dim) as u32).div_ceil(64), 1, 1);
            }

            let mut d_slot = 0usize;
            for &slots in token_slots {
                for s in slots {
                    let act_off = (d_slot as u64) * ffn_stride_b;
                    let down_off = (d_slot as u64) * emb_stride_b;
                    let (d_pipe, d_blk) = self.pipe_and_block(s.down_ty)?;
                    let d_dims = &scratch.gemv_dims_cache[&(emb_dim, ffn_dim, d_blk)];
                    let d_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &d_pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: d_dims.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(s.down_buf, s.down_off, s.down_sz) },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &scratch.swiglu_buf,
                                    offset: act_off,
                                    size: ffn_slice_sz,
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &scratch.down_out_buf,
                                    offset: down_off,
                                    size: emb_slice_sz,
                                }),
                            },
                        ],
                    });
                    pass.set_pipeline(d_pipe);
                    pass.set_bind_group(0, &d_bg, &[]);
                    let r_u32 = emb_dim as u32;
                    pass.dispatch_workgroups(r_u32.min(65535), r_u32.div_ceil(65535), 1);
                    d_slot += 1;
                }
            }

            let mut sum_slot_start = 0usize;
            for (t, &slots) in token_slots.iter().enumerate() {
                let s_dims = &scratch.sum_dims_cache[&slots.len()];
                let down_off = (sum_slot_start as u64) * emb_stride_b;
                let w_off = (t as u64) * w_stride_b;
                let out_off = (t as u64) * emb_stride_b;
                let down_sz = NonZeroU64::new((slots.len() as u64) * emb_stride_b);
                let w_sz = NonZeroU64::new((slots.len() * 4) as u64);
                let sum_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.moe_weighted_sum_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: s_dims.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &scratch.down_out_buf,
                                offset: down_off,
                                size: down_sz,
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &scratch.weights_buf,
                                offset: w_off,
                                size: w_sz,
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &scratch.sum_out_buf,
                                offset: out_off,
                                size: emb_slice_sz,
                            }),
                        },
                    ],
                });
                pass.set_pipeline(&self.moe_weighted_sum_pipe);
                pass.set_bind_group(0, &sum_bg, &[]);
                pass.dispatch_workgroups((emb_dim as u32).div_ceil(64), 1, 1);
                sum_slot_start += slots.len();
            }
        }

        let copy_bytes = (m as u64) * emb_stride_b;
        enc.copy_buffer_to_buffer(&scratch.sum_out_buf, 0, &scratch.staging_buf, 0, copy_bytes);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        scratch.staging_buf.slice(..copy_bytes).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()??;
        let view = scratch.staging_buf.slice(..copy_bytes).get_mapped_range();
        let raw: &[f32] = bytemuck::cast_slice(&view);
        let mut out = Vec::with_capacity(m * emb_dim);
        for t in 0..m {
            let base = t * scratch.emb_stride_f;
            out.extend_from_slice(&raw[base..base + emb_dim]);
        }
        drop(view);
        scratch.staging_buf.unmap();
        Ok(out)
    }

    pub(super) fn slab_gu_pipe_and_block(&self, gate_ty: GgmlType, up_ty: GgmlType) -> Option<(&wgpu::ComputePipeline, usize)> {
        if gate_ty != up_ty {
            return None;
        }
        match gate_ty {
            GgmlType::Q4K => Some((&self.moe_slab_gu_q4k_pipe, 256)),
            GgmlType::IQ4XS => Some((&self.moe_slab_gu_iq4xs_pipe, 256)),
            _ => None,
        }
    }

    pub(super) fn slab_down_pipe_and_block(&self, down_ty: GgmlType) -> Option<(&wgpu::ComputePipeline, usize)> {
        match down_ty {
            GgmlType::Q4K => Some((&self.moe_slab_down_q4k_pipe, 256)),
            GgmlType::IQ4XS => Some((&self.moe_slab_down_iq4xs_pipe, 256)),
            _ => None,
        }
    }

    /// Execute `m=1` fused-Gate+Up+SwiGLU MoE directly from `hc_scratch.mixed_buf`, apply `hc_combine`
    /// in-place on `hc_scratch.x_buf`, and submit NON-BLOCKING with 0 CPU readbacks or stalls.
    pub fn compute_moe_fused_chained_hc_gpu(
        &self,
        scratch: &mut MoeGpuScratch,
        slots: &[GpuMoeExpert<'_>],
        hc: usize,
    ) -> Result<()> {
        let n_slots = slots.len();
        let emb_dim = scratch.emb_dim;
        let ffn_dim = scratch.ffn_dim;
        if n_slots == 0 || n_slots > scratch.max_slots || n_slots > scratch.w_stride_f {
            bail!("moe_chained invalid n_slots={n_slots}");
        }
        let ffn_stride_b = (scratch.ffn_stride_f * 4) as u64;
        let emb_stride_b = (scratch.emb_stride_f * 4) as u64;
        let ffn_slice_sz = NonZeroU64::new((ffn_dim * 4) as u64);
        let emb_slice_sz = NonZeroU64::new((emb_dim * 4) as u64);

        let weights: Vec<f32> = slots.iter().map(|s| s.weight).collect();
        self.queue.write_buffer(&scratch.weights_buf, 0, bytemuck::cast_slice(&weights));

        scratch.slab_gu_dims_cache.entry((n_slots, hc, (1 << 17) | n_slots, 9)).or_insert_with(|| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("moe_sum_combine_dims"),
                contents: bytemuck::bytes_of(&MoeCombineUniform {
                    n_slots: n_slots as u32,
                    dim: emb_dim as u32,
                    stride: scratch.emb_stride_f as u32,
                    hc: hc as u32,
                    m: 1,
                    top_k: n_slots as u32,
                    sh_base_f: 0,
                    has_shexp: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        });
        for s in slots {
            let (_, gu_blk) = self
                .fused_gu_pipe_and_block(s.gate_ty, s.up_ty)
                .with_context(|| format!("moe_chained requires fused GU ({:?}/{:?})", s.gate_ty, s.up_ty))?;
            let (_, db) = self.pipe_and_block(s.down_ty)?;
            for (rows, cols, blk) in [(ffn_dim, emb_dim, gu_blk), (emb_dim, ffn_dim, db)] {
                scratch.gemv_dims_cache.entry((rows, cols, blk)).or_insert_with(|| {
                    self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("moe_gemv_dims"),
                        contents: bytemuck::bytes_of(&UniformDims {
                            a: rows as u32,
                            b: cols as u32,
                            c: (cols / blk) as u32,
                            pad: 0,
                        }),
                        usage: wgpu::BufferUsages::UNIFORM,
                    })
                });
            }
        }

        // Group dominant >=2 same-(buf, ty) slots into 1 multi-slot slab dispatch (`wid.z = k`)
        let pick_gu_batch = || -> Option<(Vec<usize>, &wgpu::Buffer, &wgpu::Buffer, GgmlType, usize)> {
            let mut best: Option<(Vec<usize>, &wgpu::Buffer, &wgpu::Buffer, GgmlType, usize)> = None;
            for (i, s) in slots.iter().enumerate() {
                let Some((_, blk)) = self.slab_gu_pipe_and_block(s.gate_ty, s.up_ty) else { continue };
                if !s.gate_off.is_multiple_of(4) || !s.up_off.is_multiple_of(4) {
                    continue;
                }
                let gp = s.gate_buf as *const wgpu::Buffer as usize;
                let up = s.up_buf as *const wgpu::Buffer as usize;
                let group: Vec<usize> = slots
                    .iter()
                    .enumerate()
                    .filter(|&(_, x)| {
                        x.gate_buf as *const wgpu::Buffer as usize == gp
                            && x.up_buf as *const wgpu::Buffer as usize == up
                            && x.gate_ty == s.gate_ty
                            && x.up_ty == s.up_ty
                            && x.gate_off.is_multiple_of(4)
                            && x.up_off.is_multiple_of(4)
                    })
                    .map(|(j, _)| j)
                    .take(16)
                    .collect();
                if group.len() >= 2 && best.as_ref().is_none_or(|b| group.len() > b.0.len()) {
                    best = Some((group, s.gate_buf, s.up_buf, s.gate_ty, blk));
                }
                let _ = i;
            }
            best
        };
        let pick_down_batch = || -> Option<(Vec<usize>, &wgpu::Buffer, GgmlType, usize)> {
            let mut best: Option<(Vec<usize>, &wgpu::Buffer, GgmlType, usize)> = None;
            for s in slots {
                let Some((_, blk)) = self.slab_down_pipe_and_block(s.down_ty) else { continue };
                if !s.down_off.is_multiple_of(4) {
                    continue;
                }
                let dp = s.down_buf as *const wgpu::Buffer as usize;
                let group: Vec<usize> = slots
                    .iter()
                    .enumerate()
                    .filter(|&(_, x)| {
                        x.down_buf as *const wgpu::Buffer as usize == dp
                            && x.down_ty == s.down_ty
                            && x.down_off.is_multiple_of(4)
                    })
                    .map(|(j, _)| j)
                    .take(16)
                    .collect();
                if group.len() >= 2 && best.as_ref().is_none_or(|b| group.len() > b.0.len()) {
                    best = Some((group, s.down_buf, s.down_ty, blk));
                }
            }
            best
        };

        let gu_batch = pick_gu_batch();
        let down_batch = pick_down_batch();

        if let Some((ref idxs, _, _, _, gu_blk)) = gu_batch {
            scratch.slab_gu_dims_cache.entry((ffn_dim, emb_dim, gu_blk, scratch.ffn_stride_f)).or_insert_with(|| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("moe_slab_gu_dims"),
                    contents: bytemuck::bytes_of(&UniformDims {
                        a: ffn_dim as u32,
                        b: emb_dim as u32,
                        c: (emb_dim / gu_blk) as u32,
                        pad: scratch.ffn_stride_f as u32,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            });
            let mut offs = [[0u32; 4]; 16];
            for (k, &si) in idxs.iter().enumerate() {
                offs[k] = [(slots[si].gate_off / 4) as u32, (slots[si].up_off / 4) as u32, si as u32, 0];
            }
            self.queue.write_buffer(&scratch.gu_slot_offs_buf, 0, bytemuck::cast_slice(&offs[..idxs.len()]));
        }
        if let Some((ref idxs, _, d_ty, d_blk)) = down_batch {
            let _ = d_ty;
            scratch.slab_down_dims_cache.entry((emb_dim, ffn_dim, d_blk, scratch.emb_stride_f)).or_insert_with(|| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("moe_slab_down_dims"),
                    contents: bytemuck::bytes_of(&UniformDims {
                        a: emb_dim as u32,
                        b: ffn_dim as u32,
                        c: (ffn_dim / d_blk) as u32,
                        pad: scratch.emb_stride_f as u32,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            });
            let mut offs = [[0u32; 4]; 16];
            for (k, &si) in idxs.iter().enumerate() {
                offs[k] = [
                    (slots[si].down_off / 4) as u32,
                    (si * scratch.ffn_stride_f) as u32,
                    (si * scratch.emb_stride_f) as u32,
                    0,
                ];
            }
            self.queue.write_buffer(&scratch.down_slot_offs_buf, 0, bytemuck::cast_slice(&offs[..idxs.len()]));
        }

        let sc_guard = self.hc_scratch.lock().unwrap();
        let hc_epoch = sc_guard.alloc_epoch;
        let hc_mixed_buf = &sc_guard.mixed_buf;
        let hc_x_buf = &sc_guard.x_buf;
        let hc_inj_buf = &sc_guard.inj_buf;

        if scratch.bg_cache.len() > 24_000 {
            scratch.bg_cache.clear();
        }

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            let r_ffn = ffn_dim as u32;
            let r_emb = emb_dim as u32;

            if let Some((ref idxs, g_buf, u_buf, gu_ty, gu_blk)) = gu_batch {
                let (pipe, _) = self.slab_gu_pipe_and_block(gu_ty, gu_ty).unwrap();
                let key = (
                    5u8,
                    (g_buf as *const wgpu::Buffer as usize) ^ ((u_buf as *const wgpu::Buffer as usize) << 1),
                    usize::from(matches!(gu_ty, GgmlType::IQ4XS)),
                    hc_epoch,
                );
                if !scratch.bg_cache.contains_key(&key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: scratch.slab_gu_dims_cache[&(ffn_dim, emb_dim, gu_blk, scratch.ffn_stride_f)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: g_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: u_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: hc_mixed_buf,
                                    offset: 0,
                                    size: emb_slice_sz,
                                }),
                            },
                            wgpu::BindGroupEntry { binding: 4, resource: scratch.swiglu_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &scratch.gu_slot_offs_buf,
                                    offset: 0,
                                    size: NonZeroU64::new(256),
                                }),
                            },
                        ],
                    });
                    scratch.bg_cache.insert(key, bg);
                }
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &scratch.bg_cache[&key], &[]);
                pass.dispatch_workgroups(r_ffn.min(65535), r_ffn.div_ceil(65535), idxs.len() as u32);
            }

            for (g_slot, s) in slots.iter().enumerate() {
                if gu_batch.as_ref().is_some_and(|b| b.0.contains(&g_slot)) {
                    continue;
                }
                let out_off = (g_slot as u64) * ffn_stride_b;
                let (gu_pipe, gu_blk) = self.fused_gu_pipe_and_block(s.gate_ty, s.up_ty).unwrap();
                let gu_key = (
                    1u8,
                    (s.gate_buf as *const wgpu::Buffer as usize) ^ (s.gate_off as usize),
                    g_slot,
                    hc_epoch ^ (s.up_off << 8),
                );
                if !scratch.bg_cache.contains_key(&gu_key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &gu_pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: scratch.gemv_dims_cache[&(ffn_dim, emb_dim, gu_blk)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(s.gate_buf, s.gate_off, s.gate_sz) },
                            wgpu::BindGroupEntry { binding: 2, resource: buf_slice_res(s.up_buf, s.up_off, s.up_sz) },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: hc_mixed_buf,
                                    offset: 0,
                                    size: emb_slice_sz,
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &scratch.swiglu_buf,
                                    offset: out_off,
                                    size: ffn_slice_sz,
                                }),
                            },
                        ],
                    });
                    scratch.bg_cache.insert(gu_key, bg);
                }
                pass.set_pipeline(gu_pipe);
                pass.set_bind_group(0, &scratch.bg_cache[&gu_key], &[]);
                pass.dispatch_workgroups(r_ffn.min(65535), r_ffn.div_ceil(65535), 1);
            }

            if let Some((ref idxs, d_buf, d_ty, d_blk)) = down_batch {
                let (pipe, _) = self.slab_down_pipe_and_block(d_ty).unwrap();
                let key = (6u8, d_buf as *const wgpu::Buffer as usize, usize::from(matches!(d_ty, GgmlType::IQ4XS)), 0u64);
                if !scratch.bg_cache.contains_key(&key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: scratch.slab_down_dims_cache[&(emb_dim, ffn_dim, d_blk, scratch.emb_stride_f)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: d_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: scratch.swiglu_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: scratch.down_out_buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &scratch.down_slot_offs_buf,
                                    offset: 0,
                                    size: NonZeroU64::new(256),
                                }),
                            },
                        ],
                    });
                    scratch.bg_cache.insert(key, bg);
                }
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &scratch.bg_cache[&key], &[]);
                pass.dispatch_workgroups(r_emb.min(65535), r_emb.div_ceil(65535), idxs.len() as u32);
            }

            for (d_slot, s) in slots.iter().enumerate() {
                if down_batch.as_ref().is_some_and(|b| b.0.contains(&d_slot)) {
                    continue;
                }
                let act_off = (d_slot as u64) * ffn_stride_b;
                let down_off = (d_slot as u64) * emb_stride_b;
                let (d_pipe, d_blk) = self.pipe_and_block(s.down_ty)?;
                let d_key = (
                    2u8,
                    (s.down_buf as *const wgpu::Buffer as usize) ^ (s.down_off as usize),
                    d_slot,
                    s.down_off,
                );
                if !scratch.bg_cache.contains_key(&d_key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &d_pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: scratch.gemv_dims_cache[&(emb_dim, ffn_dim, d_blk)].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: buf_slice_res(s.down_buf, s.down_off, s.down_sz) },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &scratch.swiglu_buf,
                                    offset: act_off,
                                    size: ffn_slice_sz,
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &scratch.down_out_buf,
                                    offset: down_off,
                                    size: emb_slice_sz,
                                }),
                            },
                        ],
                    });
                    scratch.bg_cache.insert(d_key, bg);
                }
                pass.set_pipeline(d_pipe);
                pass.set_bind_group(0, &scratch.bg_cache[&d_key], &[]);
                pass.dispatch_workgroups(r_emb.min(65535), r_emb.div_ceil(65535), 1);
            }

            let sc_key = (7u8, hc_x_buf as *const wgpu::Buffer as usize, n_slots, hc_epoch ^ ((hc as u64) << 40));
            if !scratch.bg_cache.contains_key(&sc_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.moe_sum_hc_combine_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: scratch.slab_gu_dims_cache[&(n_slots, hc, (1 << 17) | n_slots, 9)].as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &scratch.down_out_buf,
                                offset: 0,
                                size: NonZeroU64::new((n_slots as u64) * emb_stride_b),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &scratch.weights_buf,
                                offset: 0,
                                size: NonZeroU64::new((n_slots * 4) as u64),
                            }),
                        },
                        wgpu::BindGroupEntry { binding: 3, resource: hc_x_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: hc_inj_buf.as_entire_binding() },
                    ],
                });
                scratch.bg_cache.insert(sc_key, bg);
            }
            pass.set_pipeline(&self.moe_sum_hc_combine_pipe);
            pass.set_bind_group(0, &scratch.bg_cache[&sc_key], &[]);
            pass.dispatch_workgroups(r_emb.div_ceil(64), 1, 1);
        }

        self.queue.submit(Some(enc.finish()));
        Ok(())
    }


}
