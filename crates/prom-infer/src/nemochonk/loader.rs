//! GGUF loader for `Mistral-5-Nano` (`nemochonk`), packing static GPU weights & multi-bank MXFP4 slab.

use std::fs::File;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result, bail};

use crate::gguf_tensors::GgufTensorIndex;
use crate::qwen4_moe::config::{
    MatWeight, TensorSliceDesc, decode_row_f32, linux_gtt_free_bytes, linux_vram_free_bytes,
    read_tensor_f32_vec,
};
use crate::tokenizer::GgufBpeTokenizer;
use crate::wgsl_compute::InferGpuEngine;

use super::*;

impl NemochonkModel {
    pub fn load(path: &Path, use_gpu: bool) -> Result<Self> {
        let idx = GgufTensorIndex::open(path)?;
        let cfg = NemochonkConfig::from_gguf(&idx)?;
        let tok = GgufBpeTokenizer::from_gguf(&idx)?;
        let gpu = if use_gpu {
            Some(InferGpuEngine::new()?)
        } else {
            None
        };
        let mut shards = Vec::with_capacity(idx.shards.len());
        for sp in &idx.shards {
            let f = File::open(sp).with_context(|| format!("open shard {}", sp.display()))?;
            shards.push(MappedShard::open(f)?);
        }

        let tok_embd = TensorSliceDesc::from_2d(&idx, "token_embd.weight")?;
        let hc_head_w = HcReadWeight::load(&idx, "hc_head_read.weight", "output_norm.weight", gpu.as_ref())?;
        let output = MatWeight::load(&idx, "output.weight", gpu.as_ref())?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut u_max = 0u64;
        let mut d_max = 0u64;
        for il in 0..cfg.n_layers {
            let p = format!("blk.{il}");
            let hc_attn_read = HcReadWeight::load(
                &idx,
                &format!("{p}.hc_attn_read.weight"),
                &format!("{p}.attn_norm.weight"),
                gpu.as_ref(),
            )?;
            let hc_attn_write = HcWriteWeight::load(
                &idx,
                &format!("{p}.hc_attn_mix.weight"),
                &format!("{p}.hc_attn_write.weight"),
                gpu.as_ref(),
            )?;

            let attn = if cfg.is_recr[il] {
                let qkvg = MatWeight::load_concat(
                    &idx,
                    &[
                        &format!("{p}.attn_q.weight"),
                        &format!("{p}.attn_k.weight"),
                        &format!("{p}.attn_v.weight"),
                        &format!("{p}.attn_gate.weight"),
                    ],
                    &format!("{p}.qkvg"),
                    gpu.as_ref(),
                )?;
                let ab = MatWeight::load_concat(
                    &idx,
                    &[
                        &format!("{p}.ssm_alpha.weight"),
                        &format!("{p}.ssm_beta.weight"),
                    ],
                    &format!("{p}.ab"),
                    gpu.as_ref(),
                )?;
                let conv1d = read_tensor_f32_vec(&idx, &format!("{p}.ssm_conv1d.weight"))?;
                let dt_bias = read_tensor_f32_vec(&idx, &format!("{p}.ssm_dt.bias"))?;
                let ssm_a = read_tensor_f32_vec(&idx, &format!("{p}.ssm_a.weight"))?;
                let ssm_norm = read_tensor_f32_vec(&idx, &format!("{p}.ssm_norm.weight"))?;
                let conv1d_gpu = gpu.as_ref().map(|eng| {
                    eng.upload_storage_bytes("nemo_conv1d", bytemuck::cast_slice(&conv1d))
                });
                let gdp_meta_gpu = gpu.as_ref().map(|eng| {
                    let mut packed = Vec::with_capacity(dt_bias.len() + ssm_a.len());
                    packed.extend_from_slice(&dt_bias);
                    packed.extend_from_slice(&ssm_a);
                    eng.upload_storage_bytes("nemo_gdp_meta", bytemuck::cast_slice(&packed))
                });
                let ssm_norm_gpu = gpu.as_ref().map(|eng| {
                    eng.upload_storage_bytes("nemo_ssm_norm", bytemuck::cast_slice(&ssm_norm))
                });
                NemoAttnWeights::Recr {
                    qkvg,
                    ab,
                    conv1d,
                    conv1d_gpu,
                    dt_bias,
                    ssm_a,
                    gdp_meta_gpu,
                    ssm_norm,
                    ssm_norm_gpu,
                    wo: MatWeight::load(&idx, &format!("{p}.attn_output.weight"), gpu.as_ref())?,
                }
            } else {
                let wq = MatWeight::load(&idx, &format!("{p}.attn_q.weight"), gpu.as_ref())?;
                let wk = MatWeight::load(&idx, &format!("{p}.attn_k.weight"), gpu.as_ref())?;
                let wv = MatWeight::load(&idx, &format!("{p}.attn_v.weight"), gpu.as_ref())?;
                let wo = MatWeight::load(&idx, &format!("{p}.attn_output.weight"), gpu.as_ref())?;
                let q_norm_w = read_tensor_f32_vec(&idx, &format!("{p}.indexer.q_norm.weight"))?;
                let q_norm_b = read_tensor_f32_vec(&idx, &format!("{p}.indexer.q_norm.bias"))?;
                let k_norm_w = read_tensor_f32_vec(&idx, &format!("{p}.indexer.k_norm.weight"))?;
                let k_norm_b = read_tensor_f32_vec(&idx, &format!("{p}.indexer.k_norm.bias"))?;
                let pack_wb = |w: &[f32], b: &[f32]| -> Vec<f32> {
                    let mut v = Vec::with_capacity(w.len() + b.len());
                    v.extend_from_slice(w);
                    v.extend_from_slice(b);
                    v
                };
                let q_norm_gpu = gpu.as_ref().map(|eng| {
                    eng.upload_storage_bytes("nemo_idx_qn", bytemuck::cast_slice(&pack_wb(&q_norm_w, &q_norm_b)))
                });
                let k_norm_gpu = gpu.as_ref().map(|eng| {
                    eng.upload_storage_bytes("nemo_idx_kn", bytemuck::cast_slice(&pack_wb(&k_norm_w, &k_norm_b)))
                });
                let indexer = IndexerWeights {
                    attn_k: MatWeight::load(&idx, &format!("{p}.indexer.attn_k.weight"), gpu.as_ref())?,
                    attn_q_b: MatWeight::load(&idx, &format!("{p}.indexer.attn_q_b.weight"), gpu.as_ref())?,
                    proj: MatWeight::load(&idx, &format!("{p}.indexer.proj.weight"), gpu.as_ref())?,
                    q_norm_w,
                    q_norm_b,
                    k_norm_w,
                    k_norm_b,
                    q_norm_gpu,
                    k_norm_gpu,
                };
                NemoAttnWeights::Mqa { wq, wk, wv, wo, indexer: Box::new(indexer) }
            };

            let ffn = if cfg.n_ff_exp_arr[il] > 0 {
                let hc_read = HcReadWeight::load(
                    &idx,
                    &format!("{p}.hc_ffn_read.weight"),
                    &format!("{p}.ffn_norm.weight"),
                    gpu.as_ref(),
                )?;
                let hc_write = HcWriteWeight::load(
                    &idx,
                    &format!("{p}.hc_ffn_mix.weight"),
                    &format!("{p}.hc_ffn_write.weight"),
                    gpu.as_ref(),
                )?;
                let hc_moe_read = HcReadWeight::load(
                    &idx,
                    &format!("{p}.hc_moe_read.weight"),
                    &format!("{p}.ffn_pre_exp_norm.weight"),
                    gpu.as_ref(),
                )?;
                let gate_inp = MatWeight::load(&idx, &format!("{p}.ffn_gate_inp.weight"), gpu.as_ref())?;
                let exp_probs_b = read_tensor_f32_vec(&idx, &format!("{p}.exp_probs_b.bias"))?;
                let exp_probs_gpu = gpu.as_ref().map(|eng| {
                    eng.upload_storage_bytes("nemo_exp_probs", bytemuck::cast_slice(&exp_probs_b))
                });
                let latent_down = MatWeight::load(&idx, &format!("{p}.ffn_latent_down.weight"), gpu.as_ref())?;
                let latent_up = MatWeight::load(&idx, &format!("{p}.ffn_latent_up.weight"), gpu.as_ref())?;
                let routed_norm = read_tensor_f32_vec(&idx, &format!("{p}.ffn_routed_norm.weight"))?;
                let routed_norm_gpu = gpu.as_ref().map(|eng| {
                    eng.upload_storage_bytes("nemo_routed_norm", bytemuck::cast_slice(&routed_norm))
                });
                let up_shexp = MatWeight::load(&idx, &format!("{p}.ffn_up_shexp.weight"), gpu.as_ref())?;
                let down_shexp = MatWeight::load(&idx, &format!("{p}.ffn_down_shexp.weight"), gpu.as_ref())?;
                let up_exps = TensorSliceDesc::from_3d(&idx, &format!("{p}.ffn_up_exps.weight"))?;
                let down_exps = TensorSliceDesc::from_3d(&idx, &format!("{p}.ffn_down_exps.weight"))?;
                u_max = u_max.max(up_exps.slice_bytes);
                d_max = d_max.max(down_exps.slice_bytes);
                NemoFfnWeights::Moe(Box::new(NemoMoeWeights {
                    hc_read,
                    hc_write,
                    hc_moe_read,
                    gate_inp,
                    exp_probs_b,
                    exp_probs_gpu,
                    latent_down,
                    latent_up,
                    routed_norm,
                    routed_norm_gpu,
                    up_shexp,
                    down_shexp,
                    up_exps,
                    down_exps,
                }))
            } else if cfg.n_ff_arr[il] > 0 {
                let hc_read = HcReadWeight::load(
                    &idx,
                    &format!("{p}.hc_ffn_read.weight"),
                    &format!("{p}.ffn_norm.weight"),
                    gpu.as_ref(),
                )?;
                let hc_write = HcWriteWeight::load(
                    &idx,
                    &format!("{p}.hc_ffn_mix.weight"),
                    &format!("{p}.hc_ffn_write.weight"),
                    gpu.as_ref(),
                )?;
                NemoFfnWeights::Dense(Box::new(NemoDenseWeights {
                    hc_read,
                    hc_write,
                    up: MatWeight::load(&idx, &format!("{p}.ffn_up.weight"), gpu.as_ref())?,
                    down: MatWeight::load(&idx, &format!("{p}.ffn_down.weight"), gpu.as_ref())?,
                }))
            } else {
                NemoFfnWeights::None
            };

            layers.push(NemochonkLayer {
                hc_attn_read,
                hc_attn_write,
                attn,
                ffn,
            });
        }

        // Size multi-bank GPU slab across remaining free VRAM+GTT (leaving headroom so RADV stays healthy).
        let max_m = std::env::var("PROM_NEMO_PREFILL_M")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(32)
            .clamp(1, 64);
        let state = NemochonkState::new(&cfg, gpu.as_ref());
        let gpu_rt = gpu.as_ref().map(|eng| Mutex::new(NemoGpuRuntime::new(eng, &cfg, max_m)));

        // Size GPU expert slab to stay inside pure dedicated VRAM when the full 95B model exceeds VRAM+GTT,
        // keeping high-bandwidth GDDR6 for hot experts and leaving system RAM free for OS page cache.
        let exp_bytes = (u_max.next_multiple_of(256) + d_max.next_multiple_of(256)).max(1);
        let target_slots = if let Ok(v) = std::env::var("PROM_NEMO_SLAB_SLOTS")
            && let Ok(n) = v.trim().parse::<usize>()
        {
            n
        } else if let Some(eng) = gpu.as_ref() {
            let max_bind = (eng.max_storage_buffer_binding_size() as u64).min(eng.max_buffer_size());
            let spb = (max_bind / u_max.max(d_max).next_multiple_of(256).max(1)).max(1) as usize;
            let hard_cap = eng.nemo_max_slab_banks() * spb;
            let vram_free = linux_vram_free_bytes().unwrap_or(0);
            let reserve = 768u64 * 1024 * 1024;
            let vram_fit = (vram_free.saturating_sub(reserve) / exp_bytes) as usize;
            vram_fit.clamp(256, hard_cap)
        } else {
            0
        };

        let slab = if let Some(eng) = gpu.as_ref() {
            NemoExpertSlab::new(eng, target_slots, u_max, d_max, cfg.n_layers, cfg.n_experts)?
        } else {
            None
        };
        let actual_slots = slab.as_ref().map(|s| s.max_slots).unwrap_or(0);
        if std::env::var("PROM_PROFILE").is_ok() {
            let vf = linux_vram_free_bytes().unwrap_or(0) as f64 / 1e9;
            let gf = linux_gtt_free_bytes().unwrap_or(0) as f64 / 1e9;
            eprintln!(
                "[nemochonk-load] layers={} gpu={} u_max={} d_max={} target={} slab_slots={} ({:.2} GiB) free_vram={:.2}G free_gtt={:.2}G max_m={}",
                cfg.n_layers,
                gpu.is_some(),
                u_max,
                d_max,
                target_slots,
                actual_slots,
                (actual_slots as u64 * exp_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
                vf,
                gf,
                max_m,
            );
        }

        let ram_cap = if actual_slots > 0 { 0 } else { 4096 };
        Ok(Self {
            cfg,
            tok,
            gpu,
            shards,
            tok_embd,
            hc_head_cpu: hc_head_w.cpu,
            hc_head_gpu: hc_head_w.gpu,
            output,
            layers,
            slab,
            experts_cache: Mutex::new(NemoExpertLru::new(actual_slots, ram_cap)),
            gpu_rt,
            state: Mutex::new(state),
        })
    }

    pub fn backend_label(&self) -> (&'static str, String) {
        if let Some(g) = &self.gpu {
            ("wgpu-vulkan-nemochonk", g.adapter_name.clone())
        } else {
            ("cpu-rayon", "host-cpu".to_string())
        }
    }

    pub(super) fn read_token_embd(&self, token_id: u32) -> Result<Vec<f32>> {
        let row = token_id as usize;
        if row >= self.tok_embd.rows {
            bail!("token_id {token_id} >= vocab {}", self.tok_embd.rows);
        }
        let mut raw = vec![0u8; self.tok_embd.row_bytes as usize];
        self.shards[self.tok_embd.shard_idx].read_into(
            self.tok_embd.file_offset + (row as u64) * self.tok_embd.row_bytes,
            &mut raw,
        )?;
        decode_row_f32(self.tok_embd.ty, self.tok_embd.cols, &raw)
    }

    pub fn prewarm(&self) -> Result<()> {
        let (Some(eng), Some(slab)) = (self.gpu.as_ref(), self.slab.as_ref()) else {
            return Ok(());
        };
        let mut free_left = {
            let cache = self.experts_cache.lock().unwrap();
            cache.free_slots.len()
        };
        if free_left == 0 {
            return Ok(());
        }
        // Populate hot slab evenly across all 28 MoE layers so early hits are instant across layers.
        let moe_layers: Vec<usize> = self
            .layers
            .iter()
            .enumerate()
            .filter_map(|(il, l)| matches!(l.ffn, NemoFfnWeights::Moe { .. }).then_some(il))
            .collect();
        if moe_layers.is_empty() {
            return Ok(());
        }
        let per_layer = (free_left / moe_layers.len()).min(self.cfg.n_experts);
        if per_layer == 0 {
            return Ok(());
        }
        let exp_ids: Vec<usize> = (0..per_layer).collect();
        for &il in &moe_layers {
            if let NemoFfnWeights::Moe(m_w) = &self.layers[il].ffn {
                let mut cache = self.experts_cache.lock().unwrap();
                for &eid in &exp_ids {
                    if free_left == 0 {
                        break;
                    }
                    if cache.vram_map.contains_key(&(il, eid)) {
                        continue;
                    }
                    if let Some(slot_idx) = cache.free_slots.pop() {
                        free_left -= 1;
                        let u_off = m_w.up_exps.file_offset + (eid as u64) * m_w.up_exps.slice_bytes;
                        let d_off = m_w.down_exps.file_offset + (eid as u64) * m_w.down_exps.slice_bytes;
                        if let (Some(u_sl), Some(d_sl)) = (
                            self.shards[m_w.up_exps.shard_idx].mapped_slice(u_off, m_w.up_exps.slice_bytes as usize),
                            self.shards[m_w.down_exps.shard_idx].mapped_slice(d_off, m_w.down_exps.slice_bytes as usize),
                        ) {
                            slab.write_slot_slices(eng, slot_idx, u_sl, d_sl);
                        } else {
                            let mut u_buf = vec![0u8; m_w.up_exps.slice_bytes as usize];
                            let mut d_buf = vec![0u8; m_w.down_exps.slice_bytes as usize];
                            self.shards[m_w.up_exps.shard_idx].read_into(u_off, &mut u_buf)?;
                            self.shards[m_w.down_exps.shard_idx].read_into(d_off, &mut d_buf)?;
                            slab.write_slot_slices(eng, slot_idx, &u_buf, &d_buf);
                        }
                        slab.set_lut_entry(eng, self.cfg.n_experts, il, eid, slot_idx);
                        cache.insert_vram((il, eid), NemoSlotLoc { slot_idx });
                    }
                }
            }
        }
        eng.flush_wait();
        Ok(())
    }
}
