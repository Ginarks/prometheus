//! GGUF model loader, layer construction, and resident 3-bank expert slab population.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, bail};

use crate::gguf_tensors::GgufTensorIndex;
use crate::qwen4_vision::{Qwen4VisionModel, discover_mmproj_for_model};
use crate::tokenizer::GgufBpeTokenizer;
use crate::wgsl_compute::InferGpuEngine;

use super::*;

pub(super) fn load_qwen4_layer(
    idx: &GgufTensorIndex,
    cfg: &Qwen4MoeConfig,
    gpu: Option<&InferGpuEngine>,
    il: usize,
    is_recr: bool,
    has_ple_layer: bool,
) -> Result<Qwen4MoeLayer> {
    let p = format!("blk.{il}");
    let (hc_attn, hc_ffn, attn_norm, ffn_norm) = if cfg.hc > 1 {
        (
            Some(HcMixerWeights::load(idx, &format!("{p}.hc_attn"), gpu)?),
            Some(HcMixerWeights::load(idx, &format!("{p}.hc_ffn"), gpu)?),
            None,
            None,
        )
    } else {
        (
            None,
            None,
            Some(read_tensor_f32_vec(idx, &format!("{p}.attn_norm.weight"))?),
            Some(read_tensor_f32_vec(idx, &format!("{p}.ffn_norm.weight"))?),
        )
    };

    let ple = if has_ple_layer {
        Some(PleLayerWeights {
            key: MatWeight::load(idx, &format!("{p}.ple_key.weight"), gpu)?,
            value: MatWeight::load(idx, &format!("{p}.ple_value.weight"), gpu)?,
            norm_key: read_tensor_f32_vec(idx, &format!("{p}.ple_norm_key.weight"))?,
            norm_query: read_tensor_f32_vec(idx, &format!("{p}.ple_norm_query.weight"))?,
            norm_conv: read_tensor_f32_vec(idx, &format!("{p}.ple_norm_conv.weight"))?,
            conv1d: read_tensor_f32_vec(idx, &format!("{p}.ple_conv1d.weight"))?,
        })
    } else {
        None
    };

    let attn = if is_recr {
        let conv1d = read_tensor_f32_vec(idx, &format!("{p}.ssm_conv1d.weight"))?;
        let dt_bias = read_tensor_f32_vec(idx, &format!("{p}.ssm_dt.bias"))?;
        let ssm_a = read_tensor_f32_vec(idx, &format!("{p}.ssm_a"))?;
        let ssm_norm = read_tensor_f32_vec(idx, &format!("{p}.ssm_norm.weight"))?;
        let conv1d_gpu = gpu.map(|eng| eng.upload_storage_bytes("gdn_conv1d", bytemuck::cast_slice(&conv1d)));
        let meta_gpu = gpu.map(|eng| {
            let mut packed = Vec::with_capacity(dt_bias.len() + ssm_a.len() + ssm_norm.len());
            packed.extend_from_slice(&dt_bias);
            packed.extend_from_slice(&ssm_a);
            packed.extend_from_slice(&ssm_norm);
            eng.upload_storage_bytes("gdn_meta", bytemuck::cast_slice(&packed))
        });
        LayerAttnWeights::Linear {
            qkv_gate: MatWeight::load(idx, &format!("{p}.attn_qkv_gate.weight"), gpu)?,
            beta_alpha: MatWeight::load(idx, &format!("{p}.ssm_beta_alpha.weight"), gpu)?,
            conv1d,
            dt_bias,
            ssm_a,
            ssm_norm,
            conv1d_gpu,
            meta_gpu,
            ssm_out: MatWeight::load(idx, &format!("{p}.ssm_out.weight"), gpu)?,
        }
    } else {
        let q = MatWeight::load(idx, &format!("{p}.attn_q.weight"), gpu)?;
        let gated_q = q.rows == 2 * cfg.n_heads * cfg.head_dim;
        let q_norm = idx
            .by_name
            .contains_key(&format!("{p}.attn_q_norm.weight"))
            .then(|| read_tensor_f32_vec(idx, &format!("{p}.attn_q_norm.weight")))
            .transpose()?;
        let k_norm = idx
            .by_name
            .contains_key(&format!("{p}.attn_k_norm.weight"))
            .then(|| read_tensor_f32_vec(idx, &format!("{p}.attn_k_norm.weight")))
            .transpose()?;
        let qk_norm_gpu = gpu.map(|eng| {
            let mut packed = Vec::with_capacity(2 * cfg.head_dim);
            if let Some(qn) = &q_norm {
                packed.extend_from_slice(qn);
            } else {
                packed.resize(cfg.head_dim, 1.0);
            }
            if let Some(kn) = &k_norm {
                packed.extend_from_slice(kn);
            } else {
                packed.resize(2 * cfg.head_dim, 1.0);
            }
            eng.upload_storage_bytes("full_qk_norm", bytemuck::cast_slice(&packed))
        });
        LayerAttnWeights::Full {
            q,
            k: MatWeight::load(idx, &format!("{p}.attn_k.weight"), gpu)?,
            v: MatWeight::load(idx, &format!("{p}.attn_v.weight"), gpu)?,
            o: MatWeight::load(idx, &format!("{p}.attn_output.weight"), gpu)?,
            q_norm,
            k_norm,
            qk_norm_gpu,
            gated_q,
        }
    };

    let ffn_gate_inp = MatWeight::load(idx, &format!("{p}.ffn_gate_inp.weight"), gpu)?;
    let gate_exps = TensorSliceDesc::from_3d(idx, &format!("{p}.ffn_gate_exps.weight"))?;
    let up_exps = TensorSliceDesc::from_3d(idx, &format!("{p}.ffn_up_exps.weight"))?;
    let down_exps = TensorSliceDesc::from_3d(idx, &format!("{p}.ffn_down_exps.weight"))?;

    let shexp_gate_inp = idx
        .by_name
        .contains_key(&format!("{p}.ffn_gate_inp_shexp.weight"))
        .then(|| read_tensor_f32_vec(idx, &format!("{p}.ffn_gate_inp_shexp.weight")))
        .transpose()?;
    let shexp_gate_inp_gpu = shexp_gate_inp
        .as_deref()
        .and_then(|v| gpu.map(|eng| eng.upload_storage_bytes("shexp_ginp", bytemuck::cast_slice(v))));
    let shexp_gate = MatWeight::load_opt(idx, &format!("{p}.ffn_gate_shexp.weight"), gpu)?;
    let shexp_up = MatWeight::load_opt(idx, &format!("{p}.ffn_up_shexp.weight"), gpu)?;
    let shexp_down = MatWeight::load_opt(idx, &format!("{p}.ffn_down_shexp.weight"), gpu)?;

    Ok(Qwen4MoeLayer {
        hc_attn,
        hc_ffn,
        attn_norm,
        ffn_norm,
        ple,
        attn,
        ffn_gate_inp,
        gate_exps,
        up_exps,
        down_exps,
        shexp_gate_inp,
        shexp_gate_inp_gpu,
        shexp_gate,
        shexp_up,
        shexp_down,
    })
}


impl Qwen4MoeModel {
    pub fn load(path: &Path, use_gpu: bool) -> Result<Self> {
        Self::load_with_mmproj(path, None, use_gpu)
    }

    pub fn load_with_mmproj(path: &Path, mmproj: Option<&Path>, use_gpu: bool) -> Result<Self> {
        let mmproj_path = mmproj
            .map(PathBuf::from)
            .or_else(|| discover_mmproj_for_model(path));
        let idx = GgufTensorIndex::open(path)?;
        let cfg = Qwen4MoeConfig::from_gguf(&idx)?;
        let tok = GgufBpeTokenizer::from_gguf(&idx)?;
        let gpu = if use_gpu { Some(InferGpuEngine::new()?) } else { None };
        let shards: Vec<File> = idx
            .shards
            .iter()
            .map(|p| File::open(p).with_context(|| format!("opening shard {}", p.display())))
            .collect::<Result<Vec<_>>>()?;

        let tok_embd = TensorSliceDesc::from_2d(&idx, "token_embd.weight")?;
        let ple_embd = if cfg.has_ple {
            Some(TensorSliceDesc::from_2d(&idx, "per_layer_token_embd.weight")?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for il in 0..cfg.n_layers {
            layers.push(load_qwen4_layer(&idx, &cfg, gpu.as_ref(), il, cfg.is_recr[il], cfg.ple_layers[il])?);
        }

        let mtp = if cfg.nextn_predict_layers > 0
            && idx.by_name.contains_key(&format!("blk.{}.nextn.eh_proj.weight", cfg.n_layers))
        {
            let ml = cfg.n_layers;
            let p = format!("blk.{ml}.nextn");
            let enorm = read_tensor_f32_vec(&idx, &format!("{p}.enorm.weight"))?;
            let hnorm = read_tensor_f32_vec(&idx, &format!("{p}.hnorm.weight"))?;
            let eh_proj = MatWeight::load(&idx, &format!("{p}.eh_proj.weight"), gpu.as_ref())?;
            let layer = load_qwen4_layer(&idx, &cfg, gpu.as_ref(), ml, false, false)?;
            let (hc_head, output_norm) = if cfg.hc > 1 {
                (
                    Some(HcMixerWeights::load(&idx, &format!("{p}.hc_head"), gpu.as_ref())?),
                    None,
                )
            } else {
                (
                    None,
                    idx.by_name
                        .contains_key(&format!("{p}.norm.weight"))
                        .then(|| read_tensor_f32_vec(&idx, &format!("{p}.norm.weight")))
                        .transpose()?,
                )
            };
            Some(Qwen4MtpBlock {
                layer_idx: ml,
                enorm,
                hnorm,
                eh_proj,
                layer,
                hc_head,
                output_norm,
            })
        } else {
            None
        };

        let (hc_head, output_norm) = if cfg.hc > 1 {
            (
                Some(HcMixerWeights::load(&idx, "output_hc", gpu.as_ref())?),
                None,
            )
        } else {
            (None, Some(read_tensor_f32_vec(&idx, "output_norm.weight")?))
        };

        let output_name = if idx.by_name.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output = MatWeight::load(&idx, output_name, gpu.as_ref())?;
        let state = Qwen4MoeState::new(&cfg, gpu.as_ref());
        let gpu_scratch = gpu.as_ref().map(|eng| {
            Mutex::new(eng.new_moe_scratch_batched(cfg.n_expert_used + 2, 64, cfg.emb_dim, cfg.expert_ffn_dim.max(1)))
        });
        let moe_arena = gpu.as_ref().map(|eng| Mutex::new(eng.new_moe_transient_arena(64 * 1024 * 1024)));
        let gdn_scratch = if cfg.is_recr.iter().any(|&r| r) {
            gpu.as_ref().map(|eng| {
                let n_qkv = 2 * cfg.ssm_n_group * cfg.ssm_d_state + cfg.ssm_d_inner;
                let v_dim = cfg.ssm_dt_rank * cfg.ssm_d_state;
                let ba_dim = 2 * cfg.ssm_dt_rank;
                Mutex::new(eng.new_gdn_scratch(64, cfg.emb_dim, n_qkv, v_dim, ba_dim))
            })
        } else {
            None
        };
        let full_scratch = gpu.as_ref().map(|eng| {
            Mutex::new(eng.new_full_attn_scratch(
                64,
                cfg.emb_dim,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                cfg.rope_dim,
            ))
        });

        let (g_max, u_max, d_max) = layers.iter().fold((0u64, 0u64, 0u64), |(ga, ua, da), l| {
            (
                ga.max(l.gate_exps.slice_bytes),
                ua.max(l.up_exps.slice_bytes),
                da.max(l.down_exps.slice_bytes),
            )
        });

        let total_model_experts = cfg.n_layers * cfg.n_experts;
        let exp_bytes = (g_max.next_multiple_of(256)
            + u_max.next_multiple_of(256)
            + d_max.next_multiple_of(256))
        .max(1_700_000);
        let max_vram_experts = if let Ok(v) = std::env::var("PROM_VRAM_EXPERTS")
            && let Ok(n) = v.trim().parse::<usize>()
        {
            n
        } else {
            let reserve = if mmproj_path.is_some() { 1600u64 } else { 896u64 } * 1024 * 1024;
            match linux_vram_free_bytes() {
                Some(free) => ((free.saturating_sub(reserve)) / exp_bytes) as usize,
                None => 2800,
            }
        }
        .min(16_384);

        let all_layers_slab3_ok = cfg.hc > 1
            && hc_head.is_some()
            && cfg.n_experts > 0
            && cfg.n_experts <= 512
            && cfg.n_expert_used <= 16
            && gpu.as_ref().is_some_and(|eng| {
                layers.iter().all(|l| {
                    eng.slab3_gu_pipe_and_block(l.gate_exps.ty, l.up_exps.ty).is_some()
                        && eng.slab3_down_pipe_and_block(l.down_exps.ty).is_some()
                        && l.hc_attn.is_some()
                        && l.hc_ffn.is_some()
                        && l.ffn_gate_inp.gpu.is_some()
                })
            });
        let resident_slots = if all_layers_slab3_ok
            && std::env::var("PROM_RESIDENT_MOE").map(|v| v.trim() != "0").unwrap_or(true)
            && let Some(eng) = gpu.as_ref()
        {
            let max_bind = (eng.max_storage_buffer_binding_size() as u64).min(eng.max_buffer_size());
            let max_per_slot = g_max.next_multiple_of(256).max(u_max.next_multiple_of(256)).max(d_max.next_multiple_of(256)).max(1);
            let max_spb = (max_bind / max_per_slot).max(1) as usize;
            let free_pool = linux_vram_free_bytes().unwrap_or(0) + linux_gtt_free_bytes().unwrap_or(0);
            let need_pool = (total_model_experts as u64) * exp_bytes + 4u64 * 1024 * 1024 * 1024;
            if std::env::var("PROM_PROFILE").is_ok() {
                eprintln!(
                    "[resident-check] ok={all_layers_slab3_ok} tot={total_model_experts} max_spb={max_spb} free_gb={:.2} need_gb={:.2}",
                    free_pool as f64 / 1e9,
                    need_pool as f64 / 1e9,
                );
            }
            if total_model_experts > 0 && total_model_experts <= 3 * max_spb && free_pool >= need_pool {
                Some(total_model_experts)
            } else {
                None
            }
        } else {
            if std::env::var("PROM_PROFILE").is_ok() {
                eprintln!(
                    "[resident-check] disabled: all_layers_slab3_ok={all_layers_slab3_ok} has_ple={} hc={} hc_head={} n_exp={} n_used={}",
                    cfg.has_ple, cfg.hc, hc_head.is_some(), cfg.n_experts, cfg.n_expert_used
                );
            }
            None
        };

        let slab_target_slots = resident_slots.unwrap_or(max_vram_experts);
        let vram_slab = gpu
            .as_ref()
            .and_then(|eng| ExpertVramSlab::new_with_resident(eng, slab_target_slots, g_max, u_max, d_max, resident_slots));
        let slab_slots = vram_slab.as_ref().map(|_| slab_target_slots).unwrap_or(0);
        let ram_cache_cap = if resident_slots.is_some() { 2048 } else { 10500 };

        let model = Self {
            cfg,
            tok,
            gpu,
            gpu_scratch,
            moe_arena,
            gdn_scratch,
            full_scratch,
            shards,
            tok_embd,
            ple_embd,
            layers,
            hc_head,
            output_norm,
            output,
            mtp,
            vram_slab,
            resident_ready: AtomicBool::new(false),
            experts_cache: Mutex::new(ExpertLruCache::new(slab_slots, ram_cache_cap)),
            state: Mutex::new(state),
            mmproj_path,
            vision: Mutex::new(None),
        };
        if resident_slots.is_some() {
            let _ = model.ensure_resident_all();
        }
        Ok(model)
    }

    pub fn has_vision_bridge(&self) -> bool {
        self.mmproj_path.is_some()
    }

    pub fn ensure_vision(&self) -> Result<Arc<Qwen4VisionModel>> {
        let mut guard = self.vision.lock().unwrap();
        if let Some(v) = guard.as_ref() {
            return Ok(v.clone());
        }
        let path = self
            .mmproj_path
            .as_ref()
            .context("no vision mmproj GGUF attached or discovered (pass --mmproj or set PROM_MMPROJ)")?;
        let vm = Arc::new(Qwen4VisionModel::load(path, self.gpu.as_ref())?);
        *guard = Some(vm.clone());
        Ok(vm)
    }

    pub fn backend_label(&self) -> (&'static str, String) {
        if let Some(g) = &self.gpu {
            ("wgpu-vulkan-hybrid", g.adapter_name.clone())
        } else {
            ("cpu-rayon", "host-cpu".to_string())
        }
    }

    pub(super) fn read_row(&self, desc: &TensorSliceDesc, row_idx: usize) -> Result<Vec<f32>> {
        if row_idx >= desc.rows {
            bail!("row {row_idx} out of bounds ({})", desc.rows);
        }
        let mut raw = vec![0u8; desc.row_bytes as usize];
        pread_exact(
            &self.shards[desc.shard_idx],
            desc.file_offset + (row_idx as u64) * desc.row_bytes,
            &mut raw,
        )?;
        decode_row_f32(desc.ty, desc.cols, &raw)
    }


}

impl Qwen4MoeModel {
    pub(super) fn ensure_resident_all(&self) -> Result<()> {
        if self.resident_ready.load(Ordering::Acquire) {
            return Ok(());
        }
        if std::env::var("PROM_ONE_SUBMIT").map(|v| v.trim() == "0").unwrap_or(false) {
            return Ok(());
        }
        let (Some(eng), Some(slab)) = (self.gpu.as_ref(), self.vram_slab.as_ref()) else {
            return Ok(());
        };
        if slab.as_resident3().is_none() || self.cfg.n_layers * self.cfg.n_experts != slab.resident_dir_cap {
            return Ok(());
        }
        let n_exp = self.cfg.n_experts;
        let t_pop = Instant::now();
        let mut dir_table = vec![u32::MAX; self.cfg.n_layers * n_exp];

        for (il, lyr) in self.layers.iter().enumerate() {
            let mut needed = Vec::new();
            {
                let cache = self.experts_cache.lock().unwrap();
                for e in 0..n_exp {
                    if let Some(&(_, slot)) = cache.vram_map.get(&(il, e)) {
                        dir_table[il * n_exp + e] = slot.slot_idx as u32;
                    } else {
                        needed.push(e);
                    }
                }
            }
            if needed.is_empty() {
                continue;
            }
            let read_layer_all = |desc: &TensorSliceDesc| -> Result<Vec<u8>> {
                let mut buf = vec![0u8; (desc.slice_bytes as usize) * n_exp];
                pread_exact(&self.shards[desc.shard_idx], desc.file_offset, &mut buf)?;
                Ok(buf)
            };
            let g_all = read_layer_all(&lyr.gate_exps)?;
            let u_all = read_layer_all(&lyr.up_exps)?;
            let d_all = read_layer_all(&lyr.down_exps)?;
            let g_sz = lyr.gate_exps.slice_bytes as usize;
            let u_sz = lyr.up_exps.slice_bytes as usize;
            let d_sz = lyr.down_exps.slice_bytes as usize;

            let mut cache = self.experts_cache.lock().unwrap();
            for e in needed {
                let Some(slot_idx) = cache.free_slots.pop() else {
                    return Ok(());
                };
                slab.write_slot_slices(
                    eng,
                    slot_idx,
                    &g_all[e * g_sz..(e + 1) * g_sz],
                    &u_all[e * u_sz..(e + 1) * u_sz],
                    &d_all[e * d_sz..(e + 1) * d_sz],
                );
                cache.insert_vram(
                    (il, e),
                    CachedExpertSlot {
                        slot_idx,
                        gate_ty: lyr.gate_exps.ty,
                        gate_sz: g_sz as u64,
                        up_ty: lyr.up_exps.ty,
                        up_sz: u_sz as u64,
                        down_ty: lyr.down_exps.ty,
                        down_sz: d_sz as u64,
                    },
                );
                dir_table[il * n_exp + e] = slot_idx as u32;
            }
            if il % 8 == 7 || il + 1 == self.layers.len() {
                eng.flush_wait();
            }
        }

        if let Some(dir_b) = &slab.dir_buf {
            eng.write_buffer_region(dir_b, 0, bytemuck::cast_slice(&dir_table));
        }
        {
            let mut cache = self.experts_cache.lock().unwrap();
            cache.ram_map.retain(|&(k_il, _), _| k_il >= self.cfg.n_layers);
        }
        self.resident_ready.store(true, Ordering::Release);
        if std::env::var("PROM_PROFILE").is_ok() {
            let vf_gb = linux_vram_free_bytes().unwrap_or(0) as f64 / 1e9;
            let gf_gb = linux_gtt_free_bytes().unwrap_or(0) as f64 / 1e9;
            eprintln!(
                "[resident-3bank] ready=true slots={} spb={} vram_free_gb={:.2} gtt_free_gb={:.2} elapsed={:.1}ms",
                slab.resident_dir_cap,
                slab.slots_per_bank,
                vf_gb,
                gf_gb,
                t_pop.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(())
    }
}
