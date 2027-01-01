//! Hybrid GPU+CPU MoE & Split-GGUF layer runner (`qwen3moe` / `qwen4exp`).
//!
//! Streams only the Top-K active 2D expert slices from split GGUF shards (`read_tensor_expert_slice`),
//! runs dense router & GPU-friendly expert slices on AMD Vulkan RADV (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_XS`)
//! with automatic Rayon CPU fallback when exceeding VRAM limits or using niche quants (`IQ4_NL`/`BF16`).

use std::time::Instant;

use anyhow::Result;
use serde::Serialize;

use crate::cpu_ref::{gemv_any_cpu, moe_topk_route, silu_swiglu_cpu};
use crate::gguf_tensors::{GgmlType, GgufTensorIndex};
use crate::wgsl_compute::InferGpuEngine;

#[derive(Debug, Clone, Serialize)]
pub struct MoeHybridConfig {
    pub arch: String,
    pub n_layers: usize,
    pub emb_dim: usize,
    pub n_experts: usize,
    pub n_used: usize,
    pub expert_ffn_dim: usize,
    pub shared_ffn_dim: usize,
    pub moe_latent_size: usize,
    pub full_attn_interval: usize,
    pub ssm_inner_size: usize,
    pub ssm_state_size: usize,
}

impl MoeHybridConfig {
    pub fn from_gguf(idx: &GgufTensorIndex) -> Self {
        let a = &idx.arch;
        let get = |s: &str| idx.meta_u32(&format!("{a}.{s}")).unwrap_or(0) as usize;
        Self {
            arch: a.clone(),
            n_layers: idx.n_layers,
            emb_dim: get("embedding_length"),
            n_experts: get("expert_count"),
            n_used: get("expert_used_count"),
            expert_ffn_dim: get("expert_feed_forward_length"),
            shared_ffn_dim: get("expert_shared_feed_forward_length"),
            moe_latent_size: get("moe_latent_size"),
            full_attn_interval: get("full_attention_interval"),
            ssm_inner_size: get("ssm.inner_size"),
            ssm_state_size: get("ssm.state_size"),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct MoeHybridProbeReport {
    pub cfg: MoeHybridConfig,
    pub layer_idx: usize,
    pub shards: usize,
    pub routed_experts: Vec<(usize, f32)>,
    pub expert_gate_type: String,
    pub expert_down_type: String,
    pub has_shared_expert: bool,
    pub gpu_executed: bool,
    pub active_bytes_mb: f64,
    pub full_layer_exps_mb: f64,
    pub latency_ms: f64,
    pub output_l2: f32,
}

fn dispatch_2d(
    gpu: Option<&InferGpuEngine>,
    max_vram_bytes: u64,
    ty: GgmlType,
    raw: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<f32>, bool)> {
    let can_gpu = matches!(
        ty,
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::IQ4XS | GgmlType::MXFP4
    ) && (raw.len() as u64) + 16 <= max_vram_bytes;
    if let Some(eng) = gpu
        && can_gpu
    {
        let buf = eng.upload_storage_bytes("moe_slice", raw);
        let out = eng
            .compute_gemv_batch_shared_x(&[(&buf, ty, rows, cols)], x)?
            .remove(0);
        return Ok((out, true));
    }
    Ok((gemv_any_cpu(ty, raw, x, rows, cols)?, false))
}

/// Probe and execute one live MoE FFN layer directly off split-shard GGUF expert slices.
pub fn probe_moe_layer_live(
    idx: &GgufTensorIndex,
    gpu: Option<&InferGpuEngine>,
    layer_idx: usize,
    x_probe: &[f32],
) -> Result<MoeHybridProbeReport> {
    let cfg = MoeHybridConfig::from_gguf(idx);
    let max_vram = gpu
        .map(|g| g.max_storage_buffer_binding_size() as u64)
        .unwrap_or(0);
    let t0 = Instant::now();

    let router_name = format!("blk.{layer_idx}.ffn_gate_inp.weight");
    let (r_meta, r_raw) = idx.read_tensor_bytes(&router_name)?;
    let r_cols = r_meta.dims[0] as usize;
    let r_rows = r_meta.dims[1] as usize;
    let (router_logits, _) = dispatch_2d(gpu, max_vram, r_meta.ggml_type, &r_raw, x_probe, r_rows, r_cols)?;

    let routed = moe_topk_route(&router_logits, cfg.n_used.max(1));
    let mut y_acc = vec![0.0f32; cfg.emb_dim];
    let mut active_bytes = r_raw.len() as u64;
    let mut gpu_used = false;
    let mut gate_ty = String::new();
    let mut down_ty = String::new();

    let gate_name = format!("blk.{layer_idx}.ffn_gate_exps.weight");
    let up_name = format!("blk.{layer_idx}.ffn_up_exps.weight");
    let down_name = format!("blk.{layer_idx}.ffn_down_exps.weight");
    let has_gate = idx.by_name.contains_key(&gate_name);
    let latent_down_name = format!("blk.{layer_idx}.ffn_latent_down.weight");
    let latent_up_name = format!("blk.{layer_idx}.ffn_latent_up.weight");
    let is_latent = idx.by_name.contains_key(&latent_down_name) && idx.by_name.contains_key(&latent_up_name);
    let full_layer_exps_bytes: u64 = [&gate_name, &up_name, &down_name]
        .iter()
        .filter_map(|n| idx.by_name.get(*n).map(|&i| idx.tensors[i].byte_len))
        .sum();

    type LatentUpTensor = (GgmlType, usize, usize, Vec<u8>);
    let (exp_in, latent_up_w): (Vec<f32>, Option<LatentUpTensor>) = if is_latent {
        let (ld_m, ld_raw) = idx.read_tensor_bytes(&latent_down_name)?;
        let (lu_m, lu_raw) = idx.read_tensor_bytes(&latent_up_name)?;
        let (lat_x, _) = dispatch_2d(gpu, max_vram, ld_m.ggml_type, &ld_raw, x_probe, ld_m.dims[1] as usize, ld_m.dims[0] as usize)?;
        active_bytes += (ld_raw.len() + lu_raw.len()) as u64;
        (lat_x, Some((lu_m.ggml_type, lu_m.dims[1] as usize, lu_m.dims[0] as usize, lu_raw)))
    } else {
        (x_probe.to_vec(), None)
    };
    let mut y_latent = if is_latent { vec![0.0f32; exp_in.len()] } else { Vec::new() };

    for &(e_idx, w) in &routed {
        let (ut, u_rows, u_cols, u_raw) = idx.read_tensor_expert_slice(&up_name, e_idx)?;
        let (dt, d_rows, d_cols, d_raw) = idx.read_tensor_expert_slice(&down_name, e_idx)?;
        let (gt, g_rows, g_cols, g_raw) = if has_gate {
            idx.read_tensor_expert_slice(&gate_name, e_idx)?
        } else {
            (ut, u_rows, u_cols, Vec::new())
        };
        if gate_ty.is_empty() {
            gate_ty = format!("{ut:?}");
            down_ty = format!("{dt:?}");
        }
        active_bytes += (g_raw.len() + u_raw.len() + d_raw.len()) as u64;

        let (u_out, u_gpu) = dispatch_2d(gpu, max_vram, ut, &u_raw, &exp_in, u_rows, u_cols)?;
        let (act, g_gpu) = if has_gate {
            let (g_out, gg) = dispatch_2d(gpu, max_vram, gt, &g_raw, &exp_in, g_rows, g_cols)?;
            (silu_swiglu_cpu(&g_out, &u_out), gg)
        } else {
            // Non-gated ReLU^2 latent MoE activation (Mistral-5-Nano `nemochonk`)
            (u_out.iter().map(|&v| if v > 0.0 { v * v } else { 0.0 }).collect(), false)
        };
        let (d_out, d_gpu) = dispatch_2d(gpu, max_vram, dt, &d_raw, &act, d_rows, d_cols)?;
        gpu_used |= g_gpu || u_gpu || d_gpu;
        let dst_acc = if is_latent { &mut y_latent } else { &mut y_acc };
        for (dst, &src) in dst_acc.iter_mut().zip(d_out.iter()) {
            *dst += w * src;
        }
    }
    if let Some((lut, lu_rows, lu_cols, lu_raw)) = latent_up_w {
        let (proj, l_gpu) = dispatch_2d(gpu, max_vram, lut, &lu_raw, &y_latent, lu_rows, lu_cols)?;
        gpu_used |= l_gpu;
        for (dst, &src) in y_acc.iter_mut().zip(proj.iter()) {
            *dst += src;
        }
    }

    let shexp_u_name = format!("blk.{layer_idx}.ffn_up_shexp.weight");
    let shexp_g_name = format!("blk.{layer_idx}.ffn_gate_shexp.weight");
    let has_shared = idx.by_name.contains_key(&shexp_u_name);
    if has_shared {
        let (su_m, su_raw) = idx.read_tensor_bytes(&shexp_u_name)?;
        let (sd_m, sd_raw) = idx.read_tensor_bytes(&format!("blk.{layer_idx}.ffn_down_shexp.weight"))?;
        active_bytes += (su_raw.len() + sd_raw.len()) as u64;
        let (su, _) = dispatch_2d(gpu, max_vram, su_m.ggml_type, &su_raw, x_probe, su_m.dims[1] as usize, su_m.dims[0] as usize)?;
        let s_act = if idx.by_name.contains_key(&shexp_g_name) {
            let (sg_m, sg_raw) = idx.read_tensor_bytes(&shexp_g_name)?;
            active_bytes += sg_raw.len() as u64;
            let (sg, _) = dispatch_2d(gpu, max_vram, sg_m.ggml_type, &sg_raw, x_probe, sg_m.dims[1] as usize, sg_m.dims[0] as usize)?;
            silu_swiglu_cpu(&sg, &su)
        } else {
            su.iter().map(|&v| if v > 0.0 { v * v } else { 0.0 }).collect()
        };
        let (sd, sd_gpu) = dispatch_2d(gpu, max_vram, sd_m.ggml_type, &sd_raw, &s_act, sd_m.dims[1] as usize, sd_m.dims[0] as usize)?;
        gpu_used |= sd_gpu;
        let gate_scale = if let Ok((_, gw_raw)) = idx.read_tensor_bytes(&format!("blk.{layer_idx}.ffn_gate_inp_shexp.weight")) {
            let dot: f32 = gw_raw
                .as_chunks::<4>()
                .0
                .iter()
                .zip(x_probe.iter())
                .map(|(ch, &xv)| f32::from_le_bytes(*ch) * xv)
                .sum();
            1.0 / (1.0 + (-dot).exp())
        } else {
            1.0
        };
        for (dst, &src) in y_acc.iter_mut().zip(sd.iter()) {
            *dst += gate_scale * src;
        }
    }

    let l2 = y_acc.iter().map(|v| v * v).sum::<f32>().sqrt();
    Ok(MoeHybridProbeReport {
        cfg,
        layer_idx,
        shards: idx.shards.len(),
        routed_experts: routed,
        expert_gate_type: gate_ty,
        expert_down_type: down_ty,
        has_shared_expert: has_shared,
        gpu_executed: gpu_used,
        active_bytes_mb: (active_bytes as f64) / (1024.0 * 1024.0),
        full_layer_exps_mb: (full_layer_exps_bytes as f64) / (1024.0 * 1024.0),
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        output_l2: l2,
    })
}
