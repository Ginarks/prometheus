//! `nemochonk` GGUF config parser, layer weight structures, and exact CPU reference kernels.

use anyhow::{Context, Result, bail};

use crate::cpu_ref::rmsnorm_cpu;
use crate::gguf_tensors::GgufTensorIndex;
use crate::qwen4_moe::config::{MatWeight, TensorSliceDesc, read_tensor_f32_vec};
use crate::wgsl_compute::InferGpuEngine;

#[derive(Debug, Clone)]
pub struct NemochonkConfig {
    pub arch: String,
    pub n_layers: usize,
    pub emb_dim: usize,
    pub vocab_size: usize,
    pub hc: usize,
    pub n_heads: usize,
    pub n_kv_heads_arr: Vec<usize>,
    pub head_dim: usize,
    pub rms_eps: f32,
    pub ln_eps: f32,
    pub is_recr: Vec<bool>,
    pub n_ff_arr: Vec<usize>,
    pub n_ff_exp_arr: Vec<usize>,
    pub ssm_d_conv: usize,
    pub ssm_n_group: usize,
    pub ssm_d_state: usize,
    pub ssm_d_inner: usize,
    pub ssm_householder: usize,
    pub ssm_decay_min: Option<f32>,
    pub n_experts: usize,
    pub n_expert_used: usize,
    pub moe_latent_size: usize,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub router_bias_on_logits: bool,
    pub relu_clamp: f32,
    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,
    pub eos_token_id: u32,
    pub bos_token_id: u32,
}

impl NemochonkConfig {
    pub fn from_gguf(idx: &GgufTensorIndex) -> Result<Self> {
        let p = idx.arch.as_str();
        let n_layers = idx
            .meta_u32(&format!("{p}.block_count"))
            .map(|v| v as usize)
            .unwrap_or(idx.n_layers);
        let emb_dim = idx
            .meta_u32(&format!("{p}.embedding_length"))
            .context("missing nemochonk embedding_length")? as usize;
        let vocab_size = idx
            .meta_u32(&format!("{p}.vocab_size"))
            .map(|v| v as usize)
            .unwrap_or(262_144);
        let hc = idx
            .meta_u32(&format!("{p}.hyper_connection.count"))
            .unwrap_or(3) as usize;
        let n_heads = idx
            .meta_u32(&format!("{p}.attention.head_count"))
            .context("missing nemochonk attention.head_count")? as usize;
        let head_dim = idx
            .meta_u32(&format!("{p}.attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(256);
        let rms_eps = idx
            .meta_f32(&format!("{p}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);
        let ln_eps = idx
            .meta_f32(&format!("{p}.attention.layer_norm_epsilon"))
            .unwrap_or(1e-6);

        let kv_vec = idx
            .meta_u64_vec(&format!("{p}.attention.head_count_kv"))
            .context("missing nemochonk attention.head_count_kv array")?;
        let n_kv_heads_arr: Vec<usize> = (0..n_layers)
            .map(|i| kv_vec.get(i).copied().unwrap_or(0) as usize)
            .collect();
        let is_recr: Vec<bool> = n_kv_heads_arr.iter().map(|&k| k == 0).collect();

        let ff_vec = idx
            .meta_u64_vec(&format!("{p}.feed_forward_length"))
            .unwrap_or(&[]);
        let n_ff_arr: Vec<usize> = (0..n_layers)
            .map(|i| ff_vec.get(i).copied().unwrap_or(0) as usize)
            .collect();

        let ff_exp_vec = idx
            .meta_u64_vec(&format!("{p}.expert_feed_forward_length.arr"))
            .unwrap_or(&[]);
        let n_ff_exp_arr: Vec<usize> = (0..n_layers)
            .map(|i| ff_exp_vec.get(i).copied().unwrap_or(0) as usize)
            .collect();

        let ssm_d_conv = idx.meta_u32(&format!("{p}.ssm.conv_kernel")).unwrap_or(4) as usize;
        let ssm_n_group = idx.meta_u32(&format!("{p}.ssm.group_count")).unwrap_or(24) as usize;
        let ssm_d_state = idx.meta_u32(&format!("{p}.ssm.state_size")).unwrap_or(128) as usize;
        let ssm_d_inner = idx.meta_u32(&format!("{p}.ssm.inner_size")).unwrap_or(1536) as usize;
        let ssm_decay_min = idx.meta_f32(&format!("{p}.ssm.decay_min"));

        let n_experts = idx.meta_u32(&format!("{p}.expert_count")).unwrap_or(512) as usize;
        let n_expert_used = idx.meta_u32(&format!("{p}.expert_used_count")).unwrap_or(10) as usize;
        let moe_latent_size = idx.meta_u32(&format!("{p}.moe_latent_size")).unwrap_or(768) as usize;
        let expert_weights_scale = idx
            .meta_f32(&format!("{p}.expert_weights_scale"))
            .unwrap_or(3.16);
        let expert_weights_norm = idx
            .meta_u32(&format!("{p}.expert_weights_norm"))
            .map(|v| v != 0)
            .unwrap_or(true);
        let router_bias_on_logits = idx
            .meta_str(&format!("{p}.router_bias_space"))
            .map(|s| s == "logit")
            .unwrap_or(false);

        let indexer_n_head = idx
            .meta_u32(&format!("{p}.attention.indexer.head_count"))
            .unwrap_or(4) as usize;
        let indexer_head_size = idx
            .meta_u32(&format!("{p}.attention.indexer.key_length"))
            .unwrap_or(128) as usize;
        let indexer_top_k = idx
            .meta_u32(&format!("{p}.attention.indexer.top_k"))
            .unwrap_or(2048) as usize;

        let eos_token_id = idx.meta_u32("tokenizer.ggml.eos_token_id").unwrap_or(2);
        let bos_token_id = idx.meta_u32("tokenizer.ggml.bos_token_id").unwrap_or(1);

        if hc != 3 || ssm_d_state != 128 || ssm_d_conv != 4 || ssm_d_inner != 64 * ssm_n_group {
            bail!("unsupported nemochonk parameters: hc={hc} d={ssm_d_state} conv={ssm_d_conv}");
        }

        Ok(Self {
            arch: idx.arch.clone(),
            n_layers,
            emb_dim,
            vocab_size,
            hc,
            n_heads,
            n_kv_heads_arr,
            head_dim,
            rms_eps,
            ln_eps,
            is_recr,
            n_ff_arr,
            n_ff_exp_arr,
            ssm_d_conv,
            ssm_n_group,
            ssm_d_state,
            ssm_d_inner,
            ssm_householder: 3,
            ssm_decay_min,
            n_experts,
            n_expert_used,
            moe_latent_size,
            expert_weights_scale,
            expert_weights_norm,
            router_bias_on_logits,
            relu_clamp: 16.0,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            eos_token_id,
            bos_token_id,
        })
    }
}

pub(super) struct HcReadCpu {
    pub(super) w_read: [f32; 3],
    pub(super) norm_w: Vec<f32>,
}

pub(super) struct HcReadWeight {
    pub(super) cpu: HcReadCpu,
    pub(super) gpu: Option<wgpu::Buffer>,
}

impl HcReadWeight {
    pub(super) fn load(
        idx: &GgufTensorIndex,
        w_name: &str,
        norm_name: &str,
        gpu: Option<&InferGpuEngine>,
    ) -> Result<Self> {
        let wr = read_tensor_f32_vec(idx, w_name)?;
        if wr.len() != 3 {
            bail!("expected 3 floats for {w_name}, got {}", wr.len());
        }
        let norm_w = read_tensor_f32_vec(idx, norm_name)?;
        let mut packed = Vec::with_capacity(4 + norm_w.len());
        packed.extend_from_slice(&[wr[0], wr[1], wr[2], 0.0]);
        packed.extend_from_slice(&norm_w);
        let gpu_buf = gpu.map(|eng| eng.upload_storage_bytes(w_name, bytemuck::cast_slice(&packed)));
        Ok(Self {
            cpu: HcReadCpu {
                w_read: [wr[0], wr[1], wr[2]],
                norm_w,
            },
            gpu: gpu_buf,
        })
    }
}

pub(super) struct HcWriteWeight {
    pub(super) mix: [f32; 9],
    pub(super) w_write: [f32; 3],
    pub(super) gpu: Option<wgpu::Buffer>,
}

impl HcWriteWeight {
    pub(super) fn load(
        idx: &GgufTensorIndex,
        mix_name: &str,
        w_name: &str,
        gpu: Option<&InferGpuEngine>,
    ) -> Result<Self> {
        let mx = read_tensor_f32_vec(idx, mix_name)?;
        let ww = read_tensor_f32_vec(idx, w_name)?;
        if mx.len() != 9 || ww.len() != 3 {
            bail!("expected mix(9) and write(3) for {mix_name}/{w_name}");
        }
        let mut packed = [0.0f32; 12];
        packed[..9].copy_from_slice(&mx);
        packed[9..12].copy_from_slice(&ww);
        let gpu_buf = gpu.map(|eng| eng.upload_storage_bytes(mix_name, bytemuck::cast_slice(&packed)));
        Ok(Self {
            mix: packed[..9].try_into().unwrap(),
            w_write: packed[9..12].try_into().unwrap(),
            gpu: gpu_buf,
        })
    }
}

pub(super) struct IndexerWeights {
    pub(super) attn_k: MatWeight,
    pub(super) attn_q_b: MatWeight,
    pub(super) proj: MatWeight,
    pub(super) q_norm_w: Vec<f32>,
    pub(super) q_norm_b: Vec<f32>,
    pub(super) k_norm_w: Vec<f32>,
    pub(super) k_norm_b: Vec<f32>,
    pub(super) q_norm_gpu: Option<wgpu::Buffer>,
    pub(super) k_norm_gpu: Option<wgpu::Buffer>,
}

pub(super) enum NemoAttnWeights {
    Recr {
        qkvg: MatWeight,
        ab: MatWeight,
        conv1d: Vec<f32>,
        conv1d_gpu: Option<wgpu::Buffer>,
        dt_bias: Vec<f32>,
        ssm_a: Vec<f32>,
        gdp_meta_gpu: Option<wgpu::Buffer>,
        ssm_norm: Vec<f32>,
        ssm_norm_gpu: Option<wgpu::Buffer>,
        wo: MatWeight,
    },
    Mqa {
        wq: MatWeight,
        wk: MatWeight,
        wv: MatWeight,
        wo: MatWeight,
        indexer: Box<IndexerWeights>,
    },
}

pub(super) struct NemoMoeWeights {
    pub(super) hc_read: HcReadWeight,
    pub(super) hc_write: HcWriteWeight,
    pub(super) hc_moe_read: HcReadWeight,
    pub(super) gate_inp: MatWeight,
    pub(super) exp_probs_b: Vec<f32>,
    pub(super) exp_probs_gpu: Option<wgpu::Buffer>,
    pub(super) latent_down: MatWeight,
    pub(super) latent_up: MatWeight,
    pub(super) routed_norm: Vec<f32>,
    pub(super) routed_norm_gpu: Option<wgpu::Buffer>,
    pub(super) up_shexp: MatWeight,
    pub(super) down_shexp: MatWeight,
    pub(super) up_exps: TensorSliceDesc,
    pub(super) down_exps: TensorSliceDesc,
}

pub(super) struct NemoDenseWeights {
    pub(super) hc_read: HcReadWeight,
    pub(super) hc_write: HcWriteWeight,
    pub(super) up: MatWeight,
    pub(super) down: MatWeight,
}

pub(super) enum NemoFfnWeights {
    None,
    Dense(Box<NemoDenseWeights>),
    Moe(Box<NemoMoeWeights>),
}

pub(super) struct NemochonkLayer {
    pub(super) hc_attn_read: HcReadWeight,
    pub(super) hc_attn_write: HcWriteWeight,
    pub(super) attn: NemoAttnWeights,
    pub(super) ffn: NemoFfnWeights,
}

/// CPU reference: 3-stream static Hyper-Connection read + RMSNorm.
pub fn nemochonk_hc_read_cpu(
    streams: &[f32],
    w_read: &[f32; 3],
    norm_w: &[f32],
    eps: f32,
) -> Vec<f32> {
    let d = norm_w.len();
    let mut sum = vec![0.0f32; d];
    for (i, dst) in sum.iter_mut().enumerate() {
        *dst = w_read[0] * streams[i] + w_read[1] * streams[d + i] + w_read[2] * streams[2 * d + i];
    }
    rmsnorm_cpu(&sum, norm_w, eps)
}

/// CPU reference: 3-stream static Hyper-Connection write (`streams = mix * streams + w_write * update`).
pub fn nemochonk_hc_write_cpu(
    streams: &mut [f32],
    mix: &[f32; 9],
    w_write: &[f32; 3],
    update: &[f32],
) {
    let d = update.len();
    for i in 0..d {
        let s0 = streams[i];
        let s1 = streams[d + i];
        let s2 = streams[2 * d + i];
        let u = update[i];
        streams[i] = mix[0] * s0 + mix[1] * s1 + mix[2] * s2 + w_write[0] * u;
        streams[d + i] = mix[3] * s0 + mix[4] * s1 + mix[5] * s2 + w_write[1] * u;
        streams[2 * d + i] = mix[6] * s0 + mix[7] * s1 + mix[8] * s2 + w_write[2] * u;
    }
}

/// CPU reference: `relu(limit * tanh(x / limit))^2`.
pub fn nemochonk_relu_clamp_sqr_cpu(x: &mut [f32], limit: f32) {
    for v in x.iter_mut() {
        let z = (*v / limit).clamp(-15.0, 15.0);
        let r = (limit * z.tanh()).max(0.0);
        *v = r * r;
    }
}

/// CPU reference: standard LayerNorm (`mean`-subtracted, `weight` + `bias`).
pub fn nemochonk_layernorm_cpu(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let d = w.len();
    let mean = x.iter().sum::<f32>() / (d as f32);
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
    let inv = 1.0 / (var + eps).sqrt();
    (0..d)
        .map(|i| (x[i] - mean) * inv * w[i] + b[i])
        .collect()
}

/// CPU reference: sigmoid + optional score/logit bias + top-K + sum normalization * scale.
pub fn nemochonk_moe_route_cpu(
    logits: &[f32],
    bias: Option<&[f32]>,
    bias_on_logits: bool,
    top_k: usize,
    norm_w: bool,
    scale: f32,
) -> Vec<(usize, f32)> {
    let n = logits.len();
    let sig: Vec<f32> = logits.iter().map(|&z| 1.0 / (1.0 + (-z).exp())).collect();
    let mut scores: Vec<(usize, f32)> = (0..n)
        .map(|i| {
            let b = bias.and_then(|arr| arr.get(i).copied()).unwrap_or(0.0);
            let sel = if bias_on_logits { logits[i] + b } else { sig[i] + b };
            (i, sel)
        })
        .collect();
    let tk = top_k.min(n);
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut picked: Vec<(usize, f32)> = scores[..tk].iter().map(|&(i, _)| (i, sig[i])).collect();
    if norm_w {
        let sum: f32 = picked.iter().map(|p| p.1).sum::<f32>().max(6.103_515_6e-5);
        for (_, w) in &mut picked {
            *w /= sum;
        }
    }
    if scale != 0.0 && scale != 1.0 {
        for (_, w) in &mut picked {
            *w *= scale;
        }
    }
    picked
}

/// CPU reference: 3-step Householder Gated Delta Product step + pre-norm gate + RMSNorm.
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_gdp_step_cpu(
    qkv_silu: &[f32],
    gate_raw: &[f32],
    alpha_raw: &[f32],
    beta_raw: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    ssm_norm: &[f32],
    ssm_state: &mut [f32],
    h: usize,
    d: usize,
    v: usize,
    r: usize,
    eps_rms: f32,
) -> Vec<f32> {
    let hd = h * d;
    let hv = h * v;
    let scale = 1.0 / (d as f32).sqrt();
    let mut out = vec![0.0f32; hv];
    let l2 = |src: &[f32]| -> Vec<f32> {
        let sq: f32 = src.iter().map(|&x| x * x).sum();
        let inv = 1.0 / (sq + 1e-6).sqrt();
        src.iter().map(|&x| x * inv).collect()
    };

    for head in 0..h {
        let q = l2(&qkv_silu[head * d..(head + 1) * d]);
        let a_in = alpha_raw[head] + dt_bias[head];
        let softp = if a_in > 20.0 { a_in } else { (1.0 + a_in.exp()).ln() };
        let decay = (softp * ssm_a[head]).exp();
        let st = &mut ssm_state[head * v * d..(head + 1) * v * d];
        for elem in st.iter_mut() {
            *elem *= decay;
        }
        for step in 0..r {
            let kb = hd + step * hd + head * d;
            let k = l2(&qkv_silu[kb..kb + d]);
            let beta = 1.0 / (1.0 + (-beta_raw[step * h + head]).exp());
            let vb = hd * (1 + r) + step * hv + head * v;
            for j in 0..v {
                let row = &mut st[j * d..(j + 1) * d];
                let sk: f32 = row.iter().zip(&k).map(|(&s, &ki)| s * ki).sum();
                let delta = (qkv_silu[vb + j] - sk) * beta;
                for (s, &ki) in row.iter_mut().zip(&k) {
                    *s += delta * ki;
                }
            }
        }
        let mut head_g = vec![0.0f32; v];
        for (j, dst) in head_g.iter_mut().enumerate() {
            let row = &st[j * d..(j + 1) * d];
            let sq: f32 = row.iter().zip(&q).map(|(&s, &qi)| s * qi).sum();
            let g = gate_raw[head * v + j];
            let silu_g = g / (1.0 + (-g).exp());
            *dst = (sq * scale) * silu_g;
        }
        let norm_h = rmsnorm_cpu(
            &head_g,
            &ssm_norm[head * v..(head + 1) * v],
            eps_rms,
        );
        out[head * v..(head + 1) * v].copy_from_slice(&norm_h);
    }
    out
}
