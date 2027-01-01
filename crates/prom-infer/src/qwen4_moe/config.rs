//! Qwen4 MoE configuration, weight structs, CPU quantization helpers, and HC/GDN/PLE math.

use std::fs::File;

use anyhow::{Context, Result, bail};

use crate::cpu_ref::{
    bf16_to_f32, dequant_iq4_nl_block, dequant_iq4_xs_block, dequant_q4_0_block,
    dequant_q4_k_block, dequant_q5_k_block, dequant_q6_k_block, dequant_q8_0_block, f16_to_f32,
    gemv_any_cpu,
};
use crate::gguf_tensors::{GgmlType, GgufTensorIndex};
use crate::wgsl_compute::{
    HcMixGpuJob, InferGpuEngine,
};

use super::*;

#[derive(Debug, Clone)]
pub struct Qwen4MoeConfig {
    pub arch: String,
    pub n_layers: usize,
    pub nextn_predict_layers: usize,
    pub emb_dim: usize,
    pub hc: usize,
    pub hc_low_rank: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_sections: [usize; 4],
    pub freq_base: f32,
    pub rms_eps: f32,
    pub full_attn_interval: usize,
    pub is_recr: Vec<bool>,
    pub ssm_d_state: usize,
    pub ssm_n_group: usize,
    pub ssm_dt_rank: usize,
    pub ssm_d_inner: usize,
    pub ssm_d_conv: usize,
    pub n_experts: usize,
    pub n_expert_used: usize,
    pub expert_ffn_dim: usize,
    pub has_ple: bool,
    pub ple_layers: Vec<bool>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: u32,
    pub image_token_id: u32,
    pub ple_head_dim: usize,
    pub ple_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub eos_token_id: u32,
}

impl Qwen4MoeConfig {
    pub fn from_gguf(idx: &GgufTensorIndex) -> Result<Self> {
        let p = idx.arch.as_str();
        let nextn = idx
            .meta_u32(&format!("{p}.nextn_predict_layers"))
            .unwrap_or(0) as usize;
        let block_count = idx
            .meta_u32(&format!("{p}.block_count"))
            .map(|v| v as usize)
            .unwrap_or(idx.n_layers);
        let n_layers = block_count.saturating_sub(nextn).max(1);
        let emb_dim = idx
            .meta_u32(&format!("{p}.embedding_length"))
            .context("missing embedding_length")? as usize;
        let hc = idx
            .meta_u32(&format!("{p}.hyper_connection.count"))
            .unwrap_or(1) as usize;
        let hc_low_rank = idx
            .meta_u32(&format!("{p}.hyper_connection.low_rank"))
            .unwrap_or(0) as usize;
        let n_heads = idx
            .meta_u32(&format!("{p}.attention.head_count"))
            .context("missing attention.head_count")? as usize;
        let n_kv_heads = idx
            .meta_u32(&format!("{p}.attention.head_count_kv"))
            .unwrap_or(n_heads as u32) as usize;
        let head_dim = idx
            .meta_u32(&format!("{p}.attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(emb_dim / n_heads.max(1));
        let rope_dim = idx
            .meta_u32(&format!("{p}.rope.dimension_count"))
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let mut rope_sections = [11usize, 11, 10, 0];
        if let Some(sec_v) = idx.meta_u64_vec(&format!("{p}.rope.dimension_sections")) {
            for (i, dst) in rope_sections.iter_mut().enumerate() {
                *dst = sec_v.get(i).copied().unwrap_or(0) as usize;
            }
        }
        let freq_base = idx
            .meta_f32(&format!("{p}.rope.freq_base"))
            .unwrap_or(10_000_000.0);
        let rms_eps = idx
            .meta_f32(&format!("{p}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);
        let full_attn_interval = idx
            .meta_u32(&format!("{p}.full_attention_interval"))
            .unwrap_or(4) as usize;

        let mut is_recr = vec![false; n_layers];
        if p == "qwen4exp" {
            if let Some(arr) = idx.meta_u64_vec(&format!("{p}.attention.recurrent_layers")) {
                for (i, dst) in is_recr.iter_mut().enumerate() {
                    *dst = arr.get(i).copied().unwrap_or(0) != 0;
                }
            } else {
                for (i, dst) in is_recr.iter_mut().enumerate() {
                    *dst = (i + 1) % full_attn_interval.max(1) != 0;
                }
            }
        }

        let ssm_d_state = idx.meta_u32(&format!("{p}.ssm.state_size")).unwrap_or(0) as usize;
        let ssm_n_group = idx.meta_u32(&format!("{p}.ssm.group_count")).unwrap_or(0) as usize;
        let ssm_dt_rank = idx.meta_u32(&format!("{p}.ssm.time_step_rank")).unwrap_or(0) as usize;
        let ssm_d_inner = idx.meta_u32(&format!("{p}.ssm.inner_size")).unwrap_or(0) as usize;
        let ssm_d_conv = idx.meta_u32(&format!("{p}.ssm.conv_kernel")).unwrap_or(4) as usize;

        let n_experts = idx.meta_u32(&format!("{p}.expert_count")).unwrap_or(0) as usize;
        let n_expert_used = idx.meta_u32(&format!("{p}.expert_used_count")).unwrap_or(0) as usize;
        let expert_ffn_dim = idx
            .meta_u32(&format!("{p}.expert_feed_forward_length"))
            .unwrap_or(0) as usize;

        let mut ple_layers = vec![false; n_layers];
        let mut has_ple = false;
        if let Some(pl) = idx.meta_u64_vec(&format!("{p}.ple.layers")) {
            for &il in pl {
                if (il as usize) < n_layers {
                    ple_layers[il as usize] = true;
                    has_ple = true;
                }
            }
        }
        let ple_ngram_size = idx.meta_u32(&format!("{p}.ple.ngram_size")).unwrap_or(3) as usize;
        let ple_heads_per_ngram = idx
            .meta_u32(&format!("{p}.ple.heads_per_ngram"))
            .unwrap_or(8) as usize;
        let ple_conv_kernel = idx.meta_u32(&format!("{p}.ple.conv_kernel")).unwrap_or(4) as usize;
        let ple_eos_token_id = idx
            .meta_u32(&format!("{p}.ple.eos_token_id"))
            .unwrap_or(248044);
        let image_token_id = idx
            .meta_u32(&format!("{p}.ple.image_token_id"))
            .unwrap_or(248056);
        let ple_head_dim = idx
            .meta_u32(&format!("{p}.embedding_length_per_layer_input"))
            .unwrap_or(128) as usize;
        let ple_multipliers = idx
            .meta_u64_vec(&format!("{p}.ple.layer_multipliers"))
            .unwrap_or(&[])
            .to_vec();
        let ple_head_offsets = idx
            .meta_u64_vec(&format!("{p}.ple.head_offsets"))
            .unwrap_or(&[])
            .to_vec();
        let ple_head_vocab_sizes = idx
            .meta_u64_vec(&format!("{p}.ple.head_vocab_sizes"))
            .unwrap_or(&[])
            .to_vec();

        let eos_token_id = idx
            .meta_u32("tokenizer.ggml.eos_token_id")
            .unwrap_or(248046);

        Ok(Self {
            arch: idx.arch.clone(),
            n_layers,
            nextn_predict_layers: nextn,
            emb_dim,
            hc,
            hc_low_rank,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_sections,
            freq_base,
            rms_eps,
            full_attn_interval,
            is_recr,
            ssm_d_state,
            ssm_n_group,
            ssm_dt_rank,
            ssm_d_inner,
            ssm_d_conv,
            n_experts,
            n_expert_used,
            expert_ffn_dim,
            has_ple,
            ple_layers,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_conv_kernel,
            ple_eos_token_id,
            image_token_id,
            ple_head_dim,
            ple_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            eos_token_id,
        })
    }
}

pub(crate) struct MatWeight {
    pub(crate) ty: GgmlType,
    pub(crate) cols: usize,
    pub(crate) rows: usize,
    pub(crate) gpu: Option<wgpu::Buffer>,
    pub(crate) cpu: Vec<u8>,
}

impl MatWeight {
    pub(crate) fn gpu_supports(ty: GgmlType, cols: usize) -> bool {
        match ty {
            GgmlType::F32 | GgmlType::BF16 => cols.is_multiple_of(4),
            GgmlType::Q8_0 => cols.is_multiple_of(32),
            GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::IQ4XS => {
                cols.is_multiple_of(256)
            }
            _ => false,
        }
    }

    pub(crate) fn load(idx: &GgufTensorIndex, name: &str, gpu: Option<&InferGpuEngine>) -> Result<Self> {
        let (entry, raw) = idx.read_tensor_bytes(name)?;
        if entry.dims.len() < 2 {
            bail!("expected 2D matrix for '{name}', got {:?}", entry.dims);
        }
        let cols = entry.dims[0] as usize;
        let rows = entry.dims[1] as usize;
        let gpu_buf = if let Some(eng) = gpu
            && Self::gpu_supports(entry.ggml_type, cols)
            && raw.len() <= eng.max_storage_buffer_binding_size() as usize
        {
            Some(eng.upload_storage_bytes(name, &raw))
        } else {
            None
        };
        let cpu = if gpu_buf.is_some() { Vec::new() } else { raw };
        Ok(Self {
            ty: entry.ggml_type,
            cols,
            rows,
            gpu: gpu_buf,
            cpu,
        })
    }

    pub(super) fn load_opt(idx: &GgufTensorIndex, name: &str, gpu: Option<&InferGpuEngine>) -> Result<Option<Self>> {
        if idx.by_name.contains_key(name) {
            Ok(Some(Self::load(idx, name, gpu)?))
        } else {
            Ok(None)
        }
    }

    pub(crate) fn load_concat(idx: &GgufTensorIndex, names: &[&str], label: &str, gpu: Option<&InferGpuEngine>) -> Result<Self> {
        let mut raw_all = Vec::new();
        let mut ty_opt: Option<GgmlType> = None;
        let mut cols = 0usize;
        let mut total_rows = 0usize;
        for &name in names {
            let (entry, raw) = idx.read_tensor_bytes(name)?;
            if entry.dims.len() < 2 {
                bail!("expected 2D matrix for '{name}', got {:?}", entry.dims);
            }
            let c = entry.dims[0] as usize;
            let r = entry.dims[1] as usize;
            if let Some(t) = ty_opt {
                if t != entry.ggml_type || cols != c {
                    bail!("load_concat '{label}' mismatch on '{name}'");
                }
            } else {
                ty_opt = Some(entry.ggml_type);
                cols = c;
            }
            total_rows += r;
            raw_all.extend_from_slice(&raw);
        }
        let ty = ty_opt.context("empty load_concat list")?;
        let gpu_buf = if let Some(eng) = gpu
            && Self::gpu_supports(ty, cols)
            && raw_all.len() <= eng.max_storage_buffer_binding_size() as usize
        {
            Some(eng.upload_storage_bytes(label, &raw_all))
        } else {
            None
        };
        let cpu = if gpu_buf.is_some() { Vec::new() } else { raw_all };
        Ok(Self {
            ty,
            cols,
            rows: total_rows,
            gpu: gpu_buf,
            cpu,
        })
    }

    pub(crate) fn matmul(&self, gpu: Option<&InferGpuEngine>, x: &[f32]) -> Result<Vec<f32>> {
        if let (Some(eng), Some(buf)) = (gpu, self.gpu.as_ref()) {
            let mut res = eng.compute_gemv_batch_shared_x(&[(buf, self.ty, self.rows, self.cols)], x)?;
            Ok(res.pop().unwrap_or_default())
        } else {
            gemv_any_cpu(self.ty, &self.cpu, x, self.rows, self.cols)
        }
    }

    pub(crate) fn matmul_rows(&self, gpu: Option<&InferGpuEngine>, xs: &[f32], m: usize) -> Result<Vec<f32>> {
        if m == 1 {
            return self.matmul(gpu, xs);
        }
        if let (Some(eng), Some(buf)) = (gpu, self.gpu.as_ref()) {
            return eng.compute_gemm_buf(buf, self.ty, xs, m, self.rows, self.cols);
        }
        let mut out = Vec::with_capacity(m * self.rows);
        for x in xs.chunks(self.cols) {
            out.extend_from_slice(&gemv_any_cpu(self.ty, &self.cpu, x, self.rows, self.cols)?);
        }
        Ok(out)
    }
}

pub(super) fn matmul_batch(gpu: Option<&InferGpuEngine>, weights: &[&MatWeight], x: &[f32]) -> Result<Vec<Vec<f32>>> {
    if weights.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(eng) = gpu
        && weights.iter().all(|w| w.gpu.is_some())
    {
        let jobs: Vec<(&wgpu::Buffer, GgmlType, usize, usize)> = weights
            .iter()
            .map(|w| (w.gpu.as_ref().unwrap(), w.ty, w.rows, w.cols))
            .collect();
        return eng.compute_gemv_batch_shared_x(&jobs, x);
    }
    weights
        .iter()
        .map(|w| w.matmul(gpu, x))
        .collect()
}

pub(super) fn matmul_batch_rows(
    gpu: Option<&InferGpuEngine>,
    weights: &[&MatWeight],
    xs: &[f32],
    m: usize,
) -> Result<Vec<Vec<f32>>> {
    if m == 1 {
        return matmul_batch(gpu, weights, xs);
    }
    if let Some(eng) = gpu
        && weights.iter().all(|w| w.gpu.is_some())
    {
        let jobs: Vec<(&wgpu::Buffer, GgmlType, usize, usize)> = weights
            .iter()
            .map(|w| (w.gpu.as_ref().unwrap(), w.ty, w.rows, w.cols))
            .collect();
        return eng.compute_gemm_batch_shared_x(&jobs, xs, m);
    }
    weights
        .iter()
        .map(|w| w.matmul_rows(gpu, xs, m))
        .collect()
}

#[derive(Clone, Copy)]
pub(crate) struct TensorSliceDesc {
    pub(crate) ty: GgmlType,
    pub(crate) cols: usize,
    pub(crate) rows: usize,
    pub(crate) shard_idx: usize,
    pub(crate) file_offset: u64,
    pub(crate) row_bytes: u64,
    pub(crate) slice_bytes: u64,
}

impl TensorSliceDesc {
    pub(crate) fn from_2d(idx: &GgufTensorIndex, name: &str) -> Result<Self> {
        let i = *idx.by_name.get(name).with_context(|| format!("missing tensor '{name}'"))?;
        let e = &idx.tensors[i];
        if e.dims.len() < 2 || e.dims[2..].iter().any(|&d| d != 1) {
            bail!("expected 2D tensor '{name}', got {:?}", e.dims);
        }
        let (bs, bb) = e.ggml_type.block_size_and_bytes().context("unsupported quant")?;
        let cols = e.dims[0] as usize;
        let rows = e.dims[1] as usize;
        let row_bytes = (cols as u64).div_ceil(bs) * bb;
        Ok(Self {
            ty: e.ggml_type,
            cols,
            rows,
            shard_idx: e.shard_idx,
            file_offset: e.file_offset,
            row_bytes,
            slice_bytes: row_bytes * (rows as u64),
        })
    }

    pub(crate) fn from_3d(idx: &GgufTensorIndex, name: &str) -> Result<Self> {
        let i = *idx.by_name.get(name).with_context(|| format!("missing tensor '{name}'"))?;
        let e = &idx.tensors[i];
        if e.dims.len() < 3 || e.dims[3..].iter().any(|&d| d != 1) {
            bail!("expected 3D MoE tensor '{name}', got {:?}", e.dims);
        }
        let (bs, bb) = e.ggml_type.block_size_and_bytes().context("unsupported quant")?;
        let cols = e.dims[0] as usize;
        let rows = e.dims[1] as usize;
        let row_bytes = (cols as u64).div_ceil(bs) * bb;
        Ok(Self {
            ty: e.ggml_type,
            cols,
            rows,
            shard_idx: e.shard_idx,
            file_offset: e.file_offset,
            row_bytes,
            slice_bytes: row_bytes * (rows as u64),
        })
    }
}

pub(crate) fn pread_exact(file: &File, offset: u64, buf: &mut [u8]) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(buf)?;
        Ok(())
    }
}

pub(crate) fn decode_row_f32(ty: GgmlType, cols: usize, bytes: &[u8]) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(cols);
    pub(super) fn push_blocks<const B: usize, const E: usize>(
        bytes: &[u8],
        out: &mut Vec<f32>,
        mut deq: impl FnMut(&[u8], &mut [f32; E]),
    ) {
        let mut tmp = [0.0f32; E];
        for b in bytes.as_chunks::<B>().0 {
            deq(b, &mut tmp);
            out.extend_from_slice(&tmp);
        }
    }
    match ty {
        GgmlType::F32 => {
            for &c in bytes.as_chunks::<4>().0.iter().take(cols) {
                out.push(f32::from_le_bytes(c));
            }
        }
        GgmlType::F16 => {
            for &c in bytes.as_chunks::<2>().0.iter().take(cols) {
                out.push(f16_to_f32(u16::from_le_bytes(c)));
            }
        }
        GgmlType::BF16 => {
            for &c in bytes.as_chunks::<2>().0.iter().take(cols) {
                out.push(bf16_to_f32(u16::from_le_bytes(c)));
            }
        }
        GgmlType::Q4_0 => push_blocks::<18, 32>(bytes, &mut out, dequant_q4_0_block),
        GgmlType::Q8_0 => push_blocks::<34, 32>(bytes, &mut out, dequant_q8_0_block),
        GgmlType::Q4K => push_blocks::<144, 256>(bytes, &mut out, dequant_q4_k_block),
        GgmlType::Q5K => push_blocks::<176, 256>(bytes, &mut out, dequant_q5_k_block),
        GgmlType::Q6K => push_blocks::<210, 256>(bytes, &mut out, dequant_q6_k_block),
        GgmlType::IQ4NL => push_blocks::<18, 32>(bytes, &mut out, dequant_iq4_nl_block),
        GgmlType::IQ4XS => push_blocks::<136, 256>(bytes, &mut out, dequant_iq4_xs_block),
        other => bail!("unsupported embedding row decode type {other:?}"),
    }
    out.truncate(cols);
    Ok(out)
}

pub(crate) fn read_tensor_f32_vec(idx: &GgufTensorIndex, name: &str) -> Result<Vec<f32>> {
    let (entry, raw) = idx.read_tensor_bytes(name)?;
    let nelems: usize = entry.dims.iter().map(|&d| d as usize).product();
    decode_row_f32(entry.ggml_type, nelems, &raw)
}

pub(super) struct HcMixerWeights {
    pub(super) norm: Vec<f32>,
    pub(super) norm_gpu: Option<wgpu::Buffer>,
    pub(super) down_inject: Option<MatWeight>,
    pub(super) down: Option<MatWeight>,
    pub(super) up: MatWeight,
}

impl HcMixerWeights {
    pub(super) fn load(idx: &GgufTensorIndex, prefix: &str, gpu: Option<&InferGpuEngine>) -> Result<Self> {
        let norm = read_tensor_f32_vec(idx, &format!("{prefix}_norm.weight"))?;
        let norm_gpu = gpu.map(|eng| eng.upload_storage_bytes(&format!("{prefix}_norm"), bytemuck::cast_slice(&norm)));
        Ok(Self {
            norm,
            norm_gpu,
            down_inject: MatWeight::load_opt(idx, &format!("{prefix}_down_inject.weight"), gpu)?,
            down: MatWeight::load_opt(idx, &format!("{prefix}_down.weight"), gpu)?,
            up: MatWeight::load(idx, &format!("{prefix}_up.weight"), gpu)?,
        })
    }
}

pub(super) struct PleLayerWeights {
    pub(super) key: MatWeight,
    pub(super) value: MatWeight,
    pub(super) norm_key: Vec<f32>,
    pub(super) norm_query: Vec<f32>,
    pub(super) norm_conv: Vec<f32>,
    pub(super) conv1d: Vec<f32>,
}

pub(super) enum LayerAttnWeights {
    Linear {
        qkv_gate: MatWeight,
        beta_alpha: MatWeight,
        conv1d: Vec<f32>,
        dt_bias: Vec<f32>,
        ssm_a: Vec<f32>,
        ssm_norm: Vec<f32>,
        conv1d_gpu: Option<wgpu::Buffer>,
        meta_gpu: Option<wgpu::Buffer>,
        ssm_out: MatWeight,
    },
    Full {
        q: MatWeight,
        k: MatWeight,
        v: MatWeight,
        o: MatWeight,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        qk_norm_gpu: Option<wgpu::Buffer>,
        gated_q: bool,
    },
}

pub(super) struct Qwen4MoeLayer {
    pub(super) hc_attn: Option<HcMixerWeights>,
    pub(super) hc_ffn: Option<HcMixerWeights>,
    pub(super) attn_norm: Option<Vec<f32>>,
    pub(super) ffn_norm: Option<Vec<f32>>,
    pub(super) ple: Option<PleLayerWeights>,
    pub(super) attn: LayerAttnWeights,
    pub(super) ffn_gate_inp: MatWeight,
    pub(super) gate_exps: TensorSliceDesc,
    pub(super) up_exps: TensorSliceDesc,
    pub(super) down_exps: TensorSliceDesc,
    pub(super) shexp_gate_inp: Option<Vec<f32>>,
    pub(super) shexp_gate_inp_gpu: Option<wgpu::Buffer>,
    pub(super) shexp_gate: Option<MatWeight>,
    pub(super) shexp_up: Option<MatWeight>,
    pub(super) shexp_down: Option<MatWeight>,
}


pub(super) struct Qwen4MtpBlock {
    pub(super) layer_idx: usize,
    pub(super) enorm: Vec<f32>,
    pub(super) hnorm: Vec<f32>,
    pub(super) eh_proj: MatWeight,
    pub(super) layer: Qwen4MoeLayer,
    pub(super) hc_head: Option<HcMixerWeights>,
    pub(super) output_norm: Option<Vec<f32>>,
}


#[inline]
pub(super) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(super) fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(super) fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// Grouped RMSNorm: normalize each of `groups` slices of length `dim`, multiplying by `weight[groups * dim]`.
pub fn grouped_rmsnorm(x: &[f32], weight: &[f32], groups: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; groups * dim];
    for g in 0..groups {
        let base = g * dim;
        let xs = &x[base..base + dim];
        let ws = if weight.len() >= base + dim { &weight[base..base + dim] } else { &weight[..dim] };
        let ms = xs.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
        let inv = 1.0 / (ms + eps).sqrt();
        for i in 0..dim {
            out[base + i] = xs[i] * inv * ws[i];
        }
    }
    out
}

pub(super) type HcMixRouterOut = (Vec<f32>, Vec<f32>, Option<Vec<f32>>);

pub(super) fn hc_mixer_gpu_job<'a>(
    cfg: &Qwen4MoeConfig,
    hm: &'a HcMixerWeights,
    router: Option<(&'a wgpu::Buffer, GgmlType, usize)>,
) -> Option<HcMixGpuJob<'a>> {
    let d_w = hm.down_inject.as_ref().or(hm.down.as_ref())?;
    let (nb, db, ub) = (hm.norm_gpu.as_ref()?, d_w.gpu.as_ref()?, hm.up.gpu.as_ref()?);
    Some(HcMixGpuJob {
        hc: cfg.hc,
        emb_dim: cfg.emb_dim,
        low_rank: cfg.hc_low_rank,
        rms_eps: cfg.rms_eps,
        norm_buf: nb,
        down_buf: db,
        down_ty: d_w.ty,
        has_inject: hm.down_inject.is_some(),
        up_buf: ub,
        up_ty: hm.up.ty,
        router,
    })
}

pub(super) fn hc_mix_step_opt_router(
    gpu: Option<&InferGpuEngine>,
    x_hc: &[f32],
    m: usize,
    cfg: &Qwen4MoeConfig,
    hm: &HcMixerWeights,
    router: Option<&MatWeight>,
) -> Result<HcMixRouterOut> {
    let d_w = hm.down_inject.as_ref().or(hm.down.as_ref()).context("hc_mix missing down weight")?;
    let has_inject = hm.down_inject.is_some();
    if let (Some(eng), Some(nb), Some(db), Some(ub)) =
        (gpu, hm.norm_gpu.as_ref(), d_w.gpu.as_ref(), hm.up.gpu.as_ref())
    {
        let r_job = router.and_then(|rw| rw.gpu.as_ref().map(|rb| (rb, rw.ty, rw.rows)));
        if (router.is_none() || r_job.is_some())
            && let Ok((mixed, inject, rout)) = eng.compute_hc_mix_gpu(
                x_hc,
                m,
                cfg.hc,
                cfg.emb_dim,
                cfg.hc_low_rank,
                cfg.rms_eps,
                nb,
                db,
                d_w.ty,
                has_inject,
                ub,
                hm.up.ty,
                r_job,
            )
        {
            return Ok((mixed, inject, if r_job.is_some() { Some(rout) } else { None }));
        }
    }

    let hc = cfg.hc;
    let emb_dim = cfg.emb_dim;
    let hc_dim = hc * emb_dim;
    let low_rank = cfg.hc_low_rank;
    let inv_hc = 1.0 / (hc as f32);

    let mut xn_batch = Vec::with_capacity(m * hc_dim);
    for t in 0..m {
        xn_batch.extend_from_slice(&grouped_rmsnorm(
            &x_hc[t * hc_dim..(t + 1) * hc_dim],
            &hm.norm,
            hc,
            emb_dim,
            cfg.rms_eps,
        ));
    }

    let mut lo_batch = vec![0.0f32; m * low_rank];
    let mut inject_batch = Vec::new();
    if let Some(wdi) = &hm.down_inject {
        let mut li_all = wdi.matmul_rows(gpu, &xn_batch, m)?;
        let stride = low_rank + hc;
        inject_batch.resize(m * hc, 0.0);
        for t in 0..m {
            let row = &mut li_all[t * stride..(t + 1) * stride];
            for v in row.iter_mut() {
                *v *= inv_hc;
            }
            for i in 0..low_rank {
                lo_batch[t * low_rank + i] = silu_f32(row[i]);
            }
            inject_batch[t * hc..(t + 1) * hc].copy_from_slice(&row[low_rank..]);
        }
    } else {
        let wd = hm.down.as_ref().context("hc_mix missing down weight")?;
        let lo_all = wd.matmul_rows(gpu, &xn_batch, m)?;
        for (dst, &v) in lo_batch.iter_mut().zip(&lo_all) {
            *dst = silu_f32(v * inv_hc);
        }
    }

    let gate_batch = hm.up.matmul_rows(gpu, &lo_batch, m)?;
    let mut mixed_batch = vec![0.0f32; m * emb_dim];
    for t in 0..m {
        let xn_t = &xn_batch[t * hc_dim..(t + 1) * hc_dim];
        let gate_t = &gate_batch[t * hc_dim..(t + 1) * hc_dim];
        let dst = &mut mixed_batch[t * emb_dim..(t + 1) * emb_dim];
        for c in 0..hc {
            let base = c * emb_dim;
            for d in 0..emb_dim {
                dst[d] += xn_t[base + d] * sigmoid_f32(gate_t[base + d]);
            }
        }
        for v in dst.iter_mut() {
            *v *= inv_hc;
        }
    }
    let router_out = if let Some(rw) = router {
        Some(rw.matmul_rows(gpu, &mixed_batch, m)?)
    } else {
        None
    };
    Ok((mixed_batch, inject_batch, router_out))
}

pub(super) fn hc_mix_step(
    gpu: Option<&InferGpuEngine>,
    x_hc: &[f32],
    cfg: &Qwen4MoeConfig,
    hm: &HcMixerWeights,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (mixed, inject, _) = hc_mix_step_opt_router(gpu, x_hc, 1, cfg, hm, None)?;
    Ok((mixed, inject))
}

/// Pure vector helper for `hc_combine`: `res_hc[:, c] += block_out * (2 * sigmoid(inject[c]))`.
pub fn hc_combine_inplace(res_hc: &mut [f32], block_out: &[f32], inject: &[f32], hc: usize, emb_dim: usize) {
    for (c, &inj) in inject.iter().enumerate().take(hc) {
        let scale = 2.0 * sigmoid_f32(inj);
        let dst = &mut res_hc[c * emb_dim..(c + 1) * emb_dim];
        for d in 0..emb_dim {
            dst[d] += block_out[d] * scale;
        }
    }
}

pub struct PleHashSpec<'a> {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub eos_token_id: u32,
    pub multipliers: &'a [u64],
    pub head_offsets: &'a [u64],
    pub head_vocab_sizes: &'a [u64],
}

/// Compute PLE N-gram row indices into `per_layer_token_embd.weight` matching `llm_graph_input_qwen4exp_ple`.
pub fn ple_hash_row_indices(prev_tokens: &[u32], cur_token: u32, spec: &PleHashSpec<'_>) -> Vec<usize> {
    if spec.ngram_size < 2 {
        return Vec::new();
    }
    let mut ctx = vec![0u64; spec.ngram_size];
    ctx[0] = cur_token as u64;
    let mut cut = false;
    for s in 1..spec.ngram_size {
        let pred = if !cut && prev_tokens.len() >= s {
            Some(prev_tokens[prev_tokens.len() - s])
        } else {
            None
        };
        let is_cut = pred.is_none_or(|t| t == spec.eos_token_id);
        cut |= is_cut;
        ctx[s] = if cut {
            spec.eos_token_id as u64
        } else {
            pred.unwrap() as u64
        };
    }

    let n_heads = (spec.ngram_size - 1) * spec.heads_per_ngram;
    let mut rows = Vec::with_capacity(n_heads);
    for n in 2..=spec.ngram_size {
        let mut mixed = ctx[0].wrapping_mul(spec.multipliers[0]);
        for j in 1..n {
            mixed ^= ctx[j].wrapping_mul(spec.multipliers[j]);
        }
        let base = (n - 2) * spec.heads_per_ngram;
        for g in 0..spec.heads_per_ngram {
            let h_i = base + g;
            let r = (mixed % spec.head_vocab_sizes[h_i]) + spec.head_offsets[h_i];
            rows.push(r as usize);
        }
    }
    rows
}

/// Pure dilated causal depthwise Conv1D + SiLU step for PLE (`kern=4, dil=ngram_size`).
pub fn ple_dilated_conv_step(
    hist: &mut [f32],
    cur: &[f32],
    conv_w: &[f32],
    kern: usize,
    dil: usize,
    hc_dim: usize,
) -> Vec<f32> {
    let hist_slots = (kern - 1) * dil;
    let mut out = vec![0.0f32; hc_dim];
    for c in 0..hc_dim {
        let w = &conv_w[c * kern..(c + 1) * kern];
        let mut acc = 0.0f32;
        for (k, &wk) in w.iter().enumerate() {
            let back = (kern - 1 - k) * dil;
            let x_val = if back == 0 {
                cur[c]
            } else {
                let slot = hist_slots - back;
                hist[slot * hc_dim + c]
            };
            acc += wk * x_val;
        }
        out[c] = silu_f32(acc);
    }
    if hist_slots > 0 {
        hist.copy_within(hc_dim..hist_slots * hc_dim, 0);
        hist[(hist_slots - 1) * hc_dim..hist_slots * hc_dim].copy_from_slice(cur);
    }
    out
}

/// Single-token GatedDeltaNet step (`H_v` value heads sharing `H_k` L2-normalized Q/K heads via `h % H_k`).
#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step(
    ssm_state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    s_k: usize,
    s_v: usize,
    h_k: usize,
    h_v: usize,
) -> Vec<f32> {
    let scale = 1.0 / (s_k as f32).sqrt();
    let head_stride = s_v * s_k;
    let mut out = vec![0.0f32; h_v * s_v];

    out.par_chunks_mut(s_v)
        .zip(ssm_state.par_chunks_mut(head_stride))
        .enumerate()
        .for_each(|(h, (out_h, st_h))| {
            let iq = h % h_k;
            let qh = &q[iq * s_k..(iq + 1) * s_k];
            let kh = &k[iq * s_k..(iq + 1) * s_k];
            let vh = &v[h * s_v..(h + 1) * s_v];
            let decay = g[h].exp();
            let b = beta[h];

            for j in 0..s_v {
                let row = &mut st_h[j * s_k..(j + 1) * s_k];
                let mut sk_dot = 0.0f32;
                for i in 0..s_k {
                    let s_dec = row[i] * decay;
                    row[i] = s_dec;
                    sk_dot += s_dec * kh[i];
                }
                let delta = (vh[j] - sk_dot) * b;
                let mut sq_dot = 0.0f32;
                for i in 0..s_k {
                    let s_new = row[i] + delta * kh[i];
                    row[i] = s_new;
                    sq_dot += s_new * qh[i];
                }
                out_h[j] = sq_dot * scale;
            }
        });

    out
}

pub(super) fn l2_norm_heads(buf: &mut [f32], n_heads: usize, head_dim: usize, eps: f32) {
    for h in 0..n_heads {
        let s = &mut buf[h * head_dim..(h + 1) * head_dim];
        let sq_sum: f32 = s.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (sq_sum + eps).sqrt();
        for v in s {
            *v *= inv;
        }
    }
}

pub(super) fn linux_drm_free_bytes(tot_file: &str, used_file: &str) -> Option<u64> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    let mut best: Option<(u64, u64)> = None;
    for ent in entries.flatten() {
        let dev = ent.path().join("device");
        let Ok(tot_s) = std::fs::read_to_string(dev.join(tot_file)) else {
            continue;
        };
        let Ok(used_s) = std::fs::read_to_string(dev.join(used_file)) else {
            continue;
        };
        if let (Ok(tot), Ok(used)) = (tot_s.trim().parse::<u64>(), used_s.trim().parse::<u64>())
            && best.is_none_or(|(bt, _)| tot > bt)
        {
            best = Some((tot, tot.saturating_sub(used)));
        }
    }
    best.map(|(_, free)| free)
}

pub(crate) fn linux_vram_free_bytes() -> Option<u64> {
    linux_drm_free_bytes("mem_info_vram_total", "mem_info_vram_used")
}

pub(crate) fn linux_gtt_free_bytes() -> Option<u64> {
    linux_drm_free_bytes("mem_info_gtt_total", "mem_info_gtt_used")
}

