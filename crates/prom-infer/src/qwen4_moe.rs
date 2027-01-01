//! Pure-Rust + AMD Vulkan (`wgpu`) execution engine for `qwen4exp` (`Qwen4-35B-A3B`,
//! Hyper-Connections + GatedDeltaNet + PLE N-gram Embeddings + Gated GQA + 256-Expert Top-K MoE)
//! and `qwen3moe` GGUF models.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rayon::prelude::*;

use crate::cpu_ref::{
    bf16_to_f32, dequant_iq4_nl_block, dequant_iq4_xs_block, dequant_q4_0_block,
    dequant_q4_k_block, dequant_q5_k_block, dequant_q6_k_block, dequant_q8_0_block, f16_to_f32,
    gemv_any_cpu, moe_topk_route, rope_neox_inplace, softmax_inplace,
};
use crate::gguf_tensors::{GgmlType, GgufTensorIndex};
use crate::qwen3::{Qwen3GenStats, SamplingConfig, sample_from_logits};
use crate::tokenizer::GgufBpeTokenizer;
use crate::wgsl_compute::InferGpuEngine;

#[derive(Debug, Clone)]
pub struct Qwen4MoeConfig {
    pub arch: String,
    pub n_layers: usize,
    pub emb_dim: usize,
    pub hc: usize,
    pub hc_low_rank: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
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
            emb_dim,
            hc,
            hc_low_rank,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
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
            ple_head_dim,
            ple_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            eos_token_id,
        })
    }
}

struct MatWeight {
    ty: GgmlType,
    cols: usize,
    rows: usize,
    gpu: Option<wgpu::Buffer>,
    cpu: Vec<u8>,
}

impl MatWeight {
    fn load(idx: &GgufTensorIndex, name: &str, gpu: Option<&InferGpuEngine>) -> Result<Self> {
        let (entry, raw) = idx.read_tensor_bytes(name)?;
        if entry.dims.len() < 2 {
            bail!("expected 2D matrix for '{name}', got {:?}", entry.dims);
        }
        let cols = entry.dims[0] as usize;
        let rows = entry.dims[1] as usize;
        let gpu_buf = if let Some(eng) = gpu
            && matches!(
                entry.ggml_type,
                GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::IQ4XS
            )
            && raw.len() <= eng.max_storage_buffer_binding_size() as usize
            && cols.is_multiple_of(if entry.ggml_type == GgmlType::Q8_0 { 32 } else { 256 })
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

    fn load_opt(idx: &GgufTensorIndex, name: &str, gpu: Option<&InferGpuEngine>) -> Result<Option<Self>> {
        if idx.by_name.contains_key(name) {
            Ok(Some(Self::load(idx, name, gpu)?))
        } else {
            Ok(None)
        }
    }

    fn matmul(&self, gpu: Option<&InferGpuEngine>, x: &[f32]) -> Result<Vec<f32>> {
        if let (Some(eng), Some(buf)) = (gpu, self.gpu.as_ref()) {
            let mut res = eng.compute_gemv_batch_shared_x(&[(buf, self.ty, self.rows, self.cols)], x)?;
            Ok(res.pop().unwrap_or_default())
        } else {
            gemv_any_cpu(self.ty, &self.cpu, x, self.rows, self.cols)
        }
    }
}

fn matmul_batch(gpu: Option<&InferGpuEngine>, weights: &[&MatWeight], x: &[f32]) -> Result<Vec<Vec<f32>>> {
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

#[derive(Clone, Copy)]
struct TensorSliceDesc {
    ty: GgmlType,
    cols: usize,
    rows: usize,
    shard_idx: usize,
    file_offset: u64,
    row_bytes: u64,
    slice_bytes: u64,
}

impl TensorSliceDesc {
    fn from_2d(idx: &GgufTensorIndex, name: &str) -> Result<Self> {
        let i = *idx.by_name.get(name).with_context(|| format!("missing tensor '{name}'"))?;
        let e = &idx.tensors[i];
        if e.dims.len() != 2 {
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

    fn from_3d(idx: &GgufTensorIndex, name: &str) -> Result<Self> {
        let i = *idx.by_name.get(name).with_context(|| format!("missing tensor '{name}'"))?;
        let e = &idx.tensors[i];
        if e.dims.len() != 3 {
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

fn pread_exact(file: &File, offset: u64, buf: &mut [u8]) -> Result<()> {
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

fn decode_row_f32(ty: GgmlType, cols: usize, bytes: &[u8]) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(cols);
    fn push_blocks<const B: usize, const E: usize>(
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

fn read_tensor_f32_vec(idx: &GgufTensorIndex, name: &str) -> Result<Vec<f32>> {
    let (entry, raw) = idx.read_tensor_bytes(name)?;
    let nelems: usize = entry.dims.iter().map(|&d| d as usize).product();
    decode_row_f32(entry.ggml_type, nelems, &raw)
}

struct HcMixerWeights {
    norm: Vec<f32>,
    down_inject: Option<MatWeight>,
    down: Option<MatWeight>,
    up: MatWeight,
}

impl HcMixerWeights {
    fn load(idx: &GgufTensorIndex, prefix: &str, gpu: Option<&InferGpuEngine>) -> Result<Self> {
        Ok(Self {
            norm: read_tensor_f32_vec(idx, &format!("{prefix}_norm.weight"))?,
            down_inject: MatWeight::load_opt(idx, &format!("{prefix}_down_inject.weight"), gpu)?,
            down: MatWeight::load_opt(idx, &format!("{prefix}_down.weight"), gpu)?,
            up: MatWeight::load(idx, &format!("{prefix}_up.weight"), gpu)?,
        })
    }
}

struct PleLayerWeights {
    key: MatWeight,
    value: MatWeight,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv1d: Vec<f32>,
}

enum LayerAttnWeights {
    Linear {
        qkv_gate: MatWeight,
        beta_alpha: MatWeight,
        conv1d: Vec<f32>,
        dt_bias: Vec<f32>,
        ssm_a: Vec<f32>,
        ssm_norm: Vec<f32>,
        ssm_out: MatWeight,
    },
    Full {
        q: MatWeight,
        k: MatWeight,
        v: MatWeight,
        o: MatWeight,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        gated_q: bool,
    },
}

struct Qwen4MoeLayer {
    hc_attn: Option<HcMixerWeights>,
    hc_ffn: Option<HcMixerWeights>,
    attn_norm: Option<Vec<f32>>,
    ffn_norm: Option<Vec<f32>>,
    ple: Option<PleLayerWeights>,
    attn: LayerAttnWeights,
    ffn_gate_inp: MatWeight,
    gate_exps: TensorSliceDesc,
    up_exps: TensorSliceDesc,
    down_exps: TensorSliceDesc,
    shexp_gate_inp: Option<Vec<f32>>,
    shexp_gate: Option<MatWeight>,
    shexp_up: Option<MatWeight>,
    shexp_down: Option<MatWeight>,
}

struct CachedExpert {
    gate_ty: GgmlType,
    gate_cols: usize,
    gate_rows: usize,
    gate: Vec<u8>,
    up_ty: GgmlType,
    up_cols: usize,
    up_rows: usize,
    up: Vec<u8>,
    down_ty: GgmlType,
    down_cols: usize,
    down_rows: usize,
    down: Vec<u8>,
}

struct ExpertLruCache {
    max_entries: usize,
    map: HashMap<(usize, usize), Arc<CachedExpert>>,
    order: VecDeque<(usize, usize)>,
}

impl ExpertLruCache {
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            map: HashMap::with_capacity(max_entries),
            order: VecDeque::with_capacity(max_entries),
        }
    }

    fn get(&self, key: (usize, usize)) -> Option<Arc<CachedExpert>> {
        self.map.get(&key).cloned()
    }

    fn insert(&mut self, key: (usize, usize), val: Arc<CachedExpert>) {
        if self.map.contains_key(&key) {
            return;
        }
        while self.map.len() >= self.max_entries {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            } else {
                break;
            }
        }
        self.order.push_back(key);
        self.map.insert(key, val);
    }
}

struct LayerRecurrentState {
    conv_hist: Vec<f32>, // [(d_conv - 1), conv_channels]
    ssm_state: Vec<f32>, // [H_v, S_v, S_k] (row-major within each head)
}

struct LayerKvState {
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
}

struct Qwen4MoeState {
    tokens: Vec<u32>,
    recr: Vec<Option<LayerRecurrentState>>,
    kv: Vec<Option<LayerKvState>>,
    ple_conv_hist: Vec<f32>, // [(ple_conv_kernel - 1) * ple_ngram_size, hc * emb_dim]
}

impl Qwen4MoeState {
    fn new(cfg: &Qwen4MoeConfig) -> Self {
        let conv_channels = 2 * cfg.ssm_n_group * cfg.ssm_d_state + cfg.ssm_d_inner;
        let conv_hist_len = cfg.ssm_d_conv.saturating_sub(1) * conv_channels;
        let ssm_len = cfg.ssm_dt_rank * cfg.ssm_d_state * cfg.ssm_d_state;
        let mut recr = Vec::with_capacity(cfg.n_layers);
        let mut kv = Vec::with_capacity(cfg.n_layers);
        for &r in &cfg.is_recr {
            if r {
                recr.push(Some(LayerRecurrentState {
                    conv_hist: vec![0.0; conv_hist_len],
                    ssm_state: vec![0.0; ssm_len],
                }));
                kv.push(None);
            } else {
                recr.push(None);
                kv.push(Some(LayerKvState {
                    k_cache: Vec::new(),
                    v_cache: Vec::new(),
                }));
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
            recr,
            kv,
            ple_conv_hist,
        }
    }

    fn reset(&mut self) {
        self.tokens.clear();
        for r in self.recr.iter_mut().flatten() {
            r.conv_hist.fill(0.0);
            r.ssm_state.fill(0.0);
        }
        for k in self.kv.iter_mut().flatten() {
            k.k_cache.clear();
            k.v_cache.clear();
        }
        self.ple_conv_hist.fill(0.0);
    }
}

pub struct Qwen4MoeModel {
    pub cfg: Qwen4MoeConfig,
    pub tok: GgufBpeTokenizer,
    gpu: Option<InferGpuEngine>,
    shards: Vec<File>,
    tok_embd: TensorSliceDesc,
    ple_embd: Option<TensorSliceDesc>,
    layers: Vec<Qwen4MoeLayer>,
    hc_head: Option<HcMixerWeights>,
    output_norm: Option<Vec<f32>>,
    output: MatWeight,
    experts_cache: Mutex<ExpertLruCache>,
    state: Mutex<Qwen4MoeState>,
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// Grouped RMSNorm: normalize each of `groups` slices of length `dim`, multiplying by `weight[groups * dim]`.
pub fn grouped_rmsnorm(x: &[f32], weight: &[f32], groups: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; groups * dim];
    for g in 0..groups {
        let base = g * dim;
        let xs = &x[base..base + dim];
        let ws = &weight[base..base + dim];
        let ms = xs.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
        let inv = 1.0 / (ms + eps).sqrt();
        for i in 0..dim {
            out[base + i] = xs[i] * inv * ws[i];
        }
    }
    out
}

fn hc_mix_step(
    gpu: Option<&InferGpuEngine>,
    x_hc: &[f32],
    cfg: &Qwen4MoeConfig,
    hm: &HcMixerWeights,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let hc = cfg.hc;
    let emb_dim = cfg.emb_dim;
    let low_rank = cfg.hc_low_rank;
    let xn = grouped_rmsnorm(x_hc, &hm.norm, hc, emb_dim, cfg.rms_eps);
    let inv_hc = 1.0 / (hc as f32);
    let (lo, inject) = if let Some(wdi) = &hm.down_inject {
        let mut li = wdi.matmul(gpu, &xn)?;
        for v in &mut li {
            *v *= inv_hc;
        }
        let inj = li[low_rank..].to_vec();
        li.truncate(low_rank);
        (li, inj)
    } else {
        let wd = hm.down.as_ref().context("hc_mix missing down weight")?;
        let mut lo = wd.matmul(gpu, &xn)?;
        for v in &mut lo {
            *v *= inv_hc;
        }
        (lo, Vec::new())
    };
    let lo_silu: Vec<f32> = lo.into_iter().map(silu_f32).collect();
    let gate = hm.up.matmul(gpu, &lo_silu)?;

    let mut mixed = vec![0.0f32; emb_dim];
    for c in 0..hc {
        let base = c * emb_dim;
        for d in 0..emb_dim {
            mixed[d] += xn[base + d] * sigmoid_f32(gate[base + d]);
        }
    }
    for v in &mut mixed {
        *v *= inv_hc;
    }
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

fn l2_norm_heads(buf: &mut [f32], n_heads: usize, head_dim: usize, eps: f32) {
    for h in 0..n_heads {
        let s = &mut buf[h * head_dim..(h + 1) * head_dim];
        let sq_sum: f32 = s.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (sq_sum + eps).sqrt();
        for v in s {
            *v *= inv;
        }
    }
}

impl Qwen4MoeModel {
    pub fn load(path: &Path, use_gpu: bool) -> Result<Self> {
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
            let p = format!("blk.{il}");
            let (hc_attn, hc_ffn, attn_norm, ffn_norm) = if cfg.hc > 1 {
                (
                    Some(HcMixerWeights::load(&idx, &format!("{p}.hc_attn"), gpu.as_ref())?),
                    Some(HcMixerWeights::load(&idx, &format!("{p}.hc_ffn"), gpu.as_ref())?),
                    None,
                    None,
                )
            } else {
                (
                    None,
                    None,
                    Some(read_tensor_f32_vec(&idx, &format!("{p}.attn_norm.weight"))?),
                    Some(read_tensor_f32_vec(&idx, &format!("{p}.ffn_norm.weight"))?),
                )
            };

            let ple = if cfg.ple_layers[il] {
                Some(PleLayerWeights {
                    key: MatWeight::load(&idx, &format!("{p}.ple_key.weight"), gpu.as_ref())?,
                    value: MatWeight::load(&idx, &format!("{p}.ple_value.weight"), gpu.as_ref())?,
                    norm_key: read_tensor_f32_vec(&idx, &format!("{p}.ple_norm_key.weight"))?,
                    norm_query: read_tensor_f32_vec(&idx, &format!("{p}.ple_norm_query.weight"))?,
                    norm_conv: read_tensor_f32_vec(&idx, &format!("{p}.ple_norm_conv.weight"))?,
                    conv1d: read_tensor_f32_vec(&idx, &format!("{p}.ple_conv1d.weight"))?,
                })
            } else {
                None
            };

            let attn = if cfg.is_recr[il] {
                LayerAttnWeights::Linear {
                    qkv_gate: MatWeight::load(&idx, &format!("{p}.attn_qkv_gate.weight"), gpu.as_ref())?,
                    beta_alpha: MatWeight::load(&idx, &format!("{p}.ssm_beta_alpha.weight"), gpu.as_ref())?,
                    conv1d: read_tensor_f32_vec(&idx, &format!("{p}.ssm_conv1d.weight"))?,
                    dt_bias: read_tensor_f32_vec(&idx, &format!("{p}.ssm_dt.bias"))?,
                    ssm_a: read_tensor_f32_vec(&idx, &format!("{p}.ssm_a"))?,
                    ssm_norm: read_tensor_f32_vec(&idx, &format!("{p}.ssm_norm.weight"))?,
                    ssm_out: MatWeight::load(&idx, &format!("{p}.ssm_out.weight"), gpu.as_ref())?,
                }
            } else {
                let q = MatWeight::load(&idx, &format!("{p}.attn_q.weight"), gpu.as_ref())?;
                let gated_q = q.rows == 2 * cfg.n_heads * cfg.head_dim;
                LayerAttnWeights::Full {
                    q,
                    k: MatWeight::load(&idx, &format!("{p}.attn_k.weight"), gpu.as_ref())?,
                    v: MatWeight::load(&idx, &format!("{p}.attn_v.weight"), gpu.as_ref())?,
                    o: MatWeight::load(&idx, &format!("{p}.attn_output.weight"), gpu.as_ref())?,
                    q_norm: idx
                        .by_name
                        .contains_key(&format!("{p}.attn_q_norm.weight"))
                        .then(|| read_tensor_f32_vec(&idx, &format!("{p}.attn_q_norm.weight")))
                        .transpose()?,
                    k_norm: idx
                        .by_name
                        .contains_key(&format!("{p}.attn_k_norm.weight"))
                        .then(|| read_tensor_f32_vec(&idx, &format!("{p}.attn_k_norm.weight")))
                        .transpose()?,
                    gated_q,
                }
            };

            let ffn_gate_inp = MatWeight::load(&idx, &format!("{p}.ffn_gate_inp.weight"), gpu.as_ref())?;
            let gate_exps = TensorSliceDesc::from_3d(&idx, &format!("{p}.ffn_gate_exps.weight"))?;
            let up_exps = TensorSliceDesc::from_3d(&idx, &format!("{p}.ffn_up_exps.weight"))?;
            let down_exps = TensorSliceDesc::from_3d(&idx, &format!("{p}.ffn_down_exps.weight"))?;

            let shexp_gate_inp = idx
                .by_name
                .contains_key(&format!("{p}.ffn_gate_inp_shexp.weight"))
                .then(|| read_tensor_f32_vec(&idx, &format!("{p}.ffn_gate_inp_shexp.weight")))
                .transpose()?;
            let shexp_gate =
                MatWeight::load_opt(&idx, &format!("{p}.ffn_gate_shexp.weight"), gpu.as_ref())?;
            let shexp_up =
                MatWeight::load_opt(&idx, &format!("{p}.ffn_up_shexp.weight"), gpu.as_ref())?;
            let shexp_down =
                MatWeight::load_opt(&idx, &format!("{p}.ffn_down_shexp.weight"), gpu.as_ref())?;

            layers.push(Qwen4MoeLayer {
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
                shexp_gate,
                shexp_up,
                shexp_down,
            });
        }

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
        let state = Qwen4MoeState::new(&cfg);

        Ok(Self {
            cfg,
            tok,
            gpu,
            shards,
            tok_embd,
            ple_embd,
            layers,
            hc_head,
            output_norm,
            output,
            experts_cache: Mutex::new(ExpertLruCache::new(3072)),
            state: Mutex::new(state),
        })
    }

    pub fn backend_label(&self) -> (&'static str, String) {
        if let Some(g) = &self.gpu {
            ("wgpu-vulkan-hybrid", g.adapter_name.clone())
        } else {
            ("cpu-rayon", "host-cpu".to_string())
        }
    }

    fn read_row(&self, desc: &TensorSliceDesc, row_idx: usize) -> Result<Vec<f32>> {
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

    fn get_experts(&self, il: usize, picks: &[(usize, f32)]) -> Result<Vec<(f32, Arc<CachedExpert>)>> {
        let mut out: Vec<Option<Arc<CachedExpert>>> = vec![None; picks.len()];
        let mut missing = Vec::new();
        {
            let cache = self.experts_cache.lock().unwrap();
            for (idx, &(exp_idx, _)) in picks.iter().enumerate() {
                if let Some(e) = cache.get((il, exp_idx)) {
                    out[idx] = Some(e);
                } else {
                    missing.push((idx, exp_idx));
                }
            }
        }

        if !missing.is_empty() {
            let lyr = &self.layers[il];
            let fetched: Vec<(usize, usize, Arc<CachedExpert>)> = missing
                .into_par_iter()
                .map(|(slot, exp_idx)| {
                    let read_slice = |desc: &TensorSliceDesc| -> Result<Vec<u8>> {
                        let mut buf = vec![0u8; desc.slice_bytes as usize];
                        pread_exact(
                            &self.shards[desc.shard_idx],
                            desc.file_offset + (exp_idx as u64) * desc.slice_bytes,
                            &mut buf,
                        )?;
                        Ok(buf)
                    };
                    let gate = read_slice(&lyr.gate_exps)?;
                    let up = read_slice(&lyr.up_exps)?;
                    let down = read_slice(&lyr.down_exps)?;
                    Ok((
                        slot,
                        exp_idx,
                        Arc::new(CachedExpert {
                            gate_ty: lyr.gate_exps.ty,
                            gate_cols: lyr.gate_exps.cols,
                            gate_rows: lyr.gate_exps.rows,
                            gate,
                            up_ty: lyr.up_exps.ty,
                            up_cols: lyr.up_exps.cols,
                            up_rows: lyr.up_exps.rows,
                            up,
                            down_ty: lyr.down_exps.ty,
                            down_cols: lyr.down_exps.cols,
                            down_rows: lyr.down_exps.rows,
                            down,
                        }),
                    ))
                })
                .collect::<Result<Vec<_>>>()?;

            let mut cache = self.experts_cache.lock().unwrap();
            for (slot, exp_idx, arc) in fetched {
                cache.insert((il, exp_idx), arc.clone());
                out[slot] = Some(arc);
            }
        }

        Ok(picks
            .iter()
            .zip(out)
            .map(|(&(_, w), arc)| (w, arc.unwrap()))
            .collect())
    }

    fn forward_token_locked(&self, st: &mut Qwen4MoeState, token_id: u32, compute_logits: bool) -> Result<Vec<f32>> {
        let gpu = self.gpu.as_ref();
        let cfg = &self.cfg;
        let emb_dim = cfg.emb_dim;
        let hc = cfg.hc;
        let pos = st.tokens.len();

        let tok_vec = self.read_row(&self.tok_embd, token_id as usize)?;
        let mut res_hc = vec![0.0f32; hc * emb_dim];
        for c in 0..hc {
            res_hc[c * emb_dim..(c + 1) * emb_dim].copy_from_slice(&tok_vec);
        }

        let ple_emb = if let Some(ple_desc) = &self.ple_embd {
            let spec = PleHashSpec {
                ngram_size: cfg.ple_ngram_size,
                heads_per_ngram: cfg.ple_heads_per_ngram,
                eos_token_id: cfg.ple_eos_token_id,
                multipliers: &cfg.ple_multipliers,
                head_offsets: &cfg.ple_head_offsets,
                head_vocab_sizes: &cfg.ple_head_vocab_sizes,
            };
            let row_ids = ple_hash_row_indices(&st.tokens, token_id, &spec);
            let mut flat = Vec::with_capacity(row_ids.len() * cfg.ple_head_dim);
            for r in row_ids {
                flat.extend_from_slice(&self.read_row(ple_desc, r)?);
            }
            Some(flat)
        } else {
            None
        };

        st.tokens.push(token_id);

        for (il, lyr) in self.layers.iter().enumerate() {
            if let (Some(ple_w), Some(emb)) = (&lyr.ple, ple_emb.as_deref()) {
                let hc_dim = hc * emb_dim;
                let key = ple_w.key.matmul(gpu, emb)?;
                let value = ple_w.value.matmul(gpu, emb)?;
                let key_norm = grouped_rmsnorm(&key, &ple_w.norm_key, hc, emb_dim, cfg.rms_eps);
                let query_norm = grouped_rmsnorm(&res_hc, &ple_w.norm_query, hc, emb_dim, cfg.rms_eps);
                let inv_sqrt_d = 1.0 / (emb_dim as f32).sqrt();

                let mut gated = vec![0.0f32; hc_dim];
                for c in 0..hc {
                    let base = c * emb_dim;
                    let s: f32 = key_norm[base..base + emb_dim]
                        .iter()
                        .zip(&query_norm[base..base + emb_dim])
                        .map(|(&a, &b)| a * b)
                        .sum::<f32>()
                        * inv_sqrt_d;
                    let g = if s == 0.0 {
                        0.0
                    } else {
                        sigmoid_f32(s.signum() * s.abs().max(1e-6).sqrt())
                    };
                    for d in 0..emb_dim {
                        gated[base + d] = value[d] * g;
                    }
                }
                let normalized = grouped_rmsnorm(&gated, &ple_w.norm_conv, hc, emb_dim, cfg.rms_eps);
                let conv_out = ple_dilated_conv_step(
                    &mut st.ple_conv_hist,
                    &normalized,
                    &ple_w.conv1d,
                    cfg.ple_conv_kernel,
                    cfg.ple_ngram_size,
                    hc_dim,
                );
                for i in 0..hc_dim {
                    res_hc[i] += gated[i] + conv_out[i];
                }
            }

            let (attn_in, attn_inject) = if let Some(hm) = &lyr.hc_attn {
                hc_mix_step(gpu, &res_hc, cfg, hm)?
            } else {
                let norm_w = lyr.attn_norm.as_deref().context("missing attn_norm")?;
                (grouped_rmsnorm(&res_hc, norm_w, 1, emb_dim, cfg.rms_eps), Vec::new())
            };

            let attn_out = match &lyr.attn {
                LayerAttnWeights::Linear {
                    qkv_gate,
                    beta_alpha,
                    conv1d,
                    dt_bias,
                    ssm_a,
                    ssm_norm,
                    ssm_out,
                } => {
                    let mut projs = matmul_batch(gpu, &[qkv_gate, beta_alpha], &attn_in)?;
                    let ba = projs.pop().unwrap();
                    let qkvz = projs.pop().unwrap();

                    let h_k = cfg.ssm_n_group;
                    let h_v = cfg.ssm_dt_rank;
                    let s_k = cfg.ssm_d_state;
                    let s_v = cfg.ssm_d_state;
                    let qk_dim = h_k * s_k;
                    let v_dim = h_v * s_v;
                    let n_qkv = 2 * qk_dim + v_dim;
                    let qkv = &qkvz[..n_qkv];
                    let z = &qkvz[n_qkv..n_qkv + v_dim];

                    let mut beta = vec![0.0f32; h_v];
                    let mut g = vec![0.0f32; h_v];
                    for h in 0..h_v {
                        beta[h] = sigmoid_f32(ba[h]);
                        g[h] = softplus_f32(ba[h_v + h] + dt_bias[h]) * ssm_a[h];
                    }

                    let rst = st.recr[il].as_mut().context("missing recurrent state")?;
                    let d_conv = cfg.ssm_d_conv;
                    let hist_slots = d_conv - 1;
                    let mut conv_out = vec![0.0f32; n_qkv];
                    for ch in 0..n_qkv {
                        let w = &conv1d[ch * d_conv..(ch + 1) * d_conv];
                        let mut acc = w[hist_slots] * qkv[ch];
                        for (k_i, &wk) in w[..hist_slots].iter().enumerate() {
                            acc += wk * rst.conv_hist[k_i * n_qkv + ch];
                        }
                        conv_out[ch] = silu_f32(acc);
                    }
                    if hist_slots > 0 {
                        rst.conv_hist.copy_within(n_qkv..hist_slots * n_qkv, 0);
                        rst.conv_hist[(hist_slots - 1) * n_qkv..hist_slots * n_qkv].copy_from_slice(qkv);
                    }

                    let (q_slice, rest) = conv_out.split_at_mut(qk_dim);
                    let (k_slice, v_slice) = rest.split_at_mut(qk_dim);
                    l2_norm_heads(q_slice, h_k, s_k, cfg.rms_eps);
                    l2_norm_heads(k_slice, h_k, s_k, cfg.rms_eps);

                    let delta_out = gdn_recurrent_step(
                        &mut rst.ssm_state,
                        q_slice,
                        k_slice,
                        v_slice,
                        &g,
                        &beta,
                        s_k,
                        s_v,
                        h_k,
                        h_v,
                    );

                    // Gated RMSNorm with sigmoid gate (per qwen4exp reference)
                    let mut normed_z = vec![0.0f32; v_dim];
                    for h in 0..h_v {
                        let base = h * s_v;
                        let ds = &delta_out[base..base + s_v];
                        let ms = ds.iter().map(|&x| x * x).sum::<f32>() / (s_v as f32);
                        let inv = 1.0 / (ms + cfg.rms_eps).sqrt();
                        for j in 0..s_v {
                            normed_z[base + j] = ds[j] * inv * ssm_norm[j] * sigmoid_f32(z[base + j]);
                        }
                    }

                    ssm_out.matmul(gpu, &normed_z)?
                }
                LayerAttnWeights::Full {
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                    gated_q,
                } => {
                    let mut qkv = matmul_batch(gpu, &[q, k, v], &attn_in)?;
                    let v_vec = qkv.pop().unwrap();
                    let mut k_vec = qkv.pop().unwrap();
                    let q_full = qkv.pop().unwrap();

                    let hd = cfg.head_dim;
                    let q_stride = if *gated_q { 2 * hd } else { hd };
                    let mut q_heads = vec![0.0f32; cfg.n_heads * hd];
                    let mut q_gates = if *gated_q {
                        vec![0.0f32; cfg.n_heads * hd]
                    } else {
                        Vec::new()
                    };

                    for h in 0..cfg.n_heads {
                        let src = &q_full[h * q_stride..h * q_stride + hd];
                        let dst = &mut q_heads[h * hd..(h + 1) * hd];
                        if let Some(qn) = q_norm {
                            let ms = src.iter().map(|&x| x * x).sum::<f32>() / (hd as f32);
                            let inv = 1.0 / (ms + cfg.rms_eps).sqrt();
                            for d in 0..hd {
                                dst[d] = src[d] * inv * qn[d];
                            }
                        } else {
                            dst.copy_from_slice(src);
                        }
                        rope_neox_inplace(&mut dst[..cfg.rope_dim], pos, cfg.freq_base);
                        if *gated_q {
                            q_gates[h * hd..(h + 1) * hd]
                                .copy_from_slice(&q_full[h * q_stride + hd..h * q_stride + 2 * hd]);
                        }
                    }

                    for h in 0..cfg.n_kv_heads {
                        let kh = &mut k_vec[h * hd..(h + 1) * hd];
                        if let Some(kn) = k_norm {
                            let ms = kh.iter().map(|&x| x * x).sum::<f32>() / (hd as f32);
                            let inv = 1.0 / (ms + cfg.rms_eps).sqrt();
                            for d in 0..hd {
                                kh[d] = kh[d] * inv * kn[d];
                            }
                        }
                        rope_neox_inplace(&mut kh[..cfg.rope_dim], pos, cfg.freq_base);
                    }

                    let kvs = st.kv[il].as_mut().context("missing kv cache")?;
                    let kv_stride = cfg.n_kv_heads * hd;
                    kvs.k_cache.extend_from_slice(&k_vec);
                    kvs.v_cache.extend_from_slice(&v_vec);

                    let seq_len = pos + 1;
                    let gqa_group = (cfg.n_heads / cfg.n_kv_heads.max(1)).max(1);
                    let scale = 1.0 / (hd as f32).sqrt();
                    let mut ctx_out = vec![0.0f32; cfg.n_heads * hd];

                    for h in 0..cfg.n_heads {
                        let kv_h = h / gqa_group;
                        let qh = &q_heads[h * hd..(h + 1) * hd];
                        let mut scores = vec![0.0f32; seq_len];
                        for t in 0..seq_len {
                            let kh = &kvs.k_cache[t * kv_stride + kv_h * hd..t * kv_stride + (kv_h + 1) * hd];
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += qh[d] * kh[d];
                            }
                            scores[t] = dot * scale;
                        }
                        softmax_inplace(&mut scores);
                        let ch = &mut ctx_out[h * hd..(h + 1) * hd];
                        for (t, &w) in scores.iter().enumerate() {
                            let vh = &kvs.v_cache[t * kv_stride + kv_h * hd..t * kv_stride + (kv_h + 1) * hd];
                            for d in 0..hd {
                                ch[d] += w * vh[d];
                            }
                        }
                        if *gated_q {
                            for d in 0..hd {
                                ch[d] *= sigmoid_f32(q_gates[h * hd + d]);
                            }
                        }
                    }

                    o.matmul(gpu, &ctx_out)?
                }
            };

            if cfg.hc > 1 {
                hc_combine_inplace(&mut res_hc, &attn_out, &attn_inject, hc, emb_dim);
            } else {
                for d in 0..emb_dim {
                    res_hc[d] += attn_out[d];
                }
            }

            let (ffn_in, ffn_inject) = if let Some(hm) = &lyr.hc_ffn {
                hc_mix_step(gpu, &res_hc, cfg, hm)?
            } else {
                let norm_w = lyr.ffn_norm.as_deref().context("missing ffn_norm")?;
                (grouped_rmsnorm(&res_hc, norm_w, 1, emb_dim, cfg.rms_eps), Vec::new())
            };

            // Router + optional shared expert gate/projections batched on GPU
            let mut ffn_jobs = vec![&lyr.ffn_gate_inp];
            if let (Some(sh_g), Some(sh_u)) = (&lyr.shexp_gate, &lyr.shexp_up) {
                ffn_jobs.push(sh_g);
                ffn_jobs.push(sh_u);
            }
            let mut ffn_outs = matmul_batch(gpu, &ffn_jobs, &ffn_in)?;
            let router_logits = ffn_outs.remove(0);
            let picks = moe_topk_route(&router_logits, cfg.n_expert_used);
            let experts = self.get_experts(il, &picks)?;

            let exp_contribs: Vec<(f32, Vec<f32>)> = experts
                .par_iter()
                .map(|(w, exp)| {
                    let g = gemv_any_cpu(exp.gate_ty, &exp.gate, &ffn_in, exp.gate_rows, exp.gate_cols)?;
                    let u = gemv_any_cpu(exp.up_ty, &exp.up, &ffn_in, exp.up_rows, exp.up_cols)?;
                    let act: Vec<f32> = g.iter().zip(&u).map(|(&gv, &uv)| silu_f32(gv) * uv).collect();
                    let d = gemv_any_cpu(exp.down_ty, &exp.down, &act, exp.down_rows, exp.down_cols)?;
                    Ok((*w, d))
                })
                .collect::<Result<Vec<_>>>()?;

            let mut ffn_out = vec![0.0f32; emb_dim];
            for (w, d) in exp_contribs {
                for i in 0..emb_dim {
                    ffn_out[i] += w * d[i];
                }
            }

            if ffn_outs.len() == 2
                && let Some(sh_down) = &lyr.shexp_down
            {
                let sh_u = ffn_outs.pop().unwrap();
                let sh_g = ffn_outs.pop().unwrap();
                let sh_act: Vec<f32> = sh_g.iter().zip(&sh_u).map(|(&gv, &uv)| silu_f32(gv) * uv).collect();
                let sh_vec = sh_down.matmul(gpu, &sh_act)?;
                let gate_scale = if let Some(sh_ginp) = &lyr.shexp_gate_inp {
                    let dot: f32 = sh_ginp.iter().zip(&ffn_in).map(|(&a, &b)| a * b).sum();
                    sigmoid_f32(dot)
                } else {
                    1.0
                };
                for i in 0..emb_dim {
                    ffn_out[i] += sh_vec[i] * gate_scale;
                }
            }

            if cfg.hc > 1 {
                hc_combine_inplace(&mut res_hc, &ffn_out, &ffn_inject, hc, emb_dim);
            } else {
                for d in 0..emb_dim {
                    res_hc[d] += ffn_out[d];
                }
            }
        }

        if !compute_logits {
            return Ok(Vec::new());
        }

        let final_emb = if let Some(hh) = &self.hc_head {
            hc_mix_step(gpu, &res_hc, cfg, hh)?.0
        } else {
            let norm_w = self.output_norm.as_deref().context("missing output_norm")?;
            grouped_rmsnorm(&res_hc, norm_w, 1, emb_dim, cfg.rms_eps)
        };

        self.output.matmul(gpu, &final_emb)
    }

    pub fn generate_greedy(&self, prompt: &str, max_tokens: usize) -> Result<Qwen3GenStats> {
        let mut no_cache = Vec::new();
        self.generate_stream_sampled(prompt, max_tokens, &SamplingConfig::default(), &mut no_cache, |_| true)
    }

    pub fn generate_stream_sampled<F>(
        &self,
        prompt: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        cached_prefix: &mut Vec<u32>,
        mut on_piece: F,
    ) -> Result<Qwen3GenStats>
    where
        F: FnMut(&str) -> bool,
    {
        let prompt_ids = self.tok.encode(prompt);
        if prompt_ids.is_empty() {
            bail!("prompt encoded to 0 tokens");
        }

        let (backend_s, adapter_name) = self.backend_label();
        let mut st = self.state.lock().unwrap();

        let can_resume = st.tokens.len() < prompt_ids.len()
            && prompt_ids.starts_with(&st.tokens)
            && !st.tokens.is_empty();
        let reusable = if can_resume { st.tokens.len() } else { 0 };
        if !can_resume {
            st.reset();
        }

        let t0 = Instant::now();
        let mut logits = Vec::new();
        for (idx, &tid) in prompt_ids[reusable..].iter().enumerate() {
            let need_logits = reusable + idx + 1 == prompt_ids.len();
            logits = self.forward_token_locked(&mut st, tid, need_logits)?;
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut full_text = String::new();
        for step in 0..max_tokens.max(1) {
            let next_tok = sample_from_logits(&logits, &generated, step, sampling);
            if next_tok == self.cfg.eos_token_id || next_tok == self.tok.eos_token_id {
                break;
            }
            generated.push(next_tok);
            let piece = self.tok.decode_tokens(&[next_tok]);
            full_text.push_str(&piece);
            if let Some(hit) = sampling.stop.iter().find(|s| !s.is_empty() && full_text.ends_with(s.as_str())) {
                let trim_to = full_text.len() - hit.len();
                full_text.truncate(trim_to);
                break;
            }
            if !on_piece(&piece) {
                break;
            }
            if step + 1 < max_tokens {
                logits = self.forward_token_locked(&mut st, next_tok, true)?;
            }
        }
        let decode_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let gen_n = generated.len();
        *cached_prefix = st.tokens.clone();

        Ok(Qwen3GenStats {
            backend: backend_s.to_string(),
            adapter_name,
            prompt_tokens: prompt_ids.len(),
            cached_tokens: reusable,
            generated_tokens: gen_n,
            prefill_ms,
            decode_ms,
            decode_tok_per_s: if decode_ms > 0.0 {
                (gen_n as f64) / (decode_ms / 1000.0)
            } else {
                0.0
            },
            text: full_text,
        })
    }
}
