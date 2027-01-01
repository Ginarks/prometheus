//! Pure-Rust + AMD Vulkan (`wgpu`) execution engine for `qwen4exp` (`Qwen4-35B-A3B`,
//! Hyper-Connections + GatedDeltaNet + PLE N-gram Embeddings + Gated GQA + 256-Expert Top-K MoE)
//! and `qwen3moe` GGUF models.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rayon::prelude::*;

use crate::cpu_ref::{
    bf16_to_f32, dequant_iq4_nl_block, dequant_iq4_xs_block, dequant_q4_0_block,
    dequant_q4_k_block, dequant_q5_k_block, dequant_q6_k_block, dequant_q8_0_block, f16_to_f32,
    gemv_any_cpu, moe_topk_route, rope_imrope_inplace, rope_neox_inplace, softmax_inplace,
};
use crate::gguf_tensors::{GgmlType, GgufTensorIndex};
use crate::qwen3::{Qwen3GenStats, SamplingConfig, sample_from_logits};
use crate::qwen4_vision::{Qwen4VisionModel, discover_mmproj_for_model, load_rgb_image_any};
use crate::tokenizer::GgufBpeTokenizer;
use crate::wgsl_compute::{
    FullAttnGpuScratch, FullAttnGpuState, FullAttnGpuWeights, GdnGpuLayerState,
    GdnGpuLayerWeights, GdnGpuScratch, GpuMoeExpert, HcMixGpuJob, InferGpuEngine, MoeGpuScratch,
    MoeTransientArena, ResidentAttnSpec, ResidentLayerSpec, ResidentSlab3, ResidentTokenConfig,
};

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

struct MatWeight {
    ty: GgmlType,
    cols: usize,
    rows: usize,
    gpu: Option<wgpu::Buffer>,
    cpu: Vec<u8>,
}

impl MatWeight {
    fn gpu_supports(ty: GgmlType, cols: usize) -> bool {
        match ty {
            GgmlType::F32 | GgmlType::BF16 => cols.is_multiple_of(4),
            GgmlType::Q8_0 => cols.is_multiple_of(32),
            GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::IQ4XS => {
                cols.is_multiple_of(256)
            }
            _ => false,
        }
    }

    fn load(idx: &GgufTensorIndex, name: &str, gpu: Option<&InferGpuEngine>) -> Result<Self> {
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

    fn matmul_rows(&self, gpu: Option<&InferGpuEngine>, xs: &[f32], m: usize) -> Result<Vec<f32>> {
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

fn matmul_batch_rows(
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
    norm_gpu: Option<wgpu::Buffer>,
    down_inject: Option<MatWeight>,
    down: Option<MatWeight>,
    up: MatWeight,
}

impl HcMixerWeights {
    fn load(idx: &GgufTensorIndex, prefix: &str, gpu: Option<&InferGpuEngine>) -> Result<Self> {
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
    shexp_gate_inp_gpu: Option<wgpu::Buffer>,
    shexp_gate: Option<MatWeight>,
    shexp_up: Option<MatWeight>,
    shexp_down: Option<MatWeight>,
}

#[derive(Clone, Copy)]
struct CachedExpertSlot {
    slot_idx: usize,
    gate_ty: GgmlType,
    gate_sz: u64,
    up_ty: GgmlType,
    up_sz: u64,
    down_ty: GgmlType,
    down_sz: u64,
}

struct ExpertVramSlab {
    slots_per_bank: usize,
    g_stride: u64,
    u_stride: u64,
    d_stride: u64,
    g_banks: Vec<wgpu::Buffer>,
    u_banks: Vec<wgpu::Buffer>,
    d_banks: Vec<wgpu::Buffer>,
    dir_buf: Option<wgpu::Buffer>,
    resident_dir_cap: usize,
}

impl ExpertVramSlab {
    fn new_with_resident(
        eng: &InferGpuEngine,
        max_slots: usize,
        g_raw_max: u64,
        u_raw_max: u64,
        d_raw_max: u64,
        resident_slots: Option<usize>,
    ) -> Option<Self> {
        if max_slots == 0 || g_raw_max == 0 || u_raw_max == 0 || d_raw_max == 0 {
            return None;
        }
        let g_stride = g_raw_max.next_multiple_of(256);
        let u_stride = u_raw_max.next_multiple_of(256);
        let d_stride = d_raw_max.next_multiple_of(256);
        let max_bind = (eng.max_storage_buffer_binding_size() as u64).min(eng.max_buffer_size());
        let max_per_slot = g_stride.max(u_stride).max(d_stride);
        let max_slots_per_bank = (max_bind / max_per_slot).max(1) as usize;

        let (slots_per_bank, dir_buf, resident_dir_cap) = if let Some(tot) = resident_slots
            && tot <= 3 * max_slots_per_bank
        {
            let spb = tot.div_ceil(3).max(1);
            let dir_b = eng.new_storage_buffer("moe_dir_table", ((tot * 4) as u64).max(64));
            let init_ff = vec![0xFFu8; tot * 4];
            eng.write_buffer_region(&dir_b, 0, &init_ff);
            (spb, Some(dir_b), tot)
        } else {
            let cap_512 = ((512 * 1024 * 1024) / max_per_slot).max(1) as usize;
            (cap_512.min(max_slots_per_bank), None, 0)
        };
        let n_banks = max_slots.div_ceil(slots_per_bank);
        let mut g_banks = Vec::with_capacity(n_banks);
        let mut u_banks = Vec::with_capacity(n_banks);
        let mut d_banks = Vec::with_capacity(n_banks);
        for b in 0..n_banks {
            let count = if b + 1 == n_banks {
                max_slots - b * slots_per_bank
            } else {
                slots_per_bank
            } as u64;
            g_banks.push(eng.new_storage_buffer("moe_slab_g", count * g_stride));
            u_banks.push(eng.new_storage_buffer("moe_slab_u", count * u_stride));
            d_banks.push(eng.new_storage_buffer("moe_slab_d", count * d_stride));
        }
        Some(Self {
            slots_per_bank,
            g_stride,
            u_stride,
            d_stride,
            g_banks,
            u_banks,
            d_banks,
            dir_buf,
            resident_dir_cap,
        })
    }

    fn as_resident3(&self) -> Option<ResidentSlab3<'_>> {
        let dir = self.dir_buf.as_ref()?;
        if self.g_banks.is_empty() || self.g_banks.len() > 3 {
            return None;
        }
        fn bank_ref(v: &[wgpu::Buffer], idx: usize) -> &wgpu::Buffer {
            v.get(idx).unwrap_or(&v[0])
        }
        Some(ResidentSlab3 {
            slots_per_bank: self.slots_per_bank,
            g_words: (self.g_stride / 4) as usize,
            u_words: (self.u_stride / 4) as usize,
            d_words: (self.d_stride / 4) as usize,
            g_banks: [&self.g_banks[0], bank_ref(&self.g_banks, 1), bank_ref(&self.g_banks, 2)],
            u_banks: [&self.u_banks[0], bank_ref(&self.u_banks, 1), bank_ref(&self.u_banks, 2)],
            d_banks: [&self.d_banks[0], bank_ref(&self.d_banks, 1), bank_ref(&self.d_banks, 2)],
            dir_buf: dir,
        })
    }

    #[inline]
    fn loc(&self, slot_idx: usize, stride: u64) -> (usize, u64) {
        (slot_idx / self.slots_per_bank, ((slot_idx % self.slots_per_bank) as u64) * stride)
    }

    fn write_slot_slices(&self, eng: &InferGpuEngine, slot_idx: usize, gate: &[u8], up: &[u8], down: &[u8]) {
        let (bi, go) = self.loc(slot_idx, self.g_stride);
        let (_, uo) = self.loc(slot_idx, self.u_stride);
        let (_, doff) = self.loc(slot_idx, self.d_stride);
        eng.write_buffer_region(&self.g_banks[bi], go, gate);
        eng.write_buffer_region(&self.u_banks[bi], uo, up);
        eng.write_buffer_region(&self.d_banks[bi], doff, down);
    }

    fn write_slot(&self, eng: &InferGpuEngine, slot_idx: usize, raw: &RawExpertBytes) {
        self.write_slot_slices(eng, slot_idx, &raw.gate, &raw.up, &raw.down);
    }

    fn gpu_expert(&self, weight: f32, slot: CachedExpertSlot) -> GpuMoeExpert<'_> {
        let (bi, go) = self.loc(slot.slot_idx, self.g_stride);
        let (_, uo) = self.loc(slot.slot_idx, self.u_stride);
        let (_, doff) = self.loc(slot.slot_idx, self.d_stride);
        GpuMoeExpert {
            weight,
            gate_buf: &self.g_banks[bi],
            gate_ty: slot.gate_ty,
            gate_off: go,
            gate_sz: std::num::NonZeroU64::new(slot.gate_sz.next_multiple_of(4)),
            up_buf: &self.u_banks[bi],
            up_ty: slot.up_ty,
            up_off: uo,
            up_sz: std::num::NonZeroU64::new(slot.up_sz.next_multiple_of(4)),
            down_buf: &self.d_banks[bi],
            down_ty: slot.down_ty,
            down_off: doff,
            down_sz: std::num::NonZeroU64::new(slot.down_sz.next_multiple_of(4)),
        }
    }
}

struct RawExpertBytes {
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}

struct ExpertLruCache {
    max_entries: usize,
    max_ram: usize,
    tick: u64,
    vram_map: HashMap<(usize, usize), (u64, CachedExpertSlot)>,
    free_slots: Vec<usize>,
    ram_map: HashMap<(usize, usize), (u64, Arc<RawExpertBytes>)>,
}

impl ExpertLruCache {
    fn new(max_vram_entries: usize, max_ram_entries: usize) -> Self {
        Self {
            max_entries: max_vram_entries,
            max_ram: max_ram_entries,
            tick: 0,
            vram_map: HashMap::with_capacity(max_vram_entries),
            free_slots: (0..max_vram_entries).rev().collect(),
            ram_map: HashMap::with_capacity(max_ram_entries),
        }
    }

    fn get_vram(&mut self, key: (usize, usize)) -> Option<CachedExpertSlot> {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        if let Some((last_t, slot)) = self.vram_map.get_mut(&key) {
            *last_t = t;
            Some(*slot)
        } else {
            None
        }
    }

    fn get_ram(&mut self, key: (usize, usize)) -> Option<Arc<RawExpertBytes>> {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        if let Some((last_t, arc)) = self.ram_map.get_mut(&key) {
            *last_t = t;
            Some(arc.clone())
        } else {
            None
        }
    }

    fn insert_ram(&mut self, key: (usize, usize), raw: Arc<RawExpertBytes>) {
        if self.max_ram == 0 {
            return;
        }
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        if let Some(entry) = self.ram_map.get_mut(&key) {
            *entry = (t, raw);
            return;
        }
        while self.ram_map.len() >= self.max_ram {
            if let Some(oldest_key) = self
                .ram_map
                .iter()
                .min_by_key(|(_, (used_t, _))| *used_t)
                .map(|(k, _)| *k)
            {
                self.ram_map.remove(&oldest_key);
            } else {
                break;
            }
        }
        self.ram_map.insert(key, (t, raw));
    }

    fn alloc_slot_avoiding(&mut self, il: usize, keep_exp_ids: &[usize]) -> Option<usize> {
        if let Some(s) = self.free_slots.pop() {
            return Some(s);
        }
        let oldest_key = self
            .vram_map
            .iter()
            .filter(|&(&(k_il, k_exp), _)| k_il != il || !keep_exp_ids.contains(&k_exp))
            .min_by_key(|(_, (used_t, _))| *used_t)
            .map(|(k, _)| *k)?;
        let (_, old_slot) = self.vram_map.remove(&oldest_key)?;
        Some(old_slot.slot_idx)
    }

    fn insert_vram(&mut self, key: (usize, usize), val: CachedExpertSlot) {
        self.tick = self.tick.wrapping_add(1);
        self.vram_map.insert(key, (self.tick, val));
    }
}

struct LayerRecurrentState {
    conv_hist: Vec<f32>, // [(d_conv - 1), conv_channels]
    ssm_state: Vec<f32>, // [H_v, S_v, S_k] (row-major within each head)
    gpu_st: Option<GdnGpuLayerState>,
}

struct LayerKvState {
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    gpu_st: Option<FullAttnGpuState>,
}

impl LayerKvState {
    fn new(kv_stride: usize, gpu: Option<&InferGpuEngine>) -> Self {
        Self::new_with_cap(512, kv_stride, gpu)
    }

    fn new_with_cap(cap: usize, kv_stride: usize, gpu: Option<&InferGpuEngine>) -> Self {
        Self {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            gpu_st: gpu.map(|eng| eng.new_full_attn_gpu_state(cap, kv_stride)),
        }
    }

    fn empty_cpu() -> Self {
        Self {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            gpu_st: None,
        }
    }

    fn token_len(&self, kv_stride: usize) -> usize {
        if let Some(gk) = &self.gpu_st {
            gk.len_tokens
        } else {
            self.k_cache.len() / kv_stride.max(1)
        }
    }

    fn truncate_tokens(&mut self, tokens: usize, kv_stride: usize) {
        if let Some(gk) = &mut self.gpu_st {
            gk.len_tokens = tokens;
        }
        let target = tokens * kv_stride;
        self.k_cache.truncate(target);
        self.v_cache.truncate(target);
    }

    fn clear(&mut self) {
        self.k_cache.clear();
        self.v_cache.clear();
        if let Some(gk) = &mut self.gpu_st {
            gk.len_tokens = 0;
        }
    }
}

struct Qwen4StateSnapshot {
    tokens: Vec<u32>,
    rope_pos: usize,
    recr_cpu: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    recr_gpu: Vec<Option<GdnGpuLayerState>>,
    kv: Vec<Option<LayerKvState>>,
    mtp_kv: LayerKvState,
    ple_conv_hist: Vec<f32>,
    last_res_hc: Vec<f32>,
}

struct Qwen4MoeState {
    tokens: Vec<u32>,
    rope_pos: usize,
    recr: Vec<Option<LayerRecurrentState>>,
    kv: Vec<Option<LayerKvState>>,
    mtp_kv: LayerKvState,
    ple_conv_hist: Vec<f32>, // [(ple_conv_kernel - 1) * ple_ngram_size, hc * emb_dim]
    last_res_hc: Vec<f32>,
    sys_ckpt: Option<Qwen4StateSnapshot>,
    turn_ckpt: Option<Qwen4StateSnapshot>,
    spec_snaps: Vec<Qwen4StateSnapshot>,
}

impl Qwen4MoeState {
    fn new(cfg: &Qwen4MoeConfig, gpu: Option<&InferGpuEngine>) -> Self {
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

    fn reset(&mut self, gpu: Option<&InferGpuEngine>) {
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

    fn alloc_snapshot_with_kv(&self, cfg: &Qwen4MoeConfig, gpu: Option<&InferGpuEngine>, with_kv: bool) -> Qwen4StateSnapshot {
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

    fn alloc_snapshot(&self, cfg: &Qwen4MoeConfig, gpu: Option<&InferGpuEngine>) -> Qwen4StateSnapshot {
        self.alloc_snapshot_with_kv(cfg, gpu, false)
    }

    fn save_checkpoint(&self, cfg: &Qwen4MoeConfig, gpu: Option<&InferGpuEngine>, dst: &mut Option<Qwen4StateSnapshot>) {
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

    fn restore_checkpoint(&mut self, gpu: Option<&InferGpuEngine>, src: &Qwen4StateSnapshot) {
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

    fn restore_gdn_and_kv_to(&mut self, gpu: Option<&InferGpuEngine>, snap: &Qwen4StateSnapshot, target_tokens: usize, kv_stride: usize) {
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

struct Qwen4MtpBlock {
    layer_idx: usize,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: MatWeight,
    layer: Qwen4MoeLayer,
    hc_head: Option<HcMixerWeights>,
    output_norm: Option<Vec<f32>>,
}

pub struct Qwen4MoeModel {
    pub cfg: Qwen4MoeConfig,
    pub tok: GgufBpeTokenizer,
    gpu: Option<InferGpuEngine>,
    gpu_scratch: Option<Mutex<MoeGpuScratch>>,
    moe_arena: Option<Mutex<MoeTransientArena>>,
    gdn_scratch: Option<Mutex<GdnGpuScratch>>,
    full_scratch: Option<Mutex<FullAttnGpuScratch>>,
    shards: Vec<File>,
    tok_embd: TensorSliceDesc,
    ple_embd: Option<TensorSliceDesc>,
    layers: Vec<Qwen4MoeLayer>,
    hc_head: Option<HcMixerWeights>,
    output_norm: Option<Vec<f32>>,
    output: MatWeight,
    mtp: Option<Qwen4MtpBlock>,
    vram_slab: Option<ExpertVramSlab>,
    resident_ready: AtomicBool,
    experts_cache: Mutex<ExpertLruCache>,
    state: Mutex<Qwen4MoeState>,
    mmproj_path: Option<PathBuf>,
    vision: Mutex<Option<Arc<Qwen4VisionModel>>>,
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
        let ws = if weight.len() >= base + dim { &weight[base..base + dim] } else { &weight[..dim] };
        let ms = xs.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
        let inv = 1.0 / (ms + eps).sqrt();
        for i in 0..dim {
            out[base + i] = xs[i] * inv * ws[i];
        }
    }
    out
}

type HcMixRouterOut = (Vec<f32>, Vec<f32>, Option<Vec<f32>>);

fn hc_mixer_gpu_job<'a>(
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

fn hc_mix_step_opt_router(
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

fn hc_mix_step(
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

fn linux_drm_free_bytes(tot_file: &str, used_file: &str) -> Option<u64> {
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

fn linux_vram_free_bytes() -> Option<u64> {
    linux_drm_free_bytes("mem_info_vram_total", "mem_info_vram_used")
}

fn linux_gtt_free_bytes() -> Option<u64> {
    linux_drm_free_bytes("mem_info_gtt_total", "mem_info_gtt_used")
}

fn load_qwen4_layer(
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

struct ResolvedVramExperts {
    vram_by_id: HashMap<usize, CachedExpertSlot>,
    missing_raw: Vec<(usize, Arc<RawExpertBytes>)>,
    n_miss: usize,
    to_promote: usize,
}

type ResidentBatchOut = (Vec<f32>, Vec<f32>, Option<u32>);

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

    fn get_raw_experts_batch(&self, il: usize, exp_ids: &[usize]) -> Result<Vec<(usize, Arc<RawExpertBytes>)>> {
        let mut out: Vec<Option<Arc<RawExpertBytes>>> = vec![None; exp_ids.len()];
        let mut missing = Vec::new();
        {
            let mut cache = self.experts_cache.lock().unwrap();
            for (idx, &exp_id) in exp_ids.iter().enumerate() {
                if let Some(raw) = cache.get_ram((il, exp_id)) {
                    out[idx] = Some(raw);
                } else {
                    missing.push((idx, exp_id));
                }
            }
        }
        if !missing.is_empty() {
            let lyr = self.layers.get(il).or_else(|| {
                self.mtp.as_ref().filter(|m| m.layer_idx == il).map(|m| &m.layer)
            }).with_context(|| format!("invalid layer index {il}"))?;
            let fetched: Vec<(usize, usize, Arc<RawExpertBytes>)> = missing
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
                    let raw = Arc::new(RawExpertBytes {
                        gate: read_slice(&lyr.gate_exps)?,
                        up: read_slice(&lyr.up_exps)?,
                        down: read_slice(&lyr.down_exps)?,
                    });
                    Ok((slot, exp_idx, raw))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut cache = self.experts_cache.lock().unwrap();
            for (slot, exp_idx, raw) in fetched {
                cache.insert_ram((il, exp_idx), raw.clone());
                out[slot] = Some(raw);
            }
        }
        Ok(exp_ids
            .iter()
            .zip(out)
            .map(|(&exp_id, raw)| (exp_id, raw.unwrap()))
            .collect())
    }

    fn resolve_and_promote_vram_experts(
        &self,
        il: usize,
        lyr: &Qwen4MoeLayer,
        eng: &InferGpuEngine,
        unique_ids: &[usize],
    ) -> Result<ResolvedVramExperts> {
        let mut vram_by_id: HashMap<usize, CachedExpertSlot> = HashMap::new();
        let mut missing_ids: Vec<usize> = Vec::new();
        if self.vram_slab.is_some() {
            let mut cache = self.experts_cache.lock().unwrap();
            for &exp_id in unique_ids {
                if let Some(slot) = cache.get_vram((il, exp_id)) {
                    vram_by_id.insert(exp_id, slot);
                } else {
                    missing_ids.push(exp_id);
                }
            }
        } else {
            missing_ids = unique_ids.to_vec();
        }
        let n_miss = missing_ids.len();
        let missing_raw = if !missing_ids.is_empty() {
            self.get_raw_experts_batch(il, &missing_ids)?
        } else {
            Vec::new()
        };
        let mut to_promote = 0usize;
        if let Some(slab) = &self.vram_slab
            && il < self.cfg.n_layers
            && !missing_raw.is_empty()
        {
            let mut cache = self.experts_cache.lock().unwrap();
            for (exp_id, raw) in &missing_raw {
                if let Some(slot_idx) = cache.alloc_slot_avoiding(il, unique_ids) {
                    slab.write_slot(eng, slot_idx, raw);
                    let slot = CachedExpertSlot {
                        slot_idx,
                        gate_ty: lyr.gate_exps.ty,
                        gate_sz: raw.gate.len() as u64,
                        up_ty: lyr.up_exps.ty,
                        up_sz: raw.up.len() as u64,
                        down_ty: lyr.down_exps.ty,
                        down_sz: raw.down.len() as u64,
                    };
                    cache.insert_vram((il, *exp_id), slot);
                    if let Some(dir_b) = &slab.dir_buf
                        && il * self.cfg.n_experts + *exp_id < slab.resident_dir_cap
                    {
                        let off = ((il * self.cfg.n_experts + *exp_id) * 4) as u64;
                        eng.write_buffer_region(dir_b, off, &(slot_idx as u32).to_le_bytes());
                    }
                    vram_by_id.insert(*exp_id, slot);
                    to_promote += 1;
                }
            }
        }
        Ok(ResolvedVramExperts {
            vram_by_id,
            missing_raw,
            n_miss,
            to_promote,
        })
    }

    fn push_fused_shared_slot<'a>(
        lyr: &'a Qwen4MoeLayer,
        cfg: &Qwen4MoeConfig,
        x_t: &[f32],
        slots: &mut Vec<GpuMoeExpert<'a>>,
    ) -> bool {
        let has_shexp = lyr.shexp_gate.is_some() || lyr.shexp_up.is_some() || lyr.shexp_down.is_some();
        if !has_shexp {
            return true;
        }
        let (Some(sh_g), Some(sh_u), Some(sh_d)) = (&lyr.shexp_gate, &lyr.shexp_up, &lyr.shexp_down) else {
            return false;
        };
        if sh_g.rows != cfg.expert_ffn_dim || sh_g.gpu.is_none() || sh_u.gpu.is_none() || sh_d.gpu.is_none() {
            return false;
        }
        let scale = if let Some(sh_ginp) = &lyr.shexp_gate_inp {
            sigmoid_f32(sh_ginp.iter().zip(x_t).map(|(&a, &b)| a * b).sum())
        } else {
            1.0
        };
        slots.push(GpuMoeExpert::whole(
            scale,
            sh_g.gpu.as_ref().unwrap(),
            sh_g.ty,
            sh_u.gpu.as_ref().unwrap(),
            sh_u.ty,
            sh_d.gpu.as_ref().unwrap(),
            sh_d.ty,
        ));
        true
    }

    fn eval_moe_batch(
        &self,
        il: usize,
        lyr: &Qwen4MoeLayer,
        ffn_in_batch: &[f32],
        router_all: &[f32],
        m: usize,
    ) -> Result<Vec<f32>> {
        let gpu = self.gpu.as_ref();
        let cfg = &self.cfg;
        let emb_dim = cfg.emb_dim;
        let n_exp = lyr.ffn_gate_inp.rows;

        let mut all_picks: Vec<Vec<(usize, f32)>> = Vec::with_capacity(m);
        let mut unique_ids: Vec<usize> = Vec::new();
        for t in 0..m {
            let picks = moe_topk_route(&router_all[t * n_exp..(t + 1) * n_exp], cfg.n_expert_used);
            for &(exp_id, _) in &picks {
                if !unique_ids.contains(&exp_id) {
                    unique_ids.push(exp_id);
                }
            }
            all_picks.push(picks);
        }

        let prof = std::env::var("PROM_PROFILE").is_ok();
        let t_prof_start = if prof { Some(Instant::now()) } else { None };
        let can_exp_gpu = gpu.is_some()
            && self.gpu_scratch.is_some()
            && self.moe_arena.is_some()
            && MatWeight::gpu_supports(lyr.gate_exps.ty, lyr.gate_exps.cols)
            && MatWeight::gpu_supports(lyr.up_exps.ty, lyr.up_exps.cols)
            && MatWeight::gpu_supports(lyr.down_exps.ty, lyr.down_exps.cols);

        if can_exp_gpu {
            let eng = gpu.unwrap();
            let ResolvedVramExperts {
                vram_by_id,
                missing_raw,
                n_miss,
                to_promote,
            } = self.resolve_and_promote_vram_experts(il, lyr, eng, &unique_ids)?;

            struct ArenaSlice {
                g_off: u64,
                g_sz: Option<std::num::NonZeroU64>,
                u_off: u64,
                u_sz: Option<std::num::NonZeroU64>,
                d_off: u64,
                d_sz: Option<std::num::NonZeroU64>,
            }
            let mut arena_by_id: HashMap<usize, ArenaSlice> = HashMap::new();
            let mut g_blob: Vec<u8> = Vec::new();
            let mut u_blob: Vec<u8> = Vec::new();
            let mut d_blob: Vec<u8> = Vec::new();
            let append_aligned = |blob: &mut Vec<u8>, src: &[u8]| -> (u64, Option<std::num::NonZeroU64>) {
                let off = blob.len() as u64;
                let sz_4 = src.len().next_multiple_of(4);
                blob.extend_from_slice(src);
                blob.resize(off as usize + src.len().next_multiple_of(256), 0);
                (off, std::num::NonZeroU64::new(sz_4 as u64))
            };
            for (exp_id, raw) in &missing_raw {
                if vram_by_id.contains_key(exp_id) {
                    continue;
                }
                let (g_off, g_sz) = append_aligned(&mut g_blob, &raw.gate);
                let (u_off, u_sz) = append_aligned(&mut u_blob, &raw.up);
                let (d_off, d_sz) = append_aligned(&mut d_blob, &raw.down);
                arena_by_id.insert(*exp_id, ArenaSlice { g_off, g_sz, u_off, u_sz, d_off, d_sz });
            }

            let mut arena_guard = self.moe_arena.as_ref().unwrap().lock().unwrap();
            if !arena_by_id.is_empty() {
                eng.write_moe_transient_arena(&mut arena_guard, &g_blob, &u_blob, &d_blob);
            }

            let mut sc = self.gpu_scratch.as_ref().unwrap().lock().unwrap();
            let can_fuse_shared = matches!(
                (&lyr.shexp_gate, &lyr.shexp_up, &lyr.shexp_down),
                (Some(g), Some(u), Some(d)) if g.rows == cfg.expert_ffn_dim && g.gpu.is_some() && u.gpu.is_some() && d.gpu.is_some()
            );
            let mut token_slots_owned: Vec<Vec<GpuMoeExpert<'_>>> = Vec::with_capacity(m);
            let mut xs_refs: Vec<&[f32]> = Vec::with_capacity(m);
            for (t, picks) in all_picks.iter().enumerate() {
                let x_t = &ffn_in_batch[t * emb_dim..(t + 1) * emb_dim];
                xs_refs.push(x_t);
                let mut slots: Vec<GpuMoeExpert<'_>> = picks
                    .iter()
                    .map(|&(id, w)| {
                        if let (Some(slab), Some(&slot)) = (self.vram_slab.as_ref(), vram_by_id.get(&id)) {
                            slab.gpu_expert(w, slot)
                        } else {
                            let sl = &arena_by_id[&id];
                            GpuMoeExpert {
                                weight: w,
                                gate_buf: &arena_guard.g_buf,
                                gate_ty: lyr.gate_exps.ty,
                                gate_off: sl.g_off,
                                gate_sz: sl.g_sz,
                                up_buf: &arena_guard.u_buf,
                                up_ty: lyr.up_exps.ty,
                                up_off: sl.u_off,
                                up_sz: sl.u_sz,
                                down_buf: &arena_guard.d_buf,
                                down_ty: lyr.down_exps.ty,
                                down_off: sl.d_off,
                                down_sz: sl.d_sz,
                            }
                        }
                    })
                    .collect();
                if can_fuse_shared {
                    let _ = Self::push_fused_shared_slot(lyr, cfg, x_t, &mut slots);
                }
                token_slots_owned.push(slots);
            }
            let slot_refs: Vec<&[GpuMoeExpert<'_>]> = token_slots_owned.iter().map(|v| v.as_slice()).collect();
            let t_gpu_start = if prof { Some(Instant::now()) } else { None };
            let mut batch_out = eng.compute_moe_batch_gpu(&mut sc, &xs_refs, &slot_refs)?;
            drop(sc);
            drop(arena_guard);
            if let (Some(ts), Some(tg)) = (t_prof_start, t_gpu_start) {
                let tot = ts.elapsed().as_secs_f64() * 1000.0;
                let g_ms = tg.elapsed().as_secs_f64() * 1000.0;
                let (vram_n, max_v, ram_n) = {
                    let c = self.experts_cache.lock().unwrap();
                    (c.vram_map.len(), c.max_entries, c.ram_map.len())
                };
                if il == 0 {
                    eprintln!(
                        "[moe-prof lyr=0] m={m} uniq={} miss={n_miss} prom={to_promote} vram={vram_n}/{max_v} ram={ram_n} cache_io_ms={:.2} gpu_ms={:.2} fused_sh={can_fuse_shared}",
                        unique_ids.len(), tot - g_ms, g_ms
                    );
                }
            }

            if !can_fuse_shared
                && let (Some(sh_g), Some(sh_u), Some(sh_d)) =
                    (&lyr.shexp_gate, &lyr.shexp_up, &lyr.shexp_down)
            {
                let sh_g_all = sh_g.matmul_rows(gpu, ffn_in_batch, m)?;
                let sh_u_all = sh_u.matmul_rows(gpu, ffn_in_batch, m)?;
                let sh_act_all: Vec<f32> = sh_g_all.iter().zip(&sh_u_all).map(|(&gv, &uv)| silu_f32(gv) * uv).collect();
                let sh_d_all = sh_d.matmul_rows(gpu, &sh_act_all, m)?;
                for t in 0..m {
                    let x_t = &ffn_in_batch[t * emb_dim..(t + 1) * emb_dim];
                    let scale = if let Some(sh_ginp) = &lyr.shexp_gate_inp {
                        sigmoid_f32(sh_ginp.iter().zip(x_t).map(|(&a, &b)| a * b).sum())
                    } else {
                        1.0
                    };
                    for i in 0..emb_dim {
                        batch_out[t * emb_dim + i] += sh_d_all[t * emb_dim + i] * scale;
                    }
                }
            }
            return Ok(batch_out);
        }

        let mut out = Vec::with_capacity(m * emb_dim);
        for t in 0..m {
            let x_t = &ffn_in_batch[t * emb_dim..(t + 1) * emb_dim];
            out.extend_from_slice(&self.eval_moe_cpu_token(il, lyr, x_t, &all_picks[t])?);
        }
        Ok(out)
    }

    fn try_eval_moe_m1_chained_gpu(
        &self,
        il: usize,
        lyr: &Qwen4MoeLayer,
        ffn_in: &[f32],
        router_logits: &[f32],
    ) -> Result<bool> {
        let cfg = &self.cfg;
        let (Some(eng), Some(sc_mtx), Some(slab)) =
            (self.gpu.as_ref(), self.gpu_scratch.as_ref(), self.vram_slab.as_ref())
        else {
            return Ok(false);
        };
        if !MatWeight::gpu_supports(lyr.gate_exps.ty, lyr.gate_exps.cols)
            || !MatWeight::gpu_supports(lyr.up_exps.ty, lyr.up_exps.cols)
            || !MatWeight::gpu_supports(lyr.down_exps.ty, lyr.down_exps.cols)
        {
            return Ok(false);
        }
        let picks = moe_topk_route(router_logits, cfg.n_expert_used);
        let unique_ids: Vec<usize> = picks.iter().map(|&(id, _)| id).collect();
        let res = self.resolve_and_promote_vram_experts(il, lyr, eng, &unique_ids)?;
        let vram_by_id = res.vram_by_id;
        if vram_by_id.len() != unique_ids.len() {
            return Ok(false);
        }
        let mut slots: Vec<GpuMoeExpert<'_>> = picks
            .iter()
            .map(|&(id, w)| slab.gpu_expert(w, vram_by_id[&id]))
            .collect();
        if !Self::push_fused_shared_slot(lyr, cfg, ffn_in, &mut slots) {
            return Ok(false);
        }
        let mut moe_sc = sc_mtx.lock().unwrap();
        if eng.compute_moe_fused_chained_hc_gpu(&mut moe_sc, &slots, cfg.hc).is_ok() {
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn eval_moe_ffn(
        &self,
        il: usize,
        lyr: &Qwen4MoeLayer,
        ffn_in: &[f32],
        router_logits_opt: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let gpu = self.gpu.as_ref();
        let owned_router;
        let router_logits = match router_logits_opt {
            Some(r) => r,
            None => {
                owned_router = lyr.ffn_gate_inp.matmul(gpu, ffn_in)?;
                &owned_router
            }
        };
        self.eval_moe_batch(il, lyr, ffn_in, router_logits, 1)
    }

    fn eval_moe_cpu_token(
        &self,
        il: usize,
        lyr: &Qwen4MoeLayer,
        ffn_in: &[f32],
        picks: &[(usize, f32)],
    ) -> Result<Vec<f32>> {
        let gpu = self.gpu.as_ref();
        let cfg = &self.cfg;
        let emb_dim = cfg.emb_dim;
        let exp_ids: Vec<usize> = picks.iter().map(|&(id, _)| id).collect();
        let raw_list = self.get_raw_experts_batch(il, &exp_ids)?;

        let shared_gate_scale = if let Some(sh_ginp) = &lyr.shexp_gate_inp {
            let dot: f32 = sh_ginp.iter().zip(ffn_in).map(|(&a, &b)| a * b).sum();
            sigmoid_f32(dot)
        } else {
            1.0
        };

        let exp_contribs: Vec<(f32, Vec<f32>)> = picks
            .iter()
            .zip(&raw_list)
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|(&(exp_id, w), (got_id, raw))| {
                debug_assert_eq!(exp_id, *got_id);
                let g = gemv_any_cpu(lyr.gate_exps.ty, &raw.gate, ffn_in, lyr.gate_exps.rows, lyr.gate_exps.cols)?;
                let u = gemv_any_cpu(lyr.up_exps.ty, &raw.up, ffn_in, lyr.up_exps.rows, lyr.up_exps.cols)?;
                let act: Vec<f32> = g.iter().zip(&u).map(|(&gv, &uv)| silu_f32(gv) * uv).collect();
                let d = gemv_any_cpu(lyr.down_exps.ty, &raw.down, &act, lyr.down_exps.rows, lyr.down_exps.cols)?;
                Ok((w, d))
            })
            .collect::<Result<Vec<_>>>()?;

        let mut ffn_out = vec![0.0f32; emb_dim];
        for (w, d) in exp_contribs {
            for i in 0..emb_dim {
                ffn_out[i] += w * d[i];
            }
        }
        if let (Some(sh_g), Some(sh_u), Some(sh_d)) =
            (&lyr.shexp_gate, &lyr.shexp_up, &lyr.shexp_down)
        {
            let mut sh_outs = matmul_batch(gpu, &[sh_g, sh_u], ffn_in)?;
            let sh_u_v = sh_outs.pop().unwrap();
            let sh_g_v = sh_outs.pop().unwrap();
            let sh_act: Vec<f32> = sh_g_v.iter().zip(&sh_u_v).map(|(&gv, &uv)| silu_f32(gv) * uv).collect();
            let sh_vec = sh_d.matmul(gpu, &sh_act)?;
            for i in 0..emb_dim {
                ffn_out[i] += sh_vec[i] * shared_gate_scale;
            }
        }
        Ok(ffn_out)
    }

    fn apply_ple_token(
        &self,
        st: &mut Qwen4MoeState,
        ple_w: &PleLayerWeights,
        emb: &[f32],
        res_hc: &mut [f32],
    ) -> Result<()> {
        let gpu = self.gpu.as_ref();
        let cfg = &self.cfg;
        let hc = cfg.hc;
        let emb_dim = cfg.emb_dim;
        let hc_dim = hc * emb_dim;
        let key = ple_w.key.matmul(gpu, emb)?;
        let value = ple_w.value.matmul(gpu, emb)?;
        let key_norm = grouped_rmsnorm(&key, &ple_w.norm_key, hc, emb_dim, cfg.rms_eps);
        let query_norm = grouped_rmsnorm(res_hc, &ple_w.norm_query, hc, emb_dim, cfg.rms_eps);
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
        Ok(())
    }

    fn eval_linear_attn_batch(
        &self,
        st: &mut Qwen4MoeState,
        il: usize,
        lyr_attn: &LayerAttnWeights,
        xs: &[f32],
        m: usize,
    ) -> Result<Vec<f32>> {
        self.eval_linear_attn_batch_ex(st, il, lyr_attn, xs, m, &mut [])
    }

    fn eval_linear_attn_batch_ex(
        &self,
        st: &mut Qwen4MoeState,
        il: usize,
        lyr_attn: &LayerAttnWeights,
        xs: &[f32],
        m: usize,
        snap_slots: &mut [Qwen4StateSnapshot],
    ) -> Result<Vec<f32>> {
        let gpu = self.gpu.as_ref();
        let cfg = &self.cfg;
        let LayerAttnWeights::Linear {
            qkv_gate,
            beta_alpha,
            conv1d,
            dt_bias,
            ssm_a,
            ssm_norm,
            conv1d_gpu,
            meta_gpu,
            ssm_out,
        } = lyr_attn
        else {
            bail!("expected linear attention layer");
        };

        if let (
            Some(eng),
            Some(gsc_mtx),
            Some(qkv_b),
            Some(ba_b),
            Some(out_b),
            Some(c1d_b),
            Some(meta_b),
            Some(rst_gpu),
        ) = (
            gpu,
            self.gdn_scratch.as_ref(),
            qkv_gate.gpu.as_ref(),
            beta_alpha.gpu.as_ref(),
            ssm_out.gpu.as_ref(),
            conv1d_gpu.as_ref(),
            meta_gpu.as_ref(),
            st.recr[il].as_ref().and_then(|r| r.gpu_st.as_ref()),
        ) {
            let mut gsc = gsc_mtx.lock().unwrap();
            let weights = GdnGpuLayerWeights {
                qkv_gate_buf: qkv_b,
                qkv_gate_ty: qkv_gate.ty,
                beta_alpha_buf: ba_b,
                beta_alpha_ty: beta_alpha.ty,
                conv1d_w_buf: c1d_b,
                meta_buf: meta_b,
                ssm_out_buf: out_b,
                ssm_out_ty: ssm_out.ty,
            };
            let snap_slice: Vec<&GdnGpuLayerState> = snap_slots
                .iter()
                .filter_map(|s| s.recr_gpu[il].as_ref())
                .collect();
            return eng.compute_linear_attn_gpu_with_snaps(
                &mut gsc,
                rst_gpu,
                &weights,
                xs,
                m,
                cfg.ssm_n_group,
                cfg.ssm_dt_rank,
                cfg.ssm_d_state,
                cfg.ssm_d_state,
                cfg.ssm_d_conv,
                cfg.rms_eps,
                &snap_slice,
            );
        }

        let qkvz_all = qkv_gate.matmul_rows(gpu, xs, m)?;
        let ba_all = beta_alpha.matmul_rows(gpu, xs, m)?;
        let v_dim = cfg.ssm_dt_rank * cfg.ssm_d_state;
        let qkvz_stride = qkv_gate.rows;
        let ba_stride = beta_alpha.rows;
        let mut normed_batch = Vec::with_capacity(m * v_dim);
        for t in 0..m {
            let nz = self.step_linear_state(
                st,
                il,
                conv1d,
                dt_bias,
                ssm_a,
                ssm_norm,
                &qkvz_all[t * qkvz_stride..(t + 1) * qkvz_stride],
                &ba_all[t * ba_stride..(t + 1) * ba_stride],
            )?;
            normed_batch.extend_from_slice(&nz);
            if let Some(snap) = snap_slots.get_mut(t)
                && let Some(r) = st.recr[il].as_ref()
            {
                snap.recr_cpu[il] = Some((r.conv_hist.clone(), r.ssm_state.clone()));
            }
        }
        ssm_out.matmul_rows(gpu, &normed_batch, m)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_linear_state(
        &self,
        st: &mut Qwen4MoeState,
        il: usize,
        conv1d: &[f32],
        dt_bias: &[f32],
        ssm_a: &[f32],
        ssm_norm: &[f32],
        qkvz: &[f32],
        ba: &[f32],
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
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
        Ok(normed_z)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_full_attn_kv(
        &self,
        kvs: &mut LayerKvState,
        pos: usize,
        q_norm: Option<&[f32]>,
        k_norm: Option<&[f32]>,
        gated_q: bool,
        q_full: &[f32],
        k_in: &[f32],
        v_vec: &[f32],
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let hd = cfg.head_dim;
        let q_stride = if gated_q { 2 * hd } else { hd };
        let mut q_heads = vec![0.0f32; cfg.n_heads * hd];
        let mut q_gates = if gated_q {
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
            if gated_q {
                q_gates[h * hd..(h + 1) * hd]
                    .copy_from_slice(&q_full[h * q_stride + hd..h * q_stride + 2 * hd]);
            }
        }

        let mut k_vec = k_in.to_vec();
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

        let kv_stride = cfg.n_kv_heads * hd;
        kvs.k_cache.extend_from_slice(&k_vec);
        kvs.v_cache.extend_from_slice(v_vec);

        let seq_len = (kvs.k_cache.len() / kv_stride.max(1)).max(1);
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
            if gated_q {
                for d in 0..hd {
                    ch[d] *= sigmoid_f32(q_gates[h * hd + d]);
                }
            }
        }
        ctx_out
    }

    #[allow(clippy::too_many_arguments)]
    fn step_full_attn_state(
        &self,
        st: &mut Qwen4MoeState,
        il: usize,
        pos: usize,
        q_norm: Option<&[f32]>,
        k_norm: Option<&[f32]>,
        gated_q: bool,
        q_full: &[f32],
        k_in: &[f32],
        v_vec: &[f32],
    ) -> Result<Vec<f32>> {
        let kvs = st.kv[il].as_mut().context("missing kv cache")?;
        Ok(self.step_full_attn_kv(kvs, pos, q_norm, k_norm, gated_q, q_full, k_in, v_vec))
    }

    fn eval_mtp_step(
        &self,
        st: &mut Qwen4MoeState,
        token_id: u32,
        prev_res_hc: &[f32],
        pos: usize,
        compute_logits: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mtp = self.mtp.as_ref().context("MTP block not loaded")?;
        let gpu = self.gpu.as_ref();
        let cfg = &self.cfg;
        let emb_dim = cfg.emb_dim;
        let hc = cfg.hc;

        let tok_vec = self.read_row(&self.tok_embd, token_id as usize)?;
        let en = grouped_rmsnorm(&tok_vec, &mtp.enorm, 1, emb_dim, cfg.rms_eps);
        let hn = grouped_rmsnorm(prev_res_hc, &mtp.hnorm, hc, emb_dim, cfg.rms_eps);

        let mut cat_hc = vec![0.0f32; hc * 2 * emb_dim];
        for c in 0..hc {
            let dst = &mut cat_hc[c * 2 * emb_dim..(c + 1) * 2 * emb_dim];
            dst[..emb_dim].copy_from_slice(&en);
            dst[emb_dim..].copy_from_slice(&hn[c * emb_dim..(c + 1) * emb_dim]);
        }
        let mut res_hc = mtp.eh_proj.matmul_rows(gpu, &cat_hc, hc)?;

        let lyr = &mtp.layer;
        let (ffn_in, ffn_inject, router_opt) = if let Some(fused) =
            self.try_fused_full_hc_layer(lyr, &mut st.mtp_kv, pos, &mut res_hc)?
        {
            fused
        } else {
            let (attn_in, attn_inject) = if let Some(hm) = &lyr.hc_attn {
                hc_mix_step(gpu, &res_hc, cfg, hm)?
            } else {
                let norm_w = lyr.attn_norm.as_deref().context("missing mtp attn_norm")?;
                (grouped_rmsnorm(&res_hc, norm_w, 1, emb_dim, cfg.rms_eps), Vec::new())
            };

            let LayerAttnWeights::Full {
                q,
                k,
                v,
                o,
                q_norm,
                k_norm,
                gated_q,
                ..
            } = &lyr.attn
            else {
                bail!("MTP layer expected Full attention");
            };
            let mut qkv = matmul_batch(gpu, &[q, k, v], &attn_in)?;
            let v_vec = qkv.pop().unwrap();
            let k_vec = qkv.pop().unwrap();
            let q_full = qkv.pop().unwrap();
            let ctx_out = self.step_full_attn_kv(
                &mut st.mtp_kv,
                pos,
                q_norm.as_deref(),
                k_norm.as_deref(),
                *gated_q,
                &q_full,
                &k_vec,
                &v_vec,
            );
            let attn_out = o.matmul(gpu, &ctx_out)?;
            if hc > 1 {
                hc_combine_inplace(&mut res_hc, &attn_out, &attn_inject, hc, emb_dim);
            } else {
                for d in 0..emb_dim {
                    res_hc[d] += attn_out[d];
                }
            }

            if let Some(hm) = &lyr.hc_ffn {
                hc_mix_step_opt_router(gpu, &res_hc, 1, cfg, hm, Some(&lyr.ffn_gate_inp))?
            } else {
                let norm_w = lyr.ffn_norm.as_deref().context("missing mtp ffn_norm")?;
                (grouped_rmsnorm(&res_hc, norm_w, 1, emb_dim, cfg.rms_eps), Vec::new(), None)
            }
        };
        let ffn_out = self.eval_moe_ffn(mtp.layer_idx, lyr, &ffn_in, router_opt.as_deref())?;
        if hc > 1 {
            hc_combine_inplace(&mut res_hc, &ffn_out, &ffn_inject, hc, emb_dim);
        } else {
            for d in 0..emb_dim {
                res_hc[d] += ffn_out[d];
            }
        }

        if !compute_logits {
            return Ok((res_hc, Vec::new()));
        }

        let logits = self.eval_hc_head_logits(
            &res_hc,
            mtp.hc_head.as_ref(),
            mtp.output_norm.as_deref().or(self.output_norm.as_deref()),
        )?;
        Ok((res_hc, logits))
    }

    fn hc_mix_batch(
        &self,
        res_hc_batch: &[f32],
        m: usize,
        hm: &HcMixerWeights,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let (mixed, inject, _) = hc_mix_step_opt_router(self.gpu.as_ref(), res_hc_batch, m, &self.cfg, hm, None)?;
        Ok((mixed, inject))
    }

    fn forward_tokens_batch_ex(
        &self,
        st: &mut Qwen4MoeState,
        tokens: &[u32],
        compute_last_logits: bool,
        all_logits_and_res: bool,
        record_t0_snap: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.forward_tokens_batch_full(st, tokens, None, None, compute_last_logits, all_logits_and_res, record_t0_snap)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_tokens_batch_full(
        &self,
        st: &mut Qwen4MoeState,
        tokens: &[u32],
        emb_overrides: Option<&[Option<Vec<f32>>]>,
        pos_3d: Option<&[[usize; 3]]>,
        compute_last_logits: bool,
        all_logits_and_res: bool,
        record_t0_snap: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let m = tokens.len();
        if m == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if m == 1 && !all_logits_and_res && emb_overrides.is_none() && pos_3d.is_none() {
            let l = self.forward_token_locked(st, tokens[0], compute_last_logits)?;
            return Ok((l, Vec::new()));
        }
        if emb_overrides.is_none()
            && pos_3d.is_none()
            && (m <= 4 || all_logits_and_res)
            && (m == 1 || !compute_last_logits || all_logits_and_res)
            && let Some(out) = self.try_forward_resident_batch(st, tokens, compute_last_logits, all_logits_and_res, record_t0_snap, false)?
        {
            return Ok((out.0, out.1));
        }

        let gpu = self.gpu.as_ref();
        let cfg = &self.cfg;
        let emb_dim = cfg.emb_dim;
        let hc = cfg.hc;
        let hc_dim = hc * emb_dim;
        let start_pos = st.rope_pos;

        let mut spec_snaps = if record_t0_snap && m >= 2 {
            let need = m - 1;
            let mut snaps = std::mem::take(&mut st.spec_snaps);
            while snaps.len() < need {
                snaps.push(st.alloc_snapshot(cfg, gpu));
            }
            for s in &mut snaps[..need] {
                s.tokens.clear();
            }
            snaps
        } else {
            Vec::new()
        };

        let tok_vecs: Vec<Vec<f32>> = tokens
            .par_iter()
            .enumerate()
            .map(|(i, &tid)| {
                if let Some(Some(v)) = emb_overrides.and_then(|ov| ov.get(i))
                    && v.len() == emb_dim
                {
                    return Ok(v.clone());
                }
                self.read_row(&self.tok_embd, tid as usize)
            })
            .collect::<Result<Vec<_>>>()?;

        if pos_3d.is_none() {
            st.rope_pos += m;
        }

        let mut res_hc_batch = vec![0.0f32; m * hc_dim];
        for (t, tv) in tok_vecs.iter().enumerate() {
            for c in 0..hc {
                res_hc_batch[t * hc_dim + c * emb_dim..t * hc_dim + (c + 1) * emb_dim]
                    .copy_from_slice(tv);
            }
        }

        let ple_embs: Option<Vec<Vec<f32>>> = if let Some(ple_desc) = &self.ple_embd {
            let spec = PleHashSpec {
                ngram_size: cfg.ple_ngram_size,
                heads_per_ngram: cfg.ple_heads_per_ngram,
                eos_token_id: cfg.ple_eos_token_id,
                multipliers: &cfg.ple_multipliers,
                head_offsets: &cfg.ple_head_offsets,
                head_vocab_sizes: &cfg.ple_head_vocab_sizes,
            };
            let mut all_rows = Vec::with_capacity(m);
            for &tid in tokens {
                let rids = ple_hash_row_indices(&st.tokens, tid, &spec);
                st.tokens.push(tid);
                all_rows.push(rids);
            }
            let flat_vecs = all_rows
                .into_par_iter()
                .map(|rids| {
                    let mut flat = Vec::with_capacity(rids.len() * cfg.ple_head_dim);
                    for r in rids {
                        flat.extend_from_slice(&self.read_row(ple_desc, r)?);
                    }
                    Ok(flat)
                })
                .collect::<Result<Vec<Vec<f32>>>>()?;
            Some(flat_vecs)
        } else {
            st.tokens.extend_from_slice(tokens);
            None
        };

        for (il, lyr) in self.layers.iter().enumerate() {
            if let (Some(ple_w), Some(embs)) = (&lyr.ple, ple_embs.as_ref()) {
                for (t, emb) in embs.iter().enumerate() {
                    self.apply_ple_token(
                        st,
                        ple_w,
                        emb,
                        &mut res_hc_batch[t * hc_dim..(t + 1) * hc_dim],
                    )?;
                    if let Some(snap) = spec_snaps.get_mut(t) {
                        snap.ple_conv_hist.clone_from(&st.ple_conv_hist);
                    }
                }
            }

            let (attn_in_batch, attn_inject_batch) = if let Some(hm) = &lyr.hc_attn {
                self.hc_mix_batch(&res_hc_batch, m, hm)?
            } else {
                let norm_w = lyr.attn_norm.as_deref().context("missing attn_norm")?;
                let mut out = Vec::with_capacity(m * emb_dim);
                for t in 0..m {
                    out.extend_from_slice(&grouped_rmsnorm(
                        &res_hc_batch[t * emb_dim..(t + 1) * emb_dim],
                        norm_w,
                        1,
                        emb_dim,
                        cfg.rms_eps,
                    ));
                }
                (out, Vec::new())
            };

            let attn_out_batch = match &lyr.attn {
                LayerAttnWeights::Linear { .. } => {
                    let need = if spec_snaps.is_empty() { 0 } else { m - 1 };
                    self.eval_linear_attn_batch_ex(st, il, &lyr.attn, &attn_in_batch, m, &mut spec_snaps[..need])?
                }
                LayerAttnWeights::Full {
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                    qk_norm_gpu,
                    gated_q,
                } => {
                    let mut qkv = matmul_batch_rows(gpu, &[q, k, v], &attn_in_batch, m)?;
                    let v_all = qkv.pop().unwrap();
                    let k_all = qkv.pop().unwrap();
                    let q_all = qkv.pop().unwrap();
                    let hd = cfg.head_dim;
                    let kvs = st.kv[il].as_mut().context("missing kv cache")?;
                    if let (Some(eng), Some(fsc_mtx), Some(qk_b), Some(gk)) =
                        (gpu, self.full_scratch.as_ref(), qk_norm_gpu.as_ref(), kvs.gpu_st.as_mut())
                        && hd <= 256
                    {
                        let mut fsc = fsc_mtx.lock().unwrap();
                        let ctx_batch = eng.compute_full_attn_batch_gpu_ex(
                            &mut fsc,
                            gk,
                            qk_b,
                            q_norm.is_some(),
                            k_norm.is_some(),
                            *gated_q,
                            &q_all,
                            &k_all,
                            &v_all,
                            m,
                            start_pos,
                            cfg.rms_eps,
                            cfg.freq_base,
                            pos_3d.map(|coords| (coords, cfg.rope_sections)),
                        )?;
                        o.matmul_rows(gpu, &ctx_batch, m)?
                    } else {
                        let q_stride = if *gated_q { 2 * hd } else { hd };
                        let q_row = cfg.n_heads * q_stride;
                        let ctx_dim = cfg.n_heads * hd;
                        let kv_stride = cfg.n_kv_heads * hd;
                        let kv_base_len = kvs.k_cache.len() / kv_stride.max(1);

                        let mut q_heads_all = vec![0.0f32; m * ctx_dim];
                        let mut q_gates_all = if *gated_q { vec![0.0f32; m * ctx_dim] } else { Vec::new() };
                        for t in 0..m {
                            let qt = &q_all[t * q_row..(t + 1) * q_row];
                            for h in 0..cfg.n_heads {
                                let src = &qt[h * q_stride..h * q_stride + hd];
                                let dst = &mut q_heads_all[t * ctx_dim + h * hd..t * ctx_dim + (h + 1) * hd];
                                if let Some(qn) = q_norm.as_deref() {
                                    let ms = src.iter().map(|&x| x * x).sum::<f32>() / (hd as f32);
                                    let inv = 1.0 / (ms + cfg.rms_eps).sqrt();
                                    for d in 0..hd {
                                        dst[d] = src[d] * inv * qn[d];
                                    }
                                } else {
                                    dst.copy_from_slice(src);
                                }
                                if let Some(coords) = pos_3d {
                                    rope_imrope_inplace(&mut dst[..cfg.rope_dim], coords[t], cfg.freq_base, cfg.rope_sections);
                                } else {
                                    rope_neox_inplace(&mut dst[..cfg.rope_dim], start_pos + t, cfg.freq_base);
                                }
                                if *gated_q {
                                    q_gates_all[t * ctx_dim + h * hd..t * ctx_dim + (h + 1) * hd]
                                        .copy_from_slice(&qt[h * q_stride + hd..h * q_stride + 2 * hd]);
                                }
                            }
                        }

                        for t in 0..m {
                            let mut kh_all = k_all[t * kv_stride..(t + 1) * kv_stride].to_vec();
                            for h in 0..cfg.n_kv_heads {
                                let kh = &mut kh_all[h * hd..(h + 1) * hd];
                                if let Some(kn) = k_norm.as_deref() {
                                    let ms = kh.iter().map(|&x| x * x).sum::<f32>() / (hd as f32);
                                    let inv = 1.0 / (ms + cfg.rms_eps).sqrt();
                                    for d in 0..hd {
                                        kh[d] = kh[d] * inv * kn[d];
                                    }
                                }
                                if let Some(coords) = pos_3d {
                                    rope_imrope_inplace(&mut kh[..cfg.rope_dim], coords[t], cfg.freq_base, cfg.rope_sections);
                                } else {
                                    rope_neox_inplace(&mut kh[..cfg.rope_dim], start_pos + t, cfg.freq_base);
                                }
                            }
                            kvs.k_cache.extend_from_slice(&kh_all);
                            kvs.v_cache.extend_from_slice(&v_all[t * kv_stride..(t + 1) * kv_stride]);
                        }

                        let gqa_group = (cfg.n_heads / cfg.n_kv_heads.max(1)).max(1);
                        let scale = 1.0 / (hd as f32).sqrt();
                        let k_cache_ref = &kvs.k_cache;
                        let v_cache_ref = &kvs.v_cache;
                        let per_head: Vec<Vec<f32>> = (0..cfg.n_heads)
                            .into_par_iter()
                            .map(|h| {
                                let kv_h = h / gqa_group;
                                let mut scores = vec![0.0f32; kv_base_len + m];
                                let mut head_out = vec![0.0f32; m * hd];
                                for t in 0..m {
                                    let seq_len = kv_base_len + t + 1;
                                    let qh = &q_heads_all[t * ctx_dim + h * hd..t * ctx_dim + (h + 1) * hd];
                                    let sc = &mut scores[..seq_len];
                                    for (tau, sc_slot) in sc.iter_mut().enumerate() {
                                        let kh = &k_cache_ref[tau * kv_stride + kv_h * hd..tau * kv_stride + (kv_h + 1) * hd];
                                        let mut dot = 0.0f32;
                                        for d in 0..hd {
                                            dot += qh[d] * kh[d];
                                        }
                                        *sc_slot = dot * scale;
                                    }
                                    softmax_inplace(sc);
                                    let ch = &mut head_out[t * hd..(t + 1) * hd];
                                    for (tau, &w) in sc.iter().enumerate() {
                                        let vh = &v_cache_ref[tau * kv_stride + kv_h * hd..tau * kv_stride + (kv_h + 1) * hd];
                                        for d in 0..hd {
                                            ch[d] += w * vh[d];
                                        }
                                    }
                                    if *gated_q {
                                        let gt = &q_gates_all[t * ctx_dim + h * hd..t * ctx_dim + (h + 1) * hd];
                                        for d in 0..hd {
                                            ch[d] *= sigmoid_f32(gt[d]);
                                        }
                                    }
                                }
                                head_out
                            })
                            .collect();

                        let mut ctx_batch = vec![0.0f32; m * ctx_dim];
                        for (h, ho) in per_head.into_iter().enumerate() {
                            for t in 0..m {
                                ctx_batch[t * ctx_dim + h * hd..t * ctx_dim + (h + 1) * hd]
                                    .copy_from_slice(&ho[t * hd..(t + 1) * hd]);
                            }
                        }
                        o.matmul_rows(gpu, &ctx_batch, m)?
                    }
                }
            };

            for t in 0..m {
                let rh = &mut res_hc_batch[t * hc_dim..(t + 1) * hc_dim];
                let ao = &attn_out_batch[t * emb_dim..(t + 1) * emb_dim];
                if hc > 1 {
                    hc_combine_inplace(rh, ao, &attn_inject_batch[t * hc..(t + 1) * hc], hc, emb_dim);
                } else {
                    for d in 0..emb_dim {
                        rh[d] += ao[d];
                    }
                }
            }

            let (ffn_in_batch, ffn_inject_batch, router_all) = if let Some(hm) = &lyr.hc_ffn {
                let (m_b, i_b, r_opt) = hc_mix_step_opt_router(gpu, &res_hc_batch, m, cfg, hm, Some(&lyr.ffn_gate_inp))?;
                (m_b, i_b, r_opt.unwrap())
            } else {
                let norm_w = lyr.ffn_norm.as_deref().context("missing ffn_norm")?;
                let mut out = Vec::with_capacity(m * emb_dim);
                for t in 0..m {
                    out.extend_from_slice(&grouped_rmsnorm(
                        &res_hc_batch[t * emb_dim..(t + 1) * emb_dim],
                        norm_w,
                        1,
                        emb_dim,
                        cfg.rms_eps,
                    ));
                }
                let r_all = lyr.ffn_gate_inp.matmul_rows(gpu, &out, m)?;
                (out, Vec::new(), r_all)
            };

            let ffn_out_batch = self.eval_moe_batch(il, lyr, &ffn_in_batch, &router_all, m)?;
            for t in 0..m {
                let ffn_out = &ffn_out_batch[t * emb_dim..(t + 1) * emb_dim];
                let rh = &mut res_hc_batch[t * hc_dim..(t + 1) * hc_dim];
                if hc > 1 {
                    hc_combine_inplace(rh, ffn_out, &ffn_inject_batch[t * hc..(t + 1) * hc], hc, emb_dim);
                } else {
                    for d in 0..emb_dim {
                        rh[d] += ffn_out[d];
                    }
                }
            }
        }

        if !spec_snaps.is_empty() {
            st.spec_snaps = spec_snaps;
        }

        let last_rh = &res_hc_batch[(m - 1) * hc_dim..m * hc_dim];
        st.last_res_hc.clear();
        st.last_res_hc.extend_from_slice(last_rh);

        if all_logits_and_res {
            let final_embs = if let Some(hh) = &self.hc_head {
                self.hc_mix_batch(&res_hc_batch, m, hh)?.0
            } else {
                let norm_w = self.output_norm.as_deref().context("missing output_norm")?;
                let mut out = Vec::with_capacity(m * emb_dim);
                for t in 0..m {
                    out.extend_from_slice(&grouped_rmsnorm(
                        &res_hc_batch[t * emb_dim..(t + 1) * emb_dim],
                        norm_w,
                        1,
                        emb_dim,
                        cfg.rms_eps,
                    ));
                }
                out
            };
            let all_logits = self.output.matmul_rows(gpu, &final_embs, m)?;
            return Ok((all_logits, res_hc_batch));
        }

        if !compute_last_logits {
            return Ok((Vec::new(), Vec::new()));
        }

        let final_emb = if let Some(hh) = &self.hc_head {
            hc_mix_step(gpu, last_rh, cfg, hh)?.0
        } else {
            let norm_w = self.output_norm.as_deref().context("missing output_norm")?;
            grouped_rmsnorm(last_rh, norm_w, 1, emb_dim, cfg.rms_eps)
        };

        Ok((self.output.matmul(gpu, &final_emb)?, Vec::new()))
    }

    fn eval_hc_head_logits_ex(
        &self,
        res_hc_opt: Option<&[f32]>,
        hc_head_opt: Option<&HcMixerWeights>,
        norm_fallback: Option<&[f32]>,
        readback_x_hc: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let gpu = self.gpu.as_ref();
        let cfg = &self.cfg;
        if let (Some(eng), Some(hh), Some(out_b)) = (gpu, hc_head_opt, self.output.gpu.as_ref())
            && let Some(job) = hc_mixer_gpu_job(cfg, hh, None)
        {
            return eng.compute_hc_head_and_logits_ex_gpu(
                res_hc_opt,
                &job,
                out_b,
                self.output.ty,
                self.output.rows,
                readback_x_hc,
            );
        }
        let owned_x;
        let res_hc = match res_hc_opt {
            Some(r) => r,
            None => {
                let eng = gpu.context("GPU missing for resident hc_x readback")?;
                owned_x = eng.read_hc_x_from_gpu(cfg.hc, cfg.emb_dim)?;
                &owned_x
            }
        };
        let final_emb = if let Some(hh) = hc_head_opt {
            hc_mix_step(gpu, res_hc, cfg, hh)?.0
        } else {
            let norm_w = norm_fallback.context("missing output_norm")?;
            grouped_rmsnorm(res_hc, norm_w, 1, cfg.emb_dim, cfg.rms_eps)
        };
        let logits = self.output.matmul(gpu, &final_emb)?;
        let out_x = if readback_x_hc { res_hc.to_vec() } else { Vec::new() };
        Ok((logits, out_x))
    }

    fn eval_hc_head_logits(
        &self,
        res_hc: &[f32],
        hc_head_opt: Option<&HcMixerWeights>,
        norm_fallback: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        Ok(self.eval_hc_head_logits_ex(Some(res_hc), hc_head_opt, norm_fallback, false)?.0)
    }

    fn try_fused_full_hc_layer(
        &self,
        lyr: &Qwen4MoeLayer,
        kvs: &mut LayerKvState,
        pos: usize,
        res_hc: &mut Vec<f32>,
    ) -> Result<Option<HcMixRouterOut>> {
        self.try_fused_full_hc_layer_ex(lyr, kvs, pos, Some(res_hc), true).map(|opt| {
            opt.map(|o| {
                *res_hc = o.res_hc;
                (o.ffn_in, o.ffn_inject, Some(o.router_logits))
            })
        })
    }

    fn try_fused_full_hc_layer_ex(
        &self,
        lyr: &Qwen4MoeLayer,
        kvs: &mut LayerKvState,
        pos: usize,
        x_hc: Option<&[f32]>,
        readback_res_inj: bool,
    ) -> Result<Option<crate::wgsl_compute::LinearHcFusedOut>> {
        let cfg = &self.cfg;
        if cfg.head_dim > 256 {
            return Ok(None);
        }
        let LayerAttnWeights::Full {
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
            qk_norm_gpu,
            gated_q,
        } = &lyr.attn
        else {
            return Ok(None);
        };
        let (
            Some(eng),
            Some(fsc_mtx),
            Some(hc_attn),
            Some(hc_ffn),
            Some(r_buf),
            Some(qb),
            Some(kb),
            Some(vb),
            Some(ob),
            Some(qkb),
            Some(kv_st),
        ) = (
            self.gpu.as_ref(),
            self.full_scratch.as_ref(),
            lyr.hc_attn.as_ref(),
            lyr.hc_ffn.as_ref(),
            lyr.ffn_gate_inp.gpu.as_ref(),
            q.gpu.as_ref(),
            k.gpu.as_ref(),
            v.gpu.as_ref(),
            o.gpu.as_ref(),
            qk_norm_gpu.as_ref(),
            kvs.gpu_st.as_mut(),
        )
        else {
            return Ok(None);
        };
        let (Some(attn_job), Some(ffn_job)) = (
            hc_mixer_gpu_job(cfg, hc_attn, None),
            hc_mixer_gpu_job(cfg, hc_ffn, Some((r_buf, lyr.ffn_gate_inp.ty, lyr.ffn_gate_inp.rows))),
        ) else {
            return Ok(None);
        };
        if !attn_job.has_inject {
            return Ok(None);
        }
        let mut fsc = fsc_mtx.lock().unwrap();
        let fw = FullAttnGpuWeights {
            q_buf: qb,
            q_ty: q.ty,
            q_rows: q.rows,
            k_buf: kb,
            k_ty: k.ty,
            v_buf: vb,
            v_ty: v.ty,
            o_buf: ob,
            o_ty: o.ty,
            qk_norm_buf: qkb,
            gated_q: *gated_q,
            has_q_norm: q_norm.is_some(),
            has_k_norm: k_norm.is_some(),
        };
        let kv_write_len = kv_st.len_tokens + 1;
        let out = eng.compute_full_hc_fused_step_ex(
            x_hc,
            readback_res_inj,
            &attn_job,
            &mut fsc,
            kv_st,
            &fw,
            pos,
            kv_write_len,
            cfg.freq_base,
            &ffn_job,
        )?;
        Ok(Some(out))
    }

    fn try_fused_linear_hc_step_ex(
        &self,
        st: &Qwen4MoeState,
        il: usize,
        lyr: &Qwen4MoeLayer,
        x_hc: Option<&[f32]>,
        readback_res_inj: bool,
    ) -> Result<Option<crate::wgsl_compute::LinearHcFusedOut>> {
        let cfg = &self.cfg;
        let LayerAttnWeights::Linear {
            qkv_gate,
            beta_alpha,
            conv1d_gpu,
            meta_gpu,
            ssm_out,
            ..
        } = &lyr.attn
        else {
            return Ok(None);
        };
        let (
            Some(eng),
            Some(gsc_mtx),
            Some(hc_attn),
            Some(hc_ffn),
            Some(r_buf),
            Some(qkv_b),
            Some(ba_b),
            Some(out_b),
            Some(c1d_b),
            Some(meta_b),
            Some(rst_gpu),
        ) = (
            self.gpu.as_ref(),
            self.gdn_scratch.as_ref(),
            lyr.hc_attn.as_ref(),
            lyr.hc_ffn.as_ref(),
            lyr.ffn_gate_inp.gpu.as_ref(),
            qkv_gate.gpu.as_ref(),
            beta_alpha.gpu.as_ref(),
            ssm_out.gpu.as_ref(),
            conv1d_gpu.as_ref(),
            meta_gpu.as_ref(),
            st.recr[il].as_ref().and_then(|r| r.gpu_st.as_ref()),
        )
        else {
            return Ok(None);
        };
        let (Some(attn_job), Some(ffn_job)) = (
            hc_mixer_gpu_job(cfg, hc_attn, None),
            hc_mixer_gpu_job(cfg, hc_ffn, Some((r_buf, lyr.ffn_gate_inp.ty, lyr.ffn_gate_inp.rows))),
        ) else {
            return Ok(None);
        };
        if !attn_job.has_inject {
            return Ok(None);
        }

        let mut gsc = gsc_mtx.lock().unwrap();
        let gdn_w = GdnGpuLayerWeights {
            qkv_gate_buf: qkv_b,
            qkv_gate_ty: qkv_gate.ty,
            beta_alpha_buf: ba_b,
            beta_alpha_ty: beta_alpha.ty,
            conv1d_w_buf: c1d_b,
            meta_buf: meta_b,
            ssm_out_buf: out_b,
            ssm_out_ty: ssm_out.ty,
        };
        let out = eng.compute_linear_hc_fused_step_ex(
            x_hc,
            readback_res_inj,
            &attn_job,
            &mut gsc,
            rst_gpu,
            &gdn_w,
            cfg.ssm_n_group,
            cfg.ssm_dt_rank,
            cfg.ssm_d_state,
            cfg.ssm_d_state,
            cfg.ssm_d_conv,
            &ffn_job,
        )?;
        Ok(Some(out))
    }

    fn ensure_resident_all(&self) -> Result<()> {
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

    #[allow(clippy::too_many_arguments)]
    fn try_forward_resident_batch(
        &self,
        st: &mut Qwen4MoeState,
        tokens: &[u32],
        compute_last_logits: bool,
        all_logits_and_res: bool,
        record_t0_snap: bool,
        argmax_only: bool,
    ) -> Result<Option<ResidentBatchOut>> {
        let m = tokens.len();
        if m == 0
            || !self.resident_ready.load(Ordering::Acquire)
            || std::env::var("PROM_ONE_SUBMIT").map(|v| v.trim() == "0").unwrap_or(false)
        {
            return Ok(None);
        }
        let (
            Some(eng),
            Some(slab),
            Some(gdn_sc_mtx),
            Some(full_sc_mtx),
            Some(moe_sc_mtx),
            Some(hh),
            Some(out_b),
        ) = (
            self.gpu.as_ref(),
            self.vram_slab.as_ref(),
            self.gdn_scratch.as_ref(),
            self.full_scratch.as_ref(),
            self.gpu_scratch.as_ref(),
            self.hc_head.as_ref(),
            self.output.gpu.as_ref(),
        )
        else {
            return Ok(None);
        };
        let Some(slab3) = slab.as_resident3() else {
            return Ok(None);
        };
        let cfg = &self.cfg;
        let Some(head_job) = hc_mixer_gpu_job(cfg, hh, None) else {
            return Ok(None);
        };
        let need_slots = m * (cfg.n_expert_used + 1);
        if m > 64 || need_slots > (cfg.n_expert_used + 2) * 64 {
            return Ok(None);
        }
        if m > 1 && !(cfg.emb_dim * 4).is_multiple_of(256) && self.layers.iter().any(|l| l.shexp_up.is_some()) {
            return Ok(None);
        }

        let mut kv_write_len = st.rope_pos + m;
        for ((lyr, recr_opt), kv_opt) in self.layers.iter().zip(st.recr.iter()).zip(st.kv.iter()) {
            let (Some(hc_a), Some(hc_f), Some(r_buf)) = (
                lyr.hc_attn.as_ref(),
                lyr.hc_ffn.as_ref(),
                lyr.ffn_gate_inp.gpu.as_ref(),
            ) else {
                return Ok(None);
            };
            if hc_mixer_gpu_job(cfg, hc_a, None).is_none()
                || hc_mixer_gpu_job(cfg, hc_f, Some((r_buf, lyr.ffn_gate_inp.ty, lyr.ffn_gate_inp.rows))).is_none()
            {
                return Ok(None);
            }
            match &lyr.attn {
                LayerAttnWeights::Linear {
                    qkv_gate,
                    beta_alpha,
                    conv1d_gpu,
                    meta_gpu,
                    ssm_out,
                    ..
                } => {
                    if qkv_gate.gpu.is_none()
                        || beta_alpha.gpu.is_none()
                        || ssm_out.gpu.is_none()
                        || conv1d_gpu.is_none()
                        || meta_gpu.is_none()
                        || recr_opt.as_ref().and_then(|r| r.gpu_st.as_ref()).is_none()
                    {
                        return Ok(None);
                    }
                }
                LayerAttnWeights::Full {
                    q,
                    k,
                    v,
                    o,
                    qk_norm_gpu,
                    ..
                } => {
                    let Some(kv_st) = kv_opt.as_ref().and_then(|kvs| kvs.gpu_st.as_ref()) else {
                        return Ok(None);
                    };
                    if q.gpu.is_none() || k.gpu.is_none() || v.gpu.is_none() || o.gpu.is_none() || qk_norm_gpu.is_none() {
                        return Ok(None);
                    }
                    kv_write_len = kv_st.len_tokens + m;
                }
            }
            match (&lyr.shexp_gate, &lyr.shexp_up) {
                (Some(g), Some(u)) if g.gpu.is_some() && u.gpu.is_some() => {}
                (None, None) => {}
                _ => return Ok(None),
            }
            if let Some(d) = &lyr.shexp_down
                && d.gpu.is_none()
            {
                return Ok(None);
            }
        }

        let emb_dim = cfg.emb_dim;
        let hc = cfg.hc;
        let hc_dim = hc * emb_dim;
        let pos = st.rope_pos;

        let mut spec_snaps = if record_t0_snap && m >= 2 {
            let need = m - 1;
            let mut snaps = std::mem::take(&mut st.spec_snaps);
            while snaps.len() < need {
                snaps.push(st.alloc_snapshot(cfg, Some(eng)));
            }
            for s in &mut snaps[..need] {
                s.tokens.clear();
            }
            snaps
        } else {
            Vec::new()
        };

        let tok_vecs: Vec<Vec<f32>> = if m == 1 {
            vec![self.read_row(&self.tok_embd, tokens[0] as usize)?]
        } else {
            tokens
                .par_iter()
                .map(|&tid| self.read_row(&self.tok_embd, tid as usize))
                .collect::<Result<Vec<_>>>()?
        };
        let mut res_hc_batch = vec![0.0f32; m * hc_dim];
        for (t, tv) in tok_vecs.iter().enumerate() {
            for c in 0..hc {
                res_hc_batch[t * hc_dim + c * emb_dim..t * hc_dim + (c + 1) * emb_dim]
                    .copy_from_slice(tv);
            }
        }

        let mut ple_hist = if self.ple_embd.is_some() { st.tokens.clone() } else { Vec::new() };
        let ple_embs: Option<Vec<Vec<f32>>> = if let Some(ple_desc) = &self.ple_embd {
            let spec = PleHashSpec {
                ngram_size: cfg.ple_ngram_size,
                heads_per_ngram: cfg.ple_heads_per_ngram,
                eos_token_id: cfg.ple_eos_token_id,
                multipliers: &cfg.ple_multipliers,
                head_offsets: &cfg.ple_head_offsets,
                head_vocab_sizes: &cfg.ple_head_vocab_sizes,
            };
            let mut all_rows = Vec::with_capacity(m);
            for &tid in tokens {
                let rids = ple_hash_row_indices(&ple_hist, tid, &spec);
                ple_hist.push(tid);
                all_rows.push(rids);
            }
            let flat_vecs = all_rows
                .into_par_iter()
                .map(|rids| {
                    let mut flat = Vec::with_capacity(rids.len() * cfg.ple_head_dim);
                    for r in rids {
                        flat.extend_from_slice(&self.read_row(ple_desc, r)?);
                    }
                    Ok(flat)
                })
                .collect::<Result<Vec<Vec<f32>>>>()?;
            Some(flat_vecs)
        } else {
            None
        };

        let need_head = all_logits_and_res || (m == 1 && compute_last_logits);
        let need_res = all_logits_and_res || self.mtp.is_some() || !compute_last_logits;
        let n_layers = self.layers.len();
        let snap_count = if record_t0_snap && m >= 2 { m - 1 } else { 0 };
        let mut cur = 0usize;
        let mut final_logits = Vec::new();
        let mut final_head_x = Vec::new();
        let mut final_argmax = None;
        while cur < n_layers {
            if let (Some(ple_w), Some(embs)) = (&self.layers[cur].ple, ple_embs.as_ref()) {
                for (t, emb) in embs.iter().enumerate() {
                    self.apply_ple_token(
                        st,
                        ple_w,
                        emb,
                        &mut res_hc_batch[t * hc_dim..(t + 1) * hc_dim],
                    )?;
                    if let Some(snap) = spec_snaps.get_mut(t) {
                        snap.ple_conv_hist.clone_from(&st.ple_conv_hist);
                    }
                }
            }
            let seg_start = cur;
            let mut seg_end = cur + 1;
            while seg_end < n_layers && self.layers[seg_end].ple.is_none() {
                seg_end += 1;
            }
            let is_last = seg_end == n_layers;

            let gdn_snap_lists: Vec<Vec<&GdnGpuLayerState>> = (seg_start..seg_end)
                .map(|il| {
                    if snap_count > 0 && matches!(self.layers[il].attn, LayerAttnWeights::Linear { .. }) {
                        spec_snaps[..snap_count]
                            .iter()
                            .filter_map(|s| s.recr_gpu[il].as_ref())
                            .collect()
                    } else {
                        Vec::new()
                    }
                })
                .collect();

            let mut layer_specs = Vec::with_capacity(seg_end - seg_start);
            for (off, ((lyr, recr_opt), kv_opt)) in self.layers[seg_start..seg_end]
                .iter()
                .zip(&st.recr[seg_start..seg_end])
                .zip(&mut st.kv[seg_start..seg_end])
                .enumerate()
            {
                let il = seg_start + off;
                let hc_a = lyr.hc_attn.as_ref().unwrap();
                let hc_f = lyr.hc_ffn.as_ref().unwrap();
                let r_buf = lyr.ffn_gate_inp.gpu.as_ref().unwrap();
                let attn_hc = hc_mixer_gpu_job(cfg, hc_a, None).unwrap();
                let ffn_hc = hc_mixer_gpu_job(cfg, hc_f, Some((r_buf, lyr.ffn_gate_inp.ty, lyr.ffn_gate_inp.rows))).unwrap();
                let attn = match &lyr.attn {
                    LayerAttnWeights::Linear {
                        qkv_gate,
                        beta_alpha,
                        conv1d_gpu,
                        meta_gpu,
                        ssm_out,
                        ..
                    } => ResidentAttnSpec::Linear {
                        st: recr_opt.as_ref().unwrap().gpu_st.as_ref().unwrap(),
                        w: GdnGpuLayerWeights {
                            qkv_gate_buf: qkv_gate.gpu.as_ref().unwrap(),
                            qkv_gate_ty: qkv_gate.ty,
                            beta_alpha_buf: beta_alpha.gpu.as_ref().unwrap(),
                            beta_alpha_ty: beta_alpha.ty,
                            conv1d_w_buf: conv1d_gpu.as_ref().unwrap(),
                            meta_buf: meta_gpu.as_ref().unwrap(),
                            ssm_out_buf: ssm_out.gpu.as_ref().unwrap(),
                            ssm_out_ty: ssm_out.ty,
                        },
                    },
                    LayerAttnWeights::Full {
                        q,
                        k,
                        v,
                        o,
                        q_norm,
                        k_norm,
                        qk_norm_gpu,
                        gated_q,
                    } => ResidentAttnSpec::Full {
                        kv_st: kv_opt.as_mut().unwrap().gpu_st.as_mut().unwrap(),
                        w: FullAttnGpuWeights {
                            q_buf: q.gpu.as_ref().unwrap(),
                            q_ty: q.ty,
                            q_rows: q.rows,
                            k_buf: k.gpu.as_ref().unwrap(),
                            k_ty: k.ty,
                            v_buf: v.gpu.as_ref().unwrap(),
                            v_ty: v.ty,
                            o_buf: o.gpu.as_ref().unwrap(),
                            o_ty: o.ty,
                            qk_norm_buf: qk_norm_gpu.as_ref().unwrap(),
                            gated_q: *gated_q,
                            has_q_norm: q_norm.is_some(),
                            has_k_norm: k_norm.is_some(),
                        },
                    },
                };
                let shexp_gu = match (&lyr.shexp_gate, &lyr.shexp_up) {
                    (Some(g), Some(u)) => Some((g.gpu.as_ref().unwrap(), g.ty, u.gpu.as_ref().unwrap(), u.ty)),
                    _ => None,
                };
                let shexp_down = lyr.shexp_down.as_ref().map(|d| (d.gpu.as_ref().unwrap(), d.ty));
                layer_specs.push(ResidentLayerSpec {
                    layer_idx: il,
                    attn_hc,
                    ffn_hc,
                    attn,
                    gdn_snaps: &gdn_snap_lists[off],
                    gate_ty: lyr.gate_exps.ty,
                    up_ty: lyr.up_exps.ty,
                    down_ty: lyr.down_exps.ty,
                    shexp_gate_inp: lyr.shexp_gate_inp_gpu.as_ref(),
                    shexp_gu,
                    shexp_down,
                });
            }

            let res_cfg = ResidentTokenConfig {
                hc,
                emb_dim,
                n_experts: cfg.n_experts,
                top_k: cfg.n_expert_used,
                h_k: cfg.ssm_n_group,
                h_v: cfg.ssm_dt_rank,
                s_k: cfg.ssm_d_state,
                s_v: cfg.ssm_d_state,
                d_conv: cfg.ssm_d_conv,
                pos,
                kv_write_len,
                freq_base: cfg.freq_base,
                vocab_size: self.output.rows,
                head_out_ty: self.output.ty,
                readback_x_hc: !is_last || need_res,
                batch_m: m,
            };
            let mut gdn_sc = gdn_sc_mtx.lock().unwrap();
            let mut full_sc = full_sc_mtx.lock().unwrap();
            let mut moe_sc = moe_sc_mtx.lock().unwrap();
            let head_opt = if is_last && need_head {
                Some((&head_job, out_b))
            } else {
                None
            };
            let (seg_logits, seg_x, seg_arg) = eng.execute_resident_token_pass_ex(
                Some(&res_hc_batch),
                &res_cfg,
                &slab3,
                &mut layer_specs,
                &mut gdn_sc,
                &mut full_sc,
                &mut moe_sc,
                head_opt,
                is_last && argmax_only,
            )?;
            drop(moe_sc);
            drop(full_sc);
            drop(gdn_sc);
            drop(layer_specs);
            if is_last {
                final_logits = seg_logits;
                final_head_x = seg_x;
                final_argmax = seg_arg;
            } else {
                res_hc_batch = seg_x;
            }
            cur = seg_end;
        }

        for kv_opt in st.kv.iter_mut().flatten() {
            if let Some(gk) = kv_opt.gpu_st.as_mut() {
                gk.len_tokens = kv_write_len;
            }
        }
        st.rope_pos += m;
        st.tokens.extend_from_slice(tokens);
        if !spec_snaps.is_empty() {
            st.spec_snaps = spec_snaps;
        }
        if !final_head_x.is_empty() {
            let last_rh = &final_head_x[(m - 1) * hc_dim..m * hc_dim];
            st.last_res_hc.clear();
            st.last_res_hc.extend_from_slice(last_rh);
        }
        if all_logits_and_res {
            Ok(Some((final_logits, final_head_x, final_argmax)))
        } else {
            Ok(Some((final_logits, Vec::new(), final_argmax)))
        }
    }

    fn try_forward_token_one_submit(
        &self,
        st: &mut Qwen4MoeState,
        token_id: u32,
        compute_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        Ok(self
            .try_forward_resident_batch(st, &[token_id], compute_logits, false, false, false)?
            .map(|(l, _, _)| l))
    }

    fn try_forward_token_argmax(&self, st: &mut Qwen4MoeState, token_id: u32) -> Result<Option<u32>> {
        let t_all = Instant::now();
        let out = self
            .try_forward_resident_batch(st, &[token_id], true, false, false, true)?
            .and_then(|(_, _, tok)| tok);
        if out.is_some() && std::env::var("PROM_PROFILE").is_ok() {
            let p = st.rope_pos.saturating_sub(1);
            if p % 16 == 0 || p < 20 {
                let vf_gb = linux_vram_free_bytes().unwrap_or(0) as f64 / 1e9;
                eprintln!("[tok-prof-1sub-arg pos={}] total={:.2}ms vram_free_gb={:.2}", p, t_all.elapsed().as_secs_f64() * 1000.0, vf_gb);
            }
        }
        Ok(out)
    }

    fn forward_token_locked(&self, st: &mut Qwen4MoeState, token_id: u32, compute_logits: bool) -> Result<Vec<f32>> {
        let t_all = Instant::now();
        let _ = self.ensure_resident_all();
        if let Some(logits) = self.try_forward_token_one_submit(st, token_id, compute_logits)? {
            if std::env::var("PROM_PROFILE").is_ok() && (st.rope_pos % 16 == 0 || st.rope_pos < 20) {
                eprintln!("[tok-prof-1sub pos={}] total={:.2}ms", st.rope_pos.saturating_sub(1), t_all.elapsed().as_secs_f64() * 1000.0);
            }
            return Ok(logits);
        }
        let gpu = self.gpu.as_ref();
        let cfg = &self.cfg;
        let emb_dim = cfg.emb_dim;
        let hc = cfg.hc;
        let pos = st.rope_pos;
        st.rope_pos += 1;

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
        let prof = std::env::var("PROM_PROFILE").is_ok();
        let (mut ms_lin, mut ms_full, mut ms_moe) = (0.0f64, 0.0f64, 0.0f64);
        let can_chain = hc > 1 && gpu.is_some() && self.gpu_scratch.is_some() && self.vram_slab.is_some();
        let mut x_on_gpu = false;

        for (il, lyr) in self.layers.iter().enumerate() {
            if let (Some(ple_w), Some(emb)) = (&lyr.ple, ple_emb.as_deref()) {
                if x_on_gpu && let Some(eng) = gpu {
                    res_hc = eng.read_hc_x_from_gpu(hc, emb_dim)?;
                    x_on_gpu = false;
                }
                self.apply_ple_token(st, ple_w, emb, &mut res_hc)?;
            }

            let t_attn = if prof { Some(Instant::now()) } else { None };
            let is_lin = matches!(lyr.attn, LayerAttnWeights::Linear { .. });
            let x_opt = if x_on_gpu { None } else { Some(res_hc.as_slice()) };
            let readback_res_inj = !can_chain;
            let fused_out = if is_lin {
                self.try_fused_linear_hc_step_ex(st, il, lyr, x_opt, readback_res_inj)?
            } else {
                let kvs = st.kv[il].as_mut().context("missing kv cache")?;
                self.try_fused_full_hc_layer_ex(lyr, kvs, pos, x_opt, readback_res_inj)?
            };

            let (ffn_in, ffn_inject, router_opt, gpu_inj_live) = if let Some(out) = fused_out {
                if readback_res_inj {
                    res_hc = out.res_hc;
                    x_on_gpu = false;
                } else {
                    x_on_gpu = true;
                }
                (out.ffn_in, out.ffn_inject, Some(out.router_logits), !readback_res_inj)
            } else {
                if x_on_gpu && let Some(eng) = gpu {
                    res_hc = eng.read_hc_x_from_gpu(hc, emb_dim)?;
                    x_on_gpu = false;
                }
                let (attn_in, attn_inject) = if let Some(hm) = &lyr.hc_attn {
                    hc_mix_step(gpu, &res_hc, cfg, hm)?
                } else {
                    let norm_w = lyr.attn_norm.as_deref().context("missing attn_norm")?;
                    (grouped_rmsnorm(&res_hc, norm_w, 1, emb_dim, cfg.rms_eps), Vec::new())
                };
                let attn_out = if is_lin {
                    self.eval_linear_attn_batch(st, il, &lyr.attn, &attn_in, 1)?
                } else {
                    let LayerAttnWeights::Full { q, k, v, o, q_norm, k_norm, gated_q, .. } = &lyr.attn else {
                        unreachable!()
                    };
                    let mut qkv = matmul_batch(gpu, &[q, k, v], &attn_in)?;
                    let v_vec = qkv.pop().unwrap();
                    let k_vec = qkv.pop().unwrap();
                    let q_full = qkv.pop().unwrap();
                    let ctx_out = self.step_full_attn_state(
                        st, il, pos, q_norm.as_deref(), k_norm.as_deref(), *gated_q, &q_full, &k_vec, &v_vec,
                    )?;
                    o.matmul(gpu, &ctx_out)?
                };
                if cfg.hc > 1 {
                    hc_combine_inplace(&mut res_hc, &attn_out, &attn_inject, hc, emb_dim);
                } else {
                    for d in 0..emb_dim {
                        res_hc[d] += attn_out[d];
                    }
                }
                let (fi, fj, ro) = if let Some(hm) = &lyr.hc_ffn {
                    hc_mix_step_opt_router(gpu, &res_hc, 1, cfg, hm, Some(&lyr.ffn_gate_inp))?
                } else {
                    let norm_w = lyr.ffn_norm.as_deref().context("missing ffn_norm")?;
                    (grouped_rmsnorm(&res_hc, norm_w, 1, emb_dim, cfg.rms_eps), Vec::new(), None)
                };
                (fi, fj, ro, false)
            };
            if let Some(ta) = t_attn {
                let dt = ta.elapsed().as_secs_f64() * 1000.0;
                if is_lin { ms_lin += dt; } else { ms_full += dt; }
            }

            let t_moe = if prof { Some(Instant::now()) } else { None };
            let chained = if can_chain
                && gpu_inj_live
                && let Some(r_logits) = router_opt.as_deref()
            {
                self.try_eval_moe_m1_chained_gpu(il, lyr, &ffn_in, r_logits)?
            } else {
                false
            };
            if !chained {
                let ffn_out = self.eval_moe_ffn(il, lyr, &ffn_in, router_opt.as_deref())?;
                if x_on_gpu && gpu_inj_live && let Some(eng) = gpu {
                    eng.apply_hc_combine_on_gpu(&ffn_out, hc, emb_dim)?;
                } else {
                    if x_on_gpu && let Some(eng) = gpu {
                        res_hc = eng.read_hc_x_from_gpu(hc, emb_dim)?;
                        x_on_gpu = false;
                    }
                    if cfg.hc > 1 {
                        hc_combine_inplace(&mut res_hc, &ffn_out, &ffn_inject, hc, emb_dim);
                    } else {
                        for d in 0..emb_dim {
                            res_hc[d] += ffn_out[d];
                        }
                    }
                }
            }
            if let Some(tm) = t_moe {
                ms_moe += tm.elapsed().as_secs_f64() * 1000.0;
            }
        }

        let need_res = self.mtp.is_some() || !compute_logits;
        if !compute_logits {
            if x_on_gpu && let Some(eng) = gpu {
                res_hc = eng.read_hc_x_from_gpu(hc, emb_dim)?;
            }
            st.last_res_hc = res_hc;
            return Ok(Vec::new());
        }

        let t_hd = if prof { Some(Instant::now()) } else { None };
        let x_head_opt = if x_on_gpu { None } else { Some(res_hc.as_slice()) };
        let (out, head_x) = self.eval_hc_head_logits_ex(
            x_head_opt,
            self.hc_head.as_ref(),
            self.output_norm.as_deref(),
            need_res && x_on_gpu,
        )?;
        st.last_res_hc = if x_on_gpu { head_x } else { res_hc };
        if let Some(th) = t_hd {
            let ms_head = th.elapsed().as_secs_f64() * 1000.0;
            if pos % 16 == 0 || pos < 20 {
                eprintln!("[tok-prof pos={pos}] lin_hc={ms_lin:.1}ms full_attn={ms_full:.1}ms moe={ms_moe:.1}ms head={ms_head:.1}ms total={:.1}ms", ms_lin + ms_full + ms_moe + ms_head);
            }
        }
        Ok(out)
    }

    /// Pre-warm Vulkan shaders, bind caches, and full resident MoE slab, then reset conversation state.
    pub fn prewarm(&self) -> Result<()> {
        let _ = self.generate_greedy("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>\n", 4)?;
        let _ = self.ensure_resident_all();
        let mut st = self.state.lock().unwrap();
        st.reset(self.gpu.as_ref());
        st.sys_ckpt = None;
        st.turn_ckpt = None;
        Ok(())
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
        on_piece: F,
    ) -> Result<Qwen3GenStats>
    where
        F: FnMut(&str) -> bool,
    {
        self.generate_stream_multimodal(prompt, &[], max_tokens, sampling, cached_prefix, on_piece)
    }

    pub fn generate_stream_multimodal<F>(
        &self,
        prompt: &str,
        image_sources: &[String],
        max_tokens: usize,
        sampling: &SamplingConfig,
        cached_prefix: &mut Vec<u32>,
        mut on_piece: F,
    ) -> Result<Qwen3GenStats>
    where
        F: FnMut(&str) -> bool,
    {
        let (prompt_ids, emb_overrides, pos_3d, first_vis_idx, total_rope_pos) = if image_sources.is_empty() {
            (self.tok.encode(prompt), None, None, usize::MAX, None)
        } else {
            let vis = self.ensure_vision()?;
            let mut encoded_imgs = Vec::with_capacity(image_sources.len());
            for src in image_sources {
                let rgb = load_rgb_image_any(src)?;
                let enc = vis.encode_image(&rgb, self.gpu.as_ref())?;
                if enc.projection_dim != self.cfg.emb_dim {
                    bail!(
                        "vision projection_dim {} != model emb_dim {}",
                        enc.projection_dim,
                        self.cfg.emb_dim
                    );
                }
                encoded_imgs.push(enc);
            }

            let vs_id = self.tok.encode("<|vision_start|>").into_iter().next().unwrap_or(248053);
            let ve_id = self.tok.encode("<|vision_end|>").into_iter().next().unwrap_or(248054);
            let pad_id = self.cfg.image_token_id;
            let expanded = if prompt.contains("<prom_image>") {
                prompt.to_string()
            } else if let Some(pos) = prompt.rfind("<|im_start|>user\n") {
                let ins = pos + "<|im_start|>user\n".len();
                let tags: String = (0..image_sources.len()).map(|_| "<prom_image>").collect();
                format!("{}{tags}{}", &prompt[..ins], &prompt[ins..])
            } else {
                let tags: String = (0..image_sources.len()).map(|_| "<prom_image>").collect();
                format!("{tags}{prompt}")
            };

            let mut ids = Vec::new();
            let mut ovs: Vec<Option<Vec<f32>>> = Vec::new();
            let mut coords: Vec<[usize; 3]> = Vec::new();
            let mut rpos = 0usize;
            let mut first_vis = usize::MAX;
            let mut rest = expanded.as_str();
            for img in &encoded_imgs {
                let (before, after) = rest.split_once("<prom_image>").unwrap_or((rest, ""));
                rest = after;
                for tid in self.tok.encode(before) {
                    ids.push(tid);
                    ovs.push(None);
                    coords.push([rpos, rpos, rpos]);
                    rpos += 1;
                }
                if first_vis == usize::MAX {
                    first_vis = ids.len();
                }
                ids.push(vs_id);
                ovs.push(None);
                coords.push([rpos, rpos, rpos]);
                rpos += 1;

                let img_rpos = rpos;
                for ty in 0..img.grid_h {
                    for tx in 0..img.grid_w {
                        let k = ty * img.grid_w + tx;
                        let emb = img.embeddings[k * img.projection_dim..(k + 1) * img.projection_dim].to_vec();
                        ids.push(pad_id);
                        ovs.push(Some(emb));
                        coords.push([img_rpos, img_rpos + ty, img_rpos + tx]);
                    }
                }
                rpos += img.grid_h.max(img.grid_w);

                ids.push(ve_id);
                ovs.push(None);
                coords.push([rpos, rpos, rpos]);
                rpos += 1;
            }
            for tid in self.tok.encode(rest) {
                ids.push(tid);
                ovs.push(None);
                coords.push([rpos, rpos, rpos]);
                rpos += 1;
            }
            (ids, Some(ovs), Some(coords), first_vis, Some(rpos))
        };
        if prompt_ids.is_empty() {
            bail!("prompt encoded to 0 tokens");
        }

        let (backend_s, adapter_name) = self.backend_label();
        let gpu_ref = self.gpu.as_ref();
        let mut st = self.state.lock().unwrap();

        let match_ckpt = |cand: &Option<Qwen4StateSnapshot>| -> usize {
            cand.as_ref()
                .filter(|c| !c.tokens.is_empty() && c.tokens.len() < prompt_ids.len() && prompt_ids.starts_with(&c.tokens))
                .map(|c| c.tokens.len().min(first_vis_idx))
                .unwrap_or(0)
        };
        let live_match = if !st.tokens.is_empty() && st.tokens.len() < prompt_ids.len() && prompt_ids.starts_with(&st.tokens) {
            st.tokens.len().min(first_vis_idx)
        } else {
            0
        };
        let sys_match = match_ckpt(&st.sys_ckpt);
        let turn_match = match_ckpt(&st.turn_ckpt);

        let reusable = live_match.max(sys_match).max(turn_match);
        if reusable == 0 {
            st.reset(gpu_ref);
        } else if reusable != live_match {
            if reusable == turn_match {
                let snap = st.turn_ckpt.take().unwrap();
                st.restore_checkpoint(gpu_ref, &snap);
                st.turn_ckpt = Some(snap);
            } else if reusable == sys_match {
                let snap = st.sys_ckpt.take().unwrap();
                st.restore_checkpoint(gpu_ref, &snap);
                st.sys_ckpt = Some(snap);
            }
        }

        // Auto-detect immutable system block `<|im_start|>system ... <|im_end|>` boundary (>=150t) to snapshot for instant future task reuse
        let sys_boundary = prompt_ids
            .iter()
            .position(|&id| id == self.tok.eos_token_id || id == self.cfg.eos_token_id)
            .map(|p| p + 1)
            .filter(|&end| end >= 150 && end + 4 < prompt_ids.len() && end <= first_vis_idx);

        let t0 = Instant::now();
        let mut logits = Vec::new();
        let mut run_prefill_range = |st_arg: &mut Qwen4MoeState, start: usize, end: usize, final_tok: bool| -> Result<()> {
            let mut off = start;
            let res_on = self.resident_ready.load(Ordering::Acquire) && emb_overrides.is_none() && pos_3d.is_none();
            while off < end {
                if !on_piece("") {
                    bail!("client disconnected during prefill");
                }
                let mut ce = (off + 64).min(end);
                if final_tok && res_on && ce == end && ce - off > 1 {
                    ce -= 1;
                }
                let is_last = final_tok && ce == end;
                let ov_slice = emb_overrides.as_ref().map(|v| &v[off..ce]);
                let c_slice = pos_3d.as_ref().map(|v| &v[off..ce]);
                logits = self.forward_tokens_batch_full(
                    st_arg,
                    &prompt_ids[off..ce],
                    ov_slice,
                    c_slice,
                    is_last,
                    false,
                    false,
                )?.0;
                off = ce;
            }
            Ok(())
        };

        if let Some(sys_end) = sys_boundary
            && reusable < sys_end
        {
            run_prefill_range(&mut st, reusable, sys_end, false)?;
            let mut tmp_sys = st.sys_ckpt.take();
            st.save_checkpoint(&self.cfg, gpu_ref, &mut tmp_sys);
            st.sys_ckpt = tmp_sys;
            run_prefill_range(&mut st, sys_end, prompt_ids.len(), true)?;
        } else {
            run_prefill_range(&mut st, reusable, prompt_ids.len(), true)?;
        }
        if let Some(rp) = total_rope_pos {
            st.rope_pos = rp;
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut full_text = String::new();
        let default_mtp = !self.resident_ready.load(Ordering::Acquire);
        let use_mtp_spec = self.mtp.is_some()
            && sampling.temperature <= 1e-6
            && max_tokens >= 3
            && std::env::var("PROM_SPEC_MTP").map(|v| v.trim() != "0").unwrap_or(default_mtp);
        let (mut mtp_tries, mut mtp_acc) = (0usize, 0usize);

        let mut emit_tok = |tok_id: u32, out_ids: &mut Vec<u32>, text: &mut String| -> bool {
            if tok_id == self.cfg.eos_token_id || tok_id == self.tok.eos_token_id {
                return false;
            }
            out_ids.push(tok_id);
            let piece = self.tok.decode_tokens(&[tok_id]);
            text.push_str(&piece);
            if let Some(hit) = sampling.stop.iter().find(|s| !s.is_empty() && text.ends_with(s.as_str())) {
                let trim_to = text.len() - hit.len();
                text.truncate(trim_to);
                return false;
            }
            on_piece(&piece)
        };
        let restore_slot = |st: &mut Qwen4MoeState, slot_idx: usize, start_pos: usize, kv_stride: usize, rh: &[f32]| {
            let snaps = std::mem::take(&mut st.spec_snaps);
            if let Some(snap) = snaps.get(slot_idx) {
                st.restore_gdn_and_kv_to(gpu_ref, snap, start_pos + 1 + slot_idx, kv_stride);
            }
            st.spec_snaps = snaps;
            st.last_res_hc.clear();
            st.last_res_hc.extend_from_slice(rh);
        };
        let top1_margin = |lv: &[f32]| -> f32 {
            let (mut m1, mut m2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for &v in lv {
                if v > m1 {
                    m2 = m1;
                    m1 = v;
                } else if v > m2 {
                    m2 = v;
                }
            }
            m1 - m2
        };

        if use_mtp_spec {
            let kv_stride = self.cfg.n_kv_heads * self.cfg.head_dim;
            let hc_dim = self.cfg.hc * self.cfg.emb_dim;
            let spec_k_max = std::env::var("PROM_SPEC_K")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(4)
                .clamp(1, 6);
            let min_d0_margin: f32 = std::env::var("PROM_SPEC_D0_MARGIN")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(0.65);
            let min_chain_margin: f32 = std::env::var("PROM_SPEC_MARGIN")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(1.35);
            let mut cur = sample_from_logits(&logits, &generated, 0, sampling);
            if emit_tok(cur, &mut generated, &mut full_text) {
                while generated.len() < max_tokens {
                    let rem = max_tokens - generated.len();
                    if rem == 1 {
                        let next_logits = self.forward_token_locked(&mut st, cur, true)?;
                        let next_tok = sample_from_logits(&next_logits, &generated, generated.len(), sampling);
                        let _ = emit_tok(next_tok, &mut generated, &mut full_text);
                        break;
                    }
                    let start_pos = st.tokens.len();
                    let mtp_pos = st.rope_pos.saturating_sub(1);
                    let mtp_kv_base = st.mtp_kv.token_len(kv_stride);
                    let k_target = spec_k_max.min(rem - 1);

                    let mut drafts: Vec<u32> = Vec::with_capacity(k_target);
                    let mut sim_gen = generated.clone();
                    let mut prev_tok = cur;
                    let mut prev_rh = st.last_res_hc.clone();
                    for step_i in 0..k_target {
                        let (next_rh, d_logits) =
                            self.eval_mtp_step(&mut st, prev_tok, &prev_rh, mtp_pos + step_i, true)?;
                        let margin = top1_margin(&d_logits);
                        let d_tok = sample_from_logits(&d_logits, &sim_gen, sim_gen.len(), sampling);
                        if step_i == 0 && margin < min_d0_margin {
                            break;
                        }
                        drafts.push(d_tok);
                        sim_gen.push(d_tok);
                        if d_tok == self.cfg.eos_token_id
                            || d_tok == self.tok.eos_token_id
                            || (step_i + 1 < k_target && margin < min_chain_margin)
                        {
                            break;
                        }
                        prev_tok = d_tok;
                        prev_rh = next_rh;
                    }
                    if drafts.is_empty() {
                        let next_logits = self.forward_token_locked(&mut st, cur, true)?;
                        cur = sample_from_logits(&next_logits, &generated, generated.len(), sampling);
                        if !emit_tok(cur, &mut generated, &mut full_text) {
                            break;
                        }
                        continue;
                    }
                    let k_actual = drafts.len();
                    let mut verify_toks = Vec::with_capacity(1 + k_actual);
                    verify_toks.push(cur);
                    verify_toks.extend_from_slice(&drafts);

                    let (all_logits, all_res_hc) =
                        self.forward_tokens_batch_ex(&mut st, &verify_toks, false, true, true)?;
                    let vocab = all_logits.len() / (1 + k_actual);

                    let mut acc = 0usize;
                    let mut next_cur: Option<u32> = None;
                    let mut stopped_early = false;
                    for (i, &d_tok) in drafts.iter().enumerate() {
                        let li = &all_logits[i * vocab..(i + 1) * vocab];
                        let s_i = sample_from_logits(li, &generated, generated.len(), sampling);
                        mtp_tries += 1;
                        if s_i == d_tok {
                            acc += 1;
                            mtp_acc += 1;
                            let prev_len = generated.len();
                            if !emit_tok(s_i, &mut generated, &mut full_text) || generated.len() >= max_tokens {
                                if generated.len() > prev_len {
                                    if i + 1 < k_actual {
                                        restore_slot(&mut st, i + 1, start_pos, kv_stride, &all_res_hc[(i + 1) * hc_dim..(i + 2) * hc_dim]);
                                    }
                                } else {
                                    restore_slot(&mut st, i, start_pos, kv_stride, &all_res_hc[i * hc_dim..(i + 1) * hc_dim]);
                                }
                                stopped_early = true;
                                break;
                            }
                            if i + 1 == k_actual {
                                next_cur = Some(sample_from_logits(
                                    &all_logits[k_actual * vocab..(k_actual + 1) * vocab],
                                    &generated,
                                    generated.len(),
                                    sampling,
                                ));
                            }
                        } else {
                            restore_slot(&mut st, i, start_pos, kv_stride, &all_res_hc[i * hc_dim..(i + 1) * hc_dim]);
                            next_cur = Some(s_i);
                            break;
                        }
                    }

                    if stopped_early {
                        st.mtp_kv.truncate_tokens(mtp_kv_base + (1 + acc).min(k_actual), kv_stride);
                        break;
                    }

                    st.mtp_kv.truncate_tokens(mtp_kv_base + (1 + acc).min(k_actual), kv_stride);
                    if acc == k_actual {
                        let _ = self.eval_mtp_step(
                            &mut st,
                            drafts[k_actual - 1],
                            &all_res_hc[(k_actual - 1) * hc_dim..k_actual * hc_dim],
                            mtp_pos + k_actual,
                            false,
                        )?;
                    }

                    cur = next_cur.expect("verify loop must produce next token");
                    if !emit_tok(cur, &mut generated, &mut full_text) {
                        break;
                    }
                }
            }
        } else {
            let can_gpu_argmax = self.resident_ready.load(Ordering::Acquire)
                && sampling.temperature <= 1e-4
                && sampling.repeat_penalty <= 1.001;
            let mut next_tok = sample_from_logits(&logits, &generated, 0, sampling);
            for step in 0..max_tokens.max(1) {
                if !emit_tok(next_tok, &mut generated, &mut full_text) {
                    break;
                }
                if step + 1 < max_tokens {
                    if can_gpu_argmax
                        && let Some(arg_tok) = self.try_forward_token_argmax(&mut st, next_tok)?
                    {
                        next_tok = arg_tok;
                    } else {
                        logits = self.forward_token_locked(&mut st, next_tok, true)?;
                        next_tok = sample_from_logits(&logits, &generated, step + 1, sampling);
                    }
                }
            }
        }
        let decode_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let gen_n = generated.len();
        if std::env::var("PROM_INFER_TRACE").is_ok() {
            if mtp_tries > 0 {
                eprintln!(
                    "[qwen4-trace] prompt={} reusable={} gen={} prefill_ms={:.1} decode_ms={:.1} ({:.2}t/s) mtp_acc={}/{} ({:.1}%)",
                    prompt_ids.len(),
                    reusable,
                    gen_n,
                    prefill_ms,
                    decode_ms,
                    if decode_ms > 0.0 { (gen_n as f64) / (decode_ms / 1000.0) } else { 0.0 },
                    mtp_acc,
                    mtp_tries,
                    (mtp_acc as f64) * 100.0 / (mtp_tries as f64),
                );
            } else {
                eprintln!(
                    "[qwen4-trace] prompt={} reusable={} gen={} prefill_ms={:.1} decode_ms={:.1} ({:.2}t/s)",
                    prompt_ids.len(),
                    reusable,
                    gen_n,
                    prefill_ms,
                    decode_ms,
                    if decode_ms > 0.0 { (gen_n as f64) / (decode_ms / 1000.0) } else { 0.0 }
                );
            }
        }
        *cached_prefix = st.tokens.clone();
        let mut tmp_turn = st.turn_ckpt.take();
        st.save_checkpoint(&self.cfg, gpu_ref, &mut tmp_turn);
        st.turn_ckpt = tmp_turn;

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
