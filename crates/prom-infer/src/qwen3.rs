//! End-to-end `Qwen3` transformer runner backed by persistent `wgpu` AMD Vulkan WGSL storage weights
//! (`Q4_K`, `Q6_K`, `Q8_0`) + Rayon CPU fallback.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::Serialize;

use crate::cpu_ref::{
    dequant_q6_k_block, f16_to_f32, gemv_q4_k_cpu, gemv_q6_k_cpu, gemv_q8_0_cpu, rmsnorm_cpu,
    rope_neox_inplace, silu_swiglu_cpu, softmax_inplace,
};
use crate::gguf_tensors::{GgmlType, GgufTensorIndex};
use crate::gpu_forward::{LayerWeightRefs, Qwen3GpuGraph};
use crate::tokenizer::GgufBpeTokenizer;
use crate::wgsl_compute::InferGpuEngine;

#[derive(Debug, Clone, Serialize)]
pub struct Qwen3Config {
    pub n_layers: usize,
    pub emb_dim: usize,
    pub ffn_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct Qwen3GenStats {
    pub backend: String,
    pub adapter_name: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_per_s: f64,
    pub text: String,
}

struct WeightMatrix {
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
    gpu_buf: Option<wgpu::Buffer>,
    cpu_raw: Option<Vec<u8>>,
}

impl WeightMatrix {
    fn load(
        idx: &GgufTensorIndex,
        name: &str,
        gpu: Option<&InferGpuEngine>,
        max_storage_bytes: u64,
    ) -> Result<Self> {
        let (meta, raw) = idx.read_tensor_bytes(name)?;
        if meta.dims.len() != 2 {
            bail!("expected 2D matrix for '{name}', got {:?}", meta.dims);
        }
        let cols = meta.dims[0] as usize;
        let rows = meta.dims[1] as usize;
        let can_gpu = matches!(meta.ggml_type, GgmlType::Q4K | GgmlType::Q6K)
            && (raw.len() as u64) + 16 <= max_storage_bytes;
        let (gpu_buf, cpu_raw) = if let Some(eng) = gpu
            && can_gpu
        {
            (Some(eng.upload_storage_bytes(name, &raw)), None)
        } else {
            (None, Some(raw))
        };
        Ok(Self {
            ggml_type: meta.ggml_type,
            rows,
            cols,
            gpu_buf,
            cpu_raw,
        })
    }

    fn gemv(&self, gpu: Option<&InferGpuEngine>, x: &[f32]) -> Result<Vec<f32>> {
        if let (Some(eng), Some(buf)) = (gpu, &self.gpu_buf) {
            return match self.ggml_type {
                GgmlType::Q4K => eng.compute_gemv_q4_k_buf(buf, x, self.rows, self.cols),
                GgmlType::Q6K => eng.compute_gemv_q6_k_buf(buf, x, self.rows, self.cols),
                _ => bail!("unsupported GPU gemv type {:?}", self.ggml_type),
            };
        }
        let raw = self.cpu_raw.as_deref().context("missing CPU fallback buffer")?;
        match self.ggml_type {
            GgmlType::Q4K => Ok(gemv_q4_k_cpu(raw, x, self.rows, self.cols)),
            GgmlType::Q6K => Ok(gemv_q6_k_cpu(raw, x, self.rows, self.cols)),
            GgmlType::Q8_0 => Ok(gemv_q8_0_cpu(raw, x, self.rows, self.cols)),
            other => bail!("unsupported weight quant type {other:?}"),
        }
    }
}

struct Qwen3Layer {
    attn_norm: Vec<f32>,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    attn_q: WeightMatrix,
    attn_k: WeightMatrix,
    attn_v: WeightMatrix,
    attn_output: WeightMatrix,
    ffn_norm: Vec<f32>,
    ffn_gate: WeightMatrix,
    ffn_up: WeightMatrix,
    ffn_down: WeightMatrix,
}

fn read_f32_vec(idx: &GgufTensorIndex, name: &str) -> Result<Vec<f32>> {
    let (meta, raw) = idx.read_tensor_bytes(name)?;
    match meta.ggml_type {
        GgmlType::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        GgmlType::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
            .collect()),
        other => bail!("expected F32/F16 norm '{name}', got {other:?}"),
    }
}

pub struct Qwen3Model {
    pub cfg: Qwen3Config,
    pub tokenizer: GgufBpeTokenizer,
    gpu: Option<InferGpuEngine>,
    gpu_graph: Option<Qwen3GpuGraph>,
    emb_raw: Vec<u8>,
    emb_type: GgmlType,
    lm_head: Option<WeightMatrix>,
    output_norm: Vec<f32>,
    layers: Vec<Qwen3Layer>,
}

impl Qwen3Model {
    pub fn load(path: &Path, use_gpu: bool) -> Result<Self> {
        let idx = GgufTensorIndex::open(path)?;
        if idx.arch != "qwen3" {
            bail!("expected qwen3 GGUF arch, got '{}'", idx.arch);
        }
        let emb_meta = idx
            .tensors
            .get(*idx.by_name.get("token_embd.weight").context("missing token_embd.weight")?)
            .context("invalid emb index")?;
        let emb_dim = idx
            .meta_u32("qwen3.embedding_length")
            .unwrap_or(emb_meta.dims[0] as u32) as usize;
        let vocab_size = emb_meta.dims[1] as usize;
        let cfg = Qwen3Config {
            n_layers: idx.n_layers,
            emb_dim,
            ffn_dim: idx.meta_u32("qwen3.feed_forward_length").unwrap_or(9728) as usize,
            n_heads: idx.meta_u32("qwen3.attention.head_count").unwrap_or(32) as usize,
            n_kv_heads: idx.meta_u32("qwen3.attention.head_count_kv").unwrap_or(8) as usize,
            head_dim: idx.meta_u32("qwen3.attention.key_length").unwrap_or(128) as usize,
            vocab_size,
            rope_freq_base: idx.meta_f32("qwen3.rope.freq_base").unwrap_or(5_000_000.0),
            rms_eps: idx
                .meta_f32("qwen3.attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-6),
        };
        let tokenizer = GgufBpeTokenizer::from_gguf(&idx)?;
        let gpu = if use_gpu { Some(InferGpuEngine::new()?) } else { None };
        let max_buf = gpu
            .as_ref()
            .map(|g| g.max_storage_buffer_binding_size() as u64)
            .unwrap_or(0);

        let (emb_entry, emb_raw) = idx.read_tensor_bytes("token_embd.weight")?;
        let emb_type = emb_entry.ggml_type;
        let lm_name = if idx.by_name.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let lm_head = WeightMatrix::load(&idx, lm_name, gpu.as_ref(), max_buf)?;
        let output_norm = read_f32_vec(&idx, "output_norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            layers.push(Qwen3Layer {
                attn_norm: read_f32_vec(&idx, &format!("blk.{l}.attn_norm.weight"))?,
                attn_q_norm: read_f32_vec(&idx, &format!("blk.{l}.attn_q_norm.weight"))?,
                attn_k_norm: read_f32_vec(&idx, &format!("blk.{l}.attn_k_norm.weight"))?,
                attn_q: WeightMatrix::load(&idx, &format!("blk.{l}.attn_q.weight"), gpu.as_ref(), max_buf)?,
                attn_k: WeightMatrix::load(&idx, &format!("blk.{l}.attn_k.weight"), gpu.as_ref(), max_buf)?,
                attn_v: WeightMatrix::load(&idx, &format!("blk.{l}.attn_v.weight"), gpu.as_ref(), max_buf)?,
                attn_output: WeightMatrix::load(&idx, &format!("blk.{l}.attn_output.weight"), gpu.as_ref(), max_buf)?,
                ffn_norm: read_f32_vec(&idx, &format!("blk.{l}.ffn_norm.weight"))?,
                ffn_gate: WeightMatrix::load(&idx, &format!("blk.{l}.ffn_gate.weight"), gpu.as_ref(), max_buf)?,
                ffn_up: WeightMatrix::load(&idx, &format!("blk.{l}.ffn_up.weight"), gpu.as_ref(), max_buf)?,
                ffn_down: WeightMatrix::load(&idx, &format!("blk.{l}.ffn_down.weight"), gpu.as_ref(), max_buf)?,
            });
        }

        let gpu_graph = if let (Some(eng), Some(lm_buf)) = (&gpu, &lm_head.gpu_buf)
            && layers.iter().all(|l| {
                l.attn_q.gpu_buf.is_some()
                    && l.attn_k.gpu_buf.is_some()
                    && l.attn_v.gpu_buf.is_some()
                    && l.attn_output.gpu_buf.is_some()
                    && l.ffn_gate.gpu_buf.is_some()
                    && l.ffn_up.gpu_buf.is_some()
                    && l.ffn_down.gpu_buf.is_some()
            })
        {
            let layer_refs: Vec<LayerWeightRefs<'_>> = layers
                .iter()
                .map(|l| LayerWeightRefs {
                    attn_norm: &l.attn_norm,
                    attn_q_norm: &l.attn_q_norm,
                    attn_k_norm: &l.attn_k_norm,
                    attn_q: (l.attn_q.gpu_buf.as_ref().unwrap(), l.attn_q.ggml_type, l.attn_q.rows, l.attn_q.cols),
                    attn_k: (l.attn_k.gpu_buf.as_ref().unwrap(), l.attn_k.ggml_type, l.attn_k.rows, l.attn_k.cols),
                    attn_v: (l.attn_v.gpu_buf.as_ref().unwrap(), l.attn_v.ggml_type, l.attn_v.rows, l.attn_v.cols),
                    attn_out: (l.attn_output.gpu_buf.as_ref().unwrap(), l.attn_output.ggml_type, l.attn_output.rows, l.attn_output.cols),
                    ffn_norm: &l.ffn_norm,
                    ffn_gate: (l.ffn_gate.gpu_buf.as_ref().unwrap(), l.ffn_gate.ggml_type, l.ffn_gate.rows, l.ffn_gate.cols),
                    ffn_up: (l.ffn_up.gpu_buf.as_ref().unwrap(), l.ffn_up.ggml_type, l.ffn_up.rows, l.ffn_up.cols),
                    ffn_down: (l.ffn_down.gpu_buf.as_ref().unwrap(), l.ffn_down.ggml_type, l.ffn_down.rows, l.ffn_down.cols),
                })
                .collect();
            Some(Qwen3GpuGraph::build(
                eng,
                cfg.clone(),
                4096,
                &output_norm,
                Some((lm_buf, lm_head.ggml_type, lm_head.rows, lm_head.cols)),
                &layer_refs,
            )?)
        } else {
            None
        };

        Ok(Self {
            cfg,
            tokenizer,
            gpu,
            gpu_graph,
            emb_raw,
            emb_type,
            lm_head: Some(lm_head),
            output_norm,
            layers,
        })
    }

    fn embed_token(&self, token_id: u32) -> Result<Vec<f32>> {
        let tid = token_id as usize;
        if tid >= self.cfg.vocab_size {
            bail!("token_id {tid} >= vocab {}", self.cfg.vocab_size);
        }
        let dim = self.cfg.emb_dim;
        let mut out = vec![0.0f32; dim];
        match self.emb_type {
            GgmlType::Q6K => {
                let row_bytes = (dim / 256) * 210;
                let row = &self.emb_raw[tid * row_bytes..(tid + 1) * row_bytes];
                let mut tmp = [0.0f32; 256];
                for b in 0..(dim / 256) {
                    dequant_q6_k_block(&row[b * 210..(b + 1) * 210], &mut tmp);
                    out[b * 256..(b + 1) * 256].copy_from_slice(&tmp);
                }
            }
            other => bail!("unsupported token_embd type {other:?}"),
        }
        Ok(out)
    }

    /// Forward a single token at `pos`, updating KV caches cleanly, returning logits only when `need_logits`.
    pub fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        kv_k: &mut [Vec<Vec<f32>>],
        kv_v: &mut [Vec<Vec<f32>>],
        need_logits: bool,
    ) -> Result<Vec<f32>> {
        let mut x = self.embed_token(token_id)?;
        let gpu = self.gpu.as_ref();
        let hd = self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * hd;
        let gqa = (self.cfg.n_heads / self.cfg.n_kv_heads).max(1);
        let scale = 1.0 / (hd as f32).sqrt();

        for (li, layer) in self.layers.iter().enumerate() {
            let xn = rmsnorm_cpu(&x, &layer.attn_norm, self.cfg.rms_eps);
            let (mut q, mut k, v) = if let (Some(eng), Some(qb), Some(kb), Some(vb)) = (
                gpu,
                &layer.attn_q.gpu_buf,
                &layer.attn_k.gpu_buf,
                &layer.attn_v.gpu_buf,
            ) {
                let mut res = eng.compute_gemv_batch_shared_x(
                    &[
                        (qb, layer.attn_q.ggml_type, layer.attn_q.rows, layer.attn_q.cols),
                        (kb, layer.attn_k.ggml_type, layer.attn_k.rows, layer.attn_k.cols),
                        (vb, layer.attn_v.ggml_type, layer.attn_v.rows, layer.attn_v.cols),
                    ],
                    &xn,
                )?;
                let v = res.remove(2);
                let k = res.remove(1);
                let q = res.remove(0);
                (q, k, v)
            } else {
                (
                    layer.attn_q.gemv(gpu, &xn)?,
                    layer.attn_k.gemv(gpu, &xn)?,
                    layer.attn_v.gemv(gpu, &xn)?,
                )
            };

            for h in 0..self.cfg.n_heads {
                let sl = &mut q[h * hd..(h + 1) * hd];
                let normed = rmsnorm_cpu(sl, &layer.attn_q_norm, self.cfg.rms_eps);
                sl.copy_from_slice(&normed);
                rope_neox_inplace(sl, pos, self.cfg.rope_freq_base);
            }
            for kh in 0..self.cfg.n_kv_heads {
                let sl = &mut k[kh * hd..(kh + 1) * hd];
                let normed = rmsnorm_cpu(sl, &layer.attn_k_norm, self.cfg.rms_eps);
                sl.copy_from_slice(&normed);
                rope_neox_inplace(sl, pos, self.cfg.rope_freq_base);
            }

            kv_k[li].push(k);
            kv_v[li].push(v);

            let mut attn_cat = vec![0.0f32; self.cfg.n_heads * hd];
            let seq_len = kv_k[li].len();
            let mut scores = vec![0.0f32; seq_len];
            for h in 0..self.cfg.n_heads {
                let kh = h / gqa;
                let qh = &q[h * hd..(h + 1) * hd];
                let kh_off = kh * hd;
                for t in 0..seq_len {
                    let kt = &kv_k[li][t][kh_off..kh_off + hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qh[d] * kt[d];
                    }
                    scores[t] = dot * scale;
                }
                softmax_inplace(&mut scores);
                let out_h = &mut attn_cat[h * hd..(h + 1) * hd];
                for t in 0..seq_len {
                    let w = scores[t];
                    let vt = &kv_v[li][t][kh_off..kh_off + hd];
                    for d in 0..hd {
                        out_h[d] += w * vt[d];
                    }
                }
            }
            let _ = kv_dim;
            let attn_proj = layer.attn_output.gemv(gpu, &attn_cat)?;
            for (xi, &p) in x.iter_mut().zip(attn_proj.iter()) {
                *xi += p;
            }

            let fn_in = rmsnorm_cpu(&x, &layer.ffn_norm, self.cfg.rms_eps);
            let (gate, up) = if let (Some(eng), Some(gb), Some(ub)) =
                (gpu, &layer.ffn_gate.gpu_buf, &layer.ffn_up.gpu_buf)
            {
                let mut res = eng.compute_gemv_batch_shared_x(
                    &[
                        (gb, layer.ffn_gate.ggml_type, layer.ffn_gate.rows, layer.ffn_gate.cols),
                        (ub, layer.ffn_up.ggml_type, layer.ffn_up.rows, layer.ffn_up.cols),
                    ],
                    &fn_in,
                )?;
                let up = res.remove(1);
                let gate = res.remove(0);
                (gate, up)
            } else {
                (layer.ffn_gate.gemv(gpu, &fn_in)?, layer.ffn_up.gemv(gpu, &fn_in)?)
            };
            let act = silu_swiglu_cpu(&gate, &up);
            let down = layer.ffn_down.gemv(gpu, &act)?;
            for (xi, &d) in x.iter_mut().zip(down.iter()) {
                *xi += d;
            }
        }

        if !need_logits {
            return Ok(Vec::new());
        }
        let x_out = rmsnorm_cpu(&x, &self.output_norm, self.cfg.rms_eps);
        let head = self.lm_head.as_ref().context("missing lm_head")?;
        head.gemv(gpu, &x_out)
    }

    pub fn generate_greedy(&self, prompt: &str, max_tokens: usize) -> Result<Qwen3GenStats> {
        let mut dummy = Vec::new();
        self.generate_stream_cached(prompt, max_tokens, &mut dummy, |_| true)
    }

    /// Generate tokens greedily while reusing GPU KV cache prefix (`cached_seq`) across multi-turn prompts.
    pub fn generate_stream_cached<F>(
        &self,
        prompt: &str,
        max_tokens: usize,
        cached_seq: &mut Vec<u32>,
        mut on_piece: F,
    ) -> Result<Qwen3GenStats>
    where
        F: FnMut(&str) -> bool,
    {
        let prompt_ids = self.tokenizer.encode(prompt);
        if prompt_ids.is_empty() {
            bail!("prompt encoded to 0 tokens");
        }
        let max_toks = max_tokens.max(1);
        if let (Some(eng), Some(graph)) = (&self.gpu, &self.gpu_graph) {
            let mut prefix_len = cached_seq
                .iter()
                .zip(prompt_ids.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if prefix_len == prompt_ids.len() {
                prefix_len = prefix_len.saturating_sub(1);
            }

            let t_prefill = Instant::now();
            let tail_embs: Vec<Vec<f32>> = prompt_ids[prefix_len..]
                .iter()
                .map(|&tid| self.embed_token(tid))
                .collect::<Result<Vec<_>>>()?;
            let mut next_tok = graph.prefill_chunked_argmax(eng, &tail_embs, prefix_len)?;
            let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

            let t_dec = Instant::now();
            let mut gen_ids = Vec::with_capacity(max_toks);
            let mut seq_after = prompt_ids.clone();
            for cur_pos in (prompt_ids.len()..).take(max_toks) {
                gen_ids.push(next_tok);
                seq_after.push(next_tok);
                if next_tok == self.tokenizer.eos_token_id {
                    break;
                }
                let piece = self.tokenizer.decode_tokens(&[next_tok]);
                if !piece.is_empty() && !on_piece(&piece) {
                    break;
                }
                if gen_ids.len() >= max_toks {
                    break;
                }
                let emb = self.embed_token(next_tok)?;
                next_tok = graph
                    .step_token_argmax(eng, &emb, cur_pos, true)?
                    .unwrap_or(self.tokenizer.eos_token_id);
            }
            *cached_seq = seq_after;
            let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            return Ok(Qwen3GenStats {
                backend: eng.backend_name.clone(),
                adapter_name: eng.adapter_name.clone(),
                prompt_tokens: prompt_ids.len(),
                cached_tokens: prefix_len,
                generated_tokens: gen_ids.len(),
                prefill_ms,
                decode_ms,
                decode_tok_per_s: if decode_ms > 0.0 {
                    (gen_ids.len() as f64) / (decode_ms / 1000.0)
                } else {
                    0.0
                },
                text: self.tokenizer.decode_tokens(&gen_ids),
            });
        }

        let mut kv_k = vec![Vec::new(); self.cfg.n_layers];
        let mut kv_v = vec![Vec::new(); self.cfg.n_layers];

        let t_prefill = Instant::now();
        let mut logits = Vec::new();
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            let need_logits = pos + 1 == prompt_ids.len();
            logits = self.forward_token(tid, pos, &mut kv_k, &mut kv_v, need_logits)?;
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let t_dec = Instant::now();
        let mut gen_ids = Vec::with_capacity(max_toks);
        for cur_pos in (prompt_ids.len()..).take(max_toks) {
            let next_id = logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
                .unwrap_or(self.tokenizer.eos_token_id);
            gen_ids.push(next_id);
            if next_id == self.tokenizer.eos_token_id {
                break;
            }
            let piece = self.tokenizer.decode_tokens(&[next_id]);
            if !piece.is_empty() && !on_piece(&piece) {
                break;
            }
            if gen_ids.len() >= max_toks {
                break;
            }
            logits = self.forward_token(next_id, cur_pos, &mut kv_k, &mut kv_v, true)?;
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let decode_tok_per_s = if decode_ms > 0.0 {
            (gen_ids.len() as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let (backend, adapter_name) = match &self.gpu {
            Some(g) => (g.backend_name.clone(), g.adapter_name.clone()),
            None => ("CPU".into(), "Rayon".into()),
        };
        Ok(Qwen3GenStats {
            backend,
            adapter_name,
            prompt_tokens: prompt_ids.len(),
            cached_tokens: 0,
            generated_tokens: gen_ids.len(),
            prefill_ms,
            decode_ms,
            decode_tok_per_s,
            text: self.tokenizer.decode_tokens(&gen_ids),
        })
    }
}
