//! Native Qwen4-VL (`qwen3vl_merger`) vision tower & multimodal image preprocessor in pure Rust + `wgpu`.
//!
//! Reads `mmproj-*-BF16.gguf` (`clip.projector_type = "qwen3vl_merger"`), decodes/resizes images
//! preserving aspect ratio (`align = patch_size * spatial_merge_size`), runs the 27-layer ViT with
//! bilinear `position_embd` + 2D Vision M-RoPE (`GGML_ROPE_TYPE_VISION`) using GPU `BF16` GEMM when
//! available, and projects `2x2` spatially merged patches to LLM `projection_dim` (`2048`) tokens.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use base64::Engine;
use rayon::prelude::*;

use crate::cpu_ref::{bf16_to_f32, f16_to_f32, gemv_any_cpu, softmax_inplace};
use crate::gguf_tensors::{GgmlType, GgufTensorIndex};
use crate::wgsl_compute::InferGpuEngine;

#[derive(Debug, Clone)]
pub struct Qwen4VisionConfig {
    pub emb_dim: usize,
    pub ffn_dim: usize,
    pub n_blocks: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub image_size: usize,
    pub projection_dim: usize,
    pub ln_eps: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

pub struct VisMat {
    pub ty: GgmlType,
    pub cols: usize,
    pub rows: usize,
    pub gpu: Option<wgpu::Buffer>,
    pub cpu: Vec<u8>,
}

impl VisMat {
    fn load(idx: &GgufTensorIndex, name: &str, gpu: Option<&InferGpuEngine>) -> Result<Self> {
        let (entry, raw) = idx.read_tensor_bytes(name)?;
        if entry.dims.len() < 2 {
            bail!("vision tensor '{name}' expected 2D, got {:?}", entry.dims);
        }
        let cols = entry.dims[0] as usize;
        let rows = entry.dims[1] as usize;
        let gpu_ok = match entry.ggml_type {
            GgmlType::F32 | GgmlType::BF16 => cols.is_multiple_of(4),
            GgmlType::Q8_0 => cols.is_multiple_of(32),
            GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::IQ4XS => {
                cols.is_multiple_of(256)
            }
            _ => false,
        };
        let gpu_buf = if let Some(eng) = gpu
            && gpu_ok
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

    fn matmul_rows(&self, gpu: Option<&InferGpuEngine>, xs: &[f32], m: usize) -> Result<Vec<f32>> {
        if m == 0 {
            return Ok(Vec::new());
        }
        if let (Some(eng), Some(buf)) = (gpu, self.gpu.as_ref()) {
            if m == 1 {
                let mut res = eng.compute_gemv_batch_shared_x(&[(buf, self.ty, self.rows, self.cols)], xs)?;
                return Ok(res.pop().unwrap_or_default());
            }
            return eng.compute_gemm_buf(buf, self.ty, xs, m, self.rows, self.cols);
        }
        let mut out = Vec::with_capacity(m * self.rows);
        for x in xs.chunks_exact(self.cols) {
            out.extend_from_slice(&gemv_any_cpu(self.ty, &self.cpu, x, self.rows, self.cols)?);
        }
        Ok(out)
    }

    fn linear(&self, gpu: Option<&InferGpuEngine>, xs: &[f32], bias: &[f32], m: usize) -> Result<Vec<f32>> {
        let mut y = self.matmul_rows(gpu, xs, m)?;
        let rows = self.rows;
        y.par_chunks_exact_mut(rows).for_each(|row| {
            for (d, b) in row.iter_mut().zip(bias) {
                *d += *b;
            }
        });
        Ok(y)
    }
}

struct VisBlock {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    qkv_w: VisMat,
    qkv_b: Vec<f32>,
    out_w: VisMat,
    out_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    ffn_up_w: VisMat,
    ffn_up_b: Vec<f32>,
    ffn_down_w: VisMat,
    ffn_down_b: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct EncodedImageTokens {
    pub grid_h: usize,
    pub grid_w: usize,
    /// Row-major `[grid_h * grid_w, projection_dim]`.
    pub embeddings: Vec<f32>,
    pub projection_dim: usize,
}

#[derive(Debug, Clone)]
pub struct DecodedRgbImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

pub struct Qwen4VisionModel {
    pub cfg: Qwen4VisionConfig,
    /// Combined Conv3D(kt=2) static patch kernel `[emb_dim, 3 * patch_size * patch_size]`.
    patch_proj: Vec<f32>,
    patch_bias: Vec<f32>,
    /// Learned `[n_per_side * n_per_side, emb_dim]`.
    pos_embd: Vec<f32>,
    pos_side: usize,
    blocks: Vec<VisBlock>,
    post_ln_w: Vec<f32>,
    post_ln_b: Vec<f32>,
    mm0_w: VisMat,
    mm0_b: Vec<f32>,
    mm2_w: VisMat,
    mm2_b: Vec<f32>,
}

fn read_tensor_f32_vec(idx: &GgufTensorIndex, name: &str) -> Result<Vec<f32>> {
    let (entry, raw) = idx.read_tensor_bytes(name)?;
    let n_elem: usize = entry.dims.iter().map(|&d| d as usize).product();
    let out = match entry.ggml_type {
        GgmlType::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .take(n_elem)
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        GgmlType::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .take(n_elem)
            .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
            .collect(),
        GgmlType::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .take(n_elem)
            .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
            .collect(),
        other => bail!("unsupported dense float type {other:?} for vision tensor '{name}'"),
    };
    Ok(out)
}

fn layer_norm_rows(x: &[f32], w: &[f32], b: &[f32], dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    out.par_chunks_exact_mut(dim)
        .zip(x.par_chunks_exact(dim))
        .for_each(|(dst, src)| {
            let mut sum = 0.0f64;
            for &v in src {
                sum += v as f64;
            }
            let mean = (sum / dim as f64) as f32;
            let mut var_sum = 0.0f64;
            for &v in src {
                let d = (v - mean) as f64;
                var_sum += d * d;
            }
            let inv = 1.0f32 / ((var_sum / dim as f64) as f32 + eps).sqrt();
            for j in 0..dim {
                dst[j] = (src[j] - mean) * inv * w[j] + b[j];
            }
        });
    out
}

#[inline]
fn ggml_gelu_inplace(v: &mut [f32]) {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;
    v.par_chunks_mut(1024).for_each(|chunk| {
        for x in chunk {
            let xv = *x;
            let inner = SQRT_2_OVER_PI * (xv + COEFF * xv * xv * xv);
            *x = 0.5 * xv * (1.0 + inner.tanh());
        }
    });
}

fn smart_resize(
    src_w: usize,
    src_h: usize,
    align: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize) {
    let w = src_w.max(1) as f64;
    let h = src_h.max(1) as f64;
    let f = align as f64;
    let mut h_bar = ((h / f).round() * f) as usize;
    let mut w_bar = ((w / f).round() * f) as usize;
    if h_bar * w_bar > max_pixels {
        let beta = (h * w / max_pixels as f64).sqrt();
        h_bar = ((h / beta / f).floor() * f) as usize;
        w_bar = ((w / beta / f).floor() * f) as usize;
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = ((h * beta / f).ceil() * f) as usize;
        w_bar = ((w * beta / f).ceil() * f) as usize;
    }
    (w_bar.max(align), h_bar.max(align))
}

fn resize_rgb_bilinear(img: &DecodedRgbImage, dst_w: usize, dst_h: usize) -> Vec<u8> {
    if img.width == dst_w && img.height == dst_h {
        return img.rgb.clone();
    }
    let mut out = vec![0u8; dst_w * dst_h * 3];
    let sw = img.width as f32;
    let sh = img.height as f32;
    let dw = dst_w as f32;
    let dh = dst_h as f32;
    for y in 0..dst_h {
        let fy = (((y as f32 + 0.5) * (sh / dh)) - 0.5).clamp(0.0, (img.height - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(img.height - 1);
        let wy = fy - y0 as f32;
        for x in 0..dst_w {
            let fx = (((x as f32 + 0.5) * (sw / dw)) - 0.5).clamp(0.0, (img.width - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(img.width - 1);
            let wx = fx - x0 as f32;
            let p00 = (y0 * img.width + x0) * 3;
            let p01 = (y0 * img.width + x1) * 3;
            let p10 = (y1 * img.width + x0) * 3;
            let p11 = (y1 * img.width + x1) * 3;
            let dst = (y * dst_w + x) * 3;
            for c in 0..3 {
                let top = img.rgb[p00 + c] as f32 * (1.0 - wx) + img.rgb[p01 + c] as f32 * wx;
                let bot = img.rgb[p10 + c] as f32 * (1.0 - wx) + img.rgb[p11 + c] as f32 * wx;
                out[dst + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Auto-locate an accompanying `mmproj-*.gguf` near the LLM GGUF or in `../vision-mmproj/`.
pub fn discover_mmproj_for_model(model_gguf: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("PROM_MMPROJ") {
        let p = PathBuf::from(env_p.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let dir = model_gguf.parent()?;
    let mut candidate_dirs = vec![dir.to_path_buf(), dir.join("vision-mmproj")];
    if let Some(par) = dir.parent() {
        candidate_dirs.push(par.join("vision-mmproj"));
    }
    for d in candidate_dirs {
        if let Ok(rd) = std::fs::read_dir(&d) {
            let mut hits: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension().and_then(|s| s.to_str()) == Some("gguf")
                        && p.file_name()
                            .and_then(|s| s.to_str())
                            .map(|n| n.to_ascii_lowercase().contains("mmproj"))
                            .unwrap_or(false)
                })
                .collect();
            hits.sort();
            if let Some(first) = hits.into_iter().next() {
                return Some(first);
            }
        }
    }
    None
}

/// Decode an image from file path or `data:image/...;base64,...` URI into packed RGB888.
pub fn load_rgb_image_any(source: &str) -> Result<DecodedRgbImage> {
    let trimmed = source.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let (meta, b64) = rest
            .split_once(',')
            .context("invalid data URI (missing comma)")?;
        if !meta.contains(";base64") {
            bail!("only base64 data:image URIs are supported");
        }
        let raw = base64::engine::general_purpose::STANDARD
            .decode(b64.trim())
            .context("decoding base64 image URI")?;
        return decode_image_bytes(&raw);
    }
    let path = Path::new(trimmed.strip_prefix("file://").unwrap_or(trimmed));
    let bytes = std::fs::read(path).with_context(|| format!("reading image {}", path.display()))?;
    decode_image_bytes(&bytes).or_else(|_| decode_via_python_pil(path))
}

pub fn decode_image_bytes(bytes: &[u8]) -> Result<DecodedRgbImage> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        let dec = prom_render::png_dec::decode_png(bytes)?;
        let mut rgb = Vec::with_capacity((dec.width as usize) * (dec.height as usize) * 3);
        for px in dec.rgba.as_chunks::<4>().0 {
            rgb.push(px[0]);
            rgb.push(px[1]);
            rgb.push(px[2]);
        }
        return Ok(DecodedRgbImage {
            width: dec.width as usize,
            height: dec.height as usize,
            rgb,
        });
    }
    if bytes.starts_with(b"P6")
        && let Some((w, h, off)) = parse_ppm_header(bytes)
    {
        return Ok(DecodedRgbImage {
            width: w,
            height: h,
            rgb: bytes[off..off + w * h * 3].to_vec(),
        });
    }
    decode_bytes_via_python_pil(bytes)
}

fn parse_ppm_header(bytes: &[u8]) -> Option<(usize, usize, usize)> {
    let mut toks = Vec::with_capacity(4);
    let mut i = 0usize;
    while i < bytes.len() && toks.len() < 4 {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i > start {
            toks.push(std::str::from_utf8(&bytes[start..i]).ok()?);
        }
    }
    if toks.len() == 4 && toks[0] == "P6" && toks[3] == "255" && i < bytes.len() {
        let w: usize = toks[1].parse().ok()?;
        let h: usize = toks[2].parse().ok()?;
        let data_off = i + 1;
        if bytes.len() >= data_off + w * h * 3 {
            return Some((w, h, data_off));
        }
    }
    None
}

fn decode_via_python_pil(path: &Path) -> Result<DecodedRgbImage> {
    let script = "import sys; from PIL import Image; im=Image.open(sys.argv[1]).convert('RGB'); print(im.width, im.height, flush=True); sys.stdout.buffer.write(im.tobytes())";
    let out = Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(path)
        .output()
        .context("invoking python3 PIL image decoder")?;
    if !out.status.success() {
        bail!("python3 image decode failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    parse_py_rgb_output(&out.stdout)
}

fn decode_bytes_via_python_pil(bytes: &[u8]) -> Result<DecodedRgbImage> {
    let mut child = Command::new("python3")
        .arg("-c")
        .arg("import sys,io; from PIL import Image; im=Image.open(io.BytesIO(sys.stdin.buffer.read())).convert('RGB'); print(im.width, im.height, flush=True); sys.stdout.buffer.write(im.tobytes())")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .context("spawning python3 PIL stdin decoder")?;
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write;
        stdin.write_all(bytes)?;
    }
    let out = child.wait_with_output()?;
    if !out.status.success() {
        bail!("unsupported image format and python3 PIL unavailable: {}", String::from_utf8_lossy(&out.stderr));
    }
    parse_py_rgb_output(&out.stdout)
}

fn parse_py_rgb_output(raw: &[u8]) -> Result<DecodedRgbImage> {
    let nl = raw.iter().position(|&b| b == b'\n').context("malformed PIL header")?;
    let hdr = std::str::from_utf8(&raw[..nl])?.trim();
    let (ws, hs) = hdr.split_once(' ').context("malformed PIL dimensions")?;
    let width: usize = ws.parse()?;
    let height: usize = hs.parse()?;
    let rgb = raw[nl + 1..].to_vec();
    if rgb.len() != width * height * 3 {
        bail!("PIL decoded byte count {} != {}x{}x3", rgb.len(), width, height);
    }
    Ok(DecodedRgbImage { width, height, rgb })
}

impl Qwen4VisionModel {
    pub fn load(mmproj_path: &Path, gpu: Option<&InferGpuEngine>) -> Result<Self> {
        let idx = GgufTensorIndex::open(mmproj_path)?;
        let proj_ty = idx.meta_str("clip.projector_type").unwrap_or("qwen3vl_merger");
        if proj_ty != "qwen3vl_merger" && proj_ty != "qwen25vl_merger" && proj_ty != "qwen2vl_merger" {
            bail!("unsupported mmproj projector type '{proj_ty}' (expected qwen3vl_merger)");
        }
        let emb_dim = idx.meta_u32("clip.vision.embedding_length").unwrap_or(1152) as usize;
        let ffn_dim = idx.meta_u32("clip.vision.feed_forward_length").unwrap_or(4304) as usize;
        let n_blocks = idx.meta_u32("clip.vision.block_count").unwrap_or(27) as usize;
        let n_heads = idx.meta_u32("clip.vision.attention.head_count").unwrap_or(16) as usize;
        let patch_size = idx.meta_u32("clip.vision.patch_size").unwrap_or(16) as usize;
        let merge_size = idx.meta_u32("clip.vision.spatial_merge_size").unwrap_or(2) as usize;
        let image_size = idx.meta_u32("clip.vision.image_size").unwrap_or(768) as usize;
        let projection_dim = idx.meta_u32("clip.vision.projection_dim").unwrap_or(2048) as usize;
        let ln_eps = idx.meta_f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6);
        let mean_v = idx.meta_f32_vec("clip.vision.image_mean").unwrap_or(&[0.5, 0.5, 0.5]);
        let std_v = idx.meta_f32_vec("clip.vision.image_std").unwrap_or(&[0.5, 0.5, 0.5]);
        let image_mean = [mean_v[0], *mean_v.get(1).unwrap_or(&mean_v[0]), *mean_v.get(2).unwrap_or(&mean_v[0])];
        let image_std = [std_v[0], *std_v.get(1).unwrap_or(&std_v[0]), *std_v.get(2).unwrap_or(&std_v[0])];

        let cfg = Qwen4VisionConfig {
            emb_dim,
            ffn_dim,
            n_blocks,
            n_heads,
            head_dim: emb_dim / n_heads.max(1),
            patch_size,
            merge_size,
            image_size,
            projection_dim,
            ln_eps,
            image_mean,
            image_std,
        };

        let w0 = read_tensor_f32_vec(&idx, "v.patch_embd.weight")?;
        let mut patch_proj = w0;
        if idx.by_name.contains_key("v.patch_embd.weight.1") {
            let w1 = read_tensor_f32_vec(&idx, "v.patch_embd.weight.1")?;
            if w1.len() == patch_proj.len() {
                for (a, b) in patch_proj.iter_mut().zip(&w1) {
                    *a += *b;
                }
            }
        }
        let patch_bias = read_tensor_f32_vec(&idx, "v.patch_embd.bias")?;
        let pos_embd = read_tensor_f32_vec(&idx, "v.position_embd.weight")?;
        let n_pos_table = pos_embd.len() / emb_dim;
        let pos_side = (n_pos_table as f64).sqrt().round() as usize;
        if pos_side * pos_side * emb_dim != pos_embd.len() {
            bail!("unexpected v.position_embd.weight length {}", pos_embd.len());
        }

        let mut blocks = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            blocks.push(VisBlock {
                ln1_w: read_tensor_f32_vec(&idx, &format!("v.blk.{i}.ln1.weight"))?,
                ln1_b: read_tensor_f32_vec(&idx, &format!("v.blk.{i}.ln1.bias"))?,
                qkv_w: VisMat::load(&idx, &format!("v.blk.{i}.attn_qkv.weight"), gpu)?,
                qkv_b: read_tensor_f32_vec(&idx, &format!("v.blk.{i}.attn_qkv.bias"))?,
                out_w: VisMat::load(&idx, &format!("v.blk.{i}.attn_out.weight"), gpu)?,
                out_b: read_tensor_f32_vec(&idx, &format!("v.blk.{i}.attn_out.bias"))?,
                ln2_w: read_tensor_f32_vec(&idx, &format!("v.blk.{i}.ln2.weight"))?,
                ln2_b: read_tensor_f32_vec(&idx, &format!("v.blk.{i}.ln2.bias"))?,
                ffn_up_w: VisMat::load(&idx, &format!("v.blk.{i}.ffn_up.weight"), gpu)?,
                ffn_up_b: read_tensor_f32_vec(&idx, &format!("v.blk.{i}.ffn_up.bias"))?,
                ffn_down_w: VisMat::load(&idx, &format!("v.blk.{i}.ffn_down.weight"), gpu)?,
                ffn_down_b: read_tensor_f32_vec(&idx, &format!("v.blk.{i}.ffn_down.bias"))?,
            });
        }

        Ok(Self {
            cfg,
            patch_proj,
            patch_bias,
            pos_embd,
            pos_side,
            blocks,
            post_ln_w: read_tensor_f32_vec(&idx, "v.post_ln.weight")?,
            post_ln_b: read_tensor_f32_vec(&idx, "v.post_ln.bias")?,
            mm0_w: VisMat::load(&idx, "mm.0.weight", gpu)?,
            mm0_b: read_tensor_f32_vec(&idx, "mm.0.bias")?,
            mm2_w: VisMat::load(&idx, "mm.2.weight", gpu)?,
            mm2_b: read_tensor_f32_vec(&idx, "mm.2.bias")?,
        })
    }

    pub fn encode_image(&self, img: &DecodedRgbImage, gpu: Option<&InferGpuEngine>) -> Result<EncodedImageTokens> {
        let c = &self.cfg;
        let align = c.patch_size * c.merge_size;
        let min_pix = 64 * c.patch_size * c.patch_size;
        let max_pix = c.image_size * c.image_size;
        let (w_bar, h_bar) = smart_resize(img.width, img.height, align, min_pix, max_pix);
        let resized = resize_rgb_bilinear(img, w_bar, h_bar);

        let ny = h_bar / c.patch_size;
        let nx = w_bar / c.patch_size;
        let ph = ny / c.merge_size;
        let pw = nx / c.merge_size;
        let n_pos = ny * nx;
        let p = c.patch_size;
        let patch_vec_len = 3 * p * p;

        // 1. Extract flattened RGB patches `[n_pos, 3 * p * p]` in spatial-merge order + store `(y, x)` coords.
        let mut x_patches = vec![0.0f32; n_pos * patch_vec_len];
        let mut y_coords = vec![0usize; n_pos];
        let mut x_coords = vec![0usize; n_pos];
        let mut ptr = 0usize;
        for ty in 0..ph {
            for tx in 0..pw {
                for dy in 0..c.merge_size {
                    for dx in 0..c.merge_size {
                        let py = ty * c.merge_size + dy;
                        let px = tx * c.merge_size + dx;
                        y_coords[ptr] = py;
                        x_coords[ptr] = px;
                        let dst = &mut x_patches[ptr * patch_vec_len..(ptr + 1) * patch_vec_len];
                        for ch in 0..3 {
                            let inv_std = 1.0 / (255.0 * c.image_std[ch]);
                            let mean_norm = c.image_mean[ch] / c.image_std[ch];
                            for iy in 0..p {
                                let src_row = (py * p + iy) * w_bar;
                                for ix in 0..p {
                                    let val = resized[(src_row + px * p + ix) * 3 + ch] as f32;
                                    dst[(ch * p + iy) * p + ix] = val * inv_std - mean_norm;
                                }
                            }
                        }
                        ptr += 1;
                    }
                }
            }
        }

        // 2. Linear patch projection + patch bias + aligned-corners bilinear position embedding.
        let emb_dim = c.emb_dim;
        let side = self.pos_side;
        let mut hidden = vec![0.0f32; n_pos * emb_dim];
        hidden
            .par_chunks_exact_mut(emb_dim)
            .enumerate()
            .for_each(|(tok_i, dst)| {
                let x_p = &x_patches[tok_i * patch_vec_len..(tok_i + 1) * patch_vec_len];
                for (d, out_d) in dst.iter_mut().enumerate() {
                    let w_row = &self.patch_proj[d * patch_vec_len..(d + 1) * patch_vec_len];
                    let mut sum = self.patch_bias[d];
                    for (wv, xv) in w_row.iter().zip(x_p) {
                        sum += *wv * *xv;
                    }
                    *out_d = sum;
                }
                // Bilinear align_corners from [side, side, emb_dim] at (py, px)
                let py = y_coords[tok_i];
                let px = x_coords[tok_i];
                let fy = if ny > 1 { py as f32 * (side - 1) as f32 / (ny - 1) as f32 } else { 0.0 };
                let fx = if nx > 1 { px as f32 * (side - 1) as f32 / (nx - 1) as f32 } else { 0.0 };
                let y0 = (fy.floor() as usize).min(side - 1);
                let y1 = (y0 + 1).min(side - 1);
                let x0 = (fx.floor() as usize).min(side - 1);
                let x1 = (x0 + 1).min(side - 1);
                let wy = fy - y0 as f32;
                let wx = fx - x0 as f32;
                let p00 = (y0 * side + x0) * emb_dim;
                let p01 = (y0 * side + x1) * emb_dim;
                let p10 = (y1 * side + x0) * emb_dim;
                let p11 = (y1 * side + x1) * emb_dim;
                for (d, out_d) in dst.iter_mut().enumerate() {
                    let top = self.pos_embd[p00 + d] * (1.0 - wx) + self.pos_embd[p01 + d] * wx;
                    let bot = self.pos_embd[p10 + d] * (1.0 - wx) + self.pos_embd[p11 + d] * wx;
                    *out_d += top * (1.0 - wy) + bot * wy;
                }
            });

        // Precompute 2D ViT MRoPE sin/cos tables (`GGML_ROPE_TYPE_VISION`, freq_base=10000).
        let hd = c.head_dim;
        let half_hd = hd / 2;
        let sec = hd / 4; // 18
        let inv_freqs: Vec<f32> = (0..sec)
            .map(|s| 10_000.0f32.powf(-(s as f32) / (sec as f32)))
            .collect();
        let mut rope_cos = vec![0.0f32; n_pos * half_hd];
        let mut rope_sin = vec![0.0f32; n_pos * half_hd];
        for tok in 0..n_pos {
            let yf = y_coords[tok] as f32;
            let xf = x_coords[tok] as f32;
            let base = tok * half_hd;
            for s in 0..sec {
                let ay = yf * inv_freqs[s];
                rope_cos[base + s] = ay.cos();
                rope_sin[base + s] = ay.sin();
                let ax = xf * inv_freqs[s];
                rope_cos[base + sec + s] = ax.cos();
                rope_sin[base + sec + s] = ax.sin();
            }
        }

        let n_heads = c.n_heads;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();

        // 3. 27 ViT transformer blocks.
        for blk in &self.blocks {
            let n1 = layer_norm_rows(&hidden, &blk.ln1_w, &blk.ln1_b, emb_dim, c.ln_eps);
            let qkv = blk.qkv_w.linear(gpu, &n1, &blk.qkv_b, n_pos)?;
            let qkv_stride = 3 * emb_dim;

            // Parallel bidirectional attention across `(h, t)` + 2D Vision M-RoPE
            let mut q_rot = vec![0.0f32; n_pos * emb_dim];
            let mut k_rot = vec![0.0f32; n_pos * emb_dim];
            q_rot
                .par_chunks_exact_mut(emb_dim)
                .zip(k_rot.par_chunks_exact_mut(emb_dim))
                .enumerate()
                .for_each(|(t, (qr, kr))| {
                    let row = &qkv[t * qkv_stride..(t + 1) * qkv_stride];
                    let cos_t = &rope_cos[t * half_hd..(t + 1) * half_hd];
                    let sin_t = &rope_sin[t * half_hd..(t + 1) * half_hd];
                    for h in 0..n_heads {
                        let qs = &row[h * hd..(h + 1) * hd];
                        let ks = &row[emb_dim + h * hd..emb_dim + (h + 1) * hd];
                        let qd = &mut qr[h * hd..(h + 1) * hd];
                        let kd = &mut kr[h * hd..(h + 1) * hd];
                        for s in 0..half_hd {
                            let (c0, s0) = (cos_t[s], sin_t[s]);
                            qd[s] = qs[s] * c0 - qs[s + half_hd] * s0;
                            qd[s + half_hd] = qs[s] * s0 + qs[s + half_hd] * c0;
                            kd[s] = ks[s] * c0 - ks[s + half_hd] * s0;
                            kd[s + half_hd] = ks[s] * s0 + ks[s + half_hd] * c0;
                        }
                    }
                });

            let per_head: Vec<Vec<f32>> = (0..n_heads)
                .into_par_iter()
                .map(|h| {
                    let mut out_h = vec![0.0f32; n_pos * hd];
                    let mut scores = vec![0.0f32; n_pos];
                    for t in 0..n_pos {
                        let qh = &q_rot[t * emb_dim + h * hd..t * emb_dim + (h + 1) * hd];
                        for (j, sc) in scores.iter_mut().enumerate() {
                            let kh = &k_rot[j * emb_dim + h * hd..j * emb_dim + (h + 1) * hd];
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += qh[d] * kh[d];
                            }
                            *sc = dot * attn_scale;
                        }
                        softmax_inplace(&mut scores);
                        let dst = &mut out_h[t * hd..(t + 1) * hd];
                        for (j, &w) in scores.iter().enumerate() {
                            let vh = &qkv[j * qkv_stride + 2 * emb_dim + h * hd
                                ..j * qkv_stride + 2 * emb_dim + (h + 1) * hd];
                            for d in 0..hd {
                                dst[d] += w * vh[d];
                            }
                        }
                    }
                    out_h
                })
                .collect();

            let mut ctx = vec![0.0f32; n_pos * emb_dim];
            for (h, oh) in per_head.into_iter().enumerate() {
                for t in 0..n_pos {
                    ctx[t * emb_dim + h * hd..t * emb_dim + (h + 1) * hd]
                        .copy_from_slice(&oh[t * hd..(t + 1) * hd]);
                }
            }
            let attn_out = blk.out_w.linear(gpu, &ctx, &blk.out_b, n_pos)?;
            for (h, a) in hidden.iter_mut().zip(&attn_out) {
                *h += *a;
            }

            let n2 = layer_norm_rows(&hidden, &blk.ln2_w, &blk.ln2_b, emb_dim, c.ln_eps);
            let mut up = blk.ffn_up_w.linear(gpu, &n2, &blk.ffn_up_b, n_pos)?;
            ggml_gelu_inplace(&mut up);
            let down = blk.ffn_down_w.linear(gpu, &up, &blk.ffn_down_b, n_pos)?;
            for (h, d) in hidden.iter_mut().zip(&down) {
                *h += *d;
            }
        }

        // 4. Post-LN + `qwen3vl_merger` (`[n_merged, 4*emb_dim] -> mm.0 -> GELU -> mm.2`).
        let post = layer_norm_rows(&hidden, &self.post_ln_w, &self.post_ln_b, emb_dim, c.ln_eps);
        let merge_factor = c.merge_size * c.merge_size;
        let n_merged = n_pos / merge_factor;
        let mut mm_mid = self.mm0_w.linear(gpu, &post, &self.mm0_b, n_merged)?;
        ggml_gelu_inplace(&mut mm_mid);
        let embeddings = self.mm2_w.linear(gpu, &mm_mid, &self.mm2_b, n_merged)?;

        Ok(EncodedImageTokens {
            grid_h: ph,
            grid_w: pw,
            embeddings,
            projection_dim: c.projection_dim,
        })
    }
}
