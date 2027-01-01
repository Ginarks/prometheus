//! GGUF v2/v3 tensor directory parser & byte-span reader (supports single & split GGUF shards).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    IQ4NL,
    IQ4XS,
    BF16,
    MXFP4,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            20 => Self::IQ4NL,
            23 => Self::IQ4XS,
            30 => Self::BF16,
            39 => Self::MXFP4,
            other => Self::Unknown(other),
        }
    }

    pub fn block_size_and_bytes(&self) -> Option<(u64, u64)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::BF16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q8_1 => Some((32, 36)),
            Self::Q2K => Some((256, 84)),
            Self::Q3K => Some((256, 110)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::IQ4NL => Some((32, 18)),
            Self::IQ4XS => Some((256, 136)),
            Self::MXFP4 => Some((32, 17)),
            Self::Unknown(_) => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct GgufTensorEntry {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub shard_idx: usize,
    pub file_offset: u64,
    pub byte_len: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GgufTensorIndex {
    pub shards: Vec<PathBuf>,
    pub arch: String,
    pub n_layers: usize,
    pub kv_meta: HashMap<String, GgufMetaVal>,
    pub tensors: Vec<GgufTensorEntry>,
    pub by_name: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Serialize)]
pub enum GgufMetaVal {
    U32(u32),
    F32(f32),
    Str(String),
    StrVec(Vec<String>),
    U64Vec(Vec<u64>),
    F32Vec(Vec<f32>),
}

fn read_u16(r: &mut impl Read) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_str(r: &mut impl Read) -> Result<String> {
    let n = read_u64(r)?;
    if n > 1024 * 1024 {
        bail!("gguf string exceeds 1MB bound");
    }
    let mut buf = vec![0u8; n as usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn fixed_val_size(vtype: u32) -> Option<i64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip_val<R: Read + Seek>(r: &mut R, vtype: u32, depth: usize) -> Result<()> {
    if depth > 8 {
        bail!("gguf array recursion too deep");
    }
    if let Some(sz) = fixed_val_size(vtype) {
        r.seek(SeekFrom::Current(sz))?;
        return Ok(());
    }
    match vtype {
        8 => {
            let n = read_u64(r)?;
            if n > 64 * 1024 * 1024 {
                bail!("gguf string too large");
            }
            r.seek(SeekFrom::Current(n as i64))?;
        }
        9 => {
            let elem = read_u32(r)?;
            let count = read_u64(r)?;
            if let Some(sz) = fixed_val_size(elem) {
                let total = count.checked_mul(sz as u64).context("gguf array overflow")?;
                r.seek(SeekFrom::Current(total as i64))?;
            } else {
                for _ in 0..count {
                    skip_val(r, elem, depth + 1)?;
                }
            }
        }
        _ => bail!("unknown gguf value type {vtype}"),
    }
    Ok(())
}

/// Resolve multi-shard GGUF filenames cleanly (`foo-00001-of-00002.gguf` etc.).
pub fn resolve_shards(path: &Path) -> Vec<PathBuf> {
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if let Some(pos) = fname.rfind("-of-")
        && pos >= 5
        && fname[pos - 5..pos].chars().all(|c| c.is_ascii_digit())
        && let Ok(total) = fname[pos + 4..].trim_end_matches(".gguf").parse::<usize>()
        && (1..=64).contains(&total)
        && let Some(dir) = path.parent()
    {
        let prefix = &fname[..pos - 5];
        let v: Vec<PathBuf> = (1..=total)
            .map(|i| dir.join(format!("{prefix}{i:05}-of-{total:05}.gguf")))
            .filter(|p| p.is_file())
            .collect();
        if v.len() == total {
            return v;
        }
    }
    vec![path.to_path_buf()]
}

impl GgufTensorIndex {
    pub fn open(model_path: &Path) -> Result<Self> {
        let shards = resolve_shards(model_path);
        let mut arch = String::new();
        let mut n_layers = 0usize;
        let mut kv_meta: HashMap<String, GgufMetaVal> = HashMap::new();
        let mut tensors = Vec::new();
        let mut by_name = BTreeMap::new();

        for (shard_idx, sp) in shards.iter().enumerate() {
            let mut f = File::open(sp).with_context(|| format!("opening GGUF {}", sp.display()))?;
            let fsize = f.metadata()?.len();
            let mut magic = [0u8; 4];
            f.read_exact(&mut magic)?;
            if &magic != b"GGUF" {
                bail!("invalid GGUF magic in {}", sp.display());
            }
            let ver = read_u32(&mut f)?;
            if !(2..=3).contains(&ver) {
                bail!("unsupported GGUF version {ver}");
            }
            let tensor_count = read_u64(&mut f)?;
            let kv_count = read_u64(&mut f)?;
            let mut align = 32u64;

            for _ in 0..kv_count {
                let key = read_str(&mut f)?;
                let vtype = read_u32(&mut f)?;
                if (key == "general.architecture"
                    || key == "general.type"
                    || key == "general.name"
                    || key == "clip.projector_type"
                    || key == "tokenizer.ggml.pre"
                    || key.ends_with(".router_bias_space"))
                    && vtype == 8
                {
                    let s = read_str(&mut f)?;
                    if key == "general.architecture" {
                        arch = s.clone();
                    }
                    kv_meta.insert(key, GgufMetaVal::Str(s));
                } else if key == "general.alignment" && vtype == 4 {
                    align = (read_u32(&mut f)? as u64).max(1);
                } else if vtype == 4
                    && (key.ends_with(".block_count")
                        || key.ends_with(".embedding_length")
                        || key.ends_with(".feed_forward_length")
                        || key.ends_with(".expert_feed_forward_length")
                        || key.ends_with(".expert_shared_feed_forward_length")
                        || key.ends_with(".expert_count")
                        || key.ends_with(".expert_used_count")
                        || key.ends_with(".expert_shared_count")
                        || key.ends_with(".expert_gating_func")
                        || key.ends_with(".moe_latent_size")
                        || key.ends_with(".full_attention_interval")
                        || key.ends_with(".ssm.conv_kernel")
                        || key.ends_with(".ssm.group_count")
                        || key.ends_with(".ssm.inner_size")
                        || key.ends_with(".ssm.state_size")
                        || key.ends_with(".ssm.time_step_rank")
                        || key.ends_with(".hyper_connection.count")
                        || key.ends_with(".hyper_connection.low_rank")
                        || key.ends_with(".rope.dimension_count")
                        || key.ends_with(".nextn_predict_layers")
                        || key.ends_with(".ple.ngram_size")
                        || key.ends_with(".ple.heads_per_ngram")
                        || key.ends_with(".ple.conv_kernel")
                        || key.ends_with(".ple.eos_token_id")
                        || key.ends_with(".ple.image_token_id")
                        || key.ends_with(".embedding_length_per_layer_input")
                        || key.ends_with(".vision.projection_dim")
                        || key.ends_with(".vision.image_size")
                        || key.ends_with(".vision.patch_size")
                        || key.ends_with(".vision.spatial_merge_size")
                        || key.ends_with(".attention.head_count")
                        || key.ends_with(".attention.head_count_kv")
                        || key.ends_with(".attention.key_length")
                        || key.ends_with(".attention.value_length")
                        || key.ends_with(".attention.indexer.head_count")
                        || key.ends_with(".attention.indexer.key_length")
                        || key.ends_with(".attention.indexer.top_k")
                        || key == "tokenizer.ggml.bos_token_id"
                        || key == "tokenizer.ggml.eos_token_id")
                {
                    let val = read_u32(&mut f)?;
                    if key.ends_with(".block_count") {
                        n_layers = n_layers.max(val as usize);
                    }
                    kv_meta.insert(key, GgufMetaVal::U32(val));
                } else if vtype == 6
                    && (key.ends_with(".rope.freq_base")
                        || key.ends_with(".layer_norm_rms_epsilon")
                        || key.ends_with(".layer_norm_epsilon")
                        || key.ends_with(".expert_weights_scale")
                        || key.ends_with(".ssm.decay_min"))
                {
                    let b = read_u32(&mut f)?;
                    kv_meta.insert(key, GgufMetaVal::F32(f32::from_bits(b)));
                } else if vtype == 7
                    && (key.ends_with(".expert_weights_norm")
                        || key == "tokenizer.ggml.add_bos_token"
                        || key == "tokenizer.ggml.add_eos_token")
                {
                    let mut b = [0u8; 1];
                    f.read_exact(&mut b)?;
                    kv_meta.insert(key, GgufMetaVal::U32(u32::from(b[0] != 0)));
                } else if vtype == 9
                    && key.ends_with(".expert_feed_forward_length")
                {
                    let elem = read_u32(&mut f)?;
                    let cnt = read_u64(&mut f)?;
                    if (elem == 4 || elem == 5) && cnt <= 256 {
                        let mut first_nz = 0u32;
                        let mut arr = Vec::with_capacity(cnt as usize);
                        for _ in 0..cnt {
                            let v = if elem == 5 {
                                (read_u32(&mut f)? as i32).max(0) as u32
                            } else {
                                read_u32(&mut f)?
                            };
                            if first_nz == 0 && v > 0 {
                                first_nz = v;
                            }
                            arr.push(v as u64);
                        }
                        if first_nz > 0 {
                            kv_meta.insert(key.clone(), GgufMetaVal::U32(first_nz));
                        }
                        kv_meta.insert(format!("{key}.arr"), GgufMetaVal::U64Vec(arr));
                    } else {
                        for _ in 0..cnt {
                            skip_val(&mut f, elem, 1)?;
                        }
                    }
                } else if vtype == 9
                    && (key.ends_with(".vision.image_mean") || key.ends_with(".vision.image_std"))
                {
                    let elem = read_u32(&mut f)?;
                    let cnt = read_u64(&mut f)?;
                    if elem == 6 && cnt <= 64 {
                        let mut list = Vec::with_capacity(cnt as usize);
                        for _ in 0..cnt {
                            list.push(f32::from_bits(read_u32(&mut f)?));
                        }
                        kv_meta.insert(key, GgufMetaVal::F32Vec(list));
                    } else {
                        for _ in 0..cnt {
                            skip_val(&mut f, elem, 1)?;
                        }
                    }
                } else if vtype == 9
                    && (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges")
                {
                    let elem = read_u32(&mut f)?;
                    let cnt = read_u64(&mut f)?;
                    if elem == 8 && cnt <= 2_000_000 {
                        let mut list = Vec::with_capacity(cnt as usize);
                        for _ in 0..cnt {
                            list.push(read_str(&mut f)?);
                        }
                        kv_meta.insert(key, GgufMetaVal::StrVec(list));
                    } else {
                        for _ in 0..cnt {
                            skip_val(&mut f, elem, 1)?;
                        }
                    }
                } else if vtype == 9
                    && (key.ends_with(".ple.layers")
                        || key.ends_with(".ple.layer_multipliers")
                        || key.ends_with(".ple.head_offsets")
                        || key.ends_with(".ple.head_vocab_sizes")
                        || key.ends_with(".rope.dimension_sections")
                        || key.ends_with(".attention.recurrent_layers")
                        || key.ends_with(".attention.compress_ratios")
                        || key.ends_with(".attention.head_count_kv")
                        || key.ends_with(".feed_forward_length"))
                {
                    let elem = read_u32(&mut f)?;
                    let cnt = read_u64(&mut f)?;
                    if cnt <= 4096 {
                        let mut list = Vec::with_capacity(cnt as usize);
                        for _ in 0..cnt {
                            let v = match elem {
                                4 => read_u32(&mut f)? as u64,
                                5 => (read_u32(&mut f)? as i32).max(0) as u64,
                                7 => {
                                    let mut b = [0u8; 1];
                                    f.read_exact(&mut b)?;
                                    if b[0] != 0 { 1 } else { 0 }
                                }
                                10 => read_u64(&mut f)?,
                                11 => (read_u64(&mut f)? as i64).max(0) as u64,
                                2 => read_u16(&mut f)? as u64,
                                _ => {
                                    skip_val(&mut f, elem, 1)?;
                                    0
                                }
                            };
                            list.push(v);
                        }
                        kv_meta.insert(key, GgufMetaVal::U64Vec(list));
                    } else {
                        for _ in 0..cnt {
                            skip_val(&mut f, elem, 1)?;
                        }
                    }
                } else {
                    skip_val(&mut f, vtype, 0)?;
                }
            }

            let mut raw_entries = Vec::with_capacity(tensor_count as usize);
            for _ in 0..tensor_count {
                let name = read_str(&mut f)?;
                let nd = read_u32(&mut f)?;
                if nd > 8 {
                    bail!("gguf tensor ndims > 8 for {name}");
                }
                let mut dims = Vec::with_capacity(nd as usize);
                for _ in 0..nd {
                    dims.push(read_u64(&mut f)?);
                }
                let ggml_type = GgmlType::from_u32(read_u32(&mut f)?);
                let rel_off = read_u64(&mut f)?;
                raw_entries.push((name, dims, ggml_type, rel_off));
            }
            let pos = f.stream_position()?;
            let data_start = pos.div_ceil(align) * align;

            for (idx, (name, dims, ggml_type, rel_off)) in raw_entries.iter().enumerate() {
                let file_offset = data_start + rel_off;
                let nelems: u64 = dims.iter().copied().product::<u64>().max(1);
                let byte_len = match ggml_type.block_size_and_bytes() {
                    Some((bs, bb)) => nelems.div_ceil(bs) * bb,
                    None => raw_entries
                        .get(idx + 1)
                        .map(|n| n.3.saturating_sub(*rel_off))
                        .unwrap_or_else(|| fsize.saturating_sub(file_offset)),
                };
                let t_idx = tensors.len();
                by_name.insert(name.clone(), t_idx);
                tensors.push(GgufTensorEntry {
                    name: name.clone(),
                    dims: dims.clone(),
                    ggml_type: *ggml_type,
                    shard_idx,
                    file_offset,
                    byte_len,
                });
            }
        }

        Ok(Self {
            shards,
            arch,
            n_layers,
            kv_meta,
            tensors,
            by_name,
        })
    }

    pub fn meta_u32(&self, key: &str) -> Option<u32> {
        match self.kv_meta.get(key) {
            Some(GgufMetaVal::U32(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        match self.kv_meta.get(key) {
            Some(GgufMetaVal::F32(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn meta_str_vec(&self, key: &str) -> Option<&[String]> {
        match self.kv_meta.get(key) {
            Some(GgufMetaVal::StrVec(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn meta_u64_vec(&self, key: &str) -> Option<&[u64]> {
        match self.kv_meta.get(key) {
            Some(GgufMetaVal::U64Vec(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        match self.kv_meta.get(key) {
            Some(GgufMetaVal::Str(v)) => Some(v.as_str()),
            _ => None,
        }
    }

    pub fn meta_f32_vec(&self, key: &str) -> Option<&[f32]> {
        match self.kv_meta.get(key) {
            Some(GgufMetaVal::F32Vec(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Seek directly to a single row `row_idx` of a 2D tensor `[cols, rows]`.
    pub fn read_tensor_row_slice(&self, name: &str, row_idx: usize) -> Result<(GgmlType, usize, Vec<u8>)> {
        let idx = *self
            .by_name
            .get(name)
            .with_context(|| format!("tensor '{name}' not found in GGUF index"))?;
        let entry = &self.tensors[idx];
        if entry.dims.len() < 2 || entry.dims[2..].iter().any(|&d| d != 1) {
            bail!("expected 2D tensor for row slice '{name}', got {:?}", entry.dims);
        }
        let cols = entry.dims[0] as usize;
        let rows = entry.dims[1] as usize;
        if row_idx >= rows {
            bail!("row_idx {row_idx} out of range ({rows}) for '{name}'");
        }
        let (bs, bb) = entry
            .ggml_type
            .block_size_and_bytes()
            .with_context(|| format!("unsupported quant type {:?}", entry.ggml_type))?;
        let row_bytes = (cols as u64).div_ceil(bs) * bb;
        let mut f = File::open(&self.shards[entry.shard_idx])?;
        f.seek(SeekFrom::Start(entry.file_offset + (row_idx as u64) * row_bytes))?;
        let mut buf = vec![0u8; row_bytes as usize];
        f.read_exact(&mut buf)?;
        Ok((entry.ggml_type, cols, buf))
    }

    pub fn read_tensor_bytes(&self, name: &str) -> Result<(&GgufTensorEntry, Vec<u8>)> {
        let idx = *self
            .by_name
            .get(name)
            .with_context(|| format!("tensor '{name}' not found in GGUF index"))?;
        let entry = &self.tensors[idx];
        let mut f = File::open(&self.shards[entry.shard_idx])?;
        f.seek(SeekFrom::Start(entry.file_offset))?;
        let mut buf = vec![0u8; entry.byte_len as usize];
        f.read_exact(&mut buf)?;
        Ok((entry, buf))
    }

    /// Seek directly inside split GGUF shards to read one 2D expert slice `[cols, rows]` from a 3D MoE tensor `[cols, rows, n_experts]`.
    pub fn read_tensor_expert_slice(
        &self,
        name: &str,
        expert_idx: usize,
    ) -> Result<(GgmlType, usize, usize, Vec<u8>)> {
        let idx = *self
            .by_name
            .get(name)
            .with_context(|| format!("tensor '{name}' not found in GGUF index"))?;
        let entry = &self.tensors[idx];
        if entry.dims.len() < 3 || entry.dims[3..].iter().any(|&d| d != 1) {
            bail!("expected 3D MoE tensor for '{name}', got {:?}", entry.dims);
        }
        let cols = entry.dims[0] as usize;
        let rows = entry.dims[1] as usize;
        let n_experts = entry.dims[2] as usize;
        if expert_idx >= n_experts {
            bail!("expert_idx {expert_idx} out of range ({n_experts}) for '{name}'");
        }
        let (bs, bb) = entry
            .ggml_type
            .block_size_and_bytes()
            .with_context(|| format!("unsupported MoE quant type {:?}", entry.ggml_type))?;
        let row_bytes = (cols as u64).div_ceil(bs) * bb;
        let expert_bytes = row_bytes * (rows as u64);
        let mut f = File::open(&self.shards[entry.shard_idx])?;
        f.seek(SeekFrom::Start(entry.file_offset + (expert_idx as u64) * expert_bytes))?;
        let mut buf = vec![0u8; expert_bytes as usize];
        f.read_exact(&mut buf)?;
        Ok((entry.ggml_type, rows, cols, buf))
    }
}
